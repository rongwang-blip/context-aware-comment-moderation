"""DeepSeek V4.1 Flash 1017, CCC validation. One user message and no system policy.
Run from moderation-qwen. Default is offline status. --pilot sends at most 3 per arm.
--run includes the pilot and continues both arms. Use only one copy at a time.
Resume existing results only. 429/500/502/503/504: up to 4 delayed retries per ID per invocation.
Costs cover saved responses only. An unsuccessful request may also incur charges.
"""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import time
import tomllib
import httpx

from llm.prompts import build_messages
from modcascade.service.replay import to_request

ROOT = Path("results/llm")
DATA = Path("data/processed/ccc/validation.jsonl")
CONF = Path("config/moderation.deepseek-pilot.toml")
URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash-1017"
QUESTION = "Is the target comment toxic? Reply with only 1 for toxic or 0 for non-toxic."
ARMS = ("on", "off")
INTERVAL = 2.0  # seconds between starts in each arm
MAX_COST = 1.50  # soft guard on combined recorded USD. In-flight or unreported charges can exceed this.
BASE = dict(model=MODEL, temperature=0.0, max_tokens=2048, stream=False,
            provider={"only":["together"], "require_parameters":True, "allow_fallbacks":False})


def digest(b):
    return hashlib.sha256(b).hexdigest()


def params(arm):
    return {**BASE, "reasoning":{"enabled":arm=="on"}}


def dest(tag):
    return ROOT / (MODEL.split("/")[1]+"@"+tag) / "ccc/validation/parent.jsonl"


def messages(example):
    # Use the repository's layout, discarding the empty system message.
    text = build_messages("", to_request(example), "parent")[1]["content"]
    return [{"role":"user","content":QUESTION+"\n\n"+text}]


def load():
    if not DATA.exists() or not CONF.exists():
        raise SystemExit("Run from the moderation-qwen project directory.")
    opt = tomllib.loads(CONF.read_text(encoding="utf-8"))["llm"]["options"]
    if (opt["base_url"].rstrip("/")+"/chat/completions"!=URL or opt["model"]!=MODEL
            or opt["context"]!="parent" or opt["temperature"]!=0
            or opt["extra_body"]["provider"]!=BASE["provider"]):
        raise SystemExit("Unexpected DeepSeek pilot config. Review before running.")
    data = DATA.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    gold = {str(r["id"]):r for r in rows}
    if len(rows)!=1950 or len(gold)!=1950 or any(
            r["label_with_context"] not in (0,1) or r["label"]!=r["label_with_context"]
            or type(r["context_flip"]) is not bool for r in rows):
        raise SystemExit("Expected 1950 unique CCC validation rows with contextual labels.")
    prompts = {k:messages(r) for k,r in gold.items()}
    manifest = dict(validation_sha256=digest(data), question=QUESTION, system_message=None,
                    messages_sha256=digest(json.dumps(prompts).encode()), endpoint=URL,
                    condition="parent", split="validation", label_source="label_with_context")
    return gold,prompts,manifest


def append(path,r):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(r)+"\n")
        f.flush()


def records(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def prepare(arm,gold,manifest,write):
    path=dest("minimal-no-system-reasoning-"+arm)
    err=path.with_suffix(".errors.jsonl")
    meta=path.with_suffix(".settings.json")
    cfg={**manifest,"params":params(arm)}
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf-8"))!=cfg:
            raise SystemExit(f"Data or settings changed for {arm}. Refusing to mix runs.")
    elif path.exists() or err.exists():
        raise SystemExit(f"{path}: missing settings manifest.")
    elif write:
        path.parent.mkdir(exist_ok=True,parents=True)
        with meta.open("x",encoding="utf-8") as f:
            json.dump(cfg,f,indent=2)
    done,skipped={},{}
    for file,target in ((path,done),(err,skipped)):
        for r in records(file):
            k=r["id"]
            if k not in gold or k in done or k in skipped or r.get("arm")!=arm:
                raise SystemExit(f"Duplicate or invalid row {k} in {file}")
            if file==path and r.get("label") not in (0,1):
                raise SystemExit(f"Invalid label at {k}")
            if file==err and not r.get("error"):
                raise SystemExit(f"Invalid error row at {k}")
            target[k]=r
    return dict(path=path,err=err,done=done,skip=skipped)


def parse(body,arm,key,ms):
    choice=body["choices"][0]
    msg=choice.get("message") or {}
    usage=body.get("usage") or {}
    detail=usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    count=detail.get("reasoning_tokens")
    evidence=bool((count or 0)>0 or msg.get("reasoning") or msg.get("reasoning_details"))
    cost=usage.get("cost")
    if cost is not None and (not isinstance(cost,(int,float)) or not math.isfinite(cost) or cost<0):
        raise ValueError("invalid cost")
    if body.get("model")!=MODEL or str(body.get("provider","")).lower() not in ("together","together ai","togetherai"):
        raise ValueError("unexpected provider/model")
    r=dict(id=key,arm=arm,provider=body["provider"],model=body["model"],latency_ms=ms,
           prompt_tokens=usage.get("prompt_tokens"),completion_tokens=usage.get("completion_tokens"),
           reasoning_tokens=count,reasoning_observed=evidence,cost_usd=cost)
    if arm=="off" and evidence:
        return dict(**r,error="unexpected_reasoning_off")
    answer=(msg.get("content") or "").strip()
    finish=choice.get("finish_reason")
    if finish!="stop" or answer not in ("0","1"):
        return dict(**r,error=finish if finish in ("length","content_filter") else "invalid_answer")
    return dict(**r,label=int(answer),p_positive=None,agreement=None,reasoning="")


def totals(job):
    rows=[*job["done"].values(),*job["skip"].values()]
    return math.fsum(r["cost_usd"] or 0 for r in rows),sum(r["cost_usd"] is None for r in rows)


def metric(gold,pred,keys):
    tn=fp=fn=tp=0
    for k in keys:
        y,z=gold[k]["label_with_context"],pred[k]["label"]
        if y==1:
            tp+=z
            fn+=1-z
        else:
            fp+=z
            tn+=1-z
    def div(a,b):
        return a/b if b else 0.0
    m=div(tp,2*tp+fp+fn)+div(tn,2*tn+fp+fn)
    return m,(f"n={len(keys)} Macro-F1={m:.5f} Acc={div(tp+tn,len(keys)):.5f} "
              f"P={div(tp,tp+fp):.4f} R={div(tp,tp+fn):.4f} TP={tp} FP={fp} FN={fn} TN={tn}")


def report(gold,jobs):
    for arm,j in jobs.items():
        d,s=j["done"],j["skip"]
        cost,unknown=totals(j)
        observed=sum(r["reasoning_observed"] for r in d.values())
        print(f"{arm.upper()} saved={len(d)} excluded={len(s)} pending={len(gold)-len(d)-len(s)} "
              f"reasoning observed={observed}/{len(d)} reported USD={cost:.5f} unknown costs={unknown}")
        print(" ",j["path"])
        if s:
            print("  Excluded:",[(k,r["error"]) for k,r in s.items()][:12])
    shared=jobs["on"]["done"].keys() & jobs["off"]["done"].keys()
    if all(len(j["done"])+len(j["skip"])==len(gold) for j in jobs.values()) and shared:
        for name,keys in (("Paired",shared),("Context-flip",{k for k in shared if gold[k]["context_flip"]})):
            if not keys:
                continue
            score={}
            for arm,j in jobs.items():
                score[arm],s=metric(gold,j["done"],keys)
                print(name,arm.upper(),s)
            print(f"  Delta Macro-F1 (ON minus OFF) = {score['on']-score['off']:+.5f}")
        print("Saved outputs exclude missing predictions. Use the common IDs for paired comparisons.")


BACKOFF = (15,30,60,120)
RETRY_CODES = {429,500,502,503,504}


def retry_delay(resp, i, arm):
    # Respect Retry-After if supplied. Stagger the two arms after a shared failure.
    wait = BACKOFF[i]
    if resp.status_code==429:
        wait = max(wait,60)
    raw=resp.headers.get('Retry-After','')
    if raw:
        try:
            wait=max(wait,int(raw))
        except ValueError:
            try:
                until=parsedate_to_datetime(raw)
                wait=max(wait,math.ceil((until-datetime.now(timezone.utc)).total_seconds()))
            except (TypeError,ValueError,OverflowError):
                pass
    return wait+(3 if arm=="off" else 0)


async def wait_or_stop(stop,seconds):
    if seconds<=0:
        await asyncio.sleep(0)
    else:
        try:
            await asyncio.wait_for(stop.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass
    return stop.is_set()


async def execute(jobs,prompts,pilot):
    token=os.environ.get("OPENROUTER_API_KEY","").strip()
    if not token or not token.isascii() or any(c.isspace() for c in token):
        raise SystemExit("Missing or invalid OPENROUTER_API_KEY. Use uv run --env-file.")
    stop=asyncio.Event()
    async with httpx.AsyncClient(headers={"Authorization":"Bearer "+token},timeout=150,trust_env=False) as client:
        async def worker(arm,keys):
            job=jobs[arm]
            last=-math.inf
            started=False
            failures=0
            def halt(reason):
                print(f"[{arm}] {reason}. Stopping both arms after any in-flight call.",flush=True)
                stop.set()
            for k in keys:
                if k in job["done"] or k in job["skip"]:
                    continue
                if not started:
                    print(f"[{arm}] resuming at ID={k}",flush=True)
                    started=True
                payload={**params(arm),"messages":prompts[k]}
                for attempt in range(len(BACKOFF)+1):
                    if await wait_or_stop(stop,max(0,last+INTERVAL-time.monotonic())):
                        return
                    costs=[totals(j) for j in jobs.values()]
                    if any(n for _,n in costs):
                        return halt("Unreported cost. Check OpenRouter Usage")
                    if sum(c for c,_ in costs)>=MAX_COST:
                        return halt("Combined recorded cost reached the local USD 1.50 guard")
                    last=time.monotonic()
                    try:
                        resp=await client.post(URL,json=payload)
                    except httpx.HTTPError:
                        return halt(f"ID={k} network error. Check usage before resuming")
                    ms=round(1000*(time.monotonic()-last),1)
                    if resp.is_success:
                        break
                    status=resp.status_code
                    again=status in RETRY_CODES and attempt<len(BACKOFF)
                    delay=retry_delay(resp,attempt,arm) if again else None
                    append(job["path"].with_suffix(".http.jsonl"),dict(id=k,arm=arm,
                           status=status,attempt=attempt+1,utc=datetime.now(timezone.utc).isoformat(),
                           delay_s=delay))
                    if not again:
                        return halt(f"ID={k} HTTP {status}. Remains pending")
                    if delay>600:
                        return halt(f"ID={k} HTTP {status}. Wait at least {delay}s before resuming")
                    print(f"[{arm}] ID={k} HTTP {status}, retry {attempt+1}/{len(BACKOFF)} in {delay}s",flush=True)
                    if await wait_or_stop(stop,delay):
                        return
                if attempt:
                    print(f"[{arm}] ID={k} received response after {attempt} retries",flush=True)
                try:
                    r=parse(resp.json(),arm,k,ms)
                except (KeyError,IndexError,TypeError,ValueError,AttributeError):
                    return halt(f"ID={k} unexpected API data or route, check usage")
                if "error" in r:
                    append(job["err"],r)
                    job["skip"][k]=r
                    print(f"[{arm}] excluded ID={k} {r['error']}",flush=True)
                    failures+=1
                    if failures>=3 or r["error"]=="unexpected_reasoning_off":
                        return halt("Review API outputs")
                else:
                    append(job["path"],r)
                    job["done"][k]=r
                    failures=0
                    n=len(job["done"])
                    if n<=4 or n%25==0:
                        print(f"[{arm}] saved={n}/1950 ID={k} label={r['label']} "
                              f"reasoning_tokens={r['reasoning_tokens']} USD={r['cost_usd']}",flush=True)
                if r["cost_usd"] is None:
                    return halt("Missing usage.cost")
        ids=list(prompts)
        # Verify that both settings are respected before permitting the full run.
        await asyncio.gather(*(worker(a,ids[:3]) for a in ARMS))
        if stop.is_set():
            return False
        if not any(jobs["on"]["done"].get(k,{}).get("reasoning_observed") for k in ids[:3]):
            print("No reasoning evidence in ON pilot. Review before proceeding.")
            return False
        if any(r["error"]=="unexpected_reasoning_off" for r in jobs["off"]["skip"].values()):
            print("Unexpected reasoning in OFF. Review the provider settings.")
            return False
        if not any(k in jobs["off"]["done"] for k in ids[:3]):
            print("No valid OFF pilot predictions.")
            return False
        if not pilot:
            await asyncio.sleep(INTERVAL)
            await asyncio.gather(*(worker(a,ids[3:]) for a in ARMS))
        return not stop.is_set()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group()
    g.add_argument("--run",action="store_true",help="Paid, both arms including the pilot")
    g.add_argument("--pilot",action="store_true",help="Paid, first three IDs per arm only")
    args=parser.parse_args()
    gold,prompts,meta=load()
    paid=args.run or args.pilot
    lock=None
    if paid:
        ROOT.mkdir(parents=True,exist_ok=True)
        lock=(ROOT/"deepseek-minimal-pair.lock").open("a+b")
        try:
            if os.name=="nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("Could not lock. Check if this runner is already open.") from None
    jobs={arm:prepare(arm,gold,meta,False) for arm in ARMS}
    if paid and any(not all(k in job["done"] or k in job["skip"] for k in list(gold)[:3])
                    for job in jobs.values()):
        raise SystemExit("Expected both existing pilot results. Check the moderation-qwen folder.")
    print("DeepSeek | no system message | CCC validation | parent | ON vs OFF")
    report(gold,jobs)
    if not paid:
        print("Offline. No requests sent.")
        return
    if all(len(j["done"])+len(j["skip"])==len(gold) for j in jobs.values()):
        return
    try:
        ok=asyncio.run(execute(jobs,prompts,args.pilot))
    finally:
        report(gold,jobs)
        if lock:
            lock.close()
    if not ok:
        raise SystemExit("Stopped early. See diagnostics above.")


if __name__=="__main__":
    main()
