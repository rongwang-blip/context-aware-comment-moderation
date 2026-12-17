"""Finish Qwen4 Max reasoning ON only. Offline status by default.
Run from moderation-qwen with --resume after the old runner exits. At most 49 pending IDs.
Use original settings and append only successful responses. Retry HTTP 429 twice at most.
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

MODELS = {
    "qwen4": ("qwen/qwen4-max", "alibaba", 10),
}
URL = "https://openrouter.ai/api/v1/chat/completions"
TAG = "toxicity-v2-reasoning-on"
PILOT = ["240311", "240417", "241198"]
MAX_TOKENS = 2048


def prepare(name, policy, data):
    model, provider, rpm = MODELS[name]
    cfg = Path(f"config/moderation.{name}-pilot.toml")
    opt = tomllib.loads(cfg.read_text(encoding="utf-8"))["llm"]["options"]
    route = opt["extra_body"]["provider"]
    if (opt["model"] != model or opt["base_url"].rstrip("/") != URL.rsplit("/chat", 1)[0]
            or route["only"] != [provider] or opt["temperature"] != 0.0
            or opt["context"] != "parent" or route.get("allow_fallbacks") is not False):
        raise ValueError(f"{cfg}: changed model, provider, context or temperature. Review before running.")
    body = dict(model=model, provider=route, temperature=0.0, max_tokens=MAX_TOKENS,
                reasoning={"enabled": True}, stream=False)
    target = Path("results/llm") / (model.split("/")[-1] + "@" + TAG) / "ccc/validation/parent.jsonl"
    manifest = dict(params=body, condition="parent", policy="toxicity-v2",
                    policy_sha256=hashlib.sha256(policy.encode()).hexdigest(),
                    validation_sha256=hashlib.sha256(data).hexdigest())
    meta = target.with_suffix(".settings.json")
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{target}: existing settings differ. Stopping to avoid mixing runs.")
    else:
        raise ValueError(f"{target}: original settings file required. Use the same moderation-qwen folder.")
    done = {}
    if target.exists():
        for line in target.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["id"] in done or r["label"] not in (0, 1):
                raise ValueError(f"Check duplicate or invalid ID in {target}")
            done[r["id"]] = r
    if not (all(i in done for i in PILOT) and any(done[i]["reasoning_observed"] for i in PILOT)):
        raise ValueError(f"{name}: Missing original pilot. Check your worktree.")
    return name, body, rpm, target, done


def unpack(reply, key, ms):
    ch = reply["choices"][0]
    msg = ch["message"]
    answer = (msg.get("content") or "").strip()
    if ch.get("finish_reason") != "stop" or answer not in ("0", "1"):
        raise ValueError("missing binary answer or finish_reason=" + str(ch.get("finish_reason")))
    usage = reply.get("usage") or {}
    details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    count = details.get("reasoning_tokens")
    evidence = bool((count or 0) > 0 or msg.get("reasoning") or msg.get("reasoning_details"))
    return dict(id=key, label=int(answer), p_positive=None, agreement=None, reasoning="",
                prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                latency_ms=round(ms, 1), reasoning_tokens=count, reasoning_observed=evidence,
                cost_usd=usage.get("cost"), provider=reply.get("provider"), model=reply.get("model"))



def skip_reason(detail):
    s = detail.lower()
    if "finish_reason=length" in s:
        return "length"
    if ("finish_reason=content_filter" in s or
        (s.startswith(("http 403 ", "http 400 ")) and any(t in s for t in
         ("inappropriate content", "datainspectionfailed", "data_inspection_failed")))):
        return "content_filter"
    return None


def inspect_job(job, examples):
    name, body, rpm, path, done = job
    latest = {}
    errors = path.with_suffix(".errors.jsonl")
    if errors.exists():
        for line in errors.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["id"] not in done:
                    latest[r["id"]] = r["error"]
    if (set(done) | set(latest)) - set(examples):
        raise ValueError("Unknown ID in " + str(path))
    skipped = {i: skip_reason(s) for i, s in latest.items() if skip_reason(s)}
    pending = [i for i in examples if i not in done and i not in skipped]
    costs = [r["cost_usd"] for r in done.values() if isinstance(r.get("cost_usd"), (float,int))]
    estimate = None
    print(f"\n[{name}] saved={len(done)}/{len(examples)} | excluded={len(skipped)} | pending={len(pending)}")
    if len(costs)==len(done) and costs:
        total = math.fsum(costs)
        estimate = total / len(costs) * len(pending)
        print(f"  Saved cost USD {total:.5f} | estimated additional USD {estimate:.4f}")
    else:
        print(f"  Cost records incomplete: {len(costs)}/{len(done)}")
    print(f"  Skipped IDs and reasons: {list(skipped.items())[:12]}")
    print(f"  Next pending ID: {pending[0] if pending else '-'}")
    code402 = [i for i,v in latest.items() if v.startswith("HTTP 402")]
    if code402:
        print(f"  Previous HTTP 402, still pending: {code402[:10]}")
    return pending, estimate


def append(path,record):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(record)+"\n")
        f.flush()


def delay(value,attempt):
    base=60*(attempt+1)
    if not value:
        return base
    try:
        return max(base,int(value))
    except ValueError:
        try:
            return max(base,math.ceil((parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds()))
        except (TypeError,ValueError,OverflowError):
            return base


def order(path,todo):
    last={}
    err=path.with_suffix(".errors.jsonl")
    if err.exists():
        for line in err.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r=json.loads(line)
                last[r["id"]]=r["error"]
    # Do new work and recover interrupted work before revisiting previous provider errors.
    def priority(i):
        error=last.get(i,"")
        if not error or error.startswith("HTTP 429"):
            return 0
        return 2 if error.startswith("HTTP 400") else 1
    return sorted(todo,key=priority)


async def finish(job,todo,examples,policy,token):
    _,body,rpm,path,done=job
    errors=path.with_suffix(".errors.jsonl")
    stamp=path.stat().st_size
    last=-math.inf
    consecutive=0
    async with httpx.AsyncClient(timeout=150,trust_env=False,headers={"Authorization":"Bearer "+token}) as client:
        for n,k in enumerate(order(path,todo),1):
            payload={**body,"messages":build_messages(policy,to_request(examples[k]),"parent")}
            for attempt in range(3):
                await asyncio.sleep(max(0,last+60/rpm-time.monotonic()))
                if path.stat().st_size!=stamp:
                    raise SystemExit("Another writer detected. Stopping.")
                print(f"[{n}/{len(todo)}] ID={k} attempt={attempt+1}",flush=True)
                last=time.monotonic()
                try:
                    resp=await client.post(URL,json=payload)
                except httpx.HTTPError:
                    raise SystemExit("Network error. Check account usage before resuming.") from None
                ms=1000*(time.monotonic()-last)
                if resp.status_code!=429:
                    break
                append(errors,dict(id=k,error="HTTP 429 rate limited"))
                wait=delay(resp.headers.get("Retry-After"),attempt)
                if attempt==2 or wait>600:
                    raise SystemExit(f"HTTP 429 persists. ID still pending. Wait at least {wait}s before resuming.")
                print(f"HTTP 429. Waiting {wait}s before retry.",flush=True)
                await asyncio.sleep(wait)
            if path.stat().st_size!=stamp:
                raise SystemExit("Another writer detected. Stopping before append.")
            issue=None
            if resp.is_success:
                try:
                    reply=resp.json()
                    row=unpack(reply,k,ms)
                except (ValueError,KeyError,IndexError,AttributeError,TypeError) as exc:
                    issue=str(exc) if str(exc).startswith("missing binary answer or finish_reason=") else "invalid response"
                else:
                    if row["model"] and row["model"]!=body["model"]:
                        raise SystemExit("Model mismatch. Prediction not saved.")
            else:
                issue=f"HTTP {resp.status_code} provider error"
                if resp.status_code in (400,403) and skip_reason(f"HTTP {resp.status_code} "+resp.text):
                    issue=f"HTTP {resp.status_code} inappropriate content"
            if issue:
                append(errors,dict(id=k,error=issue[:160]))
                print(f"  {issue[:160]} | {'excluded' if skip_reason(issue) else 'pending'}",flush=True)
                consecutive+=1
                if (not resp.is_success and resp.status_code!=400 and not skip_reason(issue)) or consecutive>=3:
                    raise SystemExit("Stopped. Review the status before further calls.")
                continue
            append(path,row)
            stamp=path.stat().st_size
            done[k]=row
            consecutive=0
            print(f"  saved={len(done)}/1950 label={row['label']} cost_usd={row['cost_usd']}",flush=True)


async def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume",action="store_true",help="Send paid Qwen requests")
    args=p.parse_args()
    data=Path("data/processed/ccc/validation.jsonl").read_bytes()
    rows=[json.loads(l) for l in data.splitlines() if l.strip()]
    examples={str(x["id"]):x for x in rows}
    if len(examples)!=1950 or len(rows)!=1950 or list(examples)[:3]!=PILOT:
        raise SystemExit("Unexpected validation split. Check project folder.")
    policy=Path("llm/policies/toxicity-v2.md").read_text(encoding="utf-8")
    job=prepare("qwen4",policy,data)
    lock=None
    if args.resume:
        lock=job[3].with_suffix(".finish.lock").open("a+b")
        try:
            if os.name=="nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("Cannot lock output. Check for another finish_qwen process.") from None
        job=prepare("qwen4",policy,data)
    todo,_=inspect_job(job,examples)
    if not args.resume or not todo:
        print("No requests sent.")
        return
    if len(todo)>49 or len(job[4])<1895:
        raise SystemExit("This recovery script expects at least 1895 saved and at most 49 pending.")
    token=os.environ.get("OPENROUTER_API_KEY","").strip()
    if not token:
        raise SystemExit("Missing OPENROUTER_API_KEY. Use uv run --env-file.")
    print("Qwen only | 10 RPM | new/interrupted rows first | earlier HTTP 400 last")
    try:
        await finish(job,todo,examples,policy,token)
    finally:
        remaining,_=inspect_job(prepare("qwen4",policy,data),examples)
        lock.close()
    if remaining:
        print("Still pending (no labels assigned):",remaining)
        raise SystemExit("Review outstanding errors before deciding to retry.")


if __name__=="__main__":
    asyncio.run(main())
