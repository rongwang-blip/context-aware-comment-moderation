"""CCC validation 2x2, DeepSeek V2 OFF. Run from moderation-qwen using Python 3.12.
Default: offline. --pilot: first three only. --run: check pilot and finish or resume.
Only V2 OFF calls OpenRouter. The other three arms are read-only.
Independent of repository imports. Prompt equivalent to df2a892 build_messages(...,'parent').
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import httpx
import numpy as np

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash-1017"
BASE = dict(model=MODEL, temperature=0.0, max_tokens=2048, stream=False,
            provider={"only":["together"],"require_parameters":True,"allow_fallbacks":False})
PARAMS = {**BASE, "reasoning":{"enabled":False}}
INTERVAL = 2.0
GUARD = 0.35  # soft stop on recorded usage, not an account spending cap
PILOT = ["240311", "240417", "241198"]
DATA = Path("data/processed/ccc/validation.jsonl")
POLICY = Path("llm/policies/toxicity-v2.md")
SPLIT = Path("data/splits/split_manifest.csv")
ROOT = Path("results/llm")
TAGS = {"minimal_off":"minimal-no-system-reasoning-off", "minimal_on":"minimal-no-system-reasoning-on",
        "v2_off":"toxicity-v2-reasoning-off-2048", "v2_on":"toxicity-v2-reasoning-on"}
FILES = {m:ROOT/(MODEL.split("/")[1]+"@"+tag)/"ccc/validation/parent.jsonl" for m,tag in TAGS.items()}
OUT = FILES["v2_off"]
ERR = OUT.with_suffix(".errors.jsonl")
META = OUT.with_suffix(".settings.json")
REPORT = OUT.parent/"ablation_2x2"
QUESTION = "Is the target comment toxic? Reply with only 1 for toxic or 0 for non-toxic."


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_rows(path):
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8-sig") as f:
        for n,line in enumerate(f,1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                raise SystemExit(f"Invalid JSON at {path} line {n}. Check for an interrupted write.") from None
    return rows


def load_meta(path):
    require(path.is_file(), f"Missing settings: {path}. Use the original moderation-qwen worktree.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_inputs():
    for f in (DATA,POLICY,SPLIT):
        require(f.is_file(), f"Missing {f}. Start from moderation-qwen.")
    raw = DATA.read_bytes()
    rows = load_rows(DATA)
    gold = {str(r["id"]):r for r in rows}
    with SPLIT.open(encoding="utf-8-sig",newline="") as handle:
        groups = {r["id"]:r["group_id"] for r in csv.DictReader(handle) if r["split"]=="validation"}
    require(len(rows)==len(gold)==1950 and list(gold)[:3]==PILOT and set(groups)==set(gold)
            and all(r["label_with_context"] in (0,1) and r["label_with_context"]==r["label"]
                    and r["context_flip"] is (r["label"]!=r["label_without_context"]) for r in rows)
            and sum(r["label"] for r in rows)==22 and sum(r["context_flip"] for r in rows)==101,
            "Unexpected CCC validation data or group IDs.")
    policy = POLICY.read_text(encoding="utf-8")
    prior = load_meta(FILES["v2_on"].with_suffix(".settings.json"))
    expected = dict(params={**BASE,"reasoning":{"enabled":True}},condition="parent",policy="toxicity-v2",
                    policy_sha256=sha(policy.encode()), validation_sha256=sha(raw))
    require(prior==expected,"V2 ON settings, policy or data differ from the original run. No calls.")
    prompts = {}
    mini = {}
    for k,r in gold.items():
        text = "Target comment: "+r["text"]
        if r.get("parent_text") is not None:
            text = "Parent comment: "+r["parent_text"]+"\n"+text
        prompts[k] = [{"role":"system","content":policy},{"role":"user","content":text}]
        mini[k] = [{"role":"user","content":QUESTION+"\n\n"+text}]
    manifest = dict(validation_sha256=sha(raw),question=QUESTION,system_message=None,
                    messages_sha256=sha(json.dumps(mini).encode()),endpoint=URL,
                    condition="parent",split="validation",label_source="label_with_context")
    for name in ("minimal_off","minimal_on"):
        cfg = load_meta(FILES[name].with_suffix(".settings.json"))
        require(cfg==dict(manifest,params={**BASE,"reasoning":{"enabled":name=="minimal_on"}}),
                f"Settings or prompt mismatch in {name}. No calls.")
    meta = dict(prior,params=PARAMS,endpoint=URL,messages_sha256=sha(json.dumps(prompts).encode()),
                split="validation",label_source="label_with_context")
    return gold,groups,prompts,meta


def check_route(r):
    return r.get("model")==MODEL and str(r.get("provider","")).lower() in {"together","togetherai","together ai"}


def read_predictions(name,gold):
    path = FILES[name]
    if name!="v2_off":
        require(path.is_file(),f"Missing previous results: {path}")
    done = {}
    for r in load_rows(path):
        k = r["id"]
        require(k in gold and k not in done and type(r["label"]) is int and r["label"] in (0,1)
                and check_route(r) and r["reasoning_observed"] is name.endswith("_on"),
                f"Duplicate, invalid or mismatched prediction {k} in {path}")
        if name=="v2_off":
            require(r.get("reasoning_tokens")==0 and r.get("arm")=="v2_off",f"Unverified OFF row {k}")
        done[k] = r
    if name!="v2_off":
        missing = {"minimal_off":set(),"minimal_on":{"938595","5503073","5520315","6042455"},
                   "v2_on":{"610095","5621001"}}[name]
        require(gold.keys()-done.keys()==missing, f"Unexpected coverage in {name}. Check the files.")
    return done


def append(path,row):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(row)+"\n")
        f.flush()


def parse(body,k,ms):
    require(check_route(body),f"Unexpected provider/model for {k}. Pending. Check usage.")
    ch = body["choices"][0]
    msg = ch.get("message") or {}
    u = body.get("usage") or {}
    detail = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
    count = detail.get("reasoning_tokens")
    evidence = bool(count or msg.get("reasoning") or msg.get("reasoning_details"))
    cost = u.get("cost")
    if type(cost) not in (float,int) or not math.isfinite(cost) or cost<0:
        cost = None
    row = dict(id=k,arm="v2_off",model=MODEL,provider=body["provider"],latency_ms=ms,
               prompt_tokens=u.get("prompt_tokens"),completion_tokens=u.get("completion_tokens"),
               reasoning_tokens=count,reasoning_observed=evidence,cost_usd=cost)
    text = (msg.get("content") or "").strip()
    finish = ch.get("finish_reason")
    if evidence or type(count) is not int or count!=0:
        return dict(row,error="unexpected_reasoning" if evidence else "missing_reasoning_counter")
    if finish!="stop" or text not in ("0","1"):
        return dict(row,error=finish if finish in ("length","content_filter") else "invalid_output")
    return dict(row,label=int(text),p_positive=None,agreement=None,reasoning="")


def cost_so_far(done,errors):
    rows = [*done.values(),*errors.values()]
    return math.fsum(r["cost_usd"] or 0 for r in rows),sum(r["cost_usd"] is None for r in rows)


def delay(resp,attempt):
    wait = max([15,30,60,120][attempt],60 if resp.status_code==429 else 0)
    raw = resp.headers.get("retry-after","")
    if raw:
        try:
            wait = max(wait,int(raw))
        except ValueError:
            try:
                wait = max(wait,math.ceil((parsedate_to_datetime(raw)-datetime.now(timezone.utc)).total_seconds()))
            except (ValueError,TypeError,OverflowError):
                pass
    return wait


def execute(prompts,done,errors,pilot):
    key = os.getenv("OPENROUTER_API_KEY","").strip()
    require(key and key.isascii() and not any(c.isspace() for c in key),"Missing or invalid OPENROUTER_API_KEY. Use --env-file.")
    require(not any(r["error"] in {"unexpected_reasoning","missing_reasoning_counter"} for r in errors.values()),
            "An OFF response had unverified reasoning. Check the error file before proceeding.")
    keys = PILOT if pilot else list(prompts)
    last = -math.inf
    consecutive = 0
    with httpx.Client(headers={"Authorization":"Bearer "+key},timeout=150,trust_env=False) as client:
        for i,k in enumerate(keys):
            if i==3:
                require(all(v in done for v in PILOT),"Pilot incomplete. Review errors before continuing.")
                print("Pilot verified. Continuing validation.")
            if k in done or k in errors:
                continue
            usd,unknown = cost_so_far(done,errors)
            require(not unknown and usd<GUARD,f"Missing cost or local USD {GUARD:.2f} guard reached. Check usage.")
            for a in range(5):
                time.sleep(max(0,last+INTERVAL-time.monotonic()))
                last = time.monotonic()
                try:
                    resp = client.post(URL,json={**PARAMS,"messages":prompts[k]})
                except httpx.HTTPError:
                    raise SystemExit(f"Network interruption at {k}. Check usage before resuming.") from None
                ms = round((time.monotonic()-last)*1000,1)
                if resp.is_success:
                    break
                code = resp.status_code
                append(OUT.with_suffix(".http.jsonl"),dict(id=k,status=code,attempt=a+1,utc=datetime.now(timezone.utc).isoformat()))
                require(code in (429,500,502,503,504) and a<4, f"HTTP {code} on {k}. Still pending. Review before resuming.")
                wait = delay(resp,a)
                require(wait<=600,f"Wait at least {wait}s before resuming.")
                print(f"HTTP {code} on {k}. Retry {a+1}/4 in {wait}s.")
                time.sleep(wait)
            try:
                r = parse(resp.json(),k,ms)
            except (ValueError,TypeError,KeyError,IndexError,AttributeError):
                raise SystemExit(f"Malformed response at {k}. Still pending. Check usage.") from None
            if "error" in r:
                append(ERR,r)
                errors[k] = r
                consecutive += 1
                print("Excluded",k,r["error"])
                require(i>=3 and consecutive<3 and r["error"] in {"length","content_filter","invalid_output"},
                        "Paused. Inspect the error file. No label was assigned.")
            else:
                append(OUT,r)
                done[k] = r
                consecutive = 0
                if i<3 or len(done)%25==0 or i==len(keys)-1:
                    print(f"[V2 OFF] saved={len(done)}/1950 ID={k} label={r['label']} reasoning_tokens=0 "
                          f"completion={r['completion_tokens']} reported USD={cost_so_far(done,errors)[0]:.6f}")
            require(r["cost_usd"] is not None,"Usage cost missing. Check account usage.")


def save_csv(file,rows):
    with file.open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def macro(counts):
    tn,fp,fn,tp = np.moveaxis(counts,-1,0)
    return tn/np.maximum(1,2*tn+fp+fn)+tp/np.maximum(1,2*tp+fp+fn)


def summarize(gold,groups,runs,errors):
    keys = [k for k in gold if all(k in r for r in runs.values())]
    require(keys,"No shared predictions.")
    REPORT.mkdir(parents=True,exist_ok=True)
    rows = [dict(id=k,group_id=groups[k],gold=r["label_with_context"],context_flip=int(r["context_flip"]),
                 shared=int(all(k in d for d in runs.values())),
                 **{name:d.get(k,{}).get("label","") for name,d in runs.items()}) for k,r in gold.items()]
    save_csv(REPORT/"predictions.csv",rows)
    stats,contrasts = [],[]
    # Order: minimal OFF, minimal ON, V2 OFF, V2 ON.
    weights = {"reasoning_minimal":[-1,1,0,0], "reasoning_v2":[0,0,-1,1],
               "v2_minus_minimal_off":[-1,0,1,0],"v2_minus_minimal_on":[0,-1,0,1],
               "interaction":[1,-1,-1,1]}
    for scope,ids in [("all",keys),("context_flip",[k for k in keys if gold[k]["context_flip"]]),
                      ("stable",[k for k in keys if not gold[k]["context_flip"]])]:
        if not ids:
            continue
        gid,ix = np.unique([groups[k] for k in ids],return_inverse=True)
        ix = ix.reshape(-1)
        y = np.asarray([gold[k]["label_with_context"] for k in ids])
        bins = []
        for name,pred in runs.items():
            code = 2*y+np.array([pred[k]["label"] for k in ids])
            bins.append(np.bincount(4*ix+code,minlength=4*len(gid)).reshape(-1,4))
        mat = np.stack(bins,axis=1)
        counts = mat.sum(axis=0)
        points = macro(counts)
        print(f"\n{scope} | common n={len(ids)} | gold toxic={y.sum()} | groups={len(gid)}")
        for m,c,f in zip(runs,counts,points):
            tn,fp,fn,tp = map(int,c)
            stats.append(dict(scope=scope,arm=m,n=len(ids),gold_toxic=int(y.sum()),macro_f1=f,
                              precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                              accuracy=(tn+tp)/len(ids),tp=tp,fp=fp,fn=fn,tn=tn))
            print(f"  {m:<12} Macro-F1={f:.5f}  TP={tp}  FP={fp}  FN={fn}  TN={tn}  Recall={stats[-1]['recall']:.4f}")
        # Paired cluster bootstrap. One draw of thread groups for all four conditions.
        rng = np.random.default_rng(595)
        samples = []
        for _ in range(100):
            draw = rng.integers(0,len(gid),size=(100,len(gid)))
            reps = np.array([np.bincount(x,minlength=len(gid)) for x in draw])
            samples.append(macro((reps@mat.reshape(len(gid),16)).reshape(100,4,4)))
        b = np.vstack(samples)
        for label,w in weights.items():
            diff = points@w
            low,high = np.quantile(b@w,[.025,.975])
            contrasts.append(dict(scope=scope,comparison=label,n=len(ids),groups=len(gid),
                                  delta_macro_f1=diff,ci_low=low,ci_high=high))
            print(f"  {label:<23} {diff:+.5f}  95% CI [{low:+.5f}, {high:+.5f}]")
    save_csv(REPORT/"scores.csv",stats)
    save_csv(REPORT/"contrasts.csv",contrasts)
    save_csv(REPORT/"coverage.csv",[
        dict(arm=m,valid=len(p),missing=len(gold)-len(p),
             missing_ids=" ".join(sorted(gold.keys()-p.keys())),
             successful_usd=sum(r["cost_usd"] for r in p.values()) if all(r.get("cost_usd") is not None for r in p.values()) else "",
             mean_ms=np.mean([r["latency_ms"] for r in p.values()]))
        for m,p in runs.items()])
    (REPORT/"README.txt").write_text(
        "Exploratory CCC validation, parent context. All four scores per slice use shared valid IDs only.\n"
        "Gold = with-context majority. Missing predictions remain blank. Costs and latency cover valid rows only.\n"
        "Reasoning = ON minus OFF. Interaction = (V2 ON - V2 OFF) - (Minimal ON - Minimal OFF) in Macro-F1.\n"
        "Paired percentile bootstrap by group_id, 10000 replicates, seed 595, zero for undefined F1.\n"
        "Intervals exclude repeated-run and policy selection uncertainty. V2 was chosen on validation.\n"
        "Context flip means the with- and without-context gold labels differ. All arms see parents.\n"
        f"V2 OFF excluded IDs and reasons: {[(k,v['error']) for k,v in errors.items()]}\n",encoding="utf-8")
    import zipfile
    with zipfile.ZipFile(REPORT.parent/"DeepSeek_2x2.zip","w",zipfile.ZIP_DEFLATED) as z:
        for f in ("scores.csv","contrasts.csv","predictions.csv","coverage.csv","README.txt"):
            z.write(REPORT/f,f)
        z.write(OUT,"DeepSeek_V2_OFF.jsonl")
        z.write(META,"DeepSeek_V2_OFF.settings.json")
        if ERR.exists():
            z.write(ERR,"DeepSeek_V2_OFF.errors.jsonl")
    print("\nInteraction = (V2 ON - V2 OFF) - (Minimal ON - Minimal OFF).")
    print("Report:",(REPORT.parent/"DeepSeek_2x2.zip").resolve())


def lock_worker():
    OUT.parent.mkdir(parents=True,exist_ok=True)
    h = OUT.with_suffix(".lock").open("a+b")
    try:
        if os.name=="nt":
            import msvcrt
            h.seek(0)
            msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(h.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        h.close()
        raise SystemExit("A V2 OFF worker is already running or the output is locked.") from None
    return h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--pilot",action="store_true",help="Paid: first three IDs only")
    flags.add_argument("--run",action="store_true",help="Paid: start or resume; automatically verify the first three")
    flags.add_argument("--check",action="store_true",help="Offline status and final scoring (default)")
    args = parser.parse_args()
    paid = args.pilot or args.run
    gold,groups,prompts,meta = load_inputs()
    from contextlib import nullcontext
    with lock_worker() if paid else nullcontext():
        if META.exists():
            require(load_meta(META)==meta,"Existing V2 OFF settings differ. Refusing to mix runs.")
        else:
            require(not OUT.exists() and not ERR.exists(),"Existing output without settings. Check the run directory.")
            if paid:
                with META.open("x",encoding="utf-8") as f:
                    json.dump(meta,f,indent=2)
        runs = {m:read_predictions(m,gold) for m in TAGS}
        done = runs["v2_off"]
        errors = {}
        for row in load_rows(ERR):
            k = row["id"]
            require(k in gold and k not in done and k not in errors and row.get("error"),f"Invalid excluded ID {k}")
            errors[k] = row
        def status():
            usd,unknown = cost_so_far(done,errors)
            print(f"V2 OFF saved={len(done)}/1950 excluded={len(errors)} pending={1950-len(done)-len(errors)} "
                  f"reported USD={usd:.6f} unknown costs={unknown}")
        print("DeepSeek | Together | parent | toxicity-v2 | reasoning OFF | max_tokens=2048 | 30 RPM")
        print("Verified previous arms:",{m:len(v) for m,v in runs.items() if m!="v2_off"})
        print(OUT)
        status()
        if paid and len(done)+len(errors)<1950:
            try:
                execute(prompts,done,errors,args.pilot)
            except KeyboardInterrupt:
                raise SystemExit("Interrupted. Saved IDs will be skipped on --run.") from None
            finally:
                status()
        if not paid:
            print("Offline. No requests sent.")
        if len(done)+len(errors)==1950:
            require(not any(r["error"] in {"unexpected_reasoning","missing_reasoning_counter"} for r in errors.values()),
                    "Unverified reasoning in OFF. Review before scoring.")
            summarize(gold,groups,runs,errors)


if __name__=="__main__":
    main()
