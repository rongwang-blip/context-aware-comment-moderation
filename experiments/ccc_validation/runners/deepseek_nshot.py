"""DeepSeek V2 OFF • paired CCC zero-shot vs N-shot validation.
From the moderation-qwen root run with --check (offline), --pilot (3 paid calls)
or --run (paid, pilot + resume). One seed and one shot count per invocation.
Defaults: 4 shots, seed 42. Repeat with the same options to resume.
Only the N-shot predictions are requested. No training or test inference.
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
GUARD = 0.80  # soft stop on recorded usage, not an account spending cap
PILOT = ["240311", "240417", "241198"]
DATA = Path("data/processed/ccc/validation.jsonl")
POLICY = Path("llm/policies/toxicity-v2.md")
SPLIT = Path("data/splits/split_manifest.csv")
ROOT = Path("results/llm")

TRAIN = Path("data/processed/ccc/train.jsonl")
ZERO = ROOT / (MODEL.split("/")[1]+"@toxicity-v2-reasoning-off-2048") / "ccc/validation/parent.jsonl"


def configure(shots,seed):
    global OUT,ERR,META,ARM,REPORT
    ARM = f"v2_off_{shots}shot_seed{seed}"
    tag = f"toxicity-v2-reasoning-off-2048-{shots}shot-seed{seed}"
    OUT = ROOT/(MODEL.split("/")[1]+"@"+tag)/"ccc/validation/parent.jsonl"
    ERR = OUT.with_suffix(".errors.jsonl")
    META = OUT.with_suffix(".settings.json")
    REPORT = OUT.parent/f"DeepSeek_{shots}shot_seed{seed}.zip"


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


def select(train, group, shots, seed):
    # Stable across row order. Each successive block has 1 positive and 3 negatives.
    def rank(tag,key):
        return sha(f"ccc/{seed}/{tag}/{key}".encode())
    selected, used_groups, seen = [], set(), set()
    pool = sorted(train,key=lambda k:rank("pool",k))
    for block in range(shots//4):
        ids = []
        for label in (1,0,0,0):
            for k in pool:
                r = train[k]
                signature = " ".join(r["text"].casefold().split())
                if (r["label_with_context"]!=label or not r["parent_text"] or not signature
                        or group[k] in used_groups or signature in seen):
                    continue
                used_groups.add(group[k])
                seen.add(signature)
                ids.append(k)
                break
            else:
                raise SystemExit("Not enough distinct training examples.")
        selected.extend(sorted(ids,key=lambda k:rank("order",k)))
    return selected


def user_turn(r):
    # Same rendering as build_messages(policy, to_request(example), "parent") at df2a892.
    text = "Target comment: "+r["text"]
    if r.get("parent_text") is not None:
        text = "Parent comment: "+r["parent_text"]+"\n"+text
    return {"role":"user","content":text}


def load_inputs(shots,seed):
    for f in (DATA,TRAIN,POLICY,SPLIT):
        require(f.is_file(), f"Missing {f}. Start from moderation-qwen.")
    with SPLIT.open(encoding="utf-8-sig",newline="") as handle:
        manifest = list(csv.DictReader(handle))
    groups = {r["id"]:r["group_id"] for r in manifest}
    require(len(groups)==len(manifest)==9750, "Unexpected split manifest.")
    parts = {}
    for name,path,n,npos in (("train",TRAIN,5584,63),("validation",DATA,1950,22)):
        rows = load_rows(path)
        lookup = {str(r["id"]):r for r in rows}
        require(len(rows)==len(lookup)==n and set(lookup)=={x["id"] for x in manifest if x["split"]==name}
                and all(type(r["label_with_context"]) is int and r["label_with_context"] in (0,1)
                        and r["label"]==r["label_with_context"] for r in rows)
                and sum(r["label"] for r in rows)==npos, f"Unexpected {name} data or labels.")
        parts[name] = lookup
    train,gold = parts["train"],parts["validation"]
    require(list(gold)[:3]==PILOT and sum(r["context_flip"] for r in gold.values())==101,
            "Unexpected validation order or context labels.")
    require({groups[k] for k in train}.isdisjoint({groups[k] for k in gold}),
            "Train and validation group overlap.")
    ids = select(train,groups,shots,seed)
    targets = {" ".join(r["text"].casefold().split()) for r in gold.values()}
    require(all(" ".join(train[k]["text"].casefold().split()) not in targets for k in ids),
            "An example duplicates a validation target. Review before running.")
    policy = POLICY.read_text(encoding="utf-8")
    zero = {k:[{"role":"system","content":policy},user_turn(r)] for k,r in gold.items()}
    expected = dict(params=PARAMS,condition="parent",policy="toxicity-v2",
                    policy_sha256=sha(policy.encode()),validation_sha256=sha(DATA.read_bytes()),
                    endpoint=URL,messages_sha256=sha(json.dumps(zero).encode()),split="validation",
                    label_source="label_with_context")
    require(expected==load_meta(ZERO.with_suffix(".settings.json")),
            "Zero-shot V2 OFF settings or prompts differ. Refusing to mix runs.")
    examples = []
    for k in ids:
        examples += [user_turn(train[k]),{"role":"assistant","content":str(train[k]["label_with_context"])}]
    prompts = {k:[z[0],*examples,z[1]] for k,z in zero.items()}
    meta = dict(expected,shots=shots,seed=seed,train_sha256=sha(TRAIN.read_bytes()),
                manifest_sha256=sha(SPLIT.read_bytes()),zero_messages_sha256=expected["messages_sha256"],
                example_ids=ids,example_labels=[train[k]["label"] for k in ids],
                sampling="SHA256 ranks, distinct groups, one positive per block of four, ordered by block",
                messages_sha256=sha(json.dumps(prompts).encode()))
    return gold,groups,prompts,meta


def check_route(r):
    return r.get("model")==MODEL and str(r.get("provider","")).lower() in {"together","togetherai","together ai"}



def existing(path,arm,gold):
    done,errors = {},{}
    for f,items in ((path,done),(path.with_suffix(".errors.jsonl"),errors)):
        for r in load_rows(f):
            k = r["id"]
            require(k in gold and k not in done and k not in errors and check_route(r) and r["arm"]==arm,
                    f"Invalid ID, route, condition or duplicate row {k} in {f}")
            if items is done:
                require(type(r["label"]) is int and r["label"] in (0,1) and r["reasoning_observed"] is False
                        and r["reasoning_tokens"]==0, f"Invalid label or reasoning in {f} ID {k}")
            else:
                require(r.get("error") in {"length","content_filter","invalid_output"},
                        f"Check OFF reasoning or error row {k} in {f}.")
            items[k]=r
    return done,errors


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
    row = dict(id=k,arm=ARM,model=MODEL,provider=body["provider"],latency_ms=ms,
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
                est = math.fsum(done[x]["cost_usd"] or 0 for x in PILOT)*len(prompts)/3
                print(f"Pilot verified. Rough projection USD {est:.3f}. Continuing validation.")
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
                    print(f"[{ARM}] saved={len(done)}/1950 ID={k} label={r['label']} reasoning_tokens=0 "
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



def summarize(gold,groups,z,n):
    # Order is fixed for all metrics, including the matched bootstrap.
    runs = {"zero_shot":z,ARM:n}
    keys = [k for k in gold if k in z and k in n]
    require(keys,"No common valid predictions.")
    rows = [dict(id=k,group_id=groups[k],gold=r["label_with_context"],context_flip=int(r["context_flip"]),
                 shared=int(k in z and k in n),zero_shot=z.get(k,{}).get("label",""),
                 n_shot=n.get(k,{}).get("label","")) for k,r in gold.items()]
    save_csv(OUT.parent/"paired.csv",rows)
    stats,contrasts = [],[]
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
                              accuracy=(tn+tp)/len(ids),tp=tp,fp=fp,fn=fn,tn=tn,
                              flagged=tp+fp,flag_rate=(tp+fp)/len(ids),
                              cost_usd=math.fsum(runs[m][k]["cost_usd"] for k in ids)
                              if all(runs[m][k].get("cost_usd") is not None for k in ids) else "",
                              mean_ms=np.mean([runs[m][k]["latency_ms"] for k in ids])))
            print(f"  {m:<22} Macro-F1={f:.5f} TP={tp} FP={fp} FN={fn} TN={tn} Recall={stats[-1]['recall']:.4f}")
        rng = np.random.default_rng(595)
        samples = []
        for _ in range(100):
            draw = rng.integers(0,len(gid),size=(100,len(gid)))
            reps = np.array([np.bincount(x,minlength=len(gid)) for x in draw])
            samples.append(macro((reps@mat.reshape(len(gid),8)).reshape(100,2,4)))
        b = np.vstack(samples)
        diff = points[1]-points[0]
        low,high = np.quantile(b[:,1]-b[:,0],[.025,.975])
        def changed(label,old):
            return sum(gold[k]["label"]==label and z[k]["label"]==old and n[k]["label"]!=old for k in ids)
        contrasts.append(dict(scope=scope,arm=ARM,n=len(ids),groups=len(gid),delta_macro_f1=diff,
                              ci_low=low,ci_high=high,fp_corrected=changed(0,1),fp_added=changed(0,0),
                              tp_gained=changed(1,0),tp_lost=changed(1,1)))
        print(f"  N minus zero {diff:+.5f}  95% CI [{low:+.5f}, {high:+.5f}]")
    save_csv(OUT.parent/"scores.csv",stats)
    save_csv(OUT.parent/"contrasts.csv",contrasts)
    import zipfile
    with zipfile.ZipFile(REPORT,"w",zipfile.ZIP_DEFLATED) as archive:
        for f in ("scores.csv","contrasts.csv","paired.csv"):
            archive.write(OUT.parent/f,f)
        for base,label in ((ZERO,"zero_shot"),(OUT,ARM)):
            for ext in (".settings.json",".jsonl",".errors.jsonl"):
                file = base.with_suffix(ext)
                if file.exists():
                    archive.write(file,label+ext)
        archive.write(Path(__file__),"deepseek_nshot.py")
        archive.writestr("README.txt",
            "CCC validation, V2 OFF. Only the user-assistant demonstrations change.\n"
            "The prefix has 1 toxic and 3 non-toxic training examples per block of four.\n"
            "The training positive rate is 63/5584. Example composition may influence prediction rates.\n"
            "Scoring uses common valid IDs. Missing predictions are blank. Costs and latency in scores cover shared valid rows.\n"
            "Delta = N-shot minus zero-shot. 10000 paired group bootstrap draws, seed 595. Undefined F1 is zero.\n"
            "Intervals are conditional on this fixed prompt, excluding exemplar and decoding variation. Validation only.\n")
    print("Report:",REPORT.resolve())


def lock_worker():
    OUT.parent.mkdir(parents=True,exist_ok=True)
    h = (ROOT/"deepseek_nshot.lock").open("a+b")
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
        raise SystemExit("An N-shot worker is already running or the output is locked.") from None
    return h



def main():
    global GUARD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guard-usd", type=float,default=GUARD,help="Soft stop on recorded usage for this arm (default 0.80)")
    parser.add_argument("--shots", type=int,choices=(4,8,16),default=4)
    parser.add_argument("--seed", type=int,default=42)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--check",action="store_true",help="Offline (default)")
    flags.add_argument("--pilot",action="store_true",help="Paid: first three IDs only")
    flags.add_argument("--run",action="store_true",help="Paid: includes the pilot, skips saved IDs")
    args = parser.parse_args()
    GUARD = args.guard_usd
    require(math.isfinite(GUARD) and GUARD>0,"Use a positive finite USD guard.")
    configure(args.shots,args.seed)
    paid = args.pilot or args.run
    gold,groups,prompts,meta = load_inputs(args.shots,args.seed)
    zero,zerr = existing(ZERO,"v2_off",gold)
    print(f"DeepSeek V2 OFF | {args.shots}-shot | seed {args.seed} | parent | Together | 30 RPM")
    print("Train examples (ID, label):",list(zip(meta["example_ids"],meta["example_labels"])))
    print(f"Zero-shot saved={len(zero)} excluded={len(zerr)} pending={len(gold)-len(zero)-len(zerr)}")
    print(OUT)
    from contextlib import nullcontext
    with lock_worker() if paid else nullcontext():
        if META.exists():
            require(load_meta(META)==meta,"Settings or data changed. Refusing to mix runs.")
        else:
            require(not OUT.exists() and not ERR.exists(),"Missing settings for existing N-shot output.")
            if paid:
                with META.open("x",encoding="utf-8") as f:
                    json.dump(meta,f,indent=2)
        done,errors = existing(OUT,ARM,gold)
        def status():
            usd,unknown = cost_so_far(done,errors)
            print(f"{ARM} saved={len(done)}/1950 excluded={len(errors)} pending={1950-len(done)-len(errors)} "
                  f"reported USD={usd:.6f} unknown costs={unknown}")
            if done and not unknown:
                print(f"Approx. USD {usd/(len(done)+len(errors))*1950:.3f} for 1950, based on recorded usage.")
        status()
        if paid and len(done)+len(errors)<1950:
            try:
                execute(prompts,done,errors,args.pilot)
            except KeyboardInterrupt:
                raise SystemExit("Interrupted. Resume with the same --run command.") from None
            finally:
                status()
        if not paid:
            print("Offline. No requests sent.")
        if len(done)+len(errors)==1950:
            if len(zero)+len(zerr)==len(gold):
                summarize(gold,groups,zero,done)
            else:
                print("N-shot complete. Once V2 OFF finishes, use --check with the same seed and shots for paired scores.")


if __name__=="__main__":
    main()
