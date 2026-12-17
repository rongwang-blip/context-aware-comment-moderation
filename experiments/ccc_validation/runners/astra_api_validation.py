"""Continue a successful 20-item Astra API pilot from moderation-qwen.
Offline by default. --run continues to the requested total (default 1950).
Standard API estimates use USD 8 / 0.40 / 40 per million fresh / cached / output.
The USD 8 guard is local to this experiment. It cannot control account spending.
Run a single copy. No automatic retries or secret-key storage.
"""
import math
import os
import argparse
import getpass
import hashlib
import json
from pathlib import Path
import sys
import time

import httpx
from llm.prompts import build_messages
from modcascade.service.replay import to_request

MODEL = "gpt-6.3-astra"
BASE = "https://api.openai.com/v1/responses"
DATA = Path("data/processed/ccc/validation.jsonl")
POLICY = Path("llm/policies/toxicity-v2.md")
OUT = Path("results/llm/gpt-6.3-astra@toxicity-v2-api-low/ccc/validation/parent.jsonl")
PARAMS = dict(model=MODEL, reasoning={"effort":"low"}, max_output_tokens=512,
              store=False, service_tier="default")
FIRST = ["240311", "240417", "241198"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load():
    if not DATA.is_file() or not POLICY.is_file():
        raise SystemExit("Run from the moderation-qwen root with the processed CCC data.")
    data = DATA.read_bytes()
    rows = [json.loads(s) for s in data.splitlines() if s.strip()]
    examples = {str(r["id"]): r for r in rows}
    if len(examples) != 1950 or len(rows) != 1950 or not set(FIRST) <= examples.keys():
        raise SystemExit("Expected 1,950 distinct CCC validation IDs.")
    order = FIRST + sorted(set(examples)-set(FIRST),
                           key=lambda i: digest(("ccc-595-"+i).encode()))
    policy = POLICY.read_text(encoding="utf-8")
    prompts = {i:build_messages(policy, to_request(examples[i]), "parent") for i in order}
    cfg = dict(params=PARAMS, split="validation", condition="parent", policy=POLICY.stem,
               data_sha256=digest(data), prompt_sha256=digest(json.dumps(prompts).encode()),
               ids=order)
    pilot = dict(list(prompts.items())[:20])
    pilot_cfg = dict(cfg, ids=list(pilot), prompt_sha256=digest(json.dumps(pilot).encode()))
    return prompts, cfg, pilot_cfg, examples


def unpack(key, body, latency):
    usage = body.get("usage") or {}
    n, out = usage.get("input_tokens"), usage.get("output_tokens")
    cache = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    reason = (usage.get("output_tokens_details") or {}).get("reasoning_tokens")
    if (any(type(t) is not int or t < 0 for t in (n, out, cache))
            or cache > n or not n or (reason is not None and not 0 <= reason <= out)):
        raise ValueError("usage")
    # Cached tokens are included in input. Reasoning is included in output.
    cost = ((n-cache)*8 + cache*0.4 + out*40) / 1_000_000
    parts = [part for item in body.get("output", []) if item.get("type")=="message"
             for part in item.get("content", [])]
    answer = ""
    if len(parts)==1 and parts[0].get("type")=="output_text":
        answer = (parts[0].get("text") or "").strip()
    if body.get("status") != "completed" or answer not in ("0","1"):
        reason_code = (body.get("incomplete_details") or {}).get("reason")
        if reason_code not in ("content_filter", "max_output_tokens"):
            reason_code = "refusal" if any(p.get("type")=="refusal" for p in parts) else "invalid_answer"
        return dict(id=key, error=reason_code, cost_usd=round(cost,9))
    return dict(id=key, label=int(answer), p_positive=None, agreement=None, reasoning="",
                prompt_tokens=n, completion_tokens=out, cached_tokens=cache,
                reasoning_tokens=reason, reasoning_observed=None if reason is None else reason>0,
                latency_ms=latency, cost_usd=round(cost,9), provider="OpenAI",
                model=body.get("model") or MODEL, effort="low", source="responses_api")


META = OUT.with_suffix(".validation.settings.json")
ERRORS = OUT.with_suffix(".api-errors.jsonl")
LIMIT = 8.00


def read(path, prompts, errors=False):
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["id"]
            cost = row["cost_usd"]
            if (key in records or key not in prompts or not math.isfinite(cost) or cost < 0):
                raise SystemExit(f"Invalid ID or cost in {path}")
            if errors:
                if "error" not in row:
                    raise SystemExit("Check errors file.")
            elif (row.get("label") not in (0,1) or row.get("source")!="responses_api"
                  or row.get("effort")!="low" or row.get("provider")!="OpenAI"):
                raise SystemExit("Unexpected saved prediction. Check output file.")
            records[key] = row
    return records


def summarize(done, errors, examples):
    n = len(done)
    used = sum(row["cost_usd"] for row in [*done.values(), *errors.values()])
    print(f"Saved {n}/1950 | excluded={len(errors)} | pending={1950-n-len(errors)}")
    print(f"Estimated USD {used:.5f} | projected total USD {1950*used/(n+len(errors)):.2f}")
    print("Includes recorded failures only. Check OpenAI Usage for actual charges.")
    print(OUT)
    if errors:
        print("Excluded IDs and reasons:", [(k,v["error"]) for k,v in errors.items()])
    if n+len(errors)==1950:
        cm = [0]*4
        for key, row in done.items():
            cm[2*examples[key]["label_with_context"]+row["label"]] += 1
        tn,fp,fn,tp = cm
        def ratio(a,b):
            return a/b if b else 0.0
        macro = sum(ratio(c,2*c+fp+fn) for c in (tn,tp))
        print(f"Covered IDs only | TP={tp} FP={fp} FN={fn} TN={tn}")
        print(f"Accuracy={(tn+tp)/n:.5f} Macro-F1={macro:.5f} "
              f"Precision={ratio(tp,tp+fp):.5f} Recall={ratio(tp,tp+fn):.5f}")


def append(path, row):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(row)+"\n")
        f.flush()


def run(args):
    prompts, cfg, pilot, examples = load()
    original = OUT.with_suffix(".settings.json")
    if not original.is_file() or json.loads(original.read_text(encoding="utf-8")) != pilot:
        raise SystemExit("Cannot match the API pilot settings and prompts. No requests sent.")
    done = read(OUT, prompts)
    errors = read(ERRORS, prompts, True)
    if not set(pilot["ids"]) <= done.keys() or done.keys() & errors.keys():
        raise SystemExit("Expected 20 completed pilot IDs, no overlap with failed IDs.")
    if META.exists():
        if json.loads(META.read_text(encoding="utf-8")) != cfg:
            raise SystemExit("Validation settings changed. Do not mix runs.")
    elif len(done)!=20 or errors:
        raise SystemExit("Missing full validation settings. Check previous runs.")
    todo = [k for k in list(prompts)[:args.target] if k not in done and k not in errors]
    print(f"{MODEL} | low | toxicity-v2 | parent | saved={len(done)} | {len(todo)} pending to target")
    summarize(done, errors, examples)
    if not args.run or not todo:
        return
    if not sys.stdin.isatty():
        raise SystemExit("Use an interactive terminal for hidden key entry.")
    key_input = getpass.getpass("OpenAI API key (hidden, paste then Enter): ").strip()
    if (not key_input.startswith("sk-") or key_input.startswith("sk-or-")
            or not key_input.isascii() or any(c.isspace() for c in key_input)):
        raise SystemExit("Expected an OpenAI platform key. No requests sent.")
    if not META.exists():
        with META.open("x",encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    used = sum(r["cost_usd"] for r in [*done.values(),*errors.values()])
    failures = 0
    try:
        with httpx.Client(timeout=90,trust_env=False,headers={"Authorization":"Bearer "+key_input}) as client:
            for key in todo:
                # Conservative local allowance for a short request plus maximum completion.
                reserve = ((len(json.dumps(prompts[key]).encode())+512)*8 + PARAMS["max_output_tokens"]*40)/1e6
                if used+reserve > LIMIT:
                    raise SystemExit("USD 8 estimate guard. Check Usage before any further calls.")
                start = time.monotonic()
                try:
                    resp = client.post(BASE,json={**PARAMS,"input":prompts[key]})
                except httpx.HTTPError:
                    raise SystemExit(f"ID={key} network error. Check Usage before resuming. No retry.") from None
                elapsed = round((time.monotonic()-start)*1000,1)
                if not resp.is_success:
                    raise SystemExit(f"ID={key} HTTP {resp.status_code}. Stopped without retry.")
                try:
                    r = unpack(key,resp.json(),elapsed)
                except (KeyError,TypeError,ValueError,AttributeError):
                    raise SystemExit(f"ID={key} response or usage unreadable. Check Usage before resuming.") from None
                used += r["cost_usd"]
                if "error" in r:
                    append(ERRORS,r)
                    errors[key] = r
                    print(f"Excluded ID={key} {r['error']} USD~{r['cost_usd']:.6f}",flush=True)
                    failures += 1
                    if failures >= 3:
                        raise SystemExit("Three consecutive unusable responses. Stopping.")
                else:
                    append(OUT,r)
                    done[key] = r
                    failures = 0
                    if len(done)%25==0 or key==todo[0]:
                        print(f"Saved={len(done)}/1950 ID={key} label={r['label']} "
                              f"estimated cumulative USD {used:.5f}",flush=True)
    finally:
        summarize(done, errors, examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",type=int,default=1950)
    parser.add_argument("--run",action="store_true",help="Send paid API requests")
    args = parser.parse_args()
    if not 20<=args.target<=1950:
        parser.error("Target must be 20 to 1950.")
    if not args.run or not OUT.exists():
        return run(args)
    # OS advisory lock automatically released on exit, including interrupted sessions.
    with OUT.with_suffix(".run.lock").open("a+b") as lock:
        try:
            if os.name=="nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("Cannot lock output. Check for another running copy.") from None
        run(args)


if __name__ == "__main__":
    main()
