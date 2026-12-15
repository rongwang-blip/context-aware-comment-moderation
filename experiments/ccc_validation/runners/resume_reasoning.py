"""Resume CCC validation using the original reasoning_on.py paths and settings.
Default is read-only status. --check also queries OpenRouter limits with GET.
Only --resume issues paid requests. Use after stopping earlier copies of the runner.
"""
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
    "deepseek": ("deepseek/deepseek-v4.1-flash-1017", "together", 30),
    "qwen4": ("qwen/qwen4-max", "alibaba", 19),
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


async def check(client, estimate):
    print("\nOpenRouter checks (GET only, no inference)")
    limits = []
    for endpoint in ("key","credits"):
        try:
            resp = await client.get("https://openrouter.ai/api/v1/" + endpoint, timeout=15)
            if not resp.is_success:
                print(f"  /{endpoint} not available (HTTP {resp.status_code})")
                continue
            info = resp.json()["data"]
            if endpoint=="key":
                value = info.get("limit_remaining")
                print(f"  Key spending limit remaining: {value if value is not None else 'no separate cap reported'}")
                budget = info.get("effective_budget") or {}
                if budget:
                    print("  Effective budget:", {k:budget[k] for k in ('scope','remaining','limit','usage') if k in budget})
                if isinstance(value,(int,float)):
                    limits.append(value)
            else:
                value = float(info["total_credits"]) - float(info["total_usage"])
                limits.append(value)
                print(f"  Account credits minus usage USD {value:.5f}")
        except (httpx.HTTPError,KeyError,ValueError,TypeError,AttributeError):
            print(f"  /{endpoint} unavailable")
    if limits and estimate is not None and min(limits)<estimate:
        print("  WARNING: reported available amount below estimate.")
    print("  Verify account balance at https://openrouter.ai/settings/credits and key cap at https://openrouter.ai/settings/keys")
    print("  A missing key cap does not confirm a positive account balance.")


async def run(job, todo, examples, policy, client, stop):
    name, body, rpm, target, done = job
    last = 0
    consecutive = 0
    for n, key in enumerate(todo, 1):
        await asyncio.sleep(max(0, last + 60/rpm - time.monotonic()))
        if stop.is_set():
            return False
        messages = build_messages(policy, to_request(examples[key]), "parent")
        last = time.monotonic()
        status = None
        try:
            response = await client.post(URL, json={**body, "messages": messages})
            status = response.status_code
            if response.is_error:
                try:
                    error = response.json().get("error") or {}
                    meta = error.get("metadata") or {}
                    message = str(error.get("message", ""))[:175]
                    for k in ["limit_source","reason"]:
                        if meta.get(k):
                            message += f" {k}={meta[k]}"
                except (ValueError, AttributeError):
                    message = "provider error"
                raise ValueError(f"HTTP {status} {message}")
            row = unpack(response.json(), key, (time.monotonic()-last)*1000)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            detail = str(exc).replace(os.environ["OPENROUTER_API_KEY"].strip(), "[hidden]")[:320]
            print(f"[{name}] {key} failed: {detail}", flush=True)
            with target.with_suffix(".errors.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(id=key, error=detail)) + "\n")
            consecutive += 1
            if status in (401,402):
                stop.set()
            if stop.is_set() or status in (404,429) or (status==403 and not skip_reason(detail)) or consecutive>=3:
                print(f"[{name}] stopped. Successful rows are saved.", flush=True)
                return False
            continue
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        done[key] = row
        consecutive = 0
        if n==1 or n%25==0 or n==len(todo):
            print(f"[{name}] saved={len(done)}/1950 ID={key} reasoning_tokens={row['reasoning_tokens']} cost_usd={row['cost_usd']}", flush=True)
    return True


async def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true",help="Read key limit and account balance if available")
    mode.add_argument("--resume",action="store_true",help="Submit remaining comments to OpenRouter (paid)")
    parser.add_argument("--model",choices=["both",*MODELS],default="both")
    args=parser.parse_args()
    data=Path("data/processed/ccc/validation.jsonl").read_bytes()
    rows=[json.loads(l) for l in data.splitlines() if l.strip()]
    examples={str(x["id"]):x for x in rows}
    if len(examples)!=1950 or len(rows)!=1950 or list(examples)[:3]!=PILOT:
        raise SystemExit("Unexpected validation split. Check the project folder.")
    policy=Path("llm/policies/toxicity-v2.md").read_text(encoding="utf-8")
    names=MODELS if args.model=="both" else [args.model]
    jobs=[prepare(m,policy,data) for m in names]
    plan=[inspect_job(j,examples) for j in jobs]
    total=sum(e for _,e in plan) if all(e is not None for _,e in plan) else None
    if total is not None:
        print(f"\nEstimated additional USD {total:.4f}, based on successful rows. Excludes failures and other usage.")
    if not (args.resume or args.check):
        print("Offline status only. No requests sent.")
        return
    key=os.environ.get("OPENROUTER_API_KEY","").strip()
    if not key:
        raise SystemExit("Missing OPENROUTER_API_KEY. Use uv run --env-file.")
    async with httpx.AsyncClient(headers={"Authorization":"Bearer "+key},timeout=150) as client:
        if args.check:
            await check(client,total)
            return
        stop=asyncio.Event()
        ok=await asyncio.gather(*(run(job,p[0],examples,policy,client,stop) for job,p in zip(jobs,plan)))
    remaining=sum(len(inspect_job(j,examples)[0]) for j in jobs)
    if remaining or not all(ok):
        raise SystemExit("Stopped or pending requests remain. Review diagnostics before resuming.")
    print("No requests pending. Excluded items remain missing, not predictions.")


if __name__=="__main__":
    asyncio.run(main())
