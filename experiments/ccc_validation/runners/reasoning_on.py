"""Paired reasoning-enabled validation runs, launched from moderation-qwen with uv.
Default: 3 rows per selected model. --full requires a completed pilot for each.
Only hard labels, token counts, cost and diagnostics are retained, never thought text.
"""
import argparse
import asyncio
import hashlib
import json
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


def prepare(name, policy, data, full):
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
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(params=body, condition="parent", policy="toxicity-v2",
                    policy_sha256=hashlib.sha256(policy.encode()).hexdigest(),
                    validation_sha256=hashlib.sha256(data).hexdigest())
    meta = target.with_suffix(".settings.json")
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{target}: existing settings differ. Stopping to avoid mixing runs.")
    elif target.exists():
        raise ValueError(f"{target}: missing settings file. Review the existing file.")
    else:
        with meta.open("x", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    done = {}
    if target.exists():
        for line in target.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["id"] in done or r["label"] not in (0, 1):
                raise ValueError(f"Check duplicate or invalid ID in {target}")
            done[r["id"]] = r
    if full and not (all(i in done for i in PILOT) and any(done[i]["reasoning_observed"] for i in PILOT)):
        raise ValueError(f"{name}: first run without --full. Need 3 labels and evidence of reasoning.")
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


async def run(job, examples, policy, full, client):
    name, body, rpm, target, done = job
    keys = list(examples) if full else PILOT
    if set(done) - set(examples):
        raise ValueError(f"Unknown IDs in {target}")
    todo = [i for i in keys if i not in done]
    print(f"[{name}] {len(todo)} pending | {target}", flush=True)
    last = 0
    failures = 0
    for n, key in enumerate(todo, 1):
        await asyncio.sleep(max(0, last + 60/rpm - time.monotonic()))
        messages = build_messages(policy, to_request(examples[key]), "parent")
        last = time.monotonic()
        try:
            response = await client.post(URL, json={**body, "messages": messages})
            if response.is_error:
                try:
                    error = response.json().get("error") or {}
                    message = str(error.get("message", ""))[:170]
                except (ValueError, AttributeError):
                    message = "provider error"
                raise ValueError(f"HTTP {response.status_code} {message}")
            row = unpack(response.json(), key, (time.monotonic()-last)*1000)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            failures += 1
            detail = str(exc).replace(os.environ["OPENROUTER_API_KEY"], "[hidden]")[:200]
            print(f"[{name}] {key} failed: {detail}", flush=True)
            with target.with_suffix(".errors.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(id=key, error=detail)) + "\n")
            if not full or failures >= 3 or any(code in detail for code in ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 429", "HTTP 404")):
                print(f"[{name}] stopped. Successful rows are saved.", flush=True)
                break
            continue
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        done[key] = row
        if not full or n % 25 == 0 or n == len(todo):
            print(f"[{name}] {len(done)}/1950 ID={key} label={row['label']} "
                  f"reasoning_tokens={row['reasoning_tokens']} evidence={row['reasoning_observed']} "
                  f"completion={row['completion_tokens']} cost_usd={row['cost_usd']}", flush=True)
    rows = [done[i] for i in keys if i in done]
    seen = sum(r["reasoning_observed"] for r in rows)
    charge = [r["cost_usd"] for r in rows if isinstance(r.get("cost_usd"), (int, float))]
    price = f"USD {sum(charge):.6f}" if charge and len(charge)==len(rows) else "unknown"
    print(f"[{name}] valid={len(rows)}/{len(keys)} reasoning evidence={seen}/{len(rows)} "
          f"cost of saved rows={price}", flush=True)
    if seen < len(rows):
        print(f"[{name}] Missing reasoning evidence on some rows. Check provider before scaling.", flush=True)
    return len(rows)==len(keys) and seen>0


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run the remaining validation rows (paid API calls)")
    parser.add_argument("--model", choices=["both", *MODELS], default="both")
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("Missing OPENROUTER_API_KEY. Use uv run --env-file.")
    data = Path("data/processed/ccc/validation.jsonl").read_bytes()
    rows = [json.loads(l) for l in data.splitlines() if l.strip()]
    examples = {str(x["id"]):x for x in rows}
    if len(examples)!=1950 or len(rows)!=1950 or list(examples)[:3]!=PILOT:
        raise SystemExit("Unexpected CCC validation split. Stopping before requests.")
    policy = Path("llm/policies/toxicity-v2.md").read_text(encoding="utf-8")
    names = MODELS if args.model=="both" else [args.model]
    jobs = [prepare(m, policy, data, args.full) for m in names]
    async with httpx.AsyncClient(headers={"Authorization": "Bearer "+key}, timeout=150) as client:
        success = await asyncio.gather(*(run(j, examples, policy, args.full, client) for j in jobs))
    if not all(success):
        raise SystemExit("Incomplete run or reasoning not confirmed. See summaries above.")


if __name__=="__main__":
    asyncio.run(main())
