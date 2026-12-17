"""Run from moderation-qwen. Offline by default. --run sends only the 20 pilot
prompts (never the gold labels) via the OpenAI Responses API. No automatic retries.
Pricing estimates in USD, short-context Standard rates as of 2026-12-14.
"""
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
                           key=lambda i: digest(("ccc-595-"+i).encode()))[:17]
    policy = POLICY.read_text(encoding="utf-8")
    prompts = {i:build_messages(policy, to_request(examples[i]), "parent") for i in order}
    cfg = dict(params=PARAMS, split="validation", condition="parent", policy=POLICY.stem,
               data_sha256=digest(data), prompt_sha256=digest(json.dumps(prompts).encode()),
               ids=order)
    return prompts, cfg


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
        raise SystemExit(f"ID {key}: incomplete, refused or invalid answer. "
                         f"Estimated attempt USD {cost:.5f} excluded from saved total. Stopped.")
    return dict(id=key, label=int(answer), p_positive=None, agreement=None, reasoning="",
                prompt_tokens=n, completion_tokens=out, cached_tokens=cache,
                reasoning_tokens=reason, reasoning_observed=None if reason is None else reason>0,
                latency_ms=latency, cost_usd=round(cost,9), provider="OpenAI",
                model=body.get("model") or MODEL, effort="low", source="responses_api")


def summary(done):
    print(f"Saved {len(done)}/20 | {OUT}")
    if not done:
        return
    usd = sum(r["cost_usd"] for r in done.values())
    print(f"Standard estimate for saved rows: USD {usd:.5f}")
    print(f"Projected all 1950: USD {usd*1950/len(done):.2f} (rough estimate, excludes failures)")
    print("Check API Usage for actual charges.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the paid 20-row pilot")
    args = parser.parse_args()
    prompts, cfg = load()
    meta = OUT.with_suffix(".settings.json")
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf-8")) != cfg:
            raise SystemExit("Settings changed. Do not mix runs.")
    elif OUT.exists():
        raise SystemExit("Existing output without settings. Check before resuming.")
    done = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            i = r["id"]
            if (i in done or i not in prompts or r.get("label") not in (0, 1)
                    or r.get("source") != "responses_api" or r.get("cost_usd",-1) < 0):
                raise SystemExit("Invalid saved data. Check output before continuing.")
            done[i] = r
    todo = [i for i in prompts if i not in done]
    print(f"{MODEL} | low | toxicity-v2 | parent | {len(todo)} pending")
    if not args.run or not todo:
        summary(done)
        return
    if not sys.stdin.isatty():
        raise SystemExit("Use an interactive terminal for hidden key entry.")
    api_key = getpass.getpass("OpenAI API key (hidden, paste then Enter): ").strip()
    if not api_key.startswith("sk-") or api_key.startswith("sk-or-") or not api_key.isascii() or any(c.isspace() for c in api_key):
        raise SystemExit("Expected an OpenAI platform secret key. No requests sent.")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    if not meta.exists():
        with meta.open("x",encoding="utf-8") as f:
            json.dump(cfg,f,indent=2)
    headers = {"Authorization": "Bearer "+api_key}
    try:
        with httpx.Client(timeout=90,trust_env=False,headers=headers) as client, OUT.open("a", encoding="utf-8") as f:
            for key in todo:
                if sum(r["cost_usd"] for r in done.values()) >= 0.50:
                    raise SystemExit("Estimated saved spend reached USD 0.50. Stopped before next call.")
                print(f"[{len(done)+1}/20] ID={key}",flush=True)
                start = time.monotonic()
                try:
                    resp = client.post(BASE,json={**PARAMS, "input":prompts[key]})
                except httpx.HTTPError:
                    raise SystemExit("Network error. Check API Usage before resuming. No automatic retry.") from None
                latency = round(1000*(time.monotonic()-start),1)
                if not resp.is_success:
                    code = ""
                    try:
                        candidate = resp.json()["error"]["code"]
                        if candidate in ("model_not_found","insufficient_quota","rate_limit_exceeded",
                                         "invalid_api_key","unsupported_parameter","unsupported_value"):
                            code = candidate
                    except (KeyError,ValueError,TypeError):
                        pass
                    raise SystemExit(f"HTTP {resp.status_code} {code} | stopped, no retry.")
                try:
                    row = unpack(key,resp.json(),latency)
                except (TypeError,KeyError,ValueError,AttributeError):
                    raise SystemExit("Unexpected API response or usage. Check API Usage before resuming.") from None
                f.write(json.dumps(row)+"\n")
                f.flush()
                done[key] = row
                print(f"  label={row['label']} input={row['prompt_tokens']} output={row['completion_tokens']} "
                      f"reasoning={row['reasoning_tokens']} USD~{row['cost_usd']:.6f}",flush=True)
    finally:
        summary(done)


if __name__ == "__main__":
    main()
