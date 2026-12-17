"""Run a moderation-tuned LLM over the training tuning set (comment only), through OpenRouter.

    python experiments/llm_tuning/moderation_models.py meta-llama/llama-guard-4-12b
    python experiments/llm_tuning/moderation_models.py openai/gpt-oss-safeguard-20b

Llama Guard is used as shipped (its own hazard taxonomy, the comment as a user turn); gpt-oss-safeguard gets our v2
policy. Writes results/llm_tuning/<model>.jsonl and resumes if interrupted. Needs OPENROUTER_API_KEY.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

from modcascade.common import schema

MODEL = sys.argv[1]
IDS = (Path(__file__).parent / "tuning_train_ids.txt").read_text().split()
OUT = schema.RESULTS_DIR / "llm_tuning" / f"{MODEL.split('/')[-1]}.jsonl"
POLICY = (schema.REPO_ROOT / "llm/policies/toxicity-v2.md").read_text()
GUARD = "llama-guard" in MODEL


def body(text):
    if GUARD:
        return {"model": MODEL, "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 20}
    return {"model": MODEL, "temperature": 0, "max_tokens": 2000, "reasoning": {"effort": "low"},
            "messages": [{"role": "system", "content": POLICY}, {"role": "user", "content": "Target comment: " + text}]}


def parse(content):
    c = (content or "").strip().lower()
    if GUARD and c.startswith(("unsafe", "safe")):
        return int(c.startswith("unsafe"))
    if not GUARD and c in ("0", "1"):
        return int(c)
    raise ValueError(f"unexpected answer: {content!r:.80}")


async def main():
    examples = {e["id"]: e for e in schema.iter_examples("ccc", "train")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in OUT.open()} if OUT.exists() else set()
    headers = {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}
    sem = asyncio.Semaphore(8)
    with OUT.open("a") as out:
        async with httpx.AsyncClient(base_url="https://openrouter.ai/api/v1", headers=headers, timeout=120) as client:
            async def judge(i):
                async with sem:
                    for attempt in range(4):
                        try:
                            data = (await client.post("/chat/completions", json=body(examples[i]["text"]))).json()
                            if "error" in data:
                                raise RuntimeError(str(data["error"])[:150])
                            content = data["choices"][0]["message"].get("content")
                            out.write(json.dumps({"id": i, "label": parse(content), "raw": content,
                                                  "provider": data.get("provider"),
                                                  "prompt_tokens": data["usage"]["prompt_tokens"],
                                                  "completion_tokens": data["usage"]["completion_tokens"]}) + "\n")
                            out.flush()
                            return
                        except Exception as e:  # retried with backoff, then reported
                            error = e
                            await asyncio.sleep(2 * 2 ** attempt)
                    print(i, "failed:", error)

            await asyncio.gather(*(judge(i) for i in IDS if i not in done))


asyncio.run(main())
