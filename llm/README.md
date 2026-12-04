# llm/ (LLM tier, RQ3)

**Owner: Member A.**

Open-weight LLMs served with vLLM on Great Lakes, prompted with a written
community policy plus a varying amount of thread context.

**Reads:** `data/processed/{dataset}/test.jsonl` (and dev for prompt iteration)
**Writes:** `results/llm/{model}/{dataset}/{condition}.jsonl` with
`id, label, p_positive, agreement, reasoning, prompt_tokens, completion_tokens, latency_ms`
(see [common/schema.py](../common/schema.py)).

Run every condition over the **full** test set once. Routing selects from
these files offline, so the LLM never needs rerunning per budget.

## Files
- [policies/toxicity.md](policies/toxicity.md), [policies/offtopic.md](policies/offtopic.md): natural-language policies, written as a site owner would.
- [prompts.py](prompts.py): build the prompt for each context condition.
- [run.py](run.py): batch inference through vLLM, parse label + probability, write predictions.
- [serve.sh](serve.sh): Slurm job script for Great Lakes.

## Context conditions
| Dataset | Conditions |
|---|---|
| CCC | `comment`, `parent` |
| YNACC | `comment`, `headline`, `thread` |

## Tasks
- [ ] Get YNACC access (see [data/README.md](../data/README.md)); go/no-go by Dec 4.
- [ ] vLLM smoke test of `openai/gpt-oss-safeguard-20b` on Great Lakes; record GPU type and memory.
- [ ] Policy prompts; iterate on CCC dev only.
- [ ] Get `p_positive` from the logprob of the label token in the final answer, not the reasoning.
- [ ] Sampling-based `agreement` (n ≈ 5) for the human-tier ranking. A subset is fine if it's too slow.
- [ ] Full CCC test runs for `comment` and `parent` **by Dec 6**.
- [ ] YNACC conditions.
- [ ] General instruction-tuned comparison model (subset is OK).
- [ ] RQ3 analysis: score vs. tokens per condition, broken out on context-flip cases.
