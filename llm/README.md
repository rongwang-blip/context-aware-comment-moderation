# llm/ (LLM tier, RQ3)

**Owner: Member A.**

Open-weight LLMs served with vLLM on Great Lakes, prompted with a written
community policy plus a varying amount of thread context.

**Reads:** `data/processed/{dataset}/test.jsonl` (and dev for prompt iteration)
**Writes:** `results/llm/{model}/{dataset}/{condition}.jsonl` with
`id, label, p_positive, agreement, reasoning, prompt_tokens, completion_tokens, latency_ms`
(see [common/schema.py](../src/modcascade/common/schema.py)).

Run every condition over the **full** test set once. Routing selects from
these files offline, so the LLM never needs rerunning per budget.

## Files
- [policies/toxicity.md](policies/toxicity.md), [policies/offtopic.md](policies/offtopic.md): natural-language policies, written as a site owner would.
- [prompts.py](prompts.py): build the prompt for each context condition.
- [run.py](run.py): batch inference through vLLM, parse label + probability, write predictions.
- [serve.sh](serve.sh): Slurm job script for Great Lakes.

## Plugging into the live service
The service calls the LLM tier for escalated comments through the interface in
[routing/llm_tier.py](../src/modcascade/routing/llm_tier.py). Provide a factory, e.g. `llm/tier.py`:

```python
async def judge(self, request: ModerationRequest, task: TaskSpec) -> LLMVerdict: ...
async def aclose(self) -> None: ...

def create(settings: Settings) -> YourTier: ...   # config: [llm] enabled = true, factory = "llm.tier:create"
```

`request` has the comment, parent, thread title and prior comments; `task.llm_policy` is the policy file to prompt
with. Return `p_violation` (and `agreement` if sampled), so the router can send unsure verdicts to human review.
Raising or timing out is safe: the comment goes to review. Until this exists, escalations go straight to review.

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
