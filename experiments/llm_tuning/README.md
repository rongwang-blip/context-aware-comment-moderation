# LLM tuning study (train split)

Can any LLM variant beat `toxic-bert` on its own? To keep validation and test unseen, the variants are compared on the
**train split**, which no model here was trained on. [tuning_train_ids.txt](tuning_train_ids.txt) lists all 63 toxic
training comments and 437 random non-toxic ones (seed 0); non-toxic comments are weighted ×5521/437 so the scores
estimate macro-F1 on the full split. Results and discussion:
[docs/experiments.md](../../docs/experiments.md#can-the-llm-beat-toxic-bert-tuning-study-on-the-train-split).

```bash
# LLM variants (DeepSeek V4.1 Flash, comment only); add one of the variant flags below
uv run python -m llm.run --config config/moderation.deepseek-pilot.toml --split train --condition comment \
    --ids experiments/llm_tuning/tuning_train_ids.txt --policy llm/policies/toxicity-v2.md
#   --examples 8 [--balanced]       nearest training examples as few-shot turns (same thread excluded)
#   --reasoning                     reasoning before the answer
#   --scale 9 --policy llm/policies/toxicity-v2-rating.md   0-9 rating, expected value from the digit probabilities
#   --provider NAME                 pin the OpenRouter provider (the study used Cohere fp8)

# moderation-tuned models
uv run python experiments/llm_tuning/moderation_models.py meta-llama/llama-guard-4-12b
uv run python experiments/llm_tuning/moderation_models.py openai/gpt-oss-safeguard-20b

uv run python experiments/llm_tuning/score.py
```
