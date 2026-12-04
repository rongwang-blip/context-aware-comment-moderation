import ast
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent

RAW_PATH = DATA_DIR / "raw" / "CCC.csv"
OUTPUT_PATH = DATA_DIR / "processed" / "CCC_clean.csv"

df = pd.read_csv(RAW_PATH)

print(df.shape)

oc_votes = df["tox_codes_oc"].apply(ast.literal_eval)
ic_votes = df["tox_codes_ic"].apply(ast.literal_eval)

df["score_oc"] = oc_votes.apply(lambda x: sum(x) / len(x))
df["score_ic"] = ic_votes.apply(lambda x: sum(x) / len(x))

df["score_change"] = df["score_ic"] - df["score_oc"]
df["n_oc"] = oc_votes.apply(len)

assert df["id"].is_unique
assert df.isna().sum().sum() == 0
assert (df["n_oc"] == df["toxicity_annotator_count"]).all()

print(df[["score_oc", "score_ic"]].mean())

# Exclude comments with tied annotations
df_clean = df.loc[df["score_oc"] != 0.5].copy()

print("Clean dataset:", df_clean.shape)

# Generate binary toxicity labels
df_clean["label_oc"] = (df_clean["score_oc"] > 0.5).astype(int)
df_clean["label_ic"] = (df_clean["score_ic"] > 0.5).astype(int)

# Identify context-dependent label changes
df_clean["context_flip"] = (
    df_clean["label_oc"] != df_clean["label_ic"]
).astype(int)

print(pd.crosstab(df_clean["label_oc"], df_clean["label_ic"]))

# Save the processed dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

df_clean.to_csv(OUTPUT_PATH, index=False)

print("Final dataset:", df_clean.shape)
print("Saved to:", OUTPUT_PATH)
