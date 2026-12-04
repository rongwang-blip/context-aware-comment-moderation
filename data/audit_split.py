from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
DATA_PATH = DATA_DIR / "processed" / "CCC_clean.csv"

df = pd.read_csv(DATA_PATH)

# Normalize text for overlap detection
def normalize(series):
    return (
        series.str.normalize("NFKC")
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

text = normalize(df["text"])
parent = normalize(df["parent"])

print("=== Data Leakage Audit ===")
print("Total comments:", len(df))

print("\n--- Empty Text Check ---")
print("Empty targets:", text.eq("").sum())
print("Empty parents:", parent.eq("").sum())

print("\n--- Duplicate Check ---")
print("Duplicate targets:", text.duplicated().sum())
print("Duplicate parents:", parent.duplicated().sum())

print("\n--- Context Overlap ---")
print("Target-parent overlap:", text.isin(parent[parent.ne("")]).sum())
print("Unique parents:", parent.nunique())
print("Largest parent group:", parent[parent.ne("")].value_counts().max())

print("\n--- Gold Label Distribution ---")
print(df["label_ic"].value_counts())

print("\n--- Context Transition Matrix ---")
print(pd.crosstab(df["label_oc"], df["label_ic"]))
