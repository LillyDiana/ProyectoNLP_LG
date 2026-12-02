"""FastText baseline: predicts country from the entity's surface form alone
(character n-grams), with no semantic/world knowledge. This is the control
condition the thesis proposal describes: if FastText matches the probe's
accuracy, the country could be guessed just from how the word is written.
"""
import os
from pathlib import Path

import numpy as np
import fasttext
import pandas as pd
from sklearn.model_selection import train_test_split

# fasttext's predict() calls np.array(probs, copy=False), which numpy>=2.0
# rejects when a copy is actually needed. copy=None means "copy if needed".
_orig_array = np.array
def _patched_array(*args, **kwargs):
    if kwargs.get("copy") is False:
        kwargs["copy"] = None
    return _orig_array(*args, **kwargs)
np.array = _patched_array

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "data" / "processed" / "entidades_muestra_10paises.csv"
OUT_DIR = ROOT / "outputs" / "probe_data"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(SAMPLE_CSV)
print("Total entities:", len(df))
print(df["country"].value_counts())

train_df, test_df = train_test_split(df, test_size=0.3, stratify=df["country"], random_state=42)


def to_fasttext_format(d, path):
    with open(path, "w", encoding="utf-8") as f:
        for _, row in d.iterrows():
            label = f"__label__{row['country']}"
            text = str(row["entity_val"]).replace("\n", " ")
            f.write(f"{label} {text}\n")


train_path = f"{OUT_DIR}/fasttext_train.txt"
test_path = f"{OUT_DIR}/fasttext_test.txt"
to_fasttext_format(train_df, train_path)
to_fasttext_format(test_df, test_path)

model = fasttext.train_supervised(
    input=train_path,
    epoch=50,
    lr=0.5,
    wordNgrams=1,
    minn=2,
    maxn=5,  # character n-grams: captures *how the word is written*, nothing else
    dim=50,
)

n, precision, recall = model.test(test_path)
print(f"FastText baseline -> n_test={n}, precision={precision:.3f}, recall={recall:.3f}")

model.save_model(f"{OUT_DIR}/fasttext_baseline.bin")
print(f"Model saved to {OUT_DIR}/fasttext_baseline.bin")

# per-country breakdown
correct_by_country = {}
total_by_country = {}
with open(test_path, encoding="utf-8") as f:
    for line in f:
        label, text = line.split(" ", 1)
        true_c = label.replace("__label__", "")
        pred = model.predict(text.strip())[0][0].replace("__label__", "")
        total_by_country[true_c] = total_by_country.get(true_c, 0) + 1
        if pred == true_c:
            correct_by_country[true_c] = correct_by_country.get(true_c, 0) + 1

print("\nPer-country FastText accuracy:")
for c in total_by_country:
    acc = correct_by_country.get(c, 0) / total_by_country[c]
    print(f"  {c}: {acc:.3f} ({correct_by_country.get(c,0)}/{total_by_country[c]})")
