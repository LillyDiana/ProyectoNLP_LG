import os
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "probe_data"
N = 4

dfs = [pd.read_csv(f"{OUT}/llm_answers_shard{i}.csv") for i in range(N)]
combined_df = pd.concat(dfs, ignore_index=True)
print("rows per shard:", [len(d) for d in dfs], "combined:", len(combined_df))

hiddens = [np.load(f"{OUT}/hidden_states_shard{i}.npy") for i in range(N)]
print("hidden shapes:", [h.shape for h in hiddens])
combined_hidden = np.concatenate(hiddens, axis=0)
print("combined hidden shape:", combined_hidden.shape)
del hiddens

# free disk BEFORE writing the combined (large) file - quota is nearly full
for i in range(N):
    os.remove(f"{OUT}/hidden_states_shard{i}.npy")
    os.remove(f"{OUT}/llm_answers_shard{i}.csv")
print("shard files removed, disk freed")

combined_df.to_csv(f"{OUT}/llm_answers.csv", index=False)
np.save(f"{OUT}/hidden_states.npy", combined_hidden)
print("combined files written")
print(combined_df["true_country"].value_counts())
print("overall answer acc:", combined_df["correct"].mean())
