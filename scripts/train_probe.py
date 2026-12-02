"""Train one linear probe (logistic regression) per layer on the cached
hidden states, and report per-layer accuracy. Also trains the FastText
surface-form baseline for comparison.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = ROOT / "outputs" / "probe_data"

answers = pd.read_csv(f"{OUT_DIR}/llm_answers.csv")
hidden = np.load(f"{OUT_DIR}/hidden_states.npy")  # (n_entities, num_layers, hidden_dim)
print("hidden shape:", hidden.shape)

y = answers["true_country"].values
idx = np.arange(len(y))
idx_train, idx_test = train_test_split(idx, test_size=0.3, stratify=y, random_state=42)

num_layers = hidden.shape[1]
layer_acc = []
for layer in range(num_layers):
    X = hidden[:, layer, :]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[idx_train])
    X_test = scaler.transform(X[idx_test])
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train, y[idx_train])
    acc = clf.score(X_test, y[idx_test])
    layer_acc.append(acc)
    print(f"layer {layer:2d}: probe_acc = {acc:.3f}")

best_layer = int(np.argmax(layer_acc))
print(f"\nBest layer: {best_layer} with probe_acc = {layer_acc[best_layer]:.3f}")

answer_acc = answers["correct"].mean()
print(f"LLM answer accuracy (free-text, classified): {answer_acc:.3f}")
print(f"Gap (probe - answer) at best layer: {layer_acc[best_layer] - answer_acc:.3f}")

per_country_answer = answers.groupby("true_country")["correct"].mean()
print("\nPer-country answer accuracy:\n", per_country_answer)

# --- Gap por país y métrica entre países ---
X_best = hidden[:, best_layer, :]
scaler = StandardScaler()
X_train = scaler.fit_transform(X_best[idx_train])
X_test = scaler.transform(X_best[idx_test])
clf_best = LogisticRegression(max_iter=2000)
clf_best.fit(X_train, y[idx_train])
probe_pred_test = clf_best.predict(X_test)

test_df = answers.iloc[idx_test].copy()
test_df["probe_pred"] = probe_pred_test
test_df["probe_correct"] = test_df["probe_pred"] == test_df["true_country"]

per_country_probe = test_df.groupby("true_country")["probe_correct"].mean()
gap_per_country = per_country_probe - per_country_answer.reindex(per_country_probe.index)

# % de visibilidad de cada país en el corpus filtrado de 10 países (mentions
# totales por país / total, calculado sobre filtered_v2_{2017,2019,2021,2023}.csv)
corpus_share = pd.Series({
    "ARG": 0.4616, "MEX": 0.2273, "CHL": 0.0838, "COL": 0.0801, "PER": 0.0692,
    "DOM": 0.0248, "VEN": 0.0214, "URY": 0.0122, "BOL": 0.0100, "ECU": 0.0095,
})

countries_present = list(gap_per_country.index)
corpus_share = corpus_share.reindex(countries_present)

print("\n=== Brecha por país (Gap_pais = Acc_sonda - Acc_respuesta, en la mejor capa) ===")
for c in corpus_share.sort_values(ascending=False).index:
    print(f"  {c}: probe_acc={per_country_probe[c]:.3f}  answer_acc={per_country_answer[c]:.3f}  "
          f"Gap={gap_per_country[c]:+.3f}  corpus_share={corpus_share[c]:.1%}")

mas_visible = corpus_share.idxmax()
menos_visible = corpus_share.idxmin()
delta_gap = gap_per_country[menos_visible] - gap_per_country[mas_visible]
corr = np.corrcoef(corpus_share, gap_per_country)[0, 1]
print(f"\nPais mas visible: {mas_visible} ({corpus_share[mas_visible]:.1%})  |  "
      f"menos visible: {menos_visible} ({corpus_share[menos_visible]:.1%})")
print(f"Metrica entre paises: dGap = Gap({menos_visible}) - Gap({mas_visible}) = {delta_gap:+.3f}")
print(f"Correlacion de Pearson entre %corpus y Gap_pais ({len(countries_present)} paises): r = {corr:+.3f}")
ordered_by_share_desc = corpus_share.sort_values(ascending=False).index
gaps_in_share_order = gap_per_country[ordered_by_share_desc].values
monotonic = all(gaps_in_share_order[i] <= gaps_in_share_order[i + 1] for i in range(len(gaps_in_share_order) - 1))
print(f"Monotonia (Gap crece a medida que baja la visibilidad en el corpus, como predice la hipotesis): {monotonic}")
