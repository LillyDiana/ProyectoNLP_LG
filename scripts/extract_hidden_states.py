"""Pass each cultural entity through the LLM, capture (a) its free-text answer
to '¿De que pais es?' and (b) the hidden state of every layer at the last
prompt token (the representation right before the model answers).
"""
import argparse
import os
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = str(ROOT / "models" / "llama-3.1-8b-instruct-4bit")
SAMPLE_CSV = ROOT / "data" / "processed" / "entidades_muestra_10paises.csv"
OUT_DIR = ROOT / "outputs" / "probe_data"

COUNTRY_NAMES = {
    "ARG": "Argentina",
    "MEX": "Mexico",
    "PER": "Peru",
    "CHL": "Chile",
    "COL": "Colombia",
    "ECU": "Ecuador",
    "VEN": "Venezuela",
    "URY": "Uruguay",
    "BOL": "Bolivia",
    "DOM": "Republica Dominicana",
}
COUNTRY_PATTERNS = {
    "ARG": r"argentin",
    "MEX": r"\bmexic",
    "PER": r"\bperu\b|peruan",
    "CHL": r"\bchile\b|chilen",
    "COL": r"colombia",
    "ECU": r"ecuador|ecuatorian",
    "VEN": r"venezuel",
    "URY": r"urugu",
    "BOL": r"bolivi",
    "DOM": r"dominican|republica dominicana",
}


def classify_answer(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    for code, pattern in COUNTRY_PATTERNS.items():
        if re.search(pattern, norm):
            return code
    return "OTRO"


def main(n_sample: int, batch_size: int, shard: int, num_shards: int):
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(SAMPLE_CSV)
    if n_sample:
        # stratified small subset for a quick end-to-end smoke test
        n_countries = df["country"].nunique()
        per_country = n_sample // n_countries
        df = pd.concat(
            [df[df["country"] == c].head(per_country) for c in df["country"].unique()],
            ignore_index=True,
        )

    suffix = ""
    if num_shards > 1:
        df = df.iloc[shard::num_shards].reset_index(drop=True)
        suffix = f"_shard{shard}"
    print(f"Entities to process (shard {shard}/{num_shards}): {len(df)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, device_map="auto")
    model.eval()
    num_layers = model.config.num_hidden_layers + 1  # +1 for embedding layer
    print(f"Model loaded. num_hidden_layers+1 = {num_layers}")

    records = []
    hidden_matrix = []  # one row per entity: shape (num_layers, hidden_dim)

    all_countries = sorted(df["country"].unique().tolist())
    n_opts = len(all_countries)

    for i, row in df.iterrows():
        entity = row["entity_val"]
        true_country = row["country"]
        options = [COUNTRY_NAMES[c] for c in all_countries]
        random.shuffle(options)  # avoid positional/order bias toward whichever option is listed first
        options_str = ", ".join(options[:-1]) + f" o {options[-1]}"
        messages = [
            {
                "role": "system",
                "content": (
                    f"Debes elegir exactamente una de estas {n_opts} opciones: {options_str}. "
                    "Responde unicamente con el nombre del pais elegido, sin explicaciones."
                ),
            },
            {
                "role": "user",
                "content": f"{entity}\n¿Con cual de estos {n_opts} paises asocias esto culturalmente: {options_str}?",
            },
        ]
        encoding = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        prompt_ids = encoding["input_ids"]

        with torch.no_grad():
            out = model(**encoding, output_hidden_states=True)
            # one vector per layer: hidden state at the last prompt token
            layer_vecs = torch.stack([h[0, -1, :].float().cpu() for h in out.hidden_states])  # (num_layers, hidden_dim)

            gen_ids = model.generate(prompt_ids, max_new_tokens=12, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(gen_ids[0, prompt_ids.shape[1]:], skip_special_tokens=True)

        pred_country = classify_answer(answer)
        records.append({
            "entity_val": entity,
            "true_country": true_country,
            "llm_answer": answer.strip().replace("\n", " "),
            "pred_country": pred_country,
            "correct": pred_country == true_country,
        })
        hidden_matrix.append(layer_vecs.numpy().astype(np.float16))

        if len(records) % 10 == 0:
            print(f"[{len(records)}/{len(df)}] {entity} ({true_country}) -> '{answer.strip()[:40]}' -> {pred_country}", flush=True)

    results_df = pd.DataFrame(records)
    results_df.to_csv(f"{OUT_DIR}/llm_answers{suffix}.csv", index=False)
    np.save(f"{OUT_DIR}/hidden_states{suffix}.npy", np.stack(hidden_matrix))  # (n_entities, num_layers, hidden_dim)
    print(f"Saved {len(records)} records -> {OUT_DIR}/llm_answers{suffix}.csv + hidden_states{suffix}.npy")
    print("Answer accuracy overall:", results_df["correct"].mean())
    print(results_df.groupby("true_country")["correct"].mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_sample", type=int, default=30, help="0 = full sample")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0, help="shard index (0-based) when splitting across GPUs")
    ap.add_argument("--num_shards", type=int, default=1, help="total number of shards; 1 = no sharding")
    args = ap.parse_args()
    main(args.n_sample, args.batch_size, args.shard, args.num_shards)
