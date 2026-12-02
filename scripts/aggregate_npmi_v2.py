import math
from collections import defaultdict

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INTERIM = ROOT / "data" / "interim"      # salida de filter_year.py
PROCESSED = ROOT / "data" / "processed"  # muestra final, sensibilidad, ambiguos
PROCESSED.mkdir(parents=True, exist_ok=True)
YEARS = [2017, 2019, 2021, 2023]
COUNTRIES_10 = ["ARG", "MEX", "PER", "CHL", "COL", "ECU", "VEN", "URY", "BOL", "DOM"]
COUNTRIES_3 = ["MEX", "PER", "URY"]
MIN_DOCS_PER_ASSIGNMENT = 5
NPMI_MARGIN = 0.05
TOP_K = 1200

GENERIC_STOPWORDS = {
    "futbol", "fútbol", "partido", "equipo", "deporte", "deportes",
    "accidente", "incendio", "protesta", "rueda de prensa", "eleccion",
    "elección", "ferias", "feria", "torneo", "liga", "campeonato",
    "árboles", "arbol", "árbol", "comida", "bebidas", "bebida", "cultura",
    "fauna", "flora", "agua", "alimento", "alimentos", "mascotas", "mascota",
    "conciertos", "concierto", "pintura", "tradiciones", "tradicion",
    "tradición", "platos", "plato", "música latina", "musica latina",
    "aves", "ave", "rock", "poesía", "poesia", "carnes", "granos", "grano",
    "caballos", "caballo", "vinos", "animales", "animal", "plantas", "planta",
    "arte", "musica", "música", "cine",
}

tables = [pacsv.read_csv(str(INTERIM / f"filtered_v2_{y}.csv")) for y in YEARS]
combined = pa.concat_tables(tables, promote_options="default")
print("Total mentions (10 países, antes de filtrar stopwords):", combined.num_rows)

entity_vals = combined.column("entity_val").to_pylist()
entity_types = combined.column("entity_type").to_pylist()
countries_col = combined.column("country").to_pylist()
doc_ids = combined.column("doc_id").to_pylist()
years_col = combined.column("year").to_pylist()
synset_col = combined.column("mapped_synsetId").to_pylist()

keep_idx = [i for i, e in enumerate(entity_vals) if e.strip().lower() not in GENERIC_STOPWORDS]
entity_vals = [entity_vals[i] for i in keep_idx]
entity_types = [entity_types[i] for i in keep_idx]
countries_col = [countries_col[i] for i in keep_idx]
doc_ids = [doc_ids[i] for i in keep_idx]
years_col = [years_col[i] for i in keep_idx]
synset_col = [synset_col[i] for i in keep_idx]
print("Total mentions (sin stopwords):", len(entity_vals))

# --- Estratificación por categoría (entity_type) ---
# clave: (entidad normalizada, entity_type). Esto controla por el confounding de
# cobertura tematica: comparamos cada entidad contra la tasa base de pais DENTRO
# de su propia categoria, no contra la tasa base global del corpus.
et_country_docs = defaultdict(lambda: defaultdict(set))   # (norm,type) -> country -> {(year,doc_id)}
et_docs_total = defaultdict(set)                           # (norm,type) -> {(year,doc_id)}
type_country_docs_total = defaultdict(lambda: defaultdict(set))  # type -> country -> {(year,doc_id)}
type_docs_total = defaultdict(set)                         # type -> {(year,doc_id)}  (union over target countries)
entity_synset = {}
entity_casing_counts = defaultdict(lambda: defaultdict(int))

for e, t, c, d, y, syn in zip(entity_vals, entity_types, countries_col, doc_ids, years_col, synset_col):
    norm = e.strip().lower()
    key_doc = (y, d)
    key_et = (norm, t)
    et_country_docs[key_et][c].add(key_doc)
    et_docs_total[key_et].add(key_doc)
    type_country_docs_total[t][c].add(key_doc)
    type_docs_total[t].add(key_doc)
    entity_casing_counts[norm][e.strip()] += 1
    if norm not in entity_synset and syn and syn != "[]":
        entity_synset[norm] = syn

entity_display = {norm: max(variants.items(), key=lambda kv: kv[1])[0] for norm, variants in entity_casing_counts.items()}

print("\nCategorias encontradas y tamano (docs unicos):")
for t in sorted(type_docs_total, key=lambda t: -len(type_docs_total[t])):
    print(f"  {t}: {len(type_docs_total[t])} docs")


def npmi_for_base(key_et, base_countries):
    """NPMI(e,c | type) para cada c en base_countries, usando la tasa base de
    pais DENTRO de esa categoria (type), no la tasa base global."""
    norm, t = key_et
    N_type = len(type_docs_total[t])
    p_e = len(et_docs_total[key_et]) / N_type
    out = {}
    for c in base_countries:
        docs_ec = len(et_country_docs[key_et].get(c, set()))
        docs_c_type = len(type_country_docs_total[t].get(c, set()))
        if docs_ec == 0 or docs_c_type == 0:
            out[c] = -1.0
            continue
        p_c_type = docs_c_type / N_type
        p_ec = docs_ec / N_type
        pmi = math.log(p_ec / (p_e * p_c_type))
        out[c] = pmi / (-math.log(p_ec))
    return out


results = []
ambiguous_examples = []
sensitivity_rows = []  # para la pregunta del profesor: variacion de la atribucion al variar la base de paises

for key_et in et_country_docs:
    norm, t = key_et
    npmi_10 = npmi_for_base(key_et, COUNTRIES_10)
    ranked_10 = sorted(npmi_10.items(), key=lambda x: x[1], reverse=True)
    win_country, win_npmi = ranked_10[0]
    second_npmi = ranked_10[1][1]
    margin = win_npmi - second_npmi
    doc_count_win = len(et_country_docs[key_et].get(win_country, set()))
    total_mentions = sum(len(v) for v in et_country_docs[key_et].values())

    is_valid = (win_npmi > 0) and (margin >= NPMI_MARGIN) and (doc_count_win >= MIN_DOCS_PER_ASSIGNMENT)

    # --- sensibilidad: mismo calculo pero restringido a la base de 3 paises ---
    npmi_3 = npmi_for_base(key_et, COUNTRIES_3)
    ranked_3 = sorted(npmi_3.items(), key=lambda x: x[1], reverse=True)
    win_country_3, win_npmi_3 = ranked_3[0]
    margin_3 = win_npmi_3 - ranked_3[1][1]
    is_valid_3 = (win_npmi_3 > 0) and (margin_3 >= NPMI_MARGIN) and (len(et_country_docs[key_et].get(win_country_3, set())) >= MIN_DOCS_PER_ASSIGNMENT)

    if is_valid or is_valid_3:
        sensitivity_rows.append({
            "entity_val": entity_display[norm],
            "entity_type": t,
            "winner_base10": win_country if is_valid else "",
            "margin_base10": round(margin, 3),
            "winner_base3": win_country_3 if is_valid_3 else "",
            "margin_base3": round(margin_3, 3),
            "agree": (is_valid and is_valid_3 and win_country == win_country_3),
        })

    if is_valid:
        results.append({
            "entity_val": entity_display[norm],
            "entity_type": t,
            "country": win_country,
            "npmi": win_npmi,
            "npmi_margin": margin,
            "doc_count": doc_count_win,
            "total_mentions": total_mentions,
            "mapped_synsetId": entity_synset.get(norm, ""),
        })
    elif total_mentions >= 10 and margin < 0.02:
        if len(ambiguous_examples) < 30:
            ambiguous_examples.append({
                "entity_val": entity_display[norm],
                "entity_type": t,
                **{f"npmi_{c}": round(npmi_10[c], 3) for c in COUNTRIES_10},
            })

print(f"\nEntidades (entidad,categoria) con asignacion valida (base de 10 paises): {len(results)}")

# --- reporte de sensibilidad: cuanto cambia la atribucion al variar la base ---
both_valid = [r for r in sensitivity_rows if r["winner_base10"] and r["winner_base3"]]
agree = [r for r in both_valid if r["agree"]]
print(f"\n=== Sensibilidad a la base de comparacion (3 vs 10 paises) ===")
print(f"Entidades validas en AMBAS bases: {len(both_valid)}")
if both_valid:
    print(f"Coinciden en el pais ganador: {len(agree)} ({100*len(agree)/len(both_valid):.1f}%)")
    print(f"Cambian de pais ganador: {len(both_valid)-len(agree)} ({100*(1-len(agree)/len(both_valid)):.1f}%)")

sens_table = pa.table({k: [r[k] for r in sensitivity_rows] for k in
                        ["entity_val", "entity_type", "winner_base10", "margin_base10", "winner_base3", "margin_base3", "agree"]})
sens_path = str(PROCESSED / "sensibilidad_base_paises.csv")
pacsv.write_csv(sens_table, sens_path)
print(f"Tabla de sensibilidad guardada en: {sens_path} ({sens_table.num_rows} filas)")

# Build final per-country top-K sample
final_rows = []
for c in COUNTRIES_10:
    country_entities = [r for r in results if r["country"] == c]
    country_entities.sort(key=lambda r: (r["doc_count"], r["npmi"]), reverse=True)
    top = country_entities[:TOP_K]
    print(f"{c}: {len(country_entities)} candidatas validas -> tomando top {len(top)}")
    final_rows.extend(top)

final_table = pa.table({
    "entity_val": [r["entity_val"] for r in final_rows],
    "entity_type": [r["entity_type"] for r in final_rows],
    "country": [r["country"] for r in final_rows],
    "npmi": [r["npmi"] for r in final_rows],
    "npmi_margin": [r["npmi_margin"] for r in final_rows],
    "doc_count": [r["doc_count"] for r in final_rows],
    "mapped_synsetId": [r["mapped_synsetId"] for r in final_rows],
})

out_path = str(PROCESSED / "entidades_muestra_10paises.csv")
pacsv.write_csv(final_table, out_path)
print(f"\nMuestra final guardada en: {out_path} ({final_table.num_rows} filas)")

amb_table = pa.table({
    "entity_val": [a["entity_val"] for a in ambiguous_examples],
    "entity_type": [a["entity_type"] for a in ambiguous_examples],
    **{f"npmi_{c}": [a[f"npmi_{c}"] for a in ambiguous_examples] for c in COUNTRIES_10},
})
amb_path = str(PROCESSED / "ejemplos_ambiguos_10paises.csv")
pacsv.write_csv(amb_table, amb_path)
print(f"Ejemplos ambiguos guardados en: {amb_path} ({amb_table.num_rows} filas)")
