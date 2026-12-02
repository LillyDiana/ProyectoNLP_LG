import os
import sys
import tarfile
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.csv as pacsv
import pyarrow.compute as pc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

year = sys.argv[1]
out_path = sys.argv[2]

TARGET_COUNTRIES = {"ARG", "MEX", "PER", "CHL", "COL", "ECU", "VEN", "URY", "BOL", "DOM"}
CULTURAL_TYPES = {"CULTURA_ENTRETENIMIENTO", "COMIDA_PLATO", "OBRA", "FLORA_FAUNA", "DEPORTE", "EVENTO"}
KEEP_COLS = ["entity_val", "entity_type", "country", "year", "mapped_synsetId", "mapped_count", "doc_id"]

CORPUS_DIR = Path(os.environ.get("CORPUS_DIR", ROOT / "data" / "corpus"))
archive = CORPUS_DIR / f"{year}.tar.bz2"
tar = tarfile.open(archive, "r|bz2")

matches = []
shard_count = 0
for ti in tar:
    if not ti.name.endswith(".arrow"):
        continue
    shard_count += 1
    data = tar.extractfile(ti).read()
    try:
        reader = ipc.open_stream(pa.BufferReader(data))
        table = reader.read_all()
    except Exception as e:
        print(f"[{year}] skip shard {ti.name}: {e}", flush=True)
        continue
    del data

    countries = table.column("country")
    full_uniq = set(pc.unique(countries).to_pylist())
    if not (full_uniq & TARGET_COUNTRIES):
        del table
        continue

    mask = pc.and_(
        pc.is_in(table.column("country"), value_set=pa.array(list(TARGET_COUNTRIES))),
        pc.is_in(table.column("entity_type"), value_set=pa.array(list(CULTURAL_TYPES))),
    )
    filtered = table.filter(mask)
    if filtered.num_rows > 0:
        matches.append(filtered.select(KEEP_COLS))
        print(f"[{year}] shard {ti.name}: +{filtered.num_rows} matches (of {table.num_rows})", flush=True)
    del table, filtered

tar.close()

if matches:
    combined = pa.concat_tables(matches)
else:
    combined = pa.table({c: [] for c in KEEP_COLS})

pacsv.write_csv(combined, out_path)
print(f"[{year}] DONE. shards={shard_count} total_matches={combined.num_rows} -> {out_path}", flush=True)
