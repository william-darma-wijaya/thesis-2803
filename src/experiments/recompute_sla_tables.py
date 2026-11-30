"""
recompute_sla_tables.py — hitung ulang SLA level tabel dari raw_logs (poin 51).

Tabel gold sekarang = tabel dari kolom gold + tabel di FROM
(`extract_ground_truth_tables()` di src/metrics/sla.py). Tabel yang terkirim
tetap dari `predicted_schema` di raw_logs, jadi tidak perlu run ulang.

Retrieval tidak bergantung pada model dan k few-shot, jadi cukup raw_logs dari
satu run 1-Stage/2-Stage (graphrag_log.json, baseline_log.json) dan satu run
DAIL (dail_log.json). Kode custom skripsi, bukan dari SPIDER.

    python src/experiments/recompute_sla_tables.py --raw-logs <folder> --tables data/spider_data/tables.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import nltk
import pandas as pd

from src.metrics.sla import aggregate_sla, compute_sla, extract_ground_truth_tables
from src.utils.schema_utils import load_db_schema

LOG_FILES = {"1-stage": "baseline_log.json", "2-stage": "graphrag_log.json", "DAIL-SQL": "dail_log.json"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-logs", required=True, nargs="+", help="folder berisi *_log.json (boleh lebih dari satu)")
    parser.add_argument("--tables", required=True, help="tables.json Spider")
    parser.add_argument("--out", default="outputs/tables/sla_table_level.csv")
    args = parser.parse_args()

    # Tokenizer parser SPIDER butuh data punkt_tab dari NLTK
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)

    db_schema = load_db_schema(args.tables)

    # Cari tiap file log di folder-folder yang diberikan
    paths = {}
    for folder in args.raw_logs:
        for method, name in LOG_FILES.items():
            if (Path(folder) / name).is_file() and method not in paths:
                paths[method] = Path(folder) / name

    rows = []
    for method, path in paths.items():
        logs = json.loads(path.read_text(encoding="utf-8"))
        per_query = []
        for e in logs:
            gold_tables = extract_ground_truth_tables(e["gold_sql"], e["db_id"], db_schema)
            per_query.append(compute_sla(gold_tables, set(e["predicted_schema"]), level="table"))
        sla = aggregate_sla(per_query)
        rows.append({
            "Metode": method, "Queries": len(logs),
            "SLA table precision": sla.precision * 100,
            "SLA table recall": sla.recall * 100,
            "SLA table F1": sla.f1 * 100,
        })

    table = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.round(2).to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
