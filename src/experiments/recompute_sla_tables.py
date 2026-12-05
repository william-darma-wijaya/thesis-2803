"""
recompute_sla_tables.py — hitung ulang SLA dari raw_logs (poin 51).

Level tabel: tabel gold = tabel dari kolom gold + tabel di FROM
(`extract_ground_truth_tables()` di src/metrics/sla.py), semua query dihitung.
Level kolom: dua populasi, (1) semua query, query tanpa kolom gold bernilai 0,
dan (2) hanya query yang punya kolom gold.

Yang terkirim ke prompt:
- 1-Stage / 2-Stage: `predicted_schema` di raw_logs (baseline_log.json, graphrag_log.json).
  Retrieval tidak bergantung pada model dan k, jadi cukup satu run.
- DAIL-SQL: selalu seluruh schema DB (dail_steps.py), jadi diambil dari tables.json;
  pertanyaan dan gold SQL dari raw_logs GraphRAG yang sama.

Kode custom skripsi, bukan dari SPIDER.

    python src/experiments/recompute_sla_tables.py --raw-logs outputs/models/result_graphrag/k0/7B/raw_logs
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import nltk
import pandas as pd

from src.metrics.sla import aggregate_sla, compute_sla, extract_ground_truth_schema, extract_ground_truth_tables
from src.utils.schema_utils import load_db_schema


def sla_rows(method: str, logs: list, sent_of, db_schema: dict) -> list:
    """Tiga baris SLA untuk satu metode. sent_of(entry) -> himpunan "table.column" yang terkirim."""
    table, column_all, column_non_empty = [], [], []
    for e in logs:
        sent = set(sent_of(e))
        gold_columns = extract_ground_truth_schema(e["gold_sql"], e["db_id"], db_schema)
        gold_tables = extract_ground_truth_tables(e["gold_sql"], e["db_id"], db_schema)

        table.append(compute_sla(gold_tables, sent, level="table"))
        column_all.append(compute_sla(gold_columns, sent, level="column"))
        if gold_columns:
            column_non_empty.append(column_all[-1])

    rows = []
    for level, population, results in [
        ("Table", "Semua", table),
        ("Column", "Semua", column_all),
        ("Column", "Tanpa 42 query", column_non_empty),
    ]:
        sla = aggregate_sla(results)
        rows.append({"Metode": method, "Level": level, "Populasi": population, "Queries": len(results),
                     "Precision": sla.precision * 100, "Recall": sla.recall * 100, "F1": sla.f1 * 100})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-logs", required=True, help="folder raw_logs satu run GraphRAG (baseline_log.json, graphrag_log.json)")
    parser.add_argument("--tables", default="data/spider_data/tables.json", help="tables.json Spider")
    parser.add_argument("--out", default="outputs/tables/sla_recomputed.xlsx")
    args = parser.parse_args()

    # Tokenizer parser SPIDER butuh data punkt_tab dari NLTK
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)

    db_schema = load_db_schema(args.tables)
    folder = Path(args.raw_logs)
    read = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))
    one_stage, two_stage = read("baseline_log.json"), read("graphrag_log.json")

    rows = []
    rows += sla_rows("1-stage", one_stage, lambda e: e["predicted_schema"], db_schema)
    rows += sla_rows("2-stage", two_stage, lambda e: e["predicted_schema"], db_schema)
    rows += sla_rows("DAIL-SQL", two_stage, lambda e: db_schema[e["db_id"]], db_schema)

    table = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_excel(args.out, index=False)
    print(table.round(2).to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
