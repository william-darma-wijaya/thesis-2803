"""
Tes lokal F1 FROM ala Spider (src/metrics/cm_from_f1.py), tanpa data Spider dan tanpa GPU:
tables.json sintetis 1 DB (2 tabel), plus contoh agregasi 10 pertanyaan.

    python tests/test_cm_from_f1.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics.cm_from_f1 import FromScorer, aggregate_like_spider, from_f1

TABLES_JSON = [{
    "db_id": "shop",
    "table_names_original": ["customer", "orders"],
    "table_names": ["customer", "orders"],
    "column_names_original": [[-1, "*"], [0, "id"], [0, "name"], [1, "id"], [1, "customer_id"], [1, "amount"]],
    "column_names": [[-1, "*"], [0, "id"], [0, "name"], [1, "id"], [1, "customer id"], [1, "amount"]],
    "column_types": ["text", "number", "text", "number", "number", "number"],
    "primary_keys": [1, 3],
    "foreign_keys": [[4, 1]],
}]

JOIN = "SELECT T1.name FROM customer AS T1 JOIN orders AS T2 ON T1.id = T2.customer_id"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tables.json"
        path.write_text(json.dumps(TABLES_JSON), encoding="utf-8")
        scorer = FromScorer(str(path))

        # Tabel sama (urutan JOIN dibalik, alias beda) -> 1
        same = scorer.score("shop", JOIN, "SELECT a.name FROM orders AS b JOIN customer AS a ON a.id = b.customer_id")
        assert same == {"label_total": 2, "pred_total": 2, "score": 1}, same
        # Satu tabel hilang -> 0
        missing = scorer.score("shop", JOIN, "SELECT name FROM customer")
        assert missing == {"label_total": 2, "pred_total": 1, "score": 0}, missing
        # Gagal parse -> dianggap tanpa FROM, tidak ikut acc tapi ikut rec
        broken = scorer.score("shop", JOIN, "SELEC name FROM")
        assert broken == {"label_total": 2, "pred_total": 0, "score": 0}, broken

        res = from_f1(scorer, [("shop", JOIN, JOIN), ("shop", JOIN, "SELECT name FROM customer"), ("shop", JOIN, "SELEC")])
        assert abs(res["acc"] - 0.5) < 1e-9 and abs(res["rec"] - 1 / 3) < 1e-9, res

    # Contoh 10 pertanyaan: 2 benar, 1 salah, 1 halusinasi, 6 sama-sama kosong
    scores = ([{"label_total": 1, "pred_total": 1, "score": 1}] * 2
              + [{"label_total": 1, "pred_total": 1, "score": 0}]
              + [{"label_total": 0, "pred_total": 1, "score": 0}]
              + [{"label_total": 0, "pred_total": 0, "score": 1}] * 6)
    agg = aggregate_like_spider(scores)
    assert abs(agg["acc"] - 0.5) < 1e-9 and abs(agg["rec"] - 2 / 3) < 1e-9 and abs(agg["f1"] - 4 / 7) < 1e-9, agg
    # Keanehan evaluator resmi: acc = rec = 0 -> F1 = 1
    assert aggregate_like_spider([{"label_total": 1, "pred_total": 1, "score": 0}])["f1"] == 1
    print("OK: cm_from_f1 tests passed")


if __name__ == "__main__":
    main()
