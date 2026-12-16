"""
cm_from_f1.py — F1 Component Matching untuk klausa FROM, dengan cara hitung yang sama dengan SPIDER.

KODE CUSTOM untuk skripsi ini, BUKAN kode resmi SPIDER.
Evaluator resmi (external/spider_eval/evaluation.py, Evaluator.eval_partial_match())
punya F1 untuk select, where, group, order, and/or, IUEN, dan keywords, tapi tidak untuk
FROM. Tabel di FROM hanya dicek di dalam eval_exact_match() (ESM). Modul ini mengisi
celah itu dengan aturan yang sama persis dengan komponen resmi:

1. Per query (meniru eval_sel() lalu get_scores() resmi):
   - unit = satu tabel di FROM (subquery di FROM juga satu unit)
   - label_total = jumlah tabel gold, pred_total = jumlah tabel prediksi
   - cnt = jumlah tabel prediksi yang ada di gold (multiset)
   - get_scores() resmi: nilai 1 kalau pred_total == label_total == cnt, selain itu 0.
     Jadi nilainya 1 hanya kalau himpunan tabelnya sama, persis seperti pengecekan
     FROM di eval_exact_match().
2. Agregat (meniru evaluate() resmi, evaluation.py baris 561-609):
   - acc = rata-rata nilai dari query yang prediksinya punya FROM (pred_total > 0)
   - rec = rata-rata nilai dari query yang gold-nya punya FROM (label_total > 0)
   - F1 = 2 * acc * rec / (acc + rec), dan 1 kalau acc dan rec sama-sama 0
     (keanehan evaluator resmi, ikut ditiru)

Parsing memakai parser resmi (process_sql.get_sql), normalisasi JOIN yang sama dengan
evaluator di notebook pipeline (normalize_join_keywords_for_parsing), lalu
rebuild_sql_val()/rebuild_sql_col() resmi seperti evaluate(). Schema dibangun dari
tables.json (seperti sla.py), jadi tidak butuh file SQLite.
Prediksi yang gagal di-parse dianggap tanpa FROM (pred_total = 0), sama seperti
fallback SQL kosong di evaluate() resmi.
"""

import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

_SPIDER_EVAL_DIR = Path(__file__).resolve().parents[2] / "external" / "spider_eval"
if str(_SPIDER_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_SPIDER_EVAL_DIR))

from evaluation import (  # noqa: E402
    build_foreign_key_map_from_json,
    build_valid_col_units,
    get_scores,
    rebuild_sql_col,
    rebuild_sql_val,
)
from nltk import word_tokenize  # noqa: E402
from process_sql import Schema, get_sql  # noqa: E402

from src.metrics.sla import _schema_dict_for_spider_parser  # noqa: E402
from src.utils.schema_utils import load_db_schema  # noqa: E402
from src.utils.sql_normalize import normalize_join_keywords_for_parsing  # noqa: E402


class FromScorer:
    """Hitung skor FROM per query. Schema dan foreign-key map dibangun sekali dari tables.json."""

    def __init__(self, tables_json: str):
        # Tokenizer parser resmi butuh data nltk (punkt_tab). Kalau tidak ada, error di sini, karena
        # di _table_units() semua query akan gagal parse tanpa pesan dan F1 FROM jadi 100.
        word_tokenize("select 1")
        self.db_schema = load_db_schema(tables_json)
        self.kmaps = build_foreign_key_map_from_json(tables_json)
        self._schemas: Dict[str, Schema] = {}
        self._gold_cache: Dict[Tuple[str, str], list] = {}

    def _schema(self, db_id: str) -> Schema:
        if db_id not in self._schemas:
            self._schemas[db_id] = Schema(_schema_dict_for_spider_parser(db_id, self.db_schema))
        return self._schemas[db_id]

    def _table_units(self, sql_text: str, db_id: str) -> list:
        """Tabel di FROM level teratas setelah parsing + rebuild resmi; [] kalau gagal parse."""
        schema = self._schema(db_id)
        try:
            sql = get_sql(schema, normalize_join_keywords_for_parsing(sql_text))
        except Exception:
            return []
        valid_col_units = build_valid_col_units(sql["from"]["table_units"], schema)
        sql = rebuild_sql_val(sql)
        sql = rebuild_sql_col(valid_col_units, sql, self.kmaps[db_id])
        return list(sql["from"]["table_units"])

    def score(self, db_id: str, gold_sql: str, pred_sql: str) -> dict:
        """label_total, pred_total, dan nilai 0/1 untuk satu query."""
        key = (db_id, gold_sql)
        if key not in self._gold_cache:
            self._gold_cache[key] = self._table_units(gold_sql, db_id)
        label_units = list(self._gold_cache[key])
        pred_units = self._table_units(str(pred_sql), db_id)
        cnt = 0
        for unit in pred_units:
            if unit in label_units:
                cnt += 1
                label_units.remove(unit)
        acc, _, _ = get_scores(cnt, len(pred_units), len(self._gold_cache[key]))
        return {"label_total": len(self._gold_cache[key]), "pred_total": len(pred_units), "score": acc}


def aggregate_like_spider(scores: List[dict]) -> dict:
    """acc, rec, F1 dataset level dengan aturan evaluate() resmi (dalam pecahan 0-1)."""
    acc_vals = [s["score"] for s in scores if s["pred_total"] > 0]
    rec_vals = [s["score"] for s in scores if s["label_total"] > 0]
    acc = sum(acc_vals) / len(acc_vals) if acc_vals else 0
    rec = sum(rec_vals) / len(rec_vals) if rec_vals else 0
    f1 = 1 if acc == 0 and rec == 0 else 2.0 * acc * rec / (acc + rec)
    return {"acc": acc, "rec": rec, "f1": f1}


def from_f1(scorer: FromScorer, rows: Iterable[Tuple[str, str, str]]) -> dict:
    """rows = (db_id, gold_sql, pred_sql) per query. Hasil: acc, rec, F1 FROM (0-1)."""
    return aggregate_like_spider([scorer.score(db, gold, pred) for db, gold, pred in rows])
