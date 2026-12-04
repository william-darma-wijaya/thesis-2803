"""
Tes lokal: difficulty SELALU dari gold SQL dan tidak pernah "unknown", tanpa Spider dan tanpa GPU.
Database SQLite mainan dibuat di folder sementara.

    python tests/test_gold_difficulty.py
"""

import re
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import esm_ex_cm
import process_sql  # noqa: E402  (importable once esm_ex_cm has put external/spider_eval on sys.path)

try:
    process_sql.word_tokenize("SELECT a FROM b")
except LookupError:  # nltk 'punkt' data not installed locally (Kaggle setup downloads it)
    process_sql.word_tokenize = lambda s: re.findall(r"[\w.]+|[^\w\s]", s)

GOLD = {
    "easy": "SELECT count(*) FROM singer",
    "medium": "SELECT name FROM singer WHERE age > 20 ORDER BY age",
    "extra": "SELECT T1.name, count(*) FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id "
             "WHERE T1.age > 20 GROUP BY T1.name HAVING count(*) > 1 ORDER BY count(*) DESC LIMIT 3",
}
PREDICTIONS = [
    "SELECT count(*) FROM singer",          # benar untuk gold easy
    "SELECT name FROM singer",              # SQL valid, jawaban lain
    "SELEC nonsense FROM",                  # tidak bisa di-parse
    "SELECT missing_col FROM singer",       # di-parse gagal / tidak bisa dieksekusi
    "",                                     # kosong
]


def make_db(folder: Path) -> str:
    path = folder / "toy.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, age INTEGER, country TEXT)")
        conn.execute("CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, singer_id INTEGER, year TEXT)")
        conn.executemany("INSERT INTO singer VALUES (?, ?, ?, ?)", [(1, "A", 25, "X"), (2, "B", 30, "Y")])
        conn.executemany("INSERT INTO concert VALUES (?, ?, ?)", [(1, 1, "2014"), (2, 1, "2015")])
    return str(path)


def main():
    # eval_exec_match() resmi tidak menutup koneksi SQLite-nya, jadi di Windows file DB masih terkunci
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = make_db(Path(tmp))
        schema = esm_ex_cm.build_schema_for_db(db_path)

        # 1) Jalur normal: difficulty = label gold, apa pun prediksinya
        for level, gold in GOLD.items():
            assert esm_ex_cm.gold_difficulty(gold, schema) == level
            for pred in PREDICTIONS:
                r = esm_ex_cm.evaluate_single_query(pred, gold, "toy", db_path, schema, {})
                assert r.difficulty == level, (level, pred, r.difficulty)

        # 2) Jalur fallback (evaluator crash di tengah evaluasi): difficulty tetap label gold, ESM = EX = 0
        original = esm_ex_cm._evaluate_single_query_inner
        def crash(*args, **kwargs):
            raise TypeError("simulasi bug evaluator resmi")
        esm_ex_cm._evaluate_single_query_inner = crash
        try:
            for level, gold in GOLD.items():
                r = esm_ex_cm.evaluate_single_query("SELECT 1", gold, "toy", db_path, schema, {})
                assert (r.difficulty, r.esm, r.ex) == (level, 0, 0), (level, r)
        finally:
            esm_ex_cm._evaluate_single_query_inner = original

        # 3) Gold rusak atau skema tidak ada: error yang jelas, BUKAN label "unknown"
        for bad_gold, bad_schema in (("SELEC broken", schema), (GOLD["easy"], None)):
            try:
                esm_ex_cm.evaluate_single_query("SELECT 1", bad_gold, "toy", db_path, bad_schema, {})
            except ValueError:
                pass
            else:
                raise AssertionError(f"harus ValueError: gold={bad_gold!r}, schema={bad_schema}")

    print("OK: gold difficulty tests passed")


if __name__ == "__main__":
    main()
