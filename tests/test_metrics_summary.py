"""
Tes lokal alur metrik -> Excel -> gabungan dengan raw_logs sintetis (tanpa GPU/torch/data Spider).

    python tests/test_metrics_summary.py      (atau: python -m pytest tests/test_metrics_summary.py)
"""

import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openpyxl import load_workbook  # noqa: E402

from src.experiments import combine_models as cm  # noqa: E402
from src.experiments import result_tables as rt  # noqa: E402
from src.experiments.export_excel import build_workbook  # noqa: E402
from src.experiments.metrics_summary import build_metrics_results, save_metrics_results  # noqa: E402
from src.utils import timing  # noqa: E402

CLAUSE_VALUES = {c: None for c in rt.CLAUSES}


def _entry(i, ex, esm, t_in, t_out, predicted, difficulty="easy", where=1):
    return {
        "query_id": f"dev_{i:04d}", "db_id": "db", "difficulty": difficulty,
        "gold_sql": "SELECT a FROM t", "predicted_sql": "SELECT a FROM t",
        "gold_schema": ["t.a"], "predicted_schema": predicted,
        "token_input": t_in, "token_output": t_out, "esm_result": esm, "ex_result": ex,
        "cm_per_clause": {**CLAUSE_VALUES, "select": 1, "where": where},
    }


BASELINE = [_entry(1, 1, 1, 100, 10, ["t.a", "t.b"]), _entry(2, 0, 0, 100, 10, ["t.a", "t.b"], "hard", where=0)]
GRAPHRAG = [_entry(1, 1, 1, 50, 10, ["t.a"]), _entry(2, 1, 0, 50, 10, ["t.a"], "hard")]


def _qvt_dir(tmp: Path) -> Path:
    qvt = tmp / "qvt"
    qvt.mkdir()
    for condition in ("baseline", "graphrag"):
        (qvt / f"{condition}_qvt.json").write_text(json.dumps([
            {"query_id": "dev_0001", "variations": [{"is_correct": 1}, {"is_correct": 0}]},
            {"query_id": "dev_0002", "variations": [{"is_correct": 0}, {"is_correct": 0}]},
        ]), encoding="utf-8")
    return qvt


def test_six_metrics_values():
    with tempfile.TemporaryDirectory() as d:
        r = build_metrics_results(BASELINE, GRAPHRAG, 3.0, qvt_dir=_qvt_dir(Path(d)))
    m = r["metrics"]
    assert set(m) == {"sla", "esm", "ex", "cm", "token_tep", "qvt"}
    assert m["ex"]["baseline"]["overall"] == 0.5 and m["ex"]["graphrag"]["overall"] == 1.0
    assert m["esm"]["graphrag"]["by_difficulty"]["hard"] == 0
    assert m["cm"]["baseline"]["where"] == 0.5 and m["cm"]["baseline"]["having"] is None
    assert m["sla"]["graphrag"]["column"]["f1"] == 1.0
    assert abs(m["sla"]["baseline"]["column"]["precision"] - 0.5) < 1e-9
    assert m["token_tep"]["token"]["baseline"]["t_mean"] == 130
    assert m["token_tep"]["token"]["graphrag"]["t_mean"] == 80
    # TEP tidak lagi dihitung di sini: B = DAIL-SQL, lihat eval_tep.ipynb dan tests/test_tep_vs_dail.py (poin 45)
    assert set(m["token_tep"]) == {"token"}
    # Grup yang semua variasinya salah dibuang (filter wajib guide 1.6): hanya dev_0001 terhitung.
    assert m["qvt"]["graphrag"] == {"status": "ok", "qvt": 0.5, "queries_included": 1, "queries_total": 2}


def test_summary_table_has_all_six_metrics_in_one_table():
    with tempfile.TemporaryDirectory() as d:
        table = rt.metrics_summary_table(build_metrics_results(BASELINE, GRAPHRAG, 3.0, qvt_dir=_qvt_dir(Path(d))))
    rows = table.set_index("Metric")
    for metric in ("SLA column F1", "ESM", "EX", "CM SELECT", "CM WHERE", "Mean token consumption (T)", "QVT"):
        assert metric in rows.index, metric
    assert "CM HAVING" not in rows.index  # klausa tanpa nilai tidak ditampilkan
    assert abs(rows.loc["EX", "Difference (2-stage − 1-stage)"] - 50.0) < 1e-9
    assert rows.loc["Mean token consumption (T)", "Difference (2-stage − 1-stage)"] == -50
    assert not any("TEP" in str(i) for i in rows.index)
    trial = rt.metrics_summary_table(build_metrics_results(BASELINE, GRAPHRAG, 3.0)).set_index("Metric")
    assert "run penuh" in trial.loc["QVT", "Note"]


def test_qvt_not_available():
    trial = build_metrics_results(BASELINE, GRAPHRAG, 3.0)
    assert trial["metrics"]["qvt"]["baseline"]["status"] == "not_available"
    with tempfile.TemporaryDirectory() as d:
        stale = build_metrics_results(BASELINE, GRAPHRAG, 3.0, qvt_dir=_qvt_dir(Path(d)), qvt_conditions=[])
    assert stale["metrics"]["qvt"]["graphrag"]["status"] == "not_available"


def _write_run(root: Path, model: str, sample_ratio=1.0, k=3, with_tep=True, variants=None) -> None:
    slug = model.split("/")[-1]
    tables = root / slug / "tables"
    logs = root / slug / "raw_logs"
    logs.mkdir(parents=True)
    g = GRAPHRAG if with_tep else BASELINE
    meta = {"llm_model": model, "sample_ratio": sample_ratio, "is_full_run": sample_ratio >= 1.0, "commit": "abc",
            "seed": 42, "few_shot_k": k, "few_shot_selection": "skeleton", "table_threshold": 0.6, "column_threshold": 0.7, **(variants or {})}
    save_metrics_results(build_metrics_results(BASELINE, g, 3.0, meta=meta), tables)
    (logs / "baseline_log.json").write_text(json.dumps(BASELINE), encoding="utf-8")
    (logs / "graphrag_log.json").write_text(json.dumps(g), encoding="utf-8")


def test_excel_has_metric_sheets_in_order():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _write_run(root, "Qwen/Qwen2.5-Coder-7B-Instruct")
        run = root / "Qwen2.5-Coder-7B-Instruct"
        out = build_workbook(run / "raw_logs", run / "tables", run / "tables" / "hasil.xlsx")
        wb = load_workbook(out)
        names = wb.sheetnames
        groups = [n for n in names if not re.search(r" \d+$", n)]     # "M1 SLA 2" = tabel ke-2 grup M1 SLA
        assert groups[:7] == ["Summary", "M1 SLA", "M2 ESM", "M3 EX", "M4 CM", "M5 Token", "M6 QVT"]   # tanpa Info
        assert "M1 SLA 2" in names                                        # satu sheet = satu tabel (poin 52)
        assert all(len(wb[n].tables) <= 1 for n in names)
        assert all(any(t.ref.startswith("A1:") for t in wb[n].tables.values()) for n in names if wb[n].tables)
        assert names.index("M6 QVT") < names.index("Dimensions") < names.index("Overall")
        # TEP 2-Stage vs 1-Stage tidak ada lagi di Excel eval_pipeline (poin 45)
        assert not any(str(c.value).startswith("TEP") for n in names for row in wb[n].iter_rows() for c in row)
        wb.close()


def _with_latency(entries, scale):
    return [{**e, "latency": timing.finish_query({
        "retrieval_search": 0.1 * scale, "build_ddl": 0.1 * scale, "few_shot": 0.1, "build_prompt": 0.1,
        "prompt_tokenize": 0.1, "llm_generate": 1.0 * (i + 1), "sql_clean": 0.1, "count_t_in": 9.0, "evaluation": 9.0})}
        for i, e in enumerate(entries)]


def test_timing_only_records_inside_collect():
    with timing.step("outside"):
        pass
    with timing.collect() as steps, timing.step("inside"):
        pass
    assert list(steps) == ["inside"] and steps["inside"] >= 0
    with timing.collect() as nested:
        with timing.step("a"), timing.step("b"):
            pass
    assert set(nested) == {"a", "b"}
    assert timing.finish_query(None) is None
    done = _with_latency(BASELINE, 1)[0]["latency"]
    assert abs(done["retrieval_total"] - 0.2) < 1e-9
    assert abs(done["end_to_end"] - 1.6) < 1e-9   # tanpa count_t_in dan evaluation


def test_latency_tables_skip_first_and_failed_question():
    logs = _with_latency(BASELINE + BASELINE, 1)
    logs[3] = {**logs[3], "latency": None}
    run = {"steps": {"load_llm": 1.5}, "elapsed_s": 9.0, "gpu": "1 x T4", "peak_vram_gb": 2.0}
    tables = rt.latency_tables(logs, _with_latency(GRAPHRAG + GRAPHRAG, 2), run)
    assert len(tables) == 4
    by_step = tables[1]
    row = by_step[(by_step["Variant"] == "1-stage") & (by_step["Step"] == "LLM generation")].iloc[0]
    assert row["Queries"] == 2 and row["Mean (s)"] == 2.5   # pertanyaan ke-1 dan ke-4 tidak dihitung
    assert rt.latency_tables(BASELINE, GRAPHRAG) == []      # raw_logs lama tetap terbaca
    assert rt.latency_per_query(BASELINE, GRAPHRAG) is None
    assert len(rt.latency_per_query(logs, logs)) == 6


def test_latency_reaches_both_workbooks():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _write_run(root, "Qwen/Qwen2.5-Coder-7B-Instruct")
        run = root / "Qwen2.5-Coder-7B-Instruct"
        (run / "raw_logs" / "baseline_log.json").write_text(json.dumps(_with_latency(BASELINE, 1)), encoding="utf-8")
        (run / "raw_logs" / "graphrag_log.json").write_text(json.dumps(_with_latency(GRAPHRAG, 2)), encoding="utf-8")
        (run / "tables" / timing.RUN_FILENAME).write_text(json.dumps({"steps": {"load_llm": 1.5}, "gpu": "1 x T4"}), encoding="utf-8")
        out = build_workbook(run / "raw_logs", run / "tables", run / "tables" / "hasil.xlsx", skip_missing=True)
        wb = load_workbook(out)
        assert {"Latency", "Latency Per Query"} <= set(wb.sheetnames)
        wb.close()
        runs = cm.load_runs(root)
        _, xlsx = cm.write_outputs(runs, cm.find_warnings(runs), root / "combined", root / "none")
        wb = load_workbook(xlsx)
        assert "Latency" in wb.sheetnames
        wb.close()


def test_combine_three_models():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "runs"
        for size in ("14B", "3B", "7B"):
            _write_run(root, f"Qwen/Qwen2.5-Coder-{size}-Instruct")
        runs = cm.load_runs(root)
        assert list(runs) == [f"Qwen2.5-Coder-{s}-Instruct" for s in ("3B", "7B", "14B")]
        warnings = cm.find_warnings(runs)
        assert all("dimensions_results.json" in w for w in warnings), warnings
        table = cm.summary_table(runs)
        assert len(table) == 6
        assert not any("TEP" in c for c in table.columns)
        json_path, xlsx_path = cm.write_outputs(runs, warnings, Path(d) / "out", Path(d) / "none")
        assert set(json.loads(json_path.read_text(encoding="utf-8"))["models"]) == set(runs)
        wb = load_workbook(xlsx_path)
        groups = [n for n in wb.sheetnames if not re.search(r" \d+$", n)]
        assert groups[:5] == ["Warnings", "Runs", "Summary", "All Metrics", "M1 SLA"]
        assert "Token Reduction" in wb.sheetnames
        wb.close()


def test_combine_flags_incomparable_and_duplicate_runs():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _write_run(root, "Qwen/Qwen2.5-Coder-3B-Instruct", sample_ratio=0.05)
        _write_run(root, "Qwen/Qwen2.5-Coder-14B-Instruct", k=5)
        warnings = cm.find_warnings(cm.load_runs(root), ["Qwen/Qwen2.5-Coder-7B-Instruct"])
        text = "\n".join(warnings)
        assert "7B" in text and "run percobaan" in text and "few_shot_k" in text and "sample_ratio" in text

        # Saklar varian yang berbeda antar model harus diperingatkan (poin 39)
        other = Path(d) / "variants"
        _write_run(other, "Qwen/Qwen2.5-Coder-3B-Instruct", variants={"use_value_linking": True})
        _write_run(other, "Qwen/Qwen2.5-Coder-7B-Instruct", variants={"use_value_linking": False})
        assert any("use_value_linking" in w for w in cm.find_warnings(cm.load_runs(other)))

        _write_run(root / "copy", "Qwen/Qwen2.5-Coder-3B-Instruct")
        try:
            cm.load_runs(root)
        except ValueError as exc:
            assert "dua kali" in str(exc)
        else:
            raise AssertionError("model duplikat harus ditolak")


def test_metadata_records_1stage_table_threshold():
    from types import SimpleNamespace
    from src.experiments.metrics_summary import run_metadata
    cfg = SimpleNamespace(llm_model="Qwen/Qwen2.5-Coder-7B-Instruct", seed=42, few_shot_k=0, few_shot_selection="skeleton",
                          table_similarity_threshold=0.6, semantic_similarity_threshold=0.7)
    # Tanpa BASELINE_TABLE_THRESHOLD: 1-Stage memakai threshold tabel yang sama dengan 2-Stage
    assert run_metadata(cfg, 1.0)["baseline_table_threshold"] == 0.6
    # eval_pipeline.ipynb mengisi baseline_table_similarity_threshold (BASELINE_TABLE_THRESHOLD)
    cfg.baseline_table_similarity_threshold = 0.65
    meta = run_metadata(cfg, 1.0)
    assert meta["table_threshold"] == 0.6 and meta["baseline_table_threshold"] == 0.65

    # Threshold 1-Stage yang berbeda antar model harus diperingatkan
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _write_run(root, "Qwen/Qwen2.5-Coder-3B-Instruct", variants={"baseline_table_threshold": 0.65})
        _write_run(root, "Qwen/Qwen2.5-Coder-7B-Instruct", variants={"baseline_table_threshold": 0.60})
        assert any("baseline_table_threshold" in w for w in cm.find_warnings(cm.load_runs(root)))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"OK {name}")
