# CLAUDE.md — GraphRAG Text-to-SQL Pipeline

Skripsi: **Graph-Based Retrieval-Augmented Generation untuk Text-to-SQL**
Dataset: Spider benchmark
Environment: Kaggle Notebook (GPU T4, memory terbatas)

---


## Konteks Penelitian

Penelitian ini menganalisis trade-off antara performa SQL generation dan efisiensi token consumption. Metode peneliti punya dua varian:

- **GraphRAG 1-Stage** (`baseline` di kode) — table-level retrieval + table path tracing: pilih tabel, kirim semua kolom dari tabel terpilih ke LLM
- **GraphRAG 2-Stage** (`graphrag` di kode) — two-stage column-level retrieval + graph traversal: kirim hanya kolom yang relevan

**Baseline skripsi adalah DAIL-SQL (state of the art)** (poin 38). Di branch `feat/dail-sql` DAIL-SQL dijalankan apa adanya (kode asli di `external/dail_sql/`, tidak diubah), hanya LLM diganti Qwen, dan dievaluasi dengan fungsi yang sama dengan `eval_pipeline.ipynb` lewat `notebooks/experiments/dail/eval_dail.ipynb` (poin 43). TEP 1-Stage dan 2-Stage dihitung dengan DAIL-SQL sebagai B di `notebooks/analysis/eval_tep.ipynb` (poin 45). Penggabungan tiga kondisi untuk Dimensi 2-6 dan satu Excel belum (open item F). `baseline` di kode, nama file, dan kunci data adalah nama lama untuk GraphRAG 1-Stage, BUKAN baseline skripsi. Di dokumen lama, "Baseline" juga berarti GraphRAG 1-Stage dan "GraphRAG" berarti GraphRAG 2-Stage.

Token efficiency GraphRAG 2-Stage berasal dari selektivitas retrieval — bukan dari seluruh database, hanya k tabel → k kolom → kolom hasil traversal yang masuk ke prompt.

---

## Struktur File

```
thesis-2803/
├── tests/                   — test_few_shot_selection.py (butuh data/spider_data/), test_token_reduction.py, test_sampling.py, test_trial_tracing.py, test_trial_steps.py, test_metrics_summary.py, test_tep_vs_dail.py, dan test_cm_from_f1.py (sintetis, tanpa data Spider/GPU)
├── src/
│   ├── core/
│   │   ├── config.py       — semua hyperparameter dan path (sumber kebenaran tunggal)
│   │   └── schema.py       — parsing tables.json Spider → DataFrame → NetworkX graph (column-level)
│   ├── retrieval/
│   │   ├── retrieval.py    — GraphRAG: two-stage semantic linking, graph traversal, context builder
│   │   ├── baseline.py     — Baseline: table-level graph, table-level semantic linking, context builder
│   │   ├── value_linking.py — GraphRAG: exact-match value linking (nilai sel DB → kolom anchor), indeks per DB di-cache
│   │   └── dail.py         — baseline DAIL-SQL: bungkus kode DAIL asli (external/dail_sql/), `run_single_dail()` pass 1 → skeleton → pass 2 per pertanyaan, LLM = Qwen (poin 43)
│   ├── skeleton/
│   │   ├── masking.py      — de-semanticization (Guo et al., 2023, disederhanakan): pertanyaan → skeleton [MASK] untuk seleksi few-shot; dijalankan lokal (spaCy), tulis data/skeletons/{train,dev}.json (poin 29)
│   │   ├── compare_retrieval.py — cek tanpa LLM: contoh by skeleton vs by pertanyaan mentah, kemiripan struktur SQL ke gold (Kaggle, hasil di outputs/tables/skeleton_retrieval_check.json)
│   │   └── compare_ab.py   — A/B `few_shot_selection` dari dua run ablation.py: EX/ESM berpasangan (McNemar) + leak rate
│   ├── generation/
│   │   ├── generation.py   — prompt builder, SQL cleaner, model loading (4-bit quantized), greedy decode
│   │   └── few_shot.py     — few-shot index: pre-compute training set embeddings, dynamic retrieval
│   ├── experiments/
│   │   ├── pipeline.py     — orchestration utama, CLI entry point, Spider evaluation; `--baseline` juga memicu QVT + 6 dimensi lewat `run_dimension_analysis()`
│   │   ├── sweep.py        — ablation TAHAP 1: top-k persentase (GraphRAG tabel×kolom, Baseline tabel) dari `top_k_frame`, tanpa LLM, diranking SLA resmi (`sla.py`)
│   │   ├── trial_ex.py     — EX per konfigurasi untuk trial threshold: tiap prompt unik digenerate sekali, cache JSONL (poin 35)
│   │   ├── ablation.py     — ablation TAHAP 2: few-shot k dari `few_shot_frame` × {baseline, graphrag}, EX/ESM in-process per k (tidak memilih k)
│   │   ├── result_tables.py — tabel hasil sebagai DataFrame berformat (perbandingan utama, per difficulty, SLA, diagnostik SQL, per query, D1-D6, ablation/model/trial, output Spider resmi); dipakai `eval_pipeline.ipynb` (`show()`) DAN `export_excel.py`, jadi angka keduanya identik. Hanya angka faktual: field interpretasi di dimensions_results.json tidak dibaca
│   │   ├── export_excel.py — rangkum hasil run (raw_logs, confound_diagnostics.json, spider_official_eval.csv, dimensions_results.json, ablation/model/trial CSV) jadi satu workbook Excel `outputs/tables/hasil_skripsi.xlsx`; tiap tabel = Excel Table (filter), format %/pp/token, header dibekukan, sheet yang sumbernya belum ada diberi catatan
. Sheet trial `Trial Preprocessing` dan `Trial Thresholds` dari `trial_preprocessing.ipynb` dan `trial_thresholds.ipynb` (poin 35, 42); label pipeline `1-stage`/`2-stage`, tanpa sheet `Info`, judul, atau catatan sheet (poin 41)
│   │   ├── insight_html.py — notebook `insight_and_analysis.ipynb` yang sudah dijalankan (sejak 2026-12-08; Bagian B dan Bagian C ikut, `--notebook` untuk file lain) → `reports/hasil_eksperimen.html` (tabel, grafik, insight, jawaban D1-D7, gaya sama dengan `reports/metodologi_graphrag.html`); tidak menghitung angka apa pun, jalankan ulang setelah notebook di-rerun (`--banner` untuk catatan di atas halaman)
│   │   ├── metrics_summary.py — rangkum metrik satu model dari raw_logs jadi `metrics_results.json` (poin 36); TEP tidak lagi di sini (poin 45)
│   │   ├── tep_steps.py    — langkah `eval_tep.ipynb`: cari hasil 1-Stage/2-Stage/DAIL per model, satu run per model x kondisi x k few-shot (k dari metadata zip atau akhiran nama Excel `_K<k>`), cek kesebandingan (model, pertanyaan), TEP dengan B = DAIL-SQL untuk tiap pasangan k di `COMPARISONS` lewat `metrics_summary._tep()` (poin 45, 48)
│   │   ├── notebook_steps.py — langkah-langkah `eval_pipeline.ipynb` (persiapan, contoh satu pertanyaan, loop utama, evaluator resmi, simpan), diberi komentar per baris supaya sel notebook cukup satu atau dua baris (poin 36)
│   │   ├── dail_steps.py   — langkah-langkah `eval_dail.ipynb` (baseline DAIL-SQL): memakai ulang notebook_steps.py, metrics_summary.py, result_tables.py, timing.py; hasil ke file `dail_*` terpisah, TEP dengan DAIL sebagai B kalau raw_logs 1-Stage/2-Stage sebanding (poin 43)
│   │   ├── dail_preprocess.py — preprocessing DAIL (schema linking CoreNLP, kelas DAIL asli; GloVe tidak dipakai) → data/dail/, dijalankan otomatis oleh `dail_steps.load_dail()` kalau belum ada (poin 43, 44)
│   │   ├── combine_models.py — gabungkan hasil beberapa model jadi `outputs/tables/hasil_gabungan.{json,xlsx}`, dengan peringatan kalau hasil tidak sebanding (poin 36)
│   │   ├── build_qvt_variations.py — bangun data/qvt_variations/*.json dari paraphrase alami dev.json + raw_logs (lihat IMPLEMENTATION_DECISIONS.md poin 21)
│   │   └── run_all_dimensions.py — entry point evaluasi: baca raw_logs, jalankan 6 dimensi analisis
│   ├── utils/               — timing.py (latensi per tahap, hanya mencatat waktu, poin 37); helper evaluasi: schema_utils.py (load/validasi db_schema), sql_execution.py (eksekusi SQLite aman), prompt_stats.py (kolom & token schema per prompt, sama untuk kedua pipeline, poin 33), sampling.py (sampel stratified per difficulty, satu-satunya sampler dev set, poin 34)
│   ├── metrics/             — metrik skripsi level query: sla.py, esm_ex_cm.py, token_consumption.py, tep.py, qvt.py, token_reduction.py (reduksi kolom/token GraphRAG vs Baseline berpasangan, poin 33), cm_from_f1.py (KODE CUSTOM: F1 Component Matching klausa FROM dengan aturan acc/rec/F1 evaluator resmi Spider, yang tidak punya F1 FROM; dipakai D4 `insight_and_analysis.ipynb`, 2026-12-12)
│   └── dimensions/          — 6 dimensi analisis (agregasi + interpretasi dari metrics/): dim1_efficiency.py … dim6_ablation.py
├── external/
│   ├── spider_eval/        — official SPIDER evaluation.py + process_sql.py (di-wget manual, dipakai juga oleh src/metrics/)
│   └── dail_sql/           — kode DAIL-SQL asli (github.com/beachwang/DAIL-SQL commit 2061f68, tanpa .git/img/results), JANGAN diedit; dibungkus src/retrieval/dail.py (poin 43)
├── data/
│   ├── raw_logs/            — INPUT dimensi analisis: baseline_log.json, graphrag_log.json (skema di context/EVALUATION_ANALYSIS_GUIDE.md Bagian 2) — diproduksi oleh `pipeline.py`'s `run_comparison()` (via `--baseline`), BELUM oleh `ablation.py`, lihat TBD di bawah
│   ├── db_schema/           — schema per db_id untuk validasi SLA
│   ├── skeletons/           — train.json, dev.json: {db_id, question, skeleton, query}, output `src/skeleton/masking.py`
│   ├── dail/                — hasil preprocessing DAIL (`dail_preprocess.py`): train_spider_and_others.json + enc/{test,train}_schema-linking.jsonl; di Kaggle dibuat otomatis per sesi, atau Kaggle Dataset (`DAIL_DATA_DIR`)
│   └── qvt_variations/      — dataset paraphrase NL question untuk metrik QVT (Dimensi 4), dibangun otomatis oleh `build_qvt_variations.py` dari paraphrase alami di `data/spider_data/dev.json` (bukan digenerate manual — lihat IMPLEMENTATION_DECISIONS.md poin 21)
├── context/
│   ├── EVALUATION_ANALYSIS_GUIDE.md — source of truth formula & alur berpikir untuk src/metrics/ dan src/dimensions/ (JANGAN ubah formula/threshold di situ tanpa konfirmasi peneliti)
│   ├── IMPLEMENTATION_DECISIONS.md — catatan SEMUA keputusan peneliti saat implementasi (konflik guide vs kode/tooling resmi SPIDER, dan alasannya) — baca ini sebelum mengubah perilaku src/metrics/ yang terasa "aneh"
│   ├── METRICS_EXPLAINED.md — companion EVALUATION_ANALYSIS_GUIDE.md dalam bahasa non-formula: apa arti tiap angka METRIK, bukan cuma formulanya (SLA, Token Consumption, TEP, QVT sejauh ini — ESM/EX/CM ditambah seiring progres)
│   ├── DIMENSIONS_EXPLAINED.md — satu level di atas METRICS_EXPLAINED.md: apa yang disimpulkan satu DIMENSI (kombinasi beberapa metrik) yang tidak kelihatan dari satu metrik saja (Dimensi 1 sejauh ini — sisanya ditambah seiring progres)
│   ├── DAIL_SQL_EXPLAINED.md — arsitektur DAIL-SQL asli, apa yang diubah supaya apple-to-apple, dan isi tiap file DAIL (poin 43)
│   ├── TRIAL_COLUMNS_EXPLAINED.md — arti tiap kolom sheet `Trial Preprocessing` dan `Trial Thresholds` di Excel (bahasa Inggris, poin 35)
│   └── RESEARCHER_TODO.md — checklist hal yang jadi tanggung jawab PENELITI (bukan Claude Code): data yang harus disiapkan/dikumpulkan manual, eksperimen yang harus dijalankan (butuh GPU/Kaggle), keputusan yang perlu didiskusikan dulu. **Baca file ini setiap kali peneliti bertanya "hal apa yang belum kita siapkan?"** atau pertanyaan sejenis soal kesiapan/prasyarat
├── notebooks/               — dikelompokkan: experiments/{trial, graphrag, dail, legacy} dan analysis/. Hasil run per metode di <metode>/k0/ dan <metode>/k9/, nama `eval-pipeline-<model>-k<k>.ipynb` / `eval-dail-<model>-k<k>.ipynb`; template tanpa output di <metode>/ langsung. Sel setup tiap notebook naik ke root repo dari kedalaman folder mana pun
│   ├── experiments/trial/trial_preprocessing.ipynb — trial preprocessing: SEMUA kombinasi 5 langkah schema linking 2-Stage di satu (T, K), error analysis, oracle traversal (poin 42). Tidak memilih apa pun
│   ├── experiments/trial/trial_thresholds.ipynb — trial threshold: grid T x K 2-Stage dengan saklar preprocessing on/off + 1-Stage (nama tabel saja) di tiap T, EX zero-shot, `BEST_T`/`BEST_K` dipilih peneliti (poin 42). Kode bersama: `src/experiments/trial_steps.py`
│   ├── experiments/trial/ablation_fewshot.ipynb — ablation TAHAP 2 siap-upload Kaggle: setup, uji cepat (5%), `ablation.py` per pipeline (graphrag + baseline), ringkasan EX per k (tanpa memilih k), satu Excel `ablation_results_<seleksi>.xlsx` + zip. Threshold tabel/kolom diisi di sel konfigurasi (hasil trial SLA)
│   ├── analysis/eval_tep.ipynb — TEP 1-Stage dan 2-Stage dengan DAIL-SQL sebagai B, per model (3B/7B/14B) dan per pasangan k few-shot (`COMPARISONS`: GraphRAG K0 vs DAIL K9, K0 vs K0, K9 vs K9, poin 48), dari hasil yang disimpan (Excel di `outputs/tables/result_ourmethod/k<k>/` dan `outputs/tables/result_dail/k<k>/`, atau zip diekstrak ke `outputs/models/`); tanpa GPU. Logika di `src/experiments/tep_steps.py`, hasil `outputs/tables/hasil_tep.{json,xlsx}` (poin 45)
│   ├── analysis/insight_and_analysis.ipynb — versi ramping `rangkuman_insight.ipynb` (2026-12-07): D1-D7 dibaca lewat tiga perspektif pasangan k (k=0 vs k=9 konfigurasi terbaik, k=0 vs k=0 efek schema, k=9 vs k=9 efek contoh few-shot), insight format Temuan + Indikasi, analisis di luar perspektif di Bagian C. `rangkuman_insight.ipynb` tidak diubah (referensi lama); `insight_html.py` membaca notebook ini sejak 2026-12-08. Sel "Gambar 4.x Bab 4" (di D1.1, D2.1, D7.2; 2026-12-13) menyimpan Gambar 4.1-4.3 Bab 4 ke `reports/gambar_bab4/` dari tabel yang sama di notebook
│   ├── analysis/laporan_bab_4.ipynb — tabel dan gambar yang ditempel ke Bab 4 (2026-12-15), urut naskah Bab 4 peneliti sejak 2026-12-19 (`reports/Bab4_Hasil_dan_Pembahasan.docx`, ditulis dan diubah peneliti sendiri; draft markdown lama sudah dihapus): 4.1-4.8, Tabel 4.1-4.16, Gambar 4.1-4.3 ke `reports/gambar_bab4/`, plus bagian Lampiran A-J. Tabel tampil sebagai DataFrame biasa (titik desimal, dibulatkan); koma desimal dipasang saat ditempel ke Word. Cara hitung disalin dari `insight_and_analysis.ipynb` (sumber sama, tanpa metrik baru); FROM butuh nltk `punkt_tab`
│   ├── experiments/dail/eval_dail.ipynb — notebook baseline DAIL-SQL: arsitektur DAIL asli, LLM = Qwen sesuai `MODEL`, evaluasi (6 metrik, latensi, evaluator resmi, Excel `tables/dail/hasil_dail.xlsx`) sama dengan eval_pipeline (poin 43). Jalankan dengan `MODEL`/`SAMPLE_RATIO` yang sama dengan eval_pipeline supaya berpasangan
│   └── experiments/graphrag/eval_pipeline.ipynb — notebook 1-Stage (`baseline`) vs 2-Stage (`graphrag`): pilih `MODEL`, jalankan kedua varian, tampilkan metrik (TEP tidak: ada di `eval_tep.ipynb`, poin 45) dalam satu tabel beserta rinciannya, lalu 6 dimensi, baru simpan JSON/Excel/zip per model di sel terakhir (poin 36). Sel kode pendek dan diberi komentar per baris; logikanya di `src/experiments/notebook_steps.py`. Satu-satunya salinan (duplikat di root dihapus 2026-09-26). Sel setup pertama otomatis `chdir` ke root repo kalau dijalankan dari `notebooks/` (atau `git clone` di Kaggle), jadi aman dari lokasi mana pun
├── outputs/
│   ├── plots/               — EDA plot PNGs
│   ├── predictions/         — predictions.txt, baseline_predictions.txt, ablation_*_predictions_k*.txt, ablation_*_prompts_k*.jsonl
│   ├── logs/                — baseline_log.txt
│   └── tables/              — sweep_results.csv, ablation_results.csv, baseline_results.csv, comparison_report.txt
├── requirements.txt          — dependency untuk src/metrics/ & src/dimensions/ (jalan lokal, bukan Kaggle — lihat komentar di file)
└── CLAUDE.md                — file ini (tetap di root)
```

Semua modul di `src/` dipanggil sebagai `src.<paket>.<modul>` (mis. `from src.core.config import PipelineConfig`). Entry point CLI (`pipeline.py`, `sweep.py`, `ablation.py`, `baseline.py`, `run_all_dimensions.py`) masih bisa dijalankan langsung dengan `python src/experiments/pipeline.py` dkk — setiap entry point punya bootstrap `sys.path.insert(...)` di baris import supaya import `src.*`-nya tetap resolve meski dijalankan sebagai script, bukan module.

**Status `src/utils/`, `src/metrics/`, `src/dimensions/`:** hasil merge dari `evaluation_pipeline/`, sebuah folder template yang tadinya dibuat Claude tanpa melihat codebase ini (dari sesi brainstorming metrik/dimensi terpisah). Formula dan alur sudah final dari proposal (lihat `context/EVALUATION_ANALYSIS_GUIDE.md`).
- **`src/metrics/` — SEMUA sudah diimplementasi penuh** (bukan lagi stub): `sla.py`, `esm_ex_cm.py`, `token_consumption.py`, `tep.py`, `qvt.py`. `src/utils/` juga penuh: `schema_utils.py`, `sql_normalize.py` (fix parser JOIN-keyword, lihat `IMPLEMENTATION_DECISIONS.md` poin 11), `raw_logs.py` (helper grouping per difficulty, dipakai lintas `src/dimensions/`).
- **`src/dimensions/` — KEENAM dimensi sudah diimplementasi** (tidak ada stub tersisa): Dimensi 1 (Efisiensi), 2 (Struktur SQL), 3 (Komponen SQL), 4 (Robustness/QVT), 5 (Bottleneck), 6 (Ablation Few-Shot, interpretasi saja — belum ada data nyata dari `ablation.py`). Dimensi 4 diimplementasi 2026-09-14 (lihat `IMPLEMENTATION_DECISIONS.md` poin 23) — `run_dimension_4()` menerima raw_logs opsional untuk silang-ESM langkah 6, karena data QVT sengaja cuma membawa EX (poin 10). - **`run_all_dimensions.py` — SUDAH terisi** (2026-09-17, lihat `IMPLEMENTATION_DECISIONS.md` poin 24), bukan skeleton lagi. Merangkai raw_logs → 6 dimensi jadi satu run, tulis `outputs/tables/dimensions_results.json` + `dimensions_report.txt`. Perilaku penting: setiap dimensi yang prasyarat datanya belum ada di-**skip dengan alasan + perintah remedy**, bukan crash (exit code 1 HANYA untuk bug tak terduga, bukan untuk "data belum ada") — jadi file ini aman dijalankan kapan saja sebagai checklist kesiapan. Dimensi 5 di-gate oleh hasil Dimensi 2 sesuai guide (`--always-dim5` untuk menimpa); Dimensi 6 butuh `--ex-per-k` manual (lihat open item D); Dimensi 1 di-import lazy dan ter-skip lokal karena `config.py` butuh `torch` (lihat open item C).
- ✅ **Sudah divalidasi terhadap Spider dev set ASLI** (2026-08-26, bukan cuma sanity test SQLite sintetis lagi) — 1034 query dev set real (`data/spider_data/`, di luar git, lihat `.gitignore`), round-trip test lewat `esm_ex_cm.py`/`sla.py`: 0 exception, 0 kegagalan ESM. Satu limitation data upstream ditemukan (1 baris rusak encoding di `wta_1.sqlite`, pengaruh 0.19% dev set) dan didokumentasikan, bukan diperbaiki (lihat `IMPLEMENTATION_DECISIONS.md` poin 16 untuk alasan lengkap). `run_comparison()` di `pipeline.py` yang menulis `data/raw_logs/*.json` dari pipeline GraphRAG/Baseline sungguhan masih belum pernah dijalankan (butuh GPU/Kaggle, lihat `RESEARCHER_TODO.md`) — yang sudah divalidasi adalah lapisan metrics (`src/metrics/`), bukan pipeline retrieval+generation penuh.
- **Semua keputusan implementasi** (konflik guide vs kode yang sudah ada, konflik guide vs keterbatasan tooling resmi SPIDER, dan open items yang belum diputuskan) ada di **`context/IMPLEMENTATION_DECISIONS.md`** — 40 keputusan tercatat sejauh ini, termasuk formula Token Consumption, EX order-sensitivity, label difficulty, casing CM clause, keterbatasan `union_all`, fix parser JOIN-keyword, hasil validasi dev set asli, bug fix `_set_op_clause_match()` (UNION/INTERSECT/EXCEPT salah skor akibat mutasi in-place), definisi Baseline final (poin 18), proxy schema-linking vs SLA (poin 19), confound diagnostics read-only (poin 20), QVT variations dari paraphrase alami dev.json (poin 21), penghapusan `few_shot_same_db_first` (poin 22), kontrak silang QVT×ESM di Dimensi 4 (poin 23), orkestrasi 6 dimensi (poin 24), penghapusan `prune_path_nodes()` (poin 25), integrasi pipeline → dimensi (poin 26), seleksi kolom GraphRAG global + threshold + traversal by node ID (poin 27), dan ablation 3 tahap: top-k persentase by SLA, few-shot k sama untuk Baseline & GraphRAG by EX, perbandingan model (poin 28), de-semanticization pertanyaan untuk seleksi few-shot — tahap masking saja (poin 29), preprocessing GraphRAG tetap (poin 30), bug fix DDL Baseline (poin 31), seleksi tabel Baseline = Stage 1 GraphRAG (poin 32), dan hasil bimbingan 2026-11-02 (poin 33): threshold dipilih manual oleh peneliti, skeleton langsung tanpa A/B, model 3B/7B/14B terakhir, definisi apple-to-apple reduksi kolom/token (`src/utils/prompt_stats.py`, `src/metrics/token_reduction.py`). Poin 34: ablation di dev set (few-shot dari train), sampel 20% **stratified per difficulty** lewat satu sampler `src/utils/sampling.py` untuk semua script/notebook. Poin 35: trial threshold melacak EX zero-shot, persentase tabel/kolom per DB, dan reduksi terhadap DDL penuh. Alur tiga model 1-Stage/2-Stage (poin 36), latensi per tahap sebagai lampiran Excel (poin 37), kedua pipeline adalah metode peneliti dan baseline skripsi = DAIL-SQL (poin 38), Stage 1 1-Stage disamakan dengan 2-Stage (poin 39), dan penggabungan branch dengan `main` (poin 40). Open items yang masih terbuka: B (metrics jalan di mana), C (`config.py` mengikat lapisan dimensi ke torch), F (baseline DAIL-SQL). E selesai di poin 34. D (EX per k Dimensi 6) selesai di poin 28.

---

## Arsitektur Pipeline (GraphRAG 2-Stage, `graphrag` di kode)

```
Pertanyaan user (bahasa alami)
        │
        ▼
[1] Two-Stage Semantic Retrieval  ← BGE-M3 embeddings, n-gram matching
        │  Stage 1: top-k table selection (cosine similarity)
        │  Stage 2: top-k column selection dari tabel kandidat
        ▼
[2] Graph Traversal               ← NetworkX shortest-path pada schema graph
        │  Input: kolom hasil retrieval sebagai anchor nodes
        │  Output: jalur konektivitas antar tabel (untuk JOIN)
        ▼
[3] Schema Context Builder        ← CREATE TABLE DDL dengan FK annotations
        ▼
[4] Few-Shot Retrieval            ← cosine similarity terhadap training set embeddings
        ▼
[5] Prompt Builder                ← Hybrid: ASP + CRP + TRP + ODP
        │  ### Task
        │  ### Database Schema   (DDL hasil retrieval)
        │  ### Examples          (few-shot, jika k > 0)
        │  ### Question
        │  ### Instructions
        │  ### Answer\n```sql
        ▼
[6] LLM Inference                 ← Qwen2.5-Coder-7B-Instruct, 4-bit NF4 quantized
        ▼
[7] SQL Cleaner                   ← strip markdown, fix dialect quirks, normalize aliases
        ▼
predictions.txt → Spider Official Eval (EM + EX)
```

---

## Arsitektur Pipeline (GraphRAG 1-Stage, `baseline` di kode)

```
Pertanyaan user
        │
        ▼
[1] Table-Level Semantic Linking  ← n-gram vs table embeddings (sama dengan Stage 1 GraphRAG)
        │  (n-gram + threshold tabel, SAMA dengan Stage 1 GraphRAG; tanpa tahap kolom; poin 32)
        │  Embed: nama TABEL saja (nama natural Spider), persis sama dengan Stage 1 GraphRAG 2-Stage (poin 39).
        │  Varian "1-Stage+": `baseline_embed_columns=True` -> "table <name> columns <col1> <col2> ..."
        ▼
[2] Table Path Tracing            ← shortest path antar tabel via FK edges
        ▼
[3] Schema Context Builder        ← CREATE TABLE DDL, semua kolom dari tabel terpilih
        │  (TIDAK ada pruning — seluruh kolom tabel ikut masuk)
        ▼
[4] Few-Shot Retrieval            ← SAMA dengan GraphRAG: index sama, k sama (cfg.few_shot_k)
        ▼
[5] Prompt Builder + LLM + SQL Cleaner  (sama dengan GraphRAG)
        ▼
baseline_predictions.txt → Spider Official Eval
```

---

## Schema Graph

Dibangun dari `tables.json` Spider via `schema.py`:

- **Node** = satu kolom, identifier unik: `{database}.{table}.{column}`
- **Node attributes**: database, table, column, column_type, is_pk
- **Edge type 1** `belongs_to_pk` — kolom non-PK → PK tabel yang sama
- **Edge type 2** `foreign_key` — kolom FK → kolom PK di tabel lain
- Total (`tables.json`, 166 DB): 4.503 nodes, 3.847 edges (3.055 `belongs_to_pk`, 792 `foreign_key`); dev 20 DB: 441 nodes, 379 edges. Dihitung di `notebooks/analysis/exploratory_data_analysis.ipynb` bagian 3 (angka lama 8.747/2.854 tidak bisa direproduksi)

Graph baseline (`baseline.py`) berbeda — node-nya per tabel, bukan per kolom.

---

## Model

| Komponen | Model | Keterangan |
|---|---|---|
| Embedding | `BAAI/bge-m3` | Dipakai untuk schema linking DAN few-shot retrieval |
| LLM | `Qwen/Qwen2.5-Coder-7B-Instruct` | 4-bit NF4 quantized via BitsAndBytes |

Embedding model **sama** untuk dua keperluan berbeda — schema linking dan few-shot retrieval. Jangan ganti salah satu tanpa ganti keduanya.

---

## Konfigurasi (`config.py`)

Semua parameter ada di `PipelineConfig` dataclass. **Jangan hardcode nilai di file lain** — selalu referensikan dari `cfg`.

| Parameter | Nilai saat ini | Status | Keterangan |
|---|---|---|---|
| `embedding_model` | `BAAI/bge-m3` | Final | |
| `llm_model` | `Qwen/Qwen2.5-Coder-7B-Instruct` | TBD | Model tahap 1-2; model final dari ablation tahap 3 |
| `llm_model_frame` | Qwen2.5-Coder 3B/7B/14B | Final | Perbandingan model, dijalankan TERAKHIR dengan best config saja (poin 33). Pilih satu dengan `MODEL` di `eval_pipeline.ipynb` (poin 36) atau `pipeline.py --baseline --models 14B`; semua dengan `--models all` |
| `top_k_tables_pct` | `0.0` | Preprocessing | GraphRAG Stage 1 (tetap `0` = tanpa batas, poin 30): `ceil(pct × #tabel DB)`, min 1, `0` = semua. Ablation tahap 1 (`sweep.py`, SLA) |
| `top_k_columns_pct` | `0.0` | Preprocessing | GraphRAG Stage 2 (tetap `0` = tanpa cap, poin 30): cap `ceil(pct × #kolom di tabel kandidat)` untuk SELURUH pertanyaan, setelah filter threshold; `0` = tanpa cap. Ablation tahap 1 |
| `baseline_top_k_tables_pct` | `0.0` | Preprocessing | Baseline memilih tabel seperti Stage 1 GraphRAG (n-gram, `table_similarity_threshold`). Ini batas atas opsional `ceil(pct × #tabel DB)`, `0` = tanpa batas (poin 32) |
| `top_k_frame` | `[0.4, 0.5, 0.6, 0.8]` | Final | Grid tahap 1: GraphRAG tabel×kolom (16), Baseline tabel (4) |
| `semantic_similarity_threshold` | `0.65` (trial threshold 51%, 2026-12-06) | Tuning | **Pilihan GraphRAG (bersama threshold tabel), poin 30.** Skor minimum (max cosine lintas n-gram) agar kolom dipertahankan; dituning dengan SLA di `trial_thresholds.ipynb`. Tetap di nilai config saat sweep kecuali `sweep.py --thresholds` (poin 27, 28) |
| `table_similarity_threshold` | `0.65` (trial threshold 51%, 2026-12-06) | Tuning | **Pilihan GraphRAG, poin 30.** Stage 1: skor minimum (max cosine lintas n-gram) agar TABEL jadi kandidat; `0.0` = nonaktif. Dituning terpisah dari threshold kolom, lewat notebook `trial_thresholds.ipynb` (`sweep.py` belum menyapunya) |
| `baseline_table_similarity_threshold` | `0.65` | Tuning | **Threshold tabel GraphRAG 1-Stage, poin 46.** Sejak 2026-12-06 nilainya sama dengan Stage 1 2-Stage (0.65), tapi tetap field terpisah, dipilih di `trial_thresholds.ipynb`; dibaca lewat `cfg.baseline_table_threshold()`. `None` = sama dengan `table_similarity_threshold` (dipakai grid trial). CLI: `--baseline-table-threshold` |
| `query_stopword_mode` | `edge` | Preprocessing | GraphRAG saja (Baseline meng-embed seluruh pertanyaan): `none` / `remove` (buang stopword lalu n-gram) / `edge` (buang n-gram yang diawali/diakhiri stopword). Daftar kata di `query_stopwords` (kustom, bukan NLTK). Diuji di `trial_preprocessing.ipynb` |
| `traversal_mode` | `full` (trial preprocessing 51%, EX, 2026-12-06; sebelumnya `fk_only`) | Preprocessing | GraphRAG saja: node mana dari jalur traversal yang masuk prompt. `full` = semua node di jalur terpendek (jalur lewat PK via `belongs_to_pk`, jadi dua anchor di SATU tabel ikut menarik PK-nya); `fk_only` = jalur sama, tapi hanya kedua ujung edge `foreign_key` (kolom JOIN) yang ditambahkan. Graph di `schema.py` tidak berubah. Diuji di `trial_preprocessing.ipynb` (termasuk oracle: traversal dari kolom gold) |
| `connect_no_pk_tables` | `True` | Preprocessing | GraphRAG saja: tabel tanpa PK (tabel penghubung, mis. `pets_1.Has_Pet`) tidak punya edge di dalam tabel sehingga graph terputus di situ. `True` = kolom-kolomnya disambung (edge `same_table`) di salinan graph yang dipakai traversal (`traversal_graph()` di `retrieval.py`); graph `schema.py` dan DDL tidak berubah. Diuji di `trial_preprocessing.ipynb` |
| `baseline_embed_columns` | `False` | Varian | Teks tabel Stage 1 untuk 1-Stage (`baseline`). `False` = nama tabel saja, identik dengan Stage 1 2-Stage (head-to-head, poin 39). `True` = `"table <t> columns <c1> ..."` ("1-Stage+", threshold perlu dituning sendiri). CLI: `--baseline-embed-columns true` |
| `embed_natural_names` | `True` | Preprocessing | GraphRAG DAN Baseline (teks embed tabel): teks embed Stage 1/2 memakai nama anotasi Spider (`table_names`/`column_names` di `tables.json`, mis. `StuID` -> `student id`) alih-alih nama asli yang dinormalisasi. SQL, DDL, node id tetap nama asli (`load_spider_schema()` menyimpan keduanya; node graph punya atribut `table_natural`/`column_natural`). Diuji di notebook bagian 9 (G7) |
| `use_value_linking` (+ `value_*`) | `True` (teks + angka; `value_link_numbers = True` sejak trial preprocessing 51%, 2026-12-06, menggantikan `False` dari poin 46, jadi run lama tanpa angka tidak sebanding; CLI `--value-link-numbers`) | Preprocessing | GraphRAG saja (bisa dimatikan untuk ablation head-to-head: `--value-linking false`, poin 39): n-gram pertanyaan yang PERSIS sama dengan nilai sel DB (kolom `text`, bukan PK/FK, nama tidak berakhiran `id`; kolom `*_code` ikut diindeks karena kode seperti `USA` disebut di pertanyaan) menambahkan kolomnya sebagai anchor sebelum traversal (`src/retrieval/value_linking.py`). Indeks dibangun sekali per DB, di-cache. Angka opsional lewat `value_link_numbers` (kolom `number` + tahun di kolom `time`; angka di > `value_max_columns_per_number` kolom diabaikan, angka setelah `top`/`first`/`last` diabaikan). Diuji di `trial_preprocessing.ipynb` |
| `few_shot_k` | `3` | TBD | Dipakai GraphRAG DAN Baseline (selalu sama). Ablation tahap 2 (EX) |
| `few_shot_frame` | `[0, 1, 3, 5]` | Final | Grid tahap 2 |
| `few_shot_selection` | `"skeleton"` | Final | Seleksi few-shot by skeleton pertanyaan (de-semanticization, `data/skeletons/`) — default sejak keputusan peneliti 2026-10-19 (poin 30); `"question"` (pertanyaan mentah) tetap ada untuk A/B EX (`compare_ab.py`, poin 29). Prompt selalu berisi pertanyaan + SQL contoh yang asli. Sama untuk GraphRAG dan Baseline |
| `max_ngram` | `2` | Final | Segmentasi query sampai bigram (diubah dari 3, poin 32). Dipakai Stage 1/2 GraphRAG, value linking, dan seleksi tabel Baseline |
| `max_new_tokens` | `256` | Final | Budget generasi LLM. `config.py` = `256`; baris ini sebelumnya keliru tertulis `200` — kode selalu pakai `cfg.max_new_tokens`. |
| `temperature` | `0.0` | Final | Greedy decoding, deterministik |
| `load_in_4bit` | `True` | Final | Kuantisasi NF4 |
| `token_output_weight` | `3.0` | TBD | α/μ dalam T = T_in + α×T_out. SATU-SATUNYA sumber nilai α (tidak ada konstanta duplikat lagi, poin 33). Nilai final dicari peneliti dari pricing Qwen |

Parameter bertanda **TBD** akan diupdate setelah sweep dan ablation selesai. **Preprocessing** = langkah schema linking GraphRAG yang tetap (keputusan peneliti 2026-10-19, `IMPLEMENTATION_DECISIONS.md` poin 30): flag-nya ada hanya untuk menjalankan semua kombinasi di `trial_preprocessing.ipynb`, jangan diubah untuk eksperimen. **Tuning** = satu-satunya pilihan retrieval GraphRAG (threshold tabel & kolom).

---

## Ablation Study

**Bertahap, 3 tahap** (keputusan peneliti 2026-09-26, `IMPLEMENTATION_DECISIONS.md` poin 28). Tiap tahap memakai pemenang tahap sebelumnya — tulis ke `config.py`, atau oper lewat flag override (`--tables-pct`, `--columns-pct`, `--baseline-tables-pct`, `--threshold`, `--few-shot-k`, `--few-shot-selection`, `--llm-model`, tersedia di `pipeline.py` dan `ablation.py`).

| Tahap | Parameter | Grid (`config.py`) | Dipilih dengan | Butuh LLM |
|---|---|---|---|---|
| 1 | top-k persentase | `top_k_frame`: GraphRAG tabel×kolom (16), Baseline tabel (4) — **hanya referensi sejak poin 30/32**: kedua pipeline memilih tabel by threshold tanpa top-k%, `sweep.best_config()` = `{}`; threshold dituning di `trial_thresholds.ipynb` | **SLA** (`sla.py`, default F1 level kolom; `--rank-by`) | Tidak |
| 2 | few-shot k (SAMA untuk kedua pipeline) | `few_shot_frame` | **EX** in-process; k dipilih peneliti di `rangkuman_insight.ipynb`, tidak otomatis | Ya |
| 3 | model LLM | `llm_model_frame` | EX (+ token) | Ya |

**Tahap 1 — top-k (tanpa LLM):**
```bash
python src/experiments/sweep.py --sample 0.2
```
→ `outputs/tables/sweep_results.csv` (P/R/F1 tabel & kolom, tabel/kolom terkirim, per konfigurasi).

**Tahap 2 — few-shot k** (jalankan terpisah 2x untuk menghindari OOM/timeout Kaggle; sampel 51% = 527 query, minimum Cochran untuk N=1034, keyakinan 95%, margin of error 3%, p=0.5):
```bash
python src/experiments/ablation.py --mode baseline --sample 0.51
python src/experiments/ablation.py --mode graphrag --sample 0.51
```
Output per run:
- `outputs/predictions/ablation_{mode}_predictions_k{k}.txt` — SQL predictions (`--run-eval` = cross-check Spider CLI)
- `outputs/predictions/ablation_{mode}_prompts_k{k}.jsonl` — per sample: i, db_id, question, tokens_in, tokens_out, token_consumption, esm, ex, difficulty, prompt, pred_sql
- `outputs/tables/ablation_results.csv` — per mode×k: avg_ex, avg_esm (0-100, in-process), avg_recall/precision (proxy), T_in, T_out, T, konfigurasi top-k, model. Baris mode lain **dipertahankan** (merge), jadi dua run terpisah berakhir di satu file → dasar TEP
- `outputs/tables/ablation_ex_per_k_{mode}.json` — `{k: EX}` untuk Dimensi 6 (`--ex-per-k-file`)

**Tahap 3 — model** (pakai pemenang tahap 1+2):
```bash
python src/experiments/pipeline.py --baseline --skip-sweep --models all --sample 1.0
```
→ per model: `outputs/models/<model>/` (termasuk `tables/metrics_results.json`, `dimensions_results.json`, `hasil_skripsi.xlsx`), `data/raw_logs/<model>/`, `data/qvt_variations/<model>/`; ringkasan `outputs/tables/model_comparison.csv` (ditulis ulang tiap model selesai).

**Dijalankan bertiga (poin 36):** tiap orang mengganti `MODEL` di `eval_pipeline.ipynb`, mengunduh `hasil_<MODEL>.zip`, lalu hasil ketiganya diekstrak ke `outputs/models/` dan digabung dengan `python src/experiments/combine_models.py`.

**Update 2026-11-03 (poin 33, hasil bimbingan):** urutan final = threshold (tanpa LLM, `trial_thresholds.ipynb`) → few-shot k (EX, `ablation.py`) → perbandingan utama Baseline vs GraphRAG (best vs best, T sama) → terakhir model 3B/7B/14B dengan best config. Kode hanya menjalankan eksperimen; **threshold dipilih manual oleh peneliti** (`BEST_T`/`BEST_K` di bagian 9b notebook trial). Seleksi few-shot = `skeleton` langsung, A/B tidak dijalankan. Reduksi kolom/token dibandingkan berpasangan per query (`result_tables.token_reduction()`, sheet Excel "Token Reduction"; tes `python tests/test_token_reduction.py`).

**Update 2026-11-05 (poin 35):** trial threshold juga melacak EX zero-shot (bagian 9a notebook, `RUN_EX`, **butuh GPU**; `False` = tetap tanpa LLM), persentase tabel/kolom dari total DB, dan reduksi kolom/token terhadap DDL penuh DB (`full_db_summary()`). Semua hanya bahan keputusan; threshold tetap dipilih peneliti.

Tujuan tahap 2 tetap cari **elbow point** (Dimensi 6) — hipotesis: lonjakan terbesar di k=0→1, setelah itu diminishing returns. `few_shot_k` yang dipilih dipakai sama oleh Baseline dan GraphRAG di semua run berikutnya.

---

## Evaluasi Metrik

| Metrik | Tool | Keterangan |
|---|---|---|
| Exact Set Match (ESM) | Spider `external/spider_eval/evaluation.py --etype match` | |
| Execution Accuracy (EX) | Spider `external/spider_eval/evaluation.py --etype exec` | |
| Component Match (CM) | Spider `external/spider_eval/evaluation.py` | |
| Token Consumption | `avg_token_consumption` di `ablation_results.csv` | T = T_in + α×T_out. T_in = prompt tokens, T_out = generated SQL tokens, α = `token_output_weight` di config.py (**3.0**, fixed dari proposal). Diukur inline per sample setelah generate_sql. |
| TEP (Token Elasticity of Performance) | Custom metric, hitung post-hoc di `notebooks/analysis/eval_tep.ipynb` (`tep_steps.py`) | TEP_G = (ΔEX_G/EX_B) / (ΔT_G/T_B), **B = DAIL-SQL**, G = GraphRAG 1-Stage dan GraphRAG 2-Stage masing-masing, per model dan per pasangan k few-shot GraphRAG/DAIL (poin 45, 48). ΔEX_G = EX_G − EX_B, ΔT_G = T_G − T_B. Dihitung dari raw_logs (atau sheet `Per Query` Excel) hasil `eval_pipeline` dan `eval_dail`; pertanyaan harus sama persis. `eval_pipeline` tidak lagi menghitung TEP 2-Stage vs 1-Stage (juga tidak di Dimensi 1). |
| QVT (Query Variance Testing) | Custom metric | Stabilitas output terhadap variasi pertanyaan |
| Schema Linking Accuracy (SLA) | `src/metrics/sla.py` | Precision/recall/F1 retrieval vs gold schema, table-level & column-level terpisah, parser resmi SPIDER, macro-average per query. **INI metrik SLA yang dilaporkan.** Recall/precision yang di-print `retrieval.py`/`baseline.py` saat run = proxy internal (name-matching tanpa kualifikasi `table.column`, table+column dicampur satu set) — untuk progress/sweep saja, JANGAN dilaporkan sebagai SLA (`IMPLEMENTATION_DECISIONS.md` poin 19). |

Definisi lengkap + algoritma step-by-step untuk keenam metrik di atas (termasuk SLA
dan breakdown 6 dimensi analisis skripsi) ada di **`context/EVALUATION_ANALYSIS_GUIDE.md`**
— itu source of truth-nya, tabel di atas cuma ringkasan. Implementasi metrik ada di
`src/metrics/` (semua penuh), agregasi + interpretasi per dimensi ada di
`src/dimensions/` (keenam-enamnya penuh — lihat status di atas).

✅ **Konflik formula Token Consumption (μ vs α) dan keputusan EX order-sensitivity
sudah diselesaikan** — lihat `context/IMPLEMENTATION_DECISIONS.md` poin 1 dan 5
untuk detail konflik + alasan lengkap. Ringkas: `token_output_weight` = **3.0**
(bukan 1.0), dan EX tetap pakai `eval_exec_match()` resmi SPIDER apa adanya
(order-sensitive, beda dari algoritma literal di guide 1.3(c) langkah 3).

### Confound diagnostics (read-only, tidak mengubah metrik)

`run_comparison()` di `pipeline.py` menulis blok **CONFOUND DIAGNOSTICS** ke
`outputs/tables/comparison_report.txt` — instrumentasi read-only untuk dua
keterbatasan evaluasi, TIDAK memengaruhi nilai ESM/EX/CM/raw_logs (lihat
`IMPLEMENTATION_DECISIONS.md` poin 20):
- **Frekuensi outer JOIN** (`LEFT`/`RIGHT`/`FULL`) di gold vs prediksi tiap
  kondisi. Sejak poin 11, in-process evaluator menormalisasi outer JOIN → `JOIN`
  untuk *parsing* (string mentah tetap dieksekusi untuk EX), jadi tidak ada lagi
  "silent ESM/CM=0". Yang dihitung sekarang: prediksi outer-JOIN yang `ESM=1`
  tapi `EX=0` — kandidat di mana normalisasi parsing menyembunyikan beda semantik
  nyata.
- **Disagreement EX order-sensitivity** (poin 5) — jumlah query yang EX resmi
  (order-sensitive) = 0 tapi perbandingan multiset baris (order-insensitive)
  match gold, dipecah per kondisi + subset yang gold-nya punya `ORDER BY`.
  `ex_result` di raw_logs TETAP 100% dari `eval_exec_match()` resmi.

### Few-shot: sumber data & bias yang harus disebut di metodologi

Few-shot example diambil HANYA dari `train_spider.json` (bukan dev/test),
diranking murni by cosine similarity pertanyaan (BGE-M3, sama model dengan
schema linking). Ini **retrieval dari train set, bukan kebocoran dev/test** —
WAJIB disebut eksplisit di bab metodologi.

Sebelumnya ada mode `few_shot_same_db_first` yang mempromosikan contoh dari
`db_id` yang sama ke atas top-k, dengan asumsi "train/dev Spider berbagi
sebagian db_id". **Asumsi itu salah** — Spider itu cross-domain benchmark,
train (140 DB) dan dev (20 DB) disjoint total (diverifikasi: 0 overlap
`db_id`). Mode itu provably tidak pernah bisa menyala untuk evaluasi dev set
manapun, jadi dihapus 2026-09-12 (lihat `IMPLEMENTATION_DECISIONS.md` poin 22)
— bukan cuma didokumentasikan sebagai inert, tapi kode + parameter config-nya
dihapus total supaya tidak ada over-fetch pool tanpa efek.

Spider evaluation scripts harus didownload manual ke `external/spider_eval/`:
```bash
mkdir -p external/spider_eval && cd external/spider_eval
wget https://raw.githubusercontent.com/taoyds/spider/master/evaluation.py
wget https://raw.githubusercontent.com/taoyds/spider/master/process_sql.py
```

### Atribusi kode: SPIDER resmi vs custom

**Ingat ini setiap kali menulis dokumentasi/penjelasan/komentar untuk apapun yang menyentuh evaluasi** (`src/metrics/`, `src/dimensions/`, `context/*.md`) — selalu tandai jelas mana yang mana:

- **Source code resmi SPIDER** — benar-benar berasal dari `external/spider_eval/evaluation.py` / `process_sql.py` (di-download dari repo resmi `taoyds/spider` di GitHub), dipanggil apa adanya. Contoh: `Evaluator.eval_exact_match()`, `Evaluator.eval_partial_match()`, `eval_exec_match()`, `eval_hardness()`, `Schema`, `get_sql()`, `build_foreign_key_map_from_json()`, `rebuild_sql_val()`/`rebuild_sql_col()`.
- **Kode custom untuk skripsi ini** — ditulis khusus untuk project ini, MEMBUNGKUS atau MEMPERLUAS kode resmi di atas (SPIDER sendiri tidak menyediakan ini secara publik). Contoh: `evaluate_single_query()`, `build_kmaps()`, `build_schema_for_db()`, `_from_clause_match()`, `_set_op_clause_match()`, `aggregate_esm/ex/cm()` (semua di `esm_ex_cm.py`); `extract_ground_truth_schema()`, `_collect_col_ids()`, `_col_id_to_table_column()`, `compute_sla()`, `aggregate_sla()` (semua di `sla.py`) — SLA sendiri BUKAN metrik resmi SPIDER, itu spesifik untuk proposal skripsi ini. `metrics_summary.py` dan `combine_models.py` juga kode custom: hanya merangkum, tanpa formula baru.

Jangan biarkan pembaca (termasuk sesi Claude Code berikutnya) salah asumsi sesuatu itu "dari SPIDER" padahal ditulis sendiri, atau sebaliknya — penting untuk akurasi bab metodologi yang menyebut "reuse resmi SPIDER evaluation script".

---

## Paths (Kaggle)

```python
data_path = Path("/kaggle/input/datasets/alrette/spiderdataset/spider_data")
# tables.json  → data_path / "tables.json"
# dev.json     → data_path / "dev.json"
# train.json   → data_path / "train_spider.json"
# database/    → data_path / "database"
# gold SQL     → data_path / "dev_gold.sql"
```

---

## Data Storage

**Tidak ada vector database eksternal.** Semua embedding disimpan sebagai `torch.Tensor` di memori Python selama runtime:

- `SchemaIndex` — embedding tabel dan kolom per database, di-cache di `schema_cache` dict
- `FewShotIndex` — embedding seluruh training set (~7000 pertanyaan), built once at startup
- Semua hilang saat session selesai — ini by design untuk research pipeline

---

## Hal yang Jangan Diubah Tanpa Diskusi

- Format prompt di `generation.py` — sudah di-tune, perubahan kecil berdampak besar ke output LLM
- Struktur graph di `schema.py` — node identifier `{db}.{table}.{col}` dipakai di banyak tempat
- Greedy decoding (`temperature=0.0`, `do_sample=False`) — perlu deterministik untuk reprodusibilitas
- **Definisi GraphRAG 1-Stage = table-level retrieval** (`src/retrieval/baseline.py`) — FINAL per 2026-09-06. Full-schema bypass (`--full-schema` / `use_full_schema_bypass=True`) adalah mode ablation saja, BUKAN varian ini dan BUKAN baseline skripsi. Baseline skripsi = DAIL-SQL (belum diimplementasikan). Lihat `IMPLEMENTATION_DECISIONS.md` poin 18 dan 37.

## Hal yang Masih TBD (update setelah eksperimen)

- Baseline DAIL-SQL: kode ada (branch `feat/dail-sql`, poin 43; preprocessing otomatis poin 44) tapi belum dijalankan dengan preprocessing di Spider asli, mpnet asli, maupun Qwen di GPU. TEP sudah diputuskan: B = DAIL-SQL untuk 1-Stage dan 2-Stage, di `eval_tep.ipynb` (poin 45). Penggabungan tiga kondisi untuk Dimensi 2-6 dan satu Excel gabungan belum (`IMPLEMENTATION_DECISIONS.md` open item F)
- Nilai final `top_k_tables_pct`, `top_k_columns_pct`, `baseline_top_k_tables_pct` → tunggu ablation tahap 1 (`sweep.py`, SLA); `semantic_similarity_threshold` → `sweep.py --thresholds`
- Nilai final `few_shot_k` (sama untuk Baseline & GraphRAG) → tunggu ablation tahap 2 (`ablation.py`, EX)
- Nilai final `llm_model` → tunggu ablation tahap 3 (`pipeline.py --baseline --models all`)
- ✅ `max_new_tokens`: konsisten `256` di `config.py`, `generation.py` (`cfg.max_new_tokens`), README, dan tabel config di atas — baris tabel yang keliru `200` diperbaiki 2026-09-06
- `data/raw_logs/{baseline,graphrag}_log.json` sudah diproduksi oleh `run_comparison()` di `pipeline.py` (via `python src/experiments/pipeline.py --baseline`) — **belum** oleh `ablation.py` (sejak poin 28 `ablation.py` menghitung ESM/EX per query in-process, tapi tidak menulis raw_logs lengkap/CM). Pipeline retrieval+generation PENUH (GraphRAG/Baseline sungguhan) belum pernah dijalankan end-to-end di Kaggle (torch tidak tersedia di environment dev lokal). **Lapisan metrics (`src/metrics/`) SUDAH divalidasi terhadap Spider dev set asli** (2026-08-26, 1034 query nyata, lihat `IMPLEMENTATION_DECISIONS.md` poin 16) — yang belum tervalidasi spesifik hanya pipeline retrieval+generation-nya sendiri, bukan lapisan evaluasi/metrics-nya

---

## CLI Quick Reference

```bash
# GraphRAG — full dev set
python src/experiments/pipeline.py --skip-sweep

# GraphRAG — dengan sweep otomatis dulu
python src/experiments/pipeline.py

# Baseline — table-level retrieval
python src/retrieval/baseline.py --sample 1.0

# Full schema bypass (eksperimen, belum jadi mode resmi)
python src/experiments/pipeline.py --full-schema

# Ablation tahap 1 — top-k persentase, diranking SLA (tanpa LLM, cepat)
python src/experiments/sweep.py --sample 0.2
python src/experiments/sweep.py --rank-by col_recall --thresholds 0.0 0.3 0.35 0.5

# Ablation tahap 2 — few-shot k (default few_shot_frame), EX in-process, dua mode terpisah
python src/experiments/ablation.py --mode baseline --sample 0.51
python src/experiments/ablation.py --mode graphrag --sample 0.51   # threshold dari config.py: 1-Stage T0.65, 2-Stage T0.65/K0.65 (2026-12-06)

# A/B seleksi few-shot (poin 29): sama k, question vs skeleton, lalu bandingkan
python src/experiments/ablation.py --mode graphrag --sample 1.0 --k-values 3 --few-shot-selection skeleton
python src/skeleton/compare_ab.py
python src/skeleton/masking.py                              # bangun ulang data/skeletons/ (lokal, spaCy)
USE_TF=0 python tests/test_few_shot_selection.py            # tes lokal seleksi few-shot

# Ablation tahap 3 — semua model di llm_model_frame (atau sebut nama model)
python src/experiments/pipeline.py --baseline --skip-sweep --models all --sample 1.0
python src/experiments/pipeline.py --baseline --skip-sweep --models 3B

# Gabungkan hasil semua model (outputs/tables/hasil_gabungan.xlsx dan .json)
python src/experiments/combine_models.py

# Tes lokal alur metrik -> Excel -> gabungan (tanpa GPU)
python tests/test_metrics_summary.py

# Perbandingan GraphRAG vs Baseline (few-shot k sama)
python src/experiments/pipeline.py --baseline

# Bangun data QVT (butuh data/raw_logs/ dari run --baseline sample 1.0)
python src/experiments/build_qvt_variations.py

# Evaluasi: jalankan 6 dimensi analisis atas data/raw_logs/
python src/experiments/run_all_dimensions.py

# TEP 1-Stage dan 2-Stage vs DAIL-SQL, semua model (tanpa GPU; zip diekstrak ke outputs/models/)
#   jalankan notebooks/analysis/eval_tep.ipynb; tes sintetis:
python tests/test_tep_vs_dail.py

# Rangkum semua hasil jadi satu file Excel (outputs/tables/hasil_skripsi.xlsx)
python src/experiments/export_excel.py

# Baseline DAIL-SQL (poin 43, 44): jalankan notebooks/experiments/dail/eval_dail.ipynb di Kaggle; preprocessing (Java + CoreNLP)
# otomatis kalau data/dail/ belum ada. Manual:
python src/experiments/dail_preprocess.py --spider-dir data/spider_data --out-dir data/dail

# Idem, subset dimensi + data ablation untuk Dimensi 6
python src/experiments/run_all_dimensions.py --only 1 2 3
python src/experiments/pipeline.py --baseline --sample 1.0 --ex-per-k 0=45.2,1=52.1,3=54.0,5=53.8   # comparison + QVT + 6 dimensi sekaligus
python src/experiments/pipeline.py --baseline --no-dimensions                                      # comparison saja
python src/experiments/run_all_dimensions.py --ex-per-k 0=45.2,1=52.1,3=54.0,5=53.8
python src/experiments/run_all_dimensions.py --ex-per-k-file outputs/tables/ablation_ex_per_k_graphrag.json   # dari ablation.py
```
