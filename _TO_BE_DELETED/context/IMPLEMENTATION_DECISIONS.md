# Implementation Decisions — Evaluation Pipeline

> **Tujuan file ini:** `EVALUATION_ANALYSIS_GUIDE.md` adalah source of truth untuk formula/threshold, dan melarang mengubahnya tanpa konfirmasi eksplisit peneliti (lihat Bagian 4 poin 1-2 di situ). File ini adalah **catatan konfirmasi tersebut** — setiap kali implementasi menemukan ambiguitas, konflik dengan kode yang sudah ada, atau konflik dengan apa yang benar-benar bisa dilakukan tooling resmi SPIDER, keputusan peneliti dicatat di sini beserta alasannya. Kalau ada sesi Claude Code berikutnya yang mau mengubah salah satu keputusan ini, **baca alasannya dulu di sini**, jangan asumsikan itu oversight.

Format tiap entri: **Konflik/ambiguitas** → **Keputusan** → **Alasan** → **Lokasi implementasi**.

---

## 1. Formula Token Consumption: μ = 3 (bukan α = 1.0)

**Konflik:** `EVALUATION_ANALYSIS_GUIDE.md` Bagian 1.5 fix `T = T_in + μ·T_out` dengan `μ = 3` dari proposal (subbab 3.8.2.5), "jangan diubah kecuali peneliti eksplisit minta". Tapi `PipelineConfig.token_output_weight` (dipanggil α di kode) di `src/core/config.py` sudah punya default `1.0` "untuk local model", dan nilai ini SUDAH dipakai live di `src/experiments/ablation.py` untuk menghitung `avg_token_consumption`.

**Keputusan (2026-08-08):** μ = 3 menang. `PipelineConfig.token_output_weight` diupdate dari `1.0` → `3.0`.

**Alasan:** μ = 3 adalah nilai fixed dari proposal skripsi (subbab 3.8.2.5) — bukan sekadar default kode yang bisa dipilih bebas.

**Catatan:** belum ada data ablation nyata tersimpan di `outputs/` saat keputusan ini dibuat, jadi tidak ada hasil lama yang perlu di-generate ulang dengan nilai baru.

**Lokasi implementasi:** `src/core/config.py` (`token_output_weight: float = 3.0`), `src/experiments/ablation.py` (`_print_table()`'s fallback juga diupdate untuk selalu mengikuti `PipelineConfig()` default, bukan hardcode `1.0` lagi), `src/metrics/token_consumption.py` (`MU = 3`, dengan catatan HARUS tetap sama dengan `config.py`).

---

## 2. `external/spider_eval/` — reuse root, bukan duplikat

**Konteks:** folder template `evaluation_pipeline/` (dari sesi brainstorming terpisah, lihat entri 3 di bawah) datang dengan `external/spider_eval/README.md`-nya sendiri (instruksi download manual, belum ada file asli). Root project sudah punya `external/spider_eval/evaluation.py` + `process_sql.py` yang asli (sudah di-download sebelumnya).

**Keputusan:** hapus folder `external/spider_eval/` versi template, seluruh `src/metrics/` reuse `external/spider_eval/` yang di root.

**Alasan:** satu copy, tidak ada risiko dua file `evaluation.py`/`process_sql.py` yang beda versi saling drift.

---

## 3. `src/metrics/`, `src/dimensions/`, `src/utils/` — pindah ke `src/` root, bukan folder terpisah

**Konteks:** `evaluation_pipeline/` adalah folder template yang dibuat Claude di sesi brainstorming SEBELUM melihat codebase asli ini (metrik/dimensi dirancang blind, tanpa tahu struktur `src/core/`, `src/retrieval/`, dst. yang sudah ada). Root `CLAUDE.md` versi lama menyebut `evaluation_pipeline/` sebagai "proyek terpisah".

**Keputusan:** dibongkar total — `metrics/`, `dimensions/`, `utils/` masuk ke `src/` (sejajar dengan `core/`, `retrieval/`, `generation/`, `experiments/`), `run_all_dimensions.py` masuk ke `src/experiments/`, `data/` (raw_logs, db_schema, qvt_variations) naik ke root, `requirements.txt` naik ke root. `context/` folder HANYA berisi `EVALUATION_ANALYSIS_GUIDE.md` (dan file ini).

**Alasan:** metrik/dimensi analisis adalah bagian integral dari satu pipeline penelitian yang sama, bukan proyek yang benar-benar independen — import lintas `src.*` jauh lebih bersih daripada dua package terpisah yang saling bergantung.

---

## 4. Raw-logs pipeline: diimplementasi penuh, bukan cuma plumbing shell

**Konteks:** awalnya "bikin raw_logs pipeline" dikira cuma soal orkestrasi (loop + tulis JSON). Ternyata field `esm_result`/`ex_result`/`cm_per_clause`/`gold_schema`/`difficulty` di skema raw_logs TIDAK BISA diisi tanpa implementasi nyata ESM/EX/CM (`src/metrics/esm_ex_cm.py`) dan ekstraksi gold schema pakai SQL parser (`src/metrics/sla.py`'s `extract_ground_truth_schema()`) — dua-duanya sebelumnya stub.

**Keputusan:** implementasi penuh, bukan stub dengan placeholder null.

**Alasan:** tanpa ini, `data/raw_logs/*.json` tidak bisa dipakai sama sekali oleh `src/dimensions/` nanti — bukan "plumbing yang bisa diselesaikan belakangan", tapi prasyarat keras.

**Lokasi implementasi:** `src/metrics/esm_ex_cm.py` (penuh: `evaluate_single_query()`, `build_kmaps()`, `build_schema_for_db()`, `aggregate_esm/ex/cm()`), `src/metrics/sla.py` (`extract_ground_truth_schema()` saja — `compute_sla()`/`aggregate_sla()` masih stub, baru dibutuhkan di Dimensi 5), `src/utils/schema_utils.py` (penuh), `src/experiments/pipeline.py`'s `run_comparison()` (memanggil semuanya per-query, tulis `data/raw_logs/{graphrag,baseline}_log.json`), `run_single()`/`run_single_baseline()` (diperluas untuk juga menghitung token_input/token_output).

**Sudah divalidasi:** sanity test end-to-end terhadap database SQLite sintetis (bukan cuma syntax check) — ESM/EX/CM/gold_schema/JSON serialization semua diverifikasi berperilaku benar, termasuk kasus predicted SQL invalid, alias table, dan literal WHERE yang beda (ESM tetap match, EX tidak). **Belum pernah dijalankan terhadap Spider dev set asli / di Kaggle** — `torch` tidak tersedia di environment dev lokal.

---

## 5. EX order-sensitivity: pakai semantics resmi SPIDER apa adanya

**Konflik:** `EVALUATION_ANALYSIS_GUIDE.md` Bagian 1.3(c) langkah 3 minta EX dibandingkan **order-insensitive** (set of tuples) KECUALI gold SQL punya `ORDER BY` eksplisit, yang berarti order jadi relevan. Tapi `eval_exec_match()` resmi SPIDER (`external/spider_eval/evaluation.py` baris 614) yang dipakai `src/metrics/esm_ex_cm.py` SELALU order-sensitive — dicek langsung dari source resmi: `res_map()` membangun `list` per kolom SELECT langsung dari urutan `cursor.fetchall()`, lalu membandingkan `dict` berisi list itu. Tidak ada `sorted()` atau `set()` di mana pun di fungsi itu, dan tidak ada logic yang mengecek `gold['orderBy']`. Guide sendiri mensyaratkan dua hal yang berkontradiksi (1.3 poin b: "reuse parser resmi SPIDER" vs 1.3 poin c langkah 3: order-insensitivity custom) — resmi SPIDER tidak melakukan yang kedua.

**Keputusan (2026-08-08):** tetap pakai `eval_exec_match()` resmi apa adanya.

**Alasan:** angka EX tetap directly comparable dengan "Spider EX" yang dilaporkan paper/sistem lain yang juga pakai evaluator resmi ini.

**Risiko yang diterima (false negative):** query yang secara relasional/isi setara tapi dikembalikan SQLite dengan urutan baris fisik berbeda (mis. tidak ada `ORDER BY` di kedua query, tapi `JOIN`/`WHERE` disusun beda sehingga query planner SQLite memilih execution plan berbeda) bisa ke-score EX=0 walau sebenarnya benar. Sifatnya plan-dependent/non-deterministic (coba direproduksi manual di dua contoh kecil, tidak selalu muncul — SQLite kadang tetap mengembalikan urutan yang sama meski query berbeda struktur). Kemungkinan lebih sering muncul di database Spider asli yang lebih besar/kompleks daripada di toy example.

**Implikasi untuk skripsi ini secara spesifik:** GraphRAG (context dipangkas) dan Baseline (full schema, tanpa pruning) memberi LLM konteks yang sangat berbeda, jadi LLM kemungkinan menghasilkan gaya SQL yang berbeda (struktur JOIN, subquery vs join eksplisit) di antara dua kondisi bahkan untuk pertanyaan yang sama-sama "benar" — risiko false-negative dari isu ini TIDAK NETRAL antar dua kondisi, berpotensi jadi confound saat membandingkan EX_G vs EX_B.

**Mitigasi (2026-09-06, keputusan "Document + affected-query counter"):** confound ini sekarang DIUKUR, bukan dibiarkan tanpa data. `src/utils/sql_execution.py`'s `execute_sql()` + `compare_execution_results()` diimplementasi penuh (multiset comparison via `collections.Counter`, koneksi SQLite read-only) dan dipakai HANYA oleh `_update_confound_diag()` di `pipeline.run_comparison()` — counter read-only yang menghitung, per kondisi (GraphRAG vs Baseline): jumlah query dengan EX resmi = 0 tapi multiset baris hasil match gold, dipecah lagi berdasarkan apakah gold SQL punya `ORDER BY` eksplisit (kalau ya → order memang relevan, BUKAN false negative). Hasil ditulis ke blok "CONFOUND DIAGNOSTICS" di `outputs/tables/comparison_report.txt`. **`ex_result`/`ex` di raw_logs TIDAK berubah** — tetap 100% dari `eval_exec_match()` resmi. Keputusan 2026-08-08 di atas TIDAK dibalik; ini murni instrumentasi threat-to-validity. Lihat poin 20.

**Lokasi implementasi:** `src/metrics/esm_ex_cm.py` (`ex = 1 if eval_exec_match(...) else 0`, dengan komentar panjang menjelaskan keputusan ini persis di baris tersebut). `src/utils/sql_execution.py`'s `compare_execution_results()` — **implemented, tapi TIDAK pernah jadi sumber `ex_result`**; cuma dipakai counter diagnostic di poin 20. Jangan wire ke `esm_ex_cm.py` tanpa instruksi baru yang membalik keputusan ini.

---

## 6. Difficulty label: `"extra"` (konvensi SPIDER), bukan `"extra_hard"` (teks literal guide)

**Konflik:** skema raw_logs di `EVALUATION_ANALYSIS_GUIDE.md` Bagian 2 menulis `"difficulty": "easy|medium|hard|extra_hard"`. Tapi `Evaluator.eval_hardness()` resmi SPIDER (`external/spider_eval/evaluation.py` baris 362-377) — yang dipanggil verbatim oleh `evaluate_single_query()` — return string `"extra"`, bukan `"extra_hard"`.

**Keputusan (2026-08-08):** ikuti konvensi resmi SPIDER, `"extra"`. Tidak ada relabeling di kode.

**Alasan:** ini cuma perbedaan label/penamaan (bukan perbedaan formula/threshold penentuan level kesulitan), dan tetap konsisten dengan cara SPIDER benchmark dilaporkan di literatur.

**Lokasi implementasi:** `src/metrics/esm_ex_cm.py`'s `QueryEvalResult.difficulty` — nilai apa adanya dari `evaluator.eval_hardness()`, tidak di-remap.

---

## 7. CM clause key casing: lowercase snake_case, bukan uppercase

**Konflik:** `EVALUATION_ANALYSIS_GUIDE.md` menulis nama klausa dengan uppercase di teks algoritma (mis. "SELECT, FROM, WHERE, GROUP BY, ORDER BY...") dan di contoh skema raw_logs Bagian 2 (`"cm_per_clause": {"SELECT": 0|1, "FROM": 0|1, ...}`). Implementasi (`CLAUSES` constant di `src/metrics/esm_ex_cm.py`, sudah ada sejak stub awal sebelum sesi ini) pakai lowercase snake_case: `select, from, where, group_by, order_by, having, keywords, union, union_all, intersect, except`.

**Keputusan (2026-08-08):** pertahankan lowercase snake_case yang sudah ada, tidak di-rename ke uppercase.

**Alasan:** konsisten dengan konvensi penamaan key JSON/Python di seluruh codebase (semua field lain di raw_logs — `query_id`, `db_id`, `predicted_sql`, dst. — juga snake_case lowercase, bukan mengikuti casing guide secara literal).

**Lokasi implementasi:** `src/metrics/esm_ex_cm.py`'s `CLAUSES` constant dan `_PARTIAL_SCORE_KEY` mapping.

---

## 8. CM klausa `union_all`: dibiarkan `null`, tidak diaproksimasi

**Konflik:** guide 1.4 minta `union_all` dinilai sebagai klausa terpisah (0 atau 1) sama seperti klausa lain. Parser resmi SPIDER (`process_sql.py`'s `SQL_OPS = ('intersect', 'union', 'except')`) tidak membedakan `UNION` dari `UNION ALL` secara struktural — keduanya di-parse jadi node `union` yang sama, tidak ada informasi apakah `ALL` dipakai.

**Keputusan:** `cm_per_clause["union_all"]` selalu `None` (bukan `0`/`1` hasil approksimasi/tebakan).

**Alasan:** guide sendiri melarang "mengarang formula baru" — memaksa angka 0/1 dari data yang parsernya tidak punya berarti mengarang, bukan menghitung. `None` secara eksplisit menandakan "tidak bisa dihitung dari tooling ini", bukan "selalu gagal" (0) atau "selalu berhasil" (1) yang keduanya salah.

**Lokasi implementasi:** `src/metrics/esm_ex_cm.py`'s `_evaluate_single_query_inner()` dan `aggregate_cm()` (skip `None` saat agregasi, bukan dihitung sebagai 0).

---

## 9. Token Consumption: ints-only, tanpa tokenizer sendiri; TEP epsilon = ±0.05

**Konflik/ambiguitas (a):** stub asli `src/metrics/token_consumption.py` dirancang untuk memuat tokenizer Qwen2.5-Coder-7B-Instruct sendiri (`get_tokenizer()`/`count_tokens()`) dan menghitung `T_in`/`T_out` dari re-encode raw prompt/output **text**. Tapi `generate_sql_with_token_count()` (`src/generation/generation.py` baris 180) sudah menghitung `T_in`/`T_out` sebagai **int** di titik generasi, pakai tokenizer yang SUDAH dimuat (bukan instance baru) — hasilnya sudah tersimpan sebagai int di `data/raw_logs/*.json` (`token_input`/`token_output`) dan `outputs/tables/ablation_results.csv`. Tidak ada raw prompt/output text yang disimpan di raw_logs untuk di-re-tokenize belakangan.

**Keputusan (2026-08-15):** `compute_token_consumption()` di ubah jadi murni aritmetika atas int yang sudah ada (`T = T_in + mu*T_out`), `get_tokenizer()`/`count_tokens()` dihapus total dari `token_consumption.py`.

**Alasan:** memuat tokenizer kedua di `token_consumption.py` akan redundan (satu instance sudah dipakai live di `pipeline.py`/`ablation.py`) dan tidak pernah dipanggil siapa pun di alur nyata — `dim1_efficiency.py` selalu bekerja dari raw_logs yang sudah berisi int, bukan teks mentah.

**Konflik/ambiguitas (b):** guide Bagian 3 Dimensi 1 mendefinisikan tabel interpretasi TEP dengan tiga band (`TEP < 0`, `TEP ≈ 0`, `TEP > 0`) tapi tidak memberi angka eksplisit untuk lebar band "≈ 0" — beda dengan threshold lain di guide (±2% QVT, 80%/65% F1/EX Dimensi 5) yang eksplisit "WAJIB, jangan diubah".

**Keputusan (2026-08-15):** epsilon = ±0.05 sebagai default `compute_tep(..., epsilon=0.05)` di `src/metrics/tep.py`.

**Alasan:** skala kecil, konsisten dengan urutan besaran threshold ±2% QVT di guide Dimensi 4. Dioper sebagai parameter (bukan konstanta buta di dalam fungsi) supaya bisa direvisi peneliti tanpa mengubah signature kalau nanti ada angka lain yang lebih tepat.

**Lokasi implementasi:** `src/metrics/token_consumption.py` (`compute_token_consumption(token_input: int, token_output: int, mu)`, `aggregate_token_consumption()`), `src/metrics/tep.py` (`compute_tep()`, `DEFAULT_EPSILON = 0.05`).

---

## 10. QVT "is_correct": pakai EX, bukan ESM

**Konflik/ambiguitas:** guide 1.6 poin (e) eksplisit minta "benar" per variasi NL question didefinisikan pakai EX ATAU ESM — "tentukan salah satu secara konsisten" — tapi tidak memutuskan yang mana.

**Keputusan (2026-08-15):** EX.

**Alasan:**
1. QVT mengukur *stabilitas jawaban fungsional* terhadap parafrase (guide 1.6 poin (a): "apakah model tetap menghasilkan SQL yang benar" secara hasil, bukan secara struktur persis) — EX cocok dengan tujuan ini, ESM tidak (ESM sensitif ke struktur, bukan hasil).
2. Open item A di file ini (parser resmi SPIDER tidak bisa parse `LEFT JOIN`/`RIGHT JOIN` — `KeyError: 'left'`) akan menghantam ESM/CM lebih parah khusus untuk QVT: parafrase pertanyaan (mis. "siswa yang tidak punya nilai" vs "siswa dengan nilai") kemungkinan besar justru MEMICU LLM memilih idiom SQL berbeda seperti `LEFT JOIN` — variasi yang secara fungsional benar akan otomatis gagal ESM/CM murni karena parser-nya crash, bukan karena SQL-nya salah.
   **⚠️ Koreksi (2026-08-25, lihat poin 11):** klaim "EX tidak butuh parsing sama sekali, jadi tidak kena isu ini" di draf keputusan ini SALAH untuk cara `eval_exec_match()` dipanggil di `esm_ex_cm.py` — fungsi itu memang mengeksekusi string mentah, TAPI juga memakai `p_sql`/`g_sql` (dict hasil parse) untuk membangun pemetaan kolom hasil eksekusi (`pred['select'][1]`). Jadi EX **juga** ikut rusak oleh parser gap ini sebelum poin 11 di-implementasi (`p_val_units` jadi kosong saat parse gagal → perbandingan hasil eksekusi selalu `False`). Alasan #1 di atas (EX cocok dengan tujuan QVT) tetap berlaku dan keputusan EX-untuk-QVT tidak berubah — tapi setelah poin 11, EX untuk QVT (jalur in-process lewat `evaluate_single_query()`) juga otomatis mendapat fix parsingnya, bukan cuma "kebetulan tidak kena bug".
3. Trade-off yang diterima: EX mewarisi isu order-sensitivity yang sudah didokumentasikan di poin 5 di atas — tapi itu bukan risiko baru, sudah accepted risk untuk EX di seluruh skripsi ini.

**Lokasi implementasi:** `src/metrics/qvt.py` (docstring modul menegaskan kontrak data `"is_correct"` = hasil EX; `compute_qvt_per_query()`/`aggregate_qvt()` sendiri cuma mengonsumsi field itu, tidak menghitung EX/ESM sendiri). **Belum ada** kode yang benar-benar mengisi `data/qvt_variations/*.json` (generator/runner untuk itu belum ditulis) — sesi berikutnya yang membangun generator itu WAJIB memanggil `src.metrics.esm_ex_cm.evaluate_single_query()` dan mengambil field `.ex`, bukan `.esm`, supaya konsisten dengan keputusan ini.

---

## 11. Parser JOIN-keyword gap (open item A): normalisasi teks sebelum parsing, dua tier untuk jalur in-process vs subprocess

**Konflik/ambiguitas:** menyelesaikan open item A (di bawah). `process_sql.py`'s `JOIN_KEYWORDS = ('join', 'on', 'as')` (baris 32) cuma mengenali token `join` polos. Diverifikasi langsung menjalankan `get_sql()`: **`INNER JOIN`, `CROSS JOIN`, `LEFT [OUTER] JOIN`, `RIGHT [OUTER] JOIN`, `FULL [OUTER] JOIN` SEMUA crash** (`KeyError: 'inner'`/`'cross'`/`'left'`/`'right'`/`'full'`) — bukan cuma `LEFT`/`RIGHT` seperti dugaan awal open item A, `INNER JOIN` (join type paling umum di SQL biasa) juga ikut crash.

**Temuan kunci yang mengubah pendekatan:** struktur hasil parse `'from': {'table_units': [...], 'conds': condition}` (`process_sql.py` baris 15) **tidak pernah merekam join type sama sekali**. Jadi ESM/CM tidak kehilangan informasi apapun kalau join-type keyword dinormalisasi jadi `JOIN` polos SEBELUM di-parse — normalisasi teks di titik ini aman untuk *parsing*, beda dengan menormalisasi teks yang akan *dieksekusi* (itu tetap tidak aman untuk `LEFT`/`RIGHT`/`FULL JOIN`, karena join-join itu mempertahankan baris ber-`NULL` yang benar-benar mengubah result set — poin ini konsisten dengan catatan teknis open item A yang lama).

**Koreksi:** klaim lama "EX biasanya ikut 0" di open item A ternyata bukan cuma "biasanya" — **EX SELALU ikut gagal** untuk join type yang crash, karena `eval_exec_match()` (`evaluation.py:614`) memakai `pred['select'][1]` (dict hasil parse) untuk membangun pemetaan kolom hasil eksekusi; kalau parse gagal dan jatuh ke `_empty_sql()` (`"select": [False, []]`), pemetaan itu kosong dan perbandingan hasil eksekusi selalu `False`. Fix di bawah otomatis memulihkan EX juga, bukan cuma ESM/CM.

**Keputusan (2026-08-25):** buat modul baru `src/utils/sql_normalize.py` sebagai **satu-satunya sumber kebenaran** untuk normalisasi ini — `normalize_join_keywords_for_parsing(sql, execution_safe_only)` untuk string langsung, `normalize_sql_file_for_parsing(...)` untuk file (dipakai jalur subprocess). Dua tier, BUKAN satu normalisasi buta untuk semua kasus:
- `execution_safe_only=True` → cuma `INNER`/`CROSS JOIN` dinormalisasi (100% setara hasil eksekusi, aman dipakai bahkan di teks yang benar-benar akan dieksekusi).
- `execution_safe_only=False` (default) → SEMUA join type dinormalisasi. Hanya aman kalau hasilnya CUMA dipakai untuk parsing, TIDAK PERNAH untuk teks yang akan dieksekusi.

Penerapan beda per jalur, karena constraint arsitektur beda:
- **Jalur in-process** (`src/metrics/esm_ex_cm.py`'s `_evaluate_single_query_inner()`) — Python call langsung, jadi raw-string-untuk-eksekusi vs normalized-string-untuk-parsing bisa dipisah bersih sebagai dua argumen berbeda. `get_sql()` di baris ~195/199 menerima salinan ternormalisasi PENUH (`execution_safe_only=False`); `eval_exec_match()` di baris ~251 TETAP menerima `predicted_sql`/`gold_sql` mentah, tidak diubah sama sekali. **Fix penuh, semua join type, termasuk EX.**
- **Jalur subprocess** (`pipeline.py`'s `run_official_evaluation()`, `ablation.py`'s `_run_ablation_evals()`, notebook `notebooks/eval_pipeline.ipynb` Bagian 14) — `evaluation.py` CLI resmi membaca SATU file `--pred`/`--gold` dan memakai string yang SAMA untuk parsing MAUPUN eksekusi (dikonfirmasi `evaluation.py`'s `evaluate()`, baris ~501-547: `p_str = p[0]` di-`get_sql()` DAN dioper mentah ke `eval_exec_match(db, p_str, ...)`) — tidak ada cara memisahkan keduanya tanpa mengubah script resmi. Karena itu:
  - `--etype match` (dikonfirmasi baris ~546: `eval_exec_match` cuma dipanggil kalau `etype in ["all","exec"]`, jadi `match` TIDAK PERNAH mengeksekusi apapun) → file dinormalisasi PENUH, aman.
  - `--etype exec` → file HANYA dinormalisasi `execution_safe_only=True` (INNER/CROSS saja). **`LEFT`/`RIGHT`/`FULL JOIN` TETAP gagal parse di jalur subprocess-exec ini** — residual limitation yang diterima, bukan bug baru. Kalau nanti mau di-fix juga, satu-satunya cara adalah patch `external/spider_eval/process_sql.py` langsung, yang melanggar konvensi "kode resmi apa adanya" — **belum diputuskan, tanyakan ke peneliti dulu** kalau ini jadi prioritas.

**Alasan:** kode resmi SPIDER (`external/spider_eval/`) tetap byte-identical/tidak disentuh (konvensi atribusi di `CLAUDE.md`) — normalisasi selalu terjadi di teks INPUT sebelum masuk ke kode resmi, bukan modifikasi kode resminya. Satu fungsi regex dipakai semua call site (diminta peneliti) supaya tidak ada logic normalisasi yang duplikat/drift antar file.

**Lokasi implementasi:** `src/utils/sql_normalize.py` (baru), `src/metrics/esm_ex_cm.py` (`_evaluate_single_query_inner()`, baris ~195-204), `src/experiments/pipeline.py` (`run_official_evaluation()`), `src/experiments/ablation.py` (`_run_ablation_evals()`), `notebooks/eval_pipeline.ipynb` Bagian 14 (`run_spider_official()`, cell markdown diupdate dengan catatan residual limitation).

---

## 12. Dimensi 2 baris ke-4 ("EX rendah, ESM rendah"): dibaca directional (turun/turun), bukan threshold absolut baru

**Konflik/ambiguitas:** guide Bagian 3 Dimensi 2 mensyaratkan 4 kombinasi klasifikasi ESM×EX (WAJIB, "tabel ini persis"). Tiga baris pertama jelas *directional* — "naik"/"turun" berarti GraphRAG dibanding Baseline (delta). Baris ke-4 ditulis "EX rendah, ESM rendah" — kata "rendah" (bukan "turun"), tanpa angka threshold (beda dari Dimensi 5 yang eksplisit 80%/65%), dan tanpa kejelasan itu nilai absolut milik siapa (GraphRAG? Baseline? keduanya?). Dibaca literal-directional, 3 baris pertama cuma menutup 3 dari 4 kemungkinan arah delta (naik/turun, turun/naik, naik/naik) — kuadran ke-4 (turun/turun) tidak eksplisit ada di tabel manapun kecuali baris ke-4 ini dimaksudkan untuk itu.

**Keputusan (2026-08-26):** baris ke-4 dibaca directional juga — **EX turun DAN ESM turun** (melengkapi kuadran ke-4, pasangan alami baris "EX naik, ESM naik" = "kondisi paling ideal"). TIDAK memperkenalkan threshold absolut baru untuk "rendah".

**Alasan:** membaca semua 4 baris dengan semantik yang sama (directional) menghasilkan klasifikasi 4-kuadran yang lengkap dan internally consistent tanpa perlu mengarang angka threshold baru yang tidak ada di manapun di guide untuk tabel spesifik ini (melanggar aturan anti-halusinasi Bagian 4 poin 1 kalau dipaksakan). Interpretasi threshold-absolut juga berisiko tumpang-tindih dengan baris 1-3 (mis. EX naik tapi nilai absolutnya tetap rendah), yang tidak dijelaskan guide cara resolusinya.

**Catatan implementasi:** label yang ditampilkan ke pengguna tetap teks literal guide, `"EX rendah, ESM rendah"` — bukan diganti jadi `"EX turun, ESM turun"` — supaya tetap traceable ke tabel resmi proposal, walau logika pemicunya (kode) memakai perbandingan delta turun/turun.

**Edge case ditemukan saat implementasi (belum ada di guide):** kalau salah satu delta persis 0 (EX naik tapi ESM sama sekali tidak berubah, dst.), tidak ada satupun dari 4 kombinasi resmi yang cocok. Diputuskan: laporkan sebagai "tidak terklasifikasi" dengan delta mentahnya ditampilkan, BUKAN dipaksakan ke salah satu dari 4 kategori resmi.

**Lokasi implementasi:** `src/dimensions/dim2_structure.py`'s `_classify()`. Juga di kesempatan yang sama, `DIFFICULTY_LEVELS`/grouping-per-difficulty diextract dari `dim1_efficiency.py` (yang sebelumnya sengaja lokal, lihat catatan di file itu) ke `src/utils/raw_logs.py` (`group_by_difficulty()`) karena `dim2_structure.py` butuh pola identik — sesuai rencana "extract saat pemanggil kedua muncul" yang sudah dicatat di `dim1_efficiency.py` sebelumnya.

---

## 13. `union_all` di exception fallback: tetap `None`, bukan `0` (bug fix)

**Konflik/ambiguitas:** `aggregate_cm()`'s docstring dan jalur evaluasi normal (`_evaluate_single_query_inner()`, baris 278) konsisten: `cm_per_clause["union_all"]` SELALU `None` — parser resmi SPIDER tidak bisa membedakan `UNION` dari `UNION ALL` secara struktural (poin 8 di atas), jadi tidak ada satupun jalur kode yang bisa menghasilkan angka 0/1 yang valid untuknya. Tapi outer exception handler di `evaluate_single_query()` (fallback untuk query yang gagal total dievaluasi) sebelumnya menulis `cm_per_clause={clause: 0 for clause in CLAUSES}` — termasuk `union_all: 0`, kontradiksi langsung dengan kontrak "selalu None" itu.

**Ditemukan saat:** investigasi dependency `src/dimensions/dim3_component.py` (2026-08-26) — Dimensi 3 secara spesifik mencari "klausa dengan penurunan skor terbesar", jadi kontaminasi ini bukan cuma soal kerapian data tapi berpotensi langsung menyesatkan kesimpulan Dimensi 3 kalau ada cukup banyak query yang gagal total dievaluasi karena alasan lain (bukan soal `UNION ALL`).

**Keputusan (2026-08-26):** fallback exception sekarang menulis `cm_per_clause={clause: (None if clause == "union_all" else 0) for clause in CLAUSES}` — `union_all` tetap `None` bahkan di jalur kegagalan total, klausa lain tetap `0` (itu tetap valid: query yang gagal total memang gagal juga di klausa-klausa itu).

**Alasan:** `None` dan `0` punya makna yang beda secara fundamental di sini — `0` berarti "sudah dicek, salah", `None` berarti "tidak bisa dicek sama sekali, oleh siapapun, kapanpun". Menulis `0` untuk `union_all` di fallback pura-pura mengukur sesuatu yang sebenarnya tidak pernah benar-benar diukur, dan karena `aggregate_cm()` cuma merata-ratakan nilai non-`None`, tiap query yang gagal total (karena alasan APAPUN, tidak ada hubungannya dengan `UNION ALL`) diam-diam menurunkan skor `union_all` — mengubahnya jadi proxy "berapa banyak query yang crash", bukan indikator kebenaran `UNION ALL`.

**Lokasi implementasi:** `src/metrics/esm_ex_cm.py`'s `evaluate_single_query()`, exception handler (sebelumnya baris ~320-324). Diverifikasi lewat sanity check: `aggregate_cm()` atas campuran hasil normal + hasil fallback tetap melaporkan `union_all: None`, tidak tercemar oleh entri fallback.

---

## 14. Dimensi 5: signature raw_logs + satu kondisi, SLA dua level dengan diagnosis independen

**Konflik/ambiguitas (a) — signature:** stub asli `run_dimension_5(f1_score_sla: float, ex_score: float, precision: float, recall: float)` menerima angka yang SUDAH teragregasi, beda dari pola Dimensi 1-3 (`run_dimension_N(baseline_logs, graphrag_logs)` — agregasi dilakukan DI DALAM fungsi, dari raw_logs mentah).

**Keputusan:** ubah signature jadi `run_dimension_5(logs: List[dict], condition_label: str = "GraphRAG") -> dict` — raw_logs mentah untuk SATU kondisi (bukan sepasang baseline+graphrag seperti Dimensi 1-3), agregasi SLA & EX dilakukan di dalam fungsi.

**Alasan:** guide sendiri menulis Dimensi 5 sebagai diagnostik untuk "kondisi yang dianalisis" (satu kondisi, bukan perbandingan berpasangan seperti Dimensi 1-3) — beda sifat dari dimensi lain, jadi signature-nya secara alami beda juga. Konsisten dengan pola raw_logs-in yang sudah dipakai Dimensi 1-3, mengurangi kerja manual pre-agregasi yang nanti harus dilakukan `run_all_dimensions.py` (masih belum diimplementasi).

**Konflik/ambiguitas (b) — level SLA mana yang dipakai:** guide cuma menulis "F1-Score SLA" tanpa spesifik level (table atau column) — beda dari Dimensi 1.1 sendiri yang eksplisit membedakan dua level ini sebagai granularitas terpisah. Threshold 80% berlaku sama untuk berapa pun level yang dipilih, tapi tingkat keketatan (seberapa sering trigger) bisa sangat beda antara table-level (longgar) vs column-level (ketat).

**Keputusan:** hitung KEDUANYA, jalankan klasifikasi 4-kuadran PENUH (termasuk breakdown precision/recall) secara independen untuk masing-masing level — bukan cuma satu level yang dipakai untuk keputusan akhir. Kalau kedua level menghasilkan diagnosis yang beda, keduanya ditampilkan apa adanya + flag `levels_agree=False`, TIDAK ada aturan resolusi yang dikarang untuk memutuskan mana yang "benar".

**Alasan:** peneliti secara eksplisit meminta dua diagnosis independen (bukan satu level mendominasi), setelah didiskusikan opsi alternatif ("column-level saja yang menentukan, table-level cuma info tambahan"). Guide tidak mendefinisikan cara resolusi kalau dua level tidak sepakat — memaksakan resolusi (mis. "pakai yang lebih ketat") akan jadi aturan baru yang tidak ada dasarnya di guide (melanggar aturan anti-halusinasi Bagian 4 poin 1). Diverifikasi lewat sanity test: skenario di mana GraphRAG dapat tabel yang benar tapi cuma 1 dari 3 kolom yang dibutuhkan menghasilkan table-level F1=100% ("pipeline sehat") vs column-level F1=50% ("jarang terjadi, kemungkinan query sederhana") — dua diagnosis yang sungguh berbeda untuk data yang sama persis, membuktikan skenario ini bukan cuma teoretis.

**Lokasi implementasi:** `src/dimensions/dim5_bottleneck.py` (`_diagnose_level()` dipanggil dua kali dari `run_dimension_5()`, sekali per level, `levels_agree` dihitung dari perbandingan string diagnosis).

---

## 15. Dimensi 6: algoritma greedy step-wise untuk k_final, threshold 2 poin persen per langkah

**Konflik/ambiguitas:** guide Bagian 3 Dimensi 6 minta "baca pola transisi EX vs k" dan eksplisit melarang "cuma ambil EX tertinggi mentah-mentah", tapi tidak memberi angka untuk apa yang dihitung "signifikan" saat EX naik dari satu k ke k berikutnya, dan tidak memberi algoritma presisi untuk menentukan `k_final` dari pola itu — cuma tiga deskripsi kualitatif (diminishing returns, konsisten, context overload).

**Keputusan (2026-08-26):**
1. **Algoritma:** greedy/step-wise, bukan perbandingan ke EX maksimum global. Mulai dari `k` terkecil, terus maju ke `k` berikutnya SELAMA lompatan EX ke situ >= `STEP_THRESHOLD`. Begitu satu langkah gagal signifikan (termasuk kalau EX-nya turun), berhenti di `k` SEBELUM langkah itu — TIDAK lanjut lagi walau ada langkah signifikan lagi setelahnya (diverifikasi lewat sanity test: `{0:50, 1:51, 3:90, 5:91}` tetap berhenti di k=0 meski lompatan 1→3 sangat besar, karena langkah 0→1 sudah gagal signifikan duluan).
2. **`STEP_THRESHOLD = 2.0` poin persen** — dipilih supaya konsisten dengan threshold ΔQVT yang sudah WAJIB di guide Dimensi 4 (±2%), bukan angka baru yang berdiri sendiri tanpa preseden di guide manapun.
3. Pola "EX naik signifikan di semua transisi sampai k terbesar" (belum plateau dalam rentang k yang diuji) diberi label jujur `terus_naik_signifikan` — bukan salah satu dari 3 pola resmi guide, karena guide memang tidak mendeskripsikan skenario ini secara eksplisit.

**Alasan:** algoritma greedy/step-wise ini secara langsung merepresentasikan cara guide menjelaskan pola-polanya ("naik signifikan dari k=0→k=1 LALU stabil" — deskripsi berurutan per-langkah, bukan perbandingan ke titik global), dan secara alami menghasilkan ketiga pola resmi guide sebagai kasus khusus dari SATU aturan yang sama, tanpa perlu tiga pengecekan terpisah yang bisa saling kontradiksi.

**Lokasi implementasi:** `src/dimensions/dim6_ablation.py`'s `run_dimension_6()`. **Catatan:** modul ini murni interpretasi — `ex_per_k` harus diisi dari hasil run nyata `ablation.py` + evaluation resmi, yang belum pernah dijalankan (lihat `RESEARCHER_TODO.md`). Kode ini sendiri sudah diverifikasi lewat fixture sintetis untuk keempat pola (termasuk `single_k` dan guard `ex_per_k` kosong), sama seperti Dimensi 1/2/3/5 sebelumnya.

---

## 16. Validasi terhadap Spider dev set asli (2026-08-26): lulus, satu limitation data upstream ditemukan dan diterima apa adanya

**Konteks:** dataset SPIDER resmi lengkap (1034 dev queries, database SQLite per db_id) ditambahkan ke `data/spider_data/` (di luar git, lihat `.gitignore`). Ini kesempatan pertama untuk memvalidasi `src/metrics/esm_ex_cm.py` dan `src/metrics/sla.py` terhadap data Spider ASLI, bukan cuma sanity test SQLite sintetis (catatan "belum pernah divalidasi terhadap dev set asli" yang sebelumnya ada di beberapa tempat — poin 4, `CLAUDE.md` — SEKARANG SUDAH TIDAK BERLAKU, lihat hasil di bawah).

**Metodologi validasi:** round-trip test — `predicted_sql = gold_sql` untuk seluruh 1034 query dev set, jalankan lewat `evaluate_single_query()` (harus esm=1, ex=1 kalau parser/eval sehat) dan `compute_sla()` self-comparison (harus f1=1.0).

**Hasil:**
- **0 exception, 0 kegagalan ESM** dari 1034 query — parser resmi SPIDER (termasuk fix JOIN-keyword di poin 11) menangani seluruh kompleksitas SQL asli (subquery bersarang, multi-join, GROUP BY/HAVING) tanpa masalah.
- **42 "kegagalan" SLA — BUKAN bug, asumsi test yang salah.** Semuanya query `COUNT(*)`/`SELECT *` tanpa referensi kolom spesifik apapun — `extract_ground_truth_schema()` BENAR mengembalikan set kosong untuk kasus ini, dan `compute_sla()` memang didesain sengaja (keputusan lama, bukan baru) mengembalikan F1=0.0 untuk perbandingan set-kosong-vs-set-kosong (bukan "1.0 by convention"). Test round-trip saya yang salah asumsi, bukan kode yang salah — tidak ada perubahan kode.
- **2 kegagalan EX — ditemukan limitation data asli, BUKAN bug kode kita.** Satu baris di `data/spider_data/database/wta_1/wta_1.sqlite` (`player_id=212305`, kolom `last_name` berisi byte `b'Treyes Albarrac\xe3\x8dN'`, bukan UTF-8 valid — kemungkinan artefak konversi encoding saat dataset resmi dibuat) bikin `sqlite3`'s `fetchall()` throw `UnicodeDecodeError`. `eval_exec_match()` RESMI SPIDER (`external/spider_eval/evaluation.py`) menangkapnya lewat bare `except: return False` di sisi predicted — jadi query APAPUN yang menyentuh baris ini otomatis EX=0, walau SQL-nya benar. Terverifikasi affects persis 2/1034 query (0.19%), keduanya menyentuh tabel `players` di `wta_1` tanpa filter yang mengecualikan baris itu.

**Keputusan:** DIDOKUMENTASIKAN, TIDAK diperbaiki — baik di kode maupun di file database.

**Alasan:** dampaknya sangat kecil (0.19% dev set), dan "perbaikan" apapun (patch `eval_exec_match()` resmi, atau edit langsung byte yang rusak di file `.sqlite`) berarti hasil EX kita tidak lagi 100% comparable dengan paper/sistem lain yang mengevaluasi di dataset resmi SPIDER yang TIDAK dimodifikasi. Prinsip yang sama dengan keputusan EX order-sensitivity di poin 5 — comparability dengan literatur lebih diprioritaskan daripada memperbaiki keterbatasan kecil yang bukan berasal dari kode kita sendiri.

**Lokasi:** tidak ada perubahan kode. Script validasi (`validate_real_spider.py`) dijalankan sekali dari scratchpad session, tidak masuk repo (bukan bagian permanen dari test suite).

---

## 17. Bug fix: `_set_op_clause_match()` mengambil sub-query union/intersect/except SETELAH termutasi eval_exact_match() utama

**Ditemukan:** saat validasi Dimensi 3 terhadap data Spider dev set asli (lihat poin 16) — tabel CM per klausa menunjukkan `intersect`/`except` cuma ~96-97%, bukan 100%, padahal `predicted_sql = gold_sql` persis (round-trip test, harusnya selalu match). Diinvestigasi lebih dalam: dari 40 query dev set asli yang benar-benar pakai `INTERSECT`, **38 (95%) salah skor 0**; dari 31 query yang pakai `EXCEPT`, **29 (94%) salah skor 0** — walau predicted==gold persis.

**Root cause (diverifikasi langsung via reproduksi terisolasi):** `Evaluator.eval_exact_match()` resmi SPIDER memutasi in-place SEMUA list nested di dalam dict yang dioper kepadanya (bukan cuma level teratas seperti `select`/`where` — juga merambat ke sub-dict `union`/`intersect`/`except` yang tersimpan di dalam struktur SQL yang sama). `_set_op_clause_match()` (di `esm_ex_cm.py`) dipanggil SETELAH `eval_exact_match(p_sql, g_sql)` utama, dan sebelumnya mengambil sub-query lewat `pred_sql.get(key)`/`gold_sql.get(key)` — yaitu referensi ke dict yang SAMA yang baru saja termutasi. Perbandingan `eval_exact_match()` rekursif di dalam `_set_op_clause_match()` jadi membandingkan data yang sudah "termakan" sebagian, menghasilkan false-negative sistematis. Dikonfirmasi lewat reproduksi terisolasi: comparing pristine (belum tersentuh) deep copy dari sub-query yang SAMA persis memberi hasil match=True, comparing sub-query yang diambil setelah eval_exact_match() utama memberi hasil match=False -- pembeda satu-satunya adalah timing pengambilan referensi, bukan isi data.

**Keputusan (2026-08-26):** ambil deep copy (`copy.deepcopy`) dari `p_sql`/`g_sql`'s sub-dict `union`/`intersect`/`except` SEBELUM `eval_exact_match()` utama dipanggil (bukan sesudahnya), simpan di variabel lokal (`p_set_ops`/`g_set_ops`), dan oper salinan pristine itu ke `_set_op_clause_match()` — bukan mengambil ulang dari `p_sql`/`g_sql` yang sudah termutasi. `_set_op_clause_match()`'s signature diubah dari `(pred_sql, gold_sql, key, evaluator)` jadi `(pred_sub, gold_sub, evaluator)` supaya caller wajib mengoper sub-query yang sudah diekstrak, bukan dict induk + key (mencegah kesalahan yang sama terulang di masa depan).

**Alasan:** ini murni bug di kode custom thesis (bukan official SPIDER — official evaluator TIDAK punya fungsi untuk klausa union/intersect/except terpisah, `_set_op_clause_match()` seluruhnya ditulis untuk thesis ini, lihat CLAUDE.md "Atribusi kode"), jadi bebas diperbaiki langsung tanpa menyentuh `external/spider_eval/`. Dampaknya nyata: 6.9% dari dev set asli (71/1034 query) memakai UNION/INTERSECT/EXCEPT, dan hampir semuanya salah dilaporkan di CM sebelum fix ini.

**Verifikasi:** setelah fix, seluruh 40 query INTERSECT dan 31 query EXCEPT di dev set asli match sempurna (0 kegagalan, turun dari 38 dan 29). Regression check: skenario LEFT JOIN dan union_all fallback (poin 11, 13) tetap berfungsi normal setelah perubahan ini.

**Lokasi implementasi:** `src/metrics/esm_ex_cm.py` — `_set_op_clause_match()` (signature + docstring), `_evaluate_single_query_inner()` (penambahan `p_set_ops`/`g_set_ops` deep copy sebelum `eval_exact_match()` utama, dan 3 call site union/intersect/except diupdate).

---

## 18. Definisi Baseline: table-level retrieval (FINAL)

> **Pembaruan (2026-11-07, poin 38):** yang didefinisikan di sini sekarang disebut **GraphRAG 1-Stage**, salah satu varian metode peneliti. Definisi teknisnya tetap, tetapi varian ini bukan lagi baseline skripsi. Baseline skripsi = DAIL-SQL. Teks di bawah dibiarkan sebagai riwayat.

**Konflik/ambiguitas:** `CLAUDE.md` + `RESEARCHER_TODO.md` lama mencatat baseline "saat ini table-level retrieval, mungkin diubah ke full-schema bypass — diskusikan dulu". Selama belum diputuskan, tiap run raw_logs/ablation berisiko harus diulang kalau definisi berubah.

**Keputusan (2026-09-06):** Baseline skripsi = **table-level retrieval** (`src/retrieval/baseline.py`: top-k table selection + FK-path expansion + semua kolom tabel terpilih, tanpa pruning). Full-schema bypass (`use_full_schema_bypass` / `--full-schema`) tetap ada sebagai **mode ablation**, BUKAN baseline.

**Alasan:** table-level retrieval adalah kontras yang tepat untuk klaim skripsi (granularitas retrieval: table vs column). Full-schema bypass sebagai baseline utama membuat perbandingan token jadi tidak informatif (bandingan "kirim semua" vs "kirim sedikit" itu trivial).

**Lokasi implementasi:** tidak ada perubahan kode — `src/retrieval/baseline.py` sudah table-level. Dokumen di-update: `CLAUDE.md` ("Hal yang Jangan Diubah Tanpa Diskusi" + TBD list), `context/RESEARCHER_TODO.md` bagian 3 (di-check).

---

## 19. Recall/precision di `retrieval.py`/`baseline.py` = proxy internal, BUKAN SLA

**Konflik/ambiguitas:** `evaluate_schema_linking()` (`src/retrieval/retrieval.py`) dan `evaluate_table_linking()` (`src/retrieval/baseline.py`) menghitung "recall/precision" yang di-print saat run dan dipakai `sweep.py` untuk ranking F6. Tapi keduanya: (1) campur nama table + column jadi SATU set tanpa kualifikasi `table.column` (kolom `name` di dua tabel beda → kolaps jadi satu elemen), (2) ekstrak gold lewat token-matching terhadap known schema names, bukan SQL parser, (3) tidak dipecah table-level vs column-level. Semua itu yang justru diminta guide 1.1 untuk SLA yang benar, dan `src/metrics/sla.py` sudah mengimplementasikannya dengan parser resmi SPIDER.

**Keputusan (2026-09-06, opsi "Document only"):** biarkan fungsi proxy apa adanya (dipakai live di `pipeline.py`/`sweep.py`/`ablation.py` untuk progress + ranking sweep — mengganti perilakunya akan menggeser ranking F6 dan pilihan top-k, jadi TIDAK disentuh sekarang). Tambahkan warning docstring/komentar tegas di kedua fungsi + baris di `CLAUDE.md` bahwa **angka SLA yang dilaporkan di skripsi diambil dari `src/metrics/sla.py`, bukan dari fungsi proxy ini**. Tidak di-rename (ripple ke 4 file).

**Alasan:** proxy cukup sebagai sinyal relatif saat tuning dan konsisten dengan cara `sweep.py` sudah bekerja; risikonya hanya kalau seseorang salah melaporkannya sebagai SLA resmi. Dokumentasi eksplisit menutup risiko itu tanpa mengubah perilaku yang sudah tervalidasi.

**Lokasi implementasi:** komentar blok di `src/retrieval/retrieval.py` (di atas seksi "Schema evaluation"), docstring `evaluate_table_linking()` di `src/retrieval/baseline.py`, baris SLA di tabel "Evaluasi Metrik" `CLAUDE.md`.

---

## 20. Confound diagnostics read-only di `run_comparison()` (tidak mengubah metrik apapun)

**Konteks:** dua confound evaluasi yang sudah didokumentasikan (poin 5 = EX order-sensitivity; poin 11 = normalisasi outer JOIN untuk parsing) butuh data kuantitatif dari run asli, bukan cuma catatan naratif. Peneliti minta "document + affected-query counter", bukan metrik baru / bukan membalik keputusan lama.

**Keputusan (2026-09-06):** `pipeline.run_comparison()` menghitung dan menulis blok **CONFOUND DIAGNOSTICS** ke `outputs/tables/comparison_report.txt`, read-only:
- **EX order-sensitivity (poin 5):** per kondisi, jumlah query `ex_result==0` (order-sensitive resmi) tapi multiset baris hasil eksekusi match gold (order-insensitive), dipecah subset gold punya `ORDER BY`. "Likely false-negative" = tanpa `ORDER BY`. Plus asimetri GraphRAG−Baseline.
- **Outer JOIN (poin 11):** frekuensi `LEFT`/`RIGHT`/`FULL JOIN` di gold + prediksi tiap kondisi; dari prediksi outer-JOIN, berapa yang `ESM=1` tapi `EX=0` (kandidat "normalisasi parsing menutupi beda semantik nyata").

`_update_confound_diag()` punya try/except sendiri (gagal → skip sample itu, tidak ganggu raw_logs). Eksekusi SQL cuma dijalankan untuk sample yang minimal satu arm-nya sudah `EX=0` (biaya near-zero untuk mayoritas).

**Yang TIDAK berubah:** `esm_result`/`ex_result`/`cm_per_clause` di `data/raw_logs/*.json` — semua tetap 100% dari `esm_ex_cm.evaluate_single_query()` (evaluator resmi). Poin 5 tidak dibalik. `compare_execution_results()` diimplementasi tapi TIDAK pernah jadi sumber `ex_result`.

**Lokasi implementasi:** `src/experiments/pipeline.py` (`_new_confound_diag()`, `_update_confound_diag()`, `_format_confound_diag()`, dipanggil di `run_comparison()`), `src/utils/sql_execution.py` (`execute_sql()`, `compare_execution_results()` — diimplementasi penuh, dipakai HANYA di sini).

---

## 21. QVT variations: paraphrase ALAMI dari dev.json, bukan digenerate/disiapkan manual (mengganti keputusan 2026-08-15)

**Konteks:** keputusan 2026-08-15 (dicatat di `RESEARCHER_TODO.md`) bilang grouping variasi NL question untuk QVT (Dimensi 4) dikerjakan manual oleh peneliti di luar coding — waktu itu diasumsikan SPIDER dev set biasa tidak punya variasi NL question untuk SQL yang sama (asumsi ini juga tertulis literal di docstring lama `src/metrics/qvt.py`: "Ini TIDAK datang otomatis dari SPIDER dev set biasa").

**Ditemukan (2026-09-07), setelah dataset SPIDER asli tersedia di `data/spider_data/`:** asumsi itu SALAH. Proses anotasi SPIDER (penulis pertanyaan berbeda + langkah verifikasi paraphrase) menghasilkan banyak SQL yang punya >1 pertanyaan NL berbeda secara alami. Dicek langsung ke `dev.json` (1034 baris): mengelompokkan berdasarkan `(db_id, SQL text)` identik menghasilkan **470 grup dengan tepat 2 pertanyaan NL berbeda per grup** (tidak ada grup dengan 3+), mencakup **940/1034 baris (90.9%)** dev set. 94 baris sisanya SQL-nya unik (cuma 1 pertanyaan), di luar populasi QVT.

Contoh (`concert_singer`, SQL `SELECT count(*) FROM singer`):
- "How many singers do we have?"
- "What is the total number of singers?"

**Keputusan:** pakai paraphrase alami ini sebagai `N_i1, N_i2` untuk QVT (guide 1.6), BUKAN generate parafrase baru (LLM atau manual). Alasan:
1. Ini pertanyaan yang benar-benar ditulis manusia dengan intent yang sama — bukan sintetis (LLM-generated paraphrase punya risiko drift makna, dan menambah beban kerja peneliti tanpa perlu).
2. Cakupan 90.9% dari dev set sudah lebih dari cukup untuk populasi QVT yang representatif.
3. `predicted_sql`/`is_correct` (EX, sesuai poin 10) untuk tiap variasi bisa langsung diambil dari `data/raw_logs/{baseline,graphrag}_log.json` yang SUDAH diproduksi `run_comparison()` untuk keperluan Dimensi 1/2/3/5 — **tidak perlu jalankan pipeline terpisah/tambahan** untuk QVT sama sekali, tinggal join by `query_id`.

**Batasan yang harus disebut di metodologi:**
- `m_i` (jumlah variasi per query) selalu tepat 2, tidak pernah lebih — lebih kasar dari contoh ilustratif guide (m=5). `skor_i` cuma bisa 0, 0.5, atau 1.
- Populasi QVT cuma 940/1034 (90.9%) dev set — 94 query dengan SQL unik tidak pernah dievaluasi variance-nya.
- **Syarat teknis join:** `query_id` di raw_logs ("dev_XXXX") adalah posisi baris di `dev_data` SAAT `run_comparison()` jalan (lihat `pipeline.py` sekitar baris 648-652 & 782) — hanya identik dengan posisi asli di `dev.json` kalau `sample_ratio=1.0` (TANPA subsampling). Builder script mem-verifikasi `len(raw_logs) == len(dev.json)` sebelum join dan berhenti dengan pesan error kalau tidak sama, supaya tidak diam-diam menghasilkan pairing yang salah.

**Lokasi implementasi:** `src/experiments/build_qvt_variations.py` (script baru — `build_groups()` mengelompokkan `dev.json`, `join_with_raw_logs()` menjoin ke raw_logs per kondisi, tulis `data/qvt_variations/{baseline,graphrag}_qvt.json`). Diverifikasi dengan fixture raw_logs sintetis (full 1034 baris, EX acak) di scratchpad — output 470 query x 2 variasi per kondisi sesuai kontrak `src/metrics/qvt.py`, dan dua guard rail (raw_logs belum ada; raw_logs ke-subsample) diuji menghasilkan pesan error yang jelas, bukan crash/silent-wrong-output. Docstring `src/metrics/qvt.py` yang lama (klaim "tidak datang otomatis") sudah diperbaiki.

**Dampak ke `RESEARCHER_TODO.md`:** sub-tugas "grouping" untuk `data/qvt_variations/` sudah selesai secara kode (tinggal dijalankan). Yang masih jadi tanggung jawab peneliti/GPU: menjalankan `pipeline.py --baseline --sample 1.0` di Kaggle (blocker yang sama dengan Dimensi 1/2/3/5), lalu jalankan `build_qvt_variations.py`.

---

## 22. Penghapusan `few_shot_same_db_first` — provably dead code, bukan cuma inert

**Konteks:** `retrieve_few_shot_examples()` (`src/generation/few_shot.py`) punya mode `few_shot_same_db_first=True` yang, kalau aktif: (1) over-fetch pool `few_shot_k * 4` kandidat by cosine similarity dulu, (2) mempromosikan kandidat yang `db_id`-nya sama dengan pertanyaan saat ini ke depan top-k, walau similarity-nya lebih rendah dari kandidat cross-DB yang tergeser. Docstring lama beralasan "Spider train/dev splits share database IDs, so same-DB examples are often the most relevant" — juga ditulis ulang di CLAUDE.md sebagai catatan metodologi yang harus disebut soal bias.

**Ditemukan (2026-09-12), saat menjelaskan alur few-shot retrieval ke peneliti:** asumsi "train/dev share database IDs" itu SALAH. Diverifikasi langsung: `dev.json` (20 database) dan `train_spider.json` (140 database) **disjoint total** — 0 `db_id` overlap. Ini bukan kebetulan di split kita, tapi properti struktural Spider sebagai *cross-domain* benchmark (definisi intinya: model harus generalize ke database yang belum pernah dilihat). Konsekuensinya, cabang `same_db` di kode **provably selalu kosong** untuk evaluasi Spider dev set manapun — bukan "kebetulan nol di run ini", tapi tidak mungkin pernah berisi apapun selama pipeline dievaluasi terhadap dev set standar dengan few-shot dari train set standar.

**Keputusan (2026-09-12):** hapus `few_shot_same_db_first` total (parameter config + logic rerank + over-fetch pool), bukan cuma didokumentasikan sebagai "inert". Alasan:
1. Kode yang tidak mungkin pernah menyala itu dead weight — nambah kompleksitas (pool `k*4`, extra `torch.topk` di kandidat lebih besar) tanpa efek terukur apapun di hasil.
2. Membiarkannya "didokumentasikan sebagai inert" berisiko sesi/peneliti berikutnya lupa konteks ini dan menganggapnya aktif — root cause (Spider cross-domain, disjoint by design) sudah permanen, bukan sesuatu yang bisa berubah nanti kalau dataset di-refresh.
3. Trade-off yang coba dijawab fitur ini (promosikan same-DB walau similarity lebih rendah, demi vocab schema yang identik) TIDAK PERNAH tervalidasi lewat ablation — bukan keputusan berbasis bukti, cuma asumsi desain yang gagal diverifikasi terhadap data asli.

`retrieve_few_shot_examples()` sekarang murni top-k by cosine similarity, tanpa parameter `db_id` (parameter itu jadi tidak terpakai setelah logic same-DB dihapus, jadi ikut dibuang dari signature). Ranking few-shot examples sekarang: 100% cosine similarity pertanyaan, titik.

**Lokasi implementasi:** `src/generation/few_shot.py` (`retrieve_few_shot_examples()` disederhanakan, docstring modul diperbaiki), `src/core/config.py` (field `few_shot_same_db_first` dihapus dari `PipelineConfig`), `src/experiments/pipeline.py` + `src/experiments/ablation.py` (call site disesuaikan, `db_id` tidak lagi dioper ke `retrieve_few_shot_examples()`), `CLAUDE.md` (baris config table, "Few-shot: sumber data & bias", dan "Hal yang Jangan Diubah Tanpa Diskusi" diperbaiki — klaim "train/dev berbagi db_id" dikoreksi jadi "disjoint total").

**Update (2026-09-12, sama hari):** `notebooks/compiled/graphrag_text2sql.ipynb` (versi Kaggle-ready) DISINKRONKAN penuh terhadap `src/` saat ini, bukan cuma untuk `few_shot_same_db_first`. Notebook itu ternyata drift signifikan dari `src/` di banyak tempat (kemungkinan besar belum di-update sejak beberapa refactor terakhir). Yang diperbaiki di 9 cell (config, generation, few_shot, sweep, baseline, pipeline helpers, + 3 cell run):
- `predictions_file` default `"predictions.txt"` → `"outputs/predictions/predictions.txt"`; `bnb_compute_dtype` `torch.bfloat16` → `torch.float16`; `max_new_tokens` `200` → `256`; field `token_output_weight` (hilang total) ditambahkan.
- `_clean_sql()`: guard pemotong teks-setelah-SQL yang hilang ditambahkan (`_cut` regex); fix alias-stripping yang tidak membuang `table.column` prefix dari klausa WHERE/GROUP/ORDER/HAVING/LIMIT yang dipertahankan.
- `generate_sql_with_token_count()` (T_in/T_out) ditambahkan — notebook lama cuma punya `generate_sql()` tanpa hitung token.
- `sweep.py`: metrik heuristik lama (`recall_weighted_f1` ad-hoc) diganti F6 (β=6, arxiv 2501.17174) yang sudah dipakai `src/experiments/sweep.py`; export CSV yang hilang ditambahkan.
- `baseline.py`: `evaluate_table_linking()` diganti ke versi schema-aware (stopword-filtered, sama seperti `evaluate_schema_linking()`) dari versi lama raw-token-overlap; fix FK annotation (`from_col in this_cols`, bukan cuma truthy check) supaya tidak salah arah; fix bug `top_k_tables=0` yang dulu diam-diam fallback ke `top_k=3` alih-alih "semua tabel" (`_all_table_nodes()` ditambahkan).
- `pipeline.py`: `run_official_evaluation()` ditambahkan JOIN-keyword normalization (`normalize_join_keywords_for_parsing`/`normalize_sql_file_for_parsing`, di-port dari `src/utils/sql_normalize.py`) supaya prediksi `INNER`/`CROSS`/`LEFT`/`RIGHT`/`FULL JOIN` tidak bikin parser resmi SPIDER crash saat evaluasi Kaggle (poin 11) -- notebook lama tidak punya normalisasi ini sama sekali.
- **Konsekuensi yang perlu disadari:** `prune_path_nodes()` DIPANGGIL di versi notebook lama (`run_single`/sweep) tapi TIDAK dipanggil di `src/experiments/pipeline.py`/`sweep.py` saat ini (lihat open item terkait di bawah; DIPUTUSKAN di poin 25: fungsinya dihapus). Sync ini bikin notebook ikut TIDAK memanggilnya lagi (match `src/` current) -- artinya retrieval jadi kurang selektif dibanding sebelumnya (bridge node dari path-trace tidak lagi dibuang). Ini regresi nyata, bukan cuma cosmetic, kalau dibandingkan ke perilaku notebook SEBELUM sync ini. Perlu diputuskan terpisah: wire `prune_path_nodes()` balik ke `src/` + notebook, atau terima kondisi ini.
- **TIDAK di-port:** sistem `data/raw_logs/*.json` + evaluasi ESM/EX/CM inline (`src/metrics/esm_ex_cm.py`) + confound diagnostics. Sesuai `requirements.txt` ("Pipeline utama... jalan di Kaggle... metrics/dimensions... dijalankan secara lokal"), notebook ini scope-nya tetap retrieval+generation+official-eval saja. **Catatan:** ini menyisakan pertanyaan terbuka -- `pipeline.py --baseline`'s `run_comparison()` (yang memproduksi `data/raw_logs/*.json`) SECARA NYATA memanggil `src.metrics.esm_ex_cm` inline di environment yang sama dengan LLM inference (jadi harus jalan di Kaggle juga), bertentangan dengan asumsi requirements.txt bahwa metrics selalu lokal. Belum diselesaikan di sini -- lihat open items.

Diverifikasi: seluruh 27 cell notebook (termasuk yang tidak diubah) tetap valid Python (`ast.parse`) kecuali 2 cell magic command (`%pip install`/`!wget`, sudah begitu dari awal), JSON notebook valid, tidak ada sisa referensi `few_shot_same_db_first`.

---

## 23. Dimensi 4: silang-ESM butuh raw_logs terpisah (data QVT sengaja tidak membawa ESM), populasi silang = yang lolos filter wajib

**Konflik/ambiguitas:** guide Bagian 3 Dimensi 4 langkah 6 minta "silangkan dengan ESM (apakah query yang tidak konsisten juga bermasalah di ESM)". Tapi:

1. Data QVT (`data/qvt_variations/*.json`) **tidak punya ESM sama sekali** — field `is_correct` di situ adalah **EX**, bukan ESM (keputusan poin 10, sengaja, supaya definisi "benar" konsisten di seluruh perhitungan QVT). Jadi langkah 6 tidak bisa dijawab dari data QVT saja.
2. Guide tidak mendefinisikan apa arti "tidak konsisten" dan "bermasalah di ESM" secara operasional, dan tidak bilang apakah query yang dibuang filter wajib (semua variasinya salah, guide 1.6(e)) ikut masuk silang atau tidak.
3. `build_qvt_variations.py` versi awal (poin 21) cuma menyimpan **canonical** `query_id` per grup (yang terkecil), membuang `query_id` anggota lainnya — padahal ESM perlu dilihat untuk SETIAP variasi, bukan cuma satu.

**Keputusan (2026-09-14):**

**(a) Signature `run_dimension_4()` diperluas dengan raw_logs opsional:**
```python
run_dimension_4(baseline_qvt_data, graphrag_qvt_data,
                baseline_logs=None, graphrag_logs=None)
```
Dua argumen terakhir HANYA untuk silang-ESM langkah 6. Kalau tidak dioper, `esm_cross` = `None` dan `print_dimension_4()` mencetak blok `[!] DILEWATI` yang menjelaskan kenapa. Langkah guide dilewati secara **terlihat**, bukan diam-diam hilang.

**(b) `build_qvt_variations.py` sekarang menyimpan `query_id` per VARIASI** (tambahan, bukan menggantikan `query_id` canonical di level grup). Field ini tidak dipakai `src/metrics/qvt.py` sama sekali — murni supaya Dimensi 4 bisa melihat `esm_result` tiap variasi di raw_logs. `dim4_robustness.py` melempar `ValueError` dengan pesan eksplisit kalau menemui file qvt_variations versi lama tanpa field ini, alih-alih diam-diam cuma melihat 1 dari m_i variasi.

**(c) Populasi silang-ESM = query yang LOLOS filter wajib QVT (`included=True`) saja.** Query yang semua variasinya salah itu **"konsisten salah"**, bukan "tidak konsisten" — dan memang sudah dibuang dari QVT by definition. Jumlah yang dibuang tetap dilaporkan terpisah (`n_excluded`) supaya tidak tersembunyi.

**(d) Definisi operasional dua sumbu, sengaja dibuat simetris:**
- "tidak konsisten" := `qvt_score < 1.0` (tidak semua variasi benar secara EX)
- "bermasalah di ESM" := tidak semua variasi grup itu punya `esm_result == 1`

**(e) Skala threshold:** `aggregate_qvt()` mengembalikan 0–1, jadi "±2%" dari guide dipakai sebagai `0.02` pada skala itu (2 poin persen), bukan `2.0`. Batas persis mengikuti tabel guide: `ΔQVT ≥ +2%` meningkat, `−2% ≤ ΔQVT < +2%` stabil, `ΔQVT < −2%` menurun — tidak ada celah/overlap.

**Alasan:**

(a) Alternatifnya adalah memaksa data QVT membawa ESM juga. Itu ditolak karena bertentangan dengan poin 10 (satu definisi "benar" untuk seluruh QVT, jangan dicampur) dan akan bikin file qvt_variations punya dua field korektnya yang gampang tertukar. Membaca ESM dari raw_logs — sumber aslinya — lebih jujur dan tidak menduplikasi data. Dibuat opsional supaya Dimensi 4 tetap bisa dijalankan standalone atas file qvt_variations saja (mis. saat cek cepat ΔQVT) tanpa memuat raw_logs penuh.

(c) Memasukkan query yang semua variasinya gagal ke kolom "tidak konsisten" akan salah secara konseptual — variance-nya justru NOL (konsisten gagal) — dan akan mengukur hal yang berbeda dari yang ditanya guide.

(d) Kalau dua sumbu pakai ambang yang beda bentuk (mis. QVT pakai "tidak semua benar" tapi ESM pakai "rata-rata ESM < X%"), tabel 2×2-nya jadi tidak apple-to-apple. Bentuk all-or-nothing yang sama di dua sumbu bikin silangnya bisa dibaca langsung.

**Catatan keterbatasan (dari poin 21, bukan baru):** dengan paraphrase alami dev.json, `m_i` **selalu tepat 2**, jadi `qvt_score` per query hanya bisa bernilai `1.0` (2/2 benar) atau `0.5` (1/2 benar) — query 0/2 dibuang filter. Artinya sumbu "konsisten vs tidak konsisten" di praktiknya adalah biner 2/2 vs 1/2. Kode tidak meng-hardcode `m_i = 2`, tapi interpretasi hasilnya harus sadar batasan ini. Sebutkan di bab metodologi.

**Verifikasi:** 7 test fixture sintetis — QVT hand-computed (termasuk filter wajib: 4 grup → M=3, 1 dibuang), batas threshold ±2% di 7 titik (termasuk persis `+0.02`, `-0.02`, dan `0`), kontingensi 2×2 hand-computed untuk kedua kondisi (memastikan grup yang difilter TIDAK ikut masuk), `esm_cross is None` saat logs tidak dioper, dan 4 error guard (qvt_data kosong, semua query difilter → re-raise dengan label kondisi, format qvt_variations versi lama, variasi hilang di raw_logs → dihitung `n_missing_in_logs`, tidak crash). Plus satu test end-to-end atas `data/spider_data/dev.json` ASLI (1034 baris → 470 grup, semuanya `m_i=2`) lewat `build_groups()` + `join_with_raw_logs()` sungguhan dengan raw_logs sintetis — memastikan kontrak builder ↔ dim4 nyambung.

**Lokasi implementasi:** `src/dimensions/dim4_robustness.py` (implementasi penuh, `run_dimension_4()` + `print_dimension_4()`, menggantikan stub `raise NotImplementedError`), `src/experiments/build_qvt_variations.py` (`join_with_raw_logs()` menambahkan `query_id` per variasi), `src/metrics/qvt.py` (blok format data di docstring diperbarui + catatan bahwa `query_id` dalam variasi tidak dipakai modul itu), `CLAUDE.md` (status Dimensi 4), `context/DIMENSIONS_EXPLAINED.md` (bagian Dimension 4).

---

## 24. Orkestrasi 6 dimensi (`run_all_dimensions.py`): skip-dengan-alasan, gating Dimensi 5 dari Dimensi 2, `ex_per_k` manual untuk Dimensi 6

**Konflik/ambiguitas:** `run_all_dimensions.py` sebelumnya skeleton (`main()` raise `NotImplementedError`). Saat diisi, muncul empat hal yang guide tidak jawab:

1. Setiap dimensi punya prasyarat data BERBEDA (raw_logs, qvt_variations, ex_per_k) dan semuanya belum ada sampai run Kaggle selesai. Apakah file ini crash kalau salah satu belum siap?
2. Guide bikin Dimensi 5 **kondisional** ("hanya dijalankan jika pipeline belum optimal", trigger dari Dimensi 2 kondisi "EX rendah, ESM rendah"), tapi poin 14 sudah memutuskan `run_dimension_5()` sendiri TIDAK mengecek itu — gating-nya tugas pemanggil. Sekarang pemanggilnya ada, jadi gating harus diletakkan di sini.
3. Dimensi 6 butuh `ex_per_k` (EX per nilai k, skala 0–100). Tidak ada file manapun di project yang menyimpannya: `outputs/tables/ablation_results.csv` cuma punya recall/precision/token (lihat `_save_csv()` di `ablation.py`), dan EX per k dihitung oleh Spider `evaluation.py` yang dijalankan `_run_ablation_evals()` sebagai **subprocess** — outputnya ke stdout/log, tidak pernah machine-readable.
4. Dimensi 1 satu-satunya yang butuh `PipelineConfig` (untuk μ), dan `src/core/config.py` `import torch` — yang tidak ada di environment evaluasi lokal.

**Keputusan (2026-09-17):**

**(a) Skip-dengan-alasan, bukan crash.** Tiap dimensi dijalankan dalam wrapper yang mengembalikan `status` ∈ `{"ok", "skipped", "error"}`. `"skipped"` = prasyarat data belum ada (kondisi NORMAL di tahap ini) dengan `reason` yang menyebut file yang kurang + perintah persis untuk memproduksinya. `"error"` = exception tak terduga (bug). Satu dimensi gagal TIDAK membatalkan lima lainnya. **Exit code 1 hanya untuk `"error"`** — "data belum ada" exit 0, supaya file ini aman dijalankan kapan saja cuma untuk melihat status kesiapan.

**(b) Gating Dimensi 5 diletakkan di sini, sesuai guide.** Dimensi 5 dijalankan HANYA kalau `run_dimension_2()` mengembalikan `escalate_to_dimension_5=True` (yaitu kuadran "EX rendah, ESM rendah" per poin 12). Kalau tidak, di-skip dengan alasan yang menyebut kombinasi Dimensi 2 yang terbaca. Flag `--always-dim5` menimpa gating itu. Dimensi 5 dijalankan untuk **dua kondisi** (Baseline dan GraphRAG) secara terpisah — bukan digabung jadi satu diagnosis — karena dimensi itu memang diagnostik satu-kondisi (poin 14).

**(c) `ex_per_k` dioper manual** lewat `--ex-per-k 0=45.2,1=52.1,3=54.0,5=53.8` atau `--ex-per-k-file` (JSON `{"0": 45.2, ...}`). Kalau tidak diberikan, Dimensi 6 di-skip dengan alasan yang menjelaskan kenapa angkanya tidak bisa diambil otomatis. **TIDAK** dibuat parser stdout Spider eval, dan `ablation.py` **TIDAK** diubah untuk menulis kolom EX — dua-duanya perubahan ke jalur eksperimen yang sudah jalan, di luar scope pengisian orkestrator ini (lihat open item D).

**(d) Dimensi 1 di-import LAZY**, terpisah dari lima import dimensi lain di top-level. Kalau `torch` tidak ada, Dimensi 1 di-skip dengan `reason` yang menyebut sebab persisnya (`config.py` baris 5, untuk satu default `bnb_compute_dtype`) + dua remedy (`pip install torch` versi CPU, atau jalankan di Kaggle). **Sengaja TIDAK** dibuat `PipelineConfig` tiruan/shim lokal yang meng-hardcode μ=3 — itu akan bikin sumber μ bercabang dua dan bisa drift dari `config.py` tanpa ada yang sadar (justru persis masalah yang poin 1 selesaikan). Lihat open item C.

**(e) Validasi skema raw_logs saat load.** `load_raw_logs()` memeriksa 12 field wajib guide Bagian 2 per baris dan melempar `ValueError` yang menyebut **path + index baris + query_id + daftar field yang hilang**. Alasan: tanpa ini, raw_logs yang malformed baru meledak jadi `KeyError` mentah di tengah dimensi ke-2 atau ke-3, tanpa petunjuk baris mana yang salah.

**Alasan (a):** file ini adalah satu-satunya tempat peneliti bisa bertanya "apa yang sudah bisa dijalankan sekarang?". Kalau crash di prasyarat pertama yang kurang, ia tidak pernah bisa menjawab pertanyaan itu — dan output "DILEWATI + alasan + perintah remedy" per dimensi justru berguna sebagai checklist kesiapan, bukan cuma penanganan error.

**Output:** `outputs/tables/dimensions_results.json` (semua return value dimensi + status, machine-readable untuk bikin tabel/plot skripsi) dan `outputs/tables/dimensions_report.txt` (teks laporan persis seperti yang dicetak ke stdout). `--no-save` untuk print saja.

**Verifikasi:** 9 test fixture sintetis end-to-end lewat CLI sungguhan (subprocess) — (1) skenario GraphRAG lebih baik: dim 2/3/4/6 OK dan dim5 di-skip dengan alasan "Dimensi 2 tidak escalate"; (2) skenario GraphRAG lebih buruk: dim2 escalate → dim5 JALAN untuk kedua kondisi; (3) `--always-dim5` menimpa gating pada fixture (1) yang sama; (4) `qvt_variations` hilang → cuma dim4 di-skip, dim2/dim3 tetap OK; (5) raw_logs malformed (2 field dihapus di baris ke-7) → pesan menyebut `baris ke-7` + `ex_result` + `cm_per_clause`, exit 0; (6) `--only 2 3` menghasilkan tepat 2 key; (7) `--ex-per-k-file` + validasi parsing `--ex-per-k`; (8) `--only 9` → error argparse bersih (bukan traceback) + file output tetap tertulis; (9) laporan penuh dicetak dan diperiksa manual. Dimensi 1 ter-skip di semua test karena `torch` memang tidak ada di environment lokal — itu jalur (d) yang bekerja sesuai rancangan, bukan kegagalan test.

**Lokasi implementasi:** `src/experiments/run_all_dimensions.py` (seluruh file ditulis ulang dari skeleton), `CLAUDE.md` (status orkestrasi + CLI quick reference).

---

## 25. Penghapusan `prune_path_nodes()` — dead code, dihapus (2026-09-19)

**Keputusan peneliti:** path pruning tidak dipakai lagi, fungsinya dihapus dari `src/retrieval/retrieval.py`.

**Latar belakang:** `prune_path_nodes()` (buang node perantara path-trace yang bukan direct hit/PK/FK) sudah tidak dipanggil oleh `run_single()`, `sweep.py`, `ablation.py` maupun notebook sejak `log.md` mencatat pemanggilnya dicabut. Sejak itu fungsinya cuma tersisa sebagai definisi tanpa pemanggil, sementara dokumentasi (`CLAUDE.md`, komentar `sweep.py`) masih menyebut "path pruning" seolah bagian pipeline — menyesatkan untuk bab metodologi.

**Yang berubah:** fungsi dihapus (grep: tidak ada pemanggil tersisa di `src/`); `CLAUDE.md` (deskripsi GraphRAG, diagram alur GraphRAG jadi 7 tahap, struktur file) dan komentar `sweep.py` disesuaikan. **Perilaku pipeline TIDAK berubah** karena fungsi itu memang tidak dijalankan.

**Yang perlu diingat di metodologi:** GraphRAG = two-stage retrieval + graph traversal (shortest path antar kolom terpilih; node jalur masuk konteks apa adanya). Selektivitas berasal dari `top_k_tables`/`top_k_columns`, bukan dari pruning. Node perantara dari traversal ikut dikirim ke LLM, jadi `avg_precision` proxy bisa lebih rendah dari desain awal.

**Notebook:** `notebooks/eval_pipeline.ipynb` (dulu di root, dipindah ke `notebooks/` 2026-09-26 dan versi lama di `notebooks/` ditimpa) ditulis ulang 2026-09-19 mengikuti `pipeline.py` saat ini — import `src.*`, unpack `run_single`/`run_single_baseline` 7/6 nilai, evaluasi in-process + `raw_logs`, confound diagnostics, normalisasi JOIN untuk cross-check Spider, walk-through per tahap. Ini menggantikan catatan "TIDAK di-port" di poin sebelumnya untuk notebook root tersebut.

## 26. Integrasi pipeline -> metrics -> 6 dimensi (`run_dimension_analysis()`), 2026-09-19

**Keputusan:** lapisan analisis dipasang ke akhir `run_comparison()` (`pipeline.py --baseline`) dan ke `eval_pipeline.ipynb` lewat SATU fungsi, `pipeline.run_dimension_analysis()`. Fungsi ini hanya mengorkestrasi (`build_qvt_files()` + `run_all()` + `save_dimension_outputs()`); logikanya tetap di `build_qvt_variations.py` dan `run_all_dimensions.py`, jadi CLI, pipeline, dan notebook tidak punya jalur berbeda yang bisa drift.

**Aturan yang dipasang:**
- `full_dev` (= `sample_ratio >= 1.0`) menentukan Dimensi 4: hanya pada run penuh QVT dibangun ulang dan Dimensi 4 dijalankan. Pada subsample Dimensi 4 dikeluarkan dari daftar (bukan sekadar di-skip), supaya `data/qvt_variations/` sisa run penuh sebelumnya tidak dipasangkan diam-diam dengan raw_logs yang berbeda.
- Analisis dibungkus `try/except` non-fatal di `run_comparison()`: jam-jam generation sudah tersimpan di raw_logs; kegagalan analisis tidak boleh terlihat seperti run gagal (jalankan ulang `run_all_dimensions.py`).
- Flag CLI baru: `--no-dimensions`, `--ex-per-k`, `--always-dim5`. `EX_PER_K` untuk Dimensi 6 tetap manual (open item D belum berubah).
- Refactor kecil pendukung: `build_qvt_variations.build_qvt_files()` (dipisah dari `main()`, perilaku CLI sama) dan `run_all_dimensions.save_dimension_outputs()`.

**Yang perlu diingat:** `run_comparison()` sejak awal menulis raw_logs ke `data/raw_logs/` tanpa memedulikan `sample_ratio` (menimpa run penuh sebelumnya bila `--sample < 1.0`); ini perilaku lama yang tidak diubah di sini. Notebook memakai `outputs/trial/` untuk run trial.

**Verifikasi (lokal, tanpa torch):** `run_dimension_analysis()` diuji dengan fixture 1034 query (run penuh: QVT terbentuk dan Dimensi 2/3/4/5/6 `ok`; subsample: Dimensi 4 tidak muncul walau ada QVT lama; run penuh dengan raw_logs subsample: Dimensi 4 `skipped`, tanpa crash). Dimensi 1 ter-skip lokal karena `torch` (open item C), akan jalan di Kaggle. Pipeline penuh belum pernah dijalankan end-to-end.

## 27. Seleksi kolom GraphRAG: global (bukan per n-gram), threshold + cap, traversal by node ID (2026-09-26)

**Masalah yang ditemukan:** run trial melaporkan precision proxy GraphRAG 16.9% vs Baseline 15.3% dengan recall sama-sama ~99.5% — GraphRAG praktis tidak memangkas apa pun. Dua penyebab di `retrieval.py`:
1. `retrieve_candidate_columns()` mengambil top-`top_k_columns` **per n-gram**, lalu meng-union. Pertanyaan 10 kata punya ~27 n-gram; kata umum ("how", "many", "are") tetap dipaksa mengembalikan k kolom. Union-nya hampir seluruh kolom di top-k tabel, jadi `top_k_columns` tidak benar-benar membatasi apa pun.
2. `trace_schema_paths()` mencocokkan `d["column"] in detected_columns` — **nama** kolom, di seluruh DB. Kolom `id`/`name` di tabel lain (bahkan yang tidak lolos Stage 1) ikut masuk.

**Keputusan (mengubah perilaku retrieval inti):**
- Tiap kolom diskor dengan **max cosine lintas n-gram**; kolom dengan skor `< semantic_similarity_threshold` dibuang; lalu maksimal `top_k_columns` kolom dipertahankan untuk **seluruh pertanyaan**. `top_k_columns` adalah **cap, bukan target** (`min(k, jumlah lolos threshold)`); `top_k_columns=0` = threshold-only tanpa cap.
- **Fallback:** kalau tidak ada yang lolos threshold, 1 kolom terbaik dipertahankan supaya schema tidak pernah kosong.
- `retrieve_candidate_columns()` / `semantic_schema_linking()` sekarang mengembalikan **node ID** (`db.table.kolom`), dan `trace_schema_paths()` mencocokkan node ID persis. Caller (`pipeline.py`, `ablation.py`, `sweep.py`, notebook) tidak perlu berubah karena hanya meneruskan hasilnya.
- Cabang threshold lama (`top_k_columns=0`, ambil 1 kolom terbaik per n-gram) dihapus, digantikan skema di atas.

**Sweep:** `semantic_similarity_threshold` jadi dimensi ketiga (`SIM_THRESHOLD_VALUES = [0.0, 0.3, 0.4, 0.5]`; 0.0 = tanpa threshold). `run_sweep_and_get_best()` sekarang mengembalikan **3-tuple** `(tables, cols, threshold)` (`pipeline.py` dan notebook sudah disesuaikan). Sweep juga melaporkan diagnostik selektivitas `avg_cols_sent / avg_cols_available` (kolom yang dikirim vs total kolom di tabel kandidat Stage 1); nilai mendekati 1.0 = kolom tidak dipangkas. `ablation.py` sekarang ikut menyalin threshold ke cfg-nya (sebelumnya hanya `top_k_*`).

**Yang perlu diingat:**
- Threshold 0.35 belum terkalibrasi untuk BGE-M3 — nilainya harus dibaca dari sweep, bukan ditebak. Sweep memilih dengan F6 (recall 36× precision), yang cenderung memilih setelan terlongar; baca kolom precision dan `sent/avail` sebelum memutuskan.
- Angka proxy sebelum/sesudah perubahan ini **tidak sebanding** (perilaku retrieval berubah). `top_k_columns`/threshold di `config.py` masih TBD sampai sweep dijalankan ulang di Kaggle.
- Proxy `_parse_gold_elements` masih memecah SQL tanpa memisah `.`, jadi `T1.name` tidak dikenali sebagai `name` — bias proxy (bukan SLA) tidak diperbaiki di sini; SLA resmi tetap dari `src/metrics/sla.py` (poin 19).
- `notebooks/compiled/graphrag_text2sql.ipynb` (salinan compiled) TIDAK diperbarui dan masih berisi logika lama.

**Verifikasi (lokal, embedding palsu terkontrol):** cap global tidak pernah terlampaui berapa pun jumlah n-gram; threshold tinggi memberi < k kolom; fallback = tepat 1 kolom; `k=0` tanpa cap; kolom bernama sama di tabel lain tidak ikut masuk; jalur `sweep.py` (`_run_combination`, `_run_grid`, CSV) jalan. **Belum** diuji dengan BGE-M3/Spider asli.

## 28. Ablation 3 tahap (top-k persentase → few-shot → model), Baseline ikut few-shot (2026-09-26)

**Keputusan peneliti:** `config.py` diberi tiga grid — `top_k_frame = [0.4, 0.5, 0.6, 0.8]`, `few_shot_frame = [0, 1, 3, 5]`, `llm_model_frame` (Qwen2.5-Coder 1.5B/3B/7B/14B) — dan ablation dijalankan **bertahap**, pemenang tiap tahap dipakai tahap berikutnya. Baseline **tidak lagi zero-shot**: jumlah shot Baseline dan GraphRAG harus selalu sama.

**Yang diputuskan (jawaban peneliti atas pertanyaan desain):**
1. **Top-k jadi persentase**, bukan jumlah absolut, supaya budget retrieval ikut skala database. Tabel = `ceil(p × #tabel DB)`; kolom = `ceil(p × #kolom di tabel kandidat Stage 1)`; minimal 1; `0` = nonaktif (`retrieval.k_from_pct()`, dengan `round()` untuk kebisingan float: 0.6×5 harus 3, bukan 4). Field lama `top_k_tables`/`top_k_columns` diganti `top_k_tables_pct`/`top_k_columns_pct`; `PipelineConfig.validate()` menolak nilai di luar [0, 1] supaya angka absolut lama (mis. `3`) tidak diam-diam jadi "300%".
2. **Grid tahap 1 = cross product** tabel × kolom (16 konfigurasi GraphRAG). Baseline tidak punya tahap kolom → 4 konfigurasi, dan persentase tabelnya disimpan terpisah (`baseline_top_k_tables_pct`) — tiap pipeline dituning dengan caranya sendiri, bukan meminjam pemenang GraphRAG (itu akan bias melawan Baseline).
3. **Metrik pemilihan dipisah per tahap:** tahap 1 dengan **SLA** (tanpa LLM), tahap 2 dengan **EX**, tahap 3 dengan EX (+ token).

**Konsekuensi implementasi:**
- **Tahap 1 = `sweep.py`, tanpa LLM.** Karena SLA murni membandingkan himpunan `tabel.kolom` yang masuk prompt dengan gold schema, tahap ini tidak butuh generasi. Sweep sekarang memakai **SLA resmi** (`src/metrics/sla.py`: parser Spider, level tabel & kolom, macro-average) — bukan lagi proxy name-matching + F6 (poin 19, 27). Pemenang default = **F1 level kolom** tertinggi (seri → kolom terkirim lebih sedikit); `--rank-by` bisa diganti ke `col_recall` dll. `semantic_similarity_threshold` tetap di nilai config (peneliti tidak memasukkannya ke grid); `--thresholds` untuk ikut men-sweep-nya. `run_sweep_and_get_best()` sekarang mengembalikan **dict** `{field config: nilai}` (bukan 3-tuple). `main()` dan `run_sweep_and_get_best()` yang tadinya duplikat digabung ke `run_sweep()`.
- **Tahap 2 = `ablation.py`, EX in-process.** Tiap prediksi dinilai `esm_ex_cm.evaluate_single_query()` (evaluator yang sama dengan raw_logs), jadi `ablation_results.csv` punya kolom `avg_ex`/`avg_esm` dan `ablation_ex_per_k_{mode}.json` ditulis dalam format `--ex-per-k-file` → **menutup open item D** (opsi 2). CSV sekarang di-**merge** (baris mode lain dipertahankan) karena dua mode dijalankan sebagai dua proses terpisah. k bersama = EX rata-rata kedua mode tertinggi (seri → k lebih kecil), karena k harus satu untuk dua pipeline. Fallback `"SELECT 1"` saat generation error tetap dinilai (EX=0), sama dengan `run_comparison()`.
- **Tahap 3 = `pipeline.py --baseline --models all|<nama>`** → `run_model_comparison()`: `run_comparison()` sekali per model, output per model di `model_run_dirs()` (`outputs/models/<model>/`, `data/raw_logs/<model>/`, `data/qvt_variations/<model>/`), ringkasan `outputs/tables/model_comparison.csv` ditulis ulang tiap model selesai (aman terhadap timeout Kaggle). `run_comparison()` diberi parameter `out_dir`/`raw_logs_dir`/`qvt_dir` (default = path lama) dan mengembalikan ringkasan EX/ESM/token.
- **Baseline few-shot:** `run_single_baseline(..., few_shot_index=...)` memakai `build_few_shot_block()` — helper yang sama dengan `run_single()`, index sama, `cfg.few_shot_k` sama. `run_comparison()`, `run_baseline()`, `ablation.py`, dan notebook semuanya meneruskan index yang sama ke kedua arm. Catatan lama "Baseline zero-shot, selisih bercampur efek few-shot" di notebook tidak berlaku lagi.
- **Satu jalur retrieval per arm:** `retrieve_graphrag_schema()` (retrieval.py) dan `retrieve_baseline_tables()` (baseline.py) dipakai pipeline, ablation, sweep, dan notebook. Sebelumnya `ablation.py` punya salinan sendiri yang sudah menyimpang (Baseline `top_k_tables=0` → diam-diam 3). `column_nodes_to_schema()` / `table_nodes_to_schema()` dipindah dari `pipeline.py` (nama lama `_column_nodes_to_predicted_schema` dkk tetap ada sebagai alias untuk notebook).
- **Urutan konteks prompt deterministik:** `list(set(...))` di jalur GraphRAG dan `trace_table_paths()` diganti `dict.fromkeys(...)`. Urutan `set` string berubah antar proses Python (hash randomization), jadi urutan blok `CREATE TABLE` — dan akibatnya output greedy LLM — sebelumnya bisa berbeda antar run dengan config yang sama.
- **Override CLI** (`--tables-pct`, `--columns-pct`, `--baseline-tables-pct`, `--threshold`, `--few-shot-k`, `--llm-model`) di `pipeline.py` dan `ablation.py`, supaya pemenang tahap sebelumnya bisa dipakai di Kaggle sebelum di-commit ke `config.py`. Urutan prioritas: CLI > sweep otomatis > `config.py`.

**Yang perlu diingat di metodologi:**
- Grid tahap 1 bisa "datar" di kolom: kalau threshold similarity sudah memotong kolom di bawah cap persentase, menaikkan `top_k_columns_pct` tidak mengubah apa pun. Kolom `avg_cols_sent` vs `avg_cols_candidate` di `sweep_results.csv` menunjukkannya; pertimbangkan `--thresholds 0.0 ...`.
- F1 kolom cenderung memilih konteks lebih ketat daripada F6/recall (poin 27). Itu sesuai pilihan peneliti (trade-off token vs performa), tapi kalau EX tahap 2 jatuh karena recall, `--rank-by col_recall` adalah alternatif yang terdokumentasi.
- SLA memberi 0 pada query yang gold schema-nya kosong (mis. `SELECT count(*) FROM t`, limitasi `*` di `sla.py`). Nilainya sama untuk semua konfigurasi, jadi tidak mengubah ranking — hanya menurunkan angka absolut.
- Pemilihan k (tahap 2) dan model (tahap 3) dilakukan di dev set yang sama dengan yang dilaporkan — sebut sebagai keterbatasan (tidak ada split validasi terpisah di Spider publik).

**Verifikasi (lokal, fixture Spider sintetis 2 DB / 6 query, embedding & LLM palsu):** sweep menghasilkan 16 + 4 konfigurasi dan pemenang per mode; persentase benar-benar mengubah jumlah tabel/kolom terkirim; ablation dua mode ter-merge di satu CSV, Baseline k=0 → EX 0 dan k≥1 → EX 100 (few-shot benar-benar masuk ke prompt Baseline), `recommend_k` memilih k bersama; `run_model_comparison` menulis direktori per model + `model_comparison.csv`, semua prompt kedua arm berisi tepat k contoh; semua sel kode `eval_pipeline.ipynb` jalan (model default dan model non-default). **Belum** diuji dengan BGE-M3/Qwen/Spider asli. `notebooks/compiled/graphrag_text2sql.ipynb` tetap TIDAK diperbarui (poin 27).

## 29. De-semanticization pertanyaan untuk seleksi few-shot — tahap masking (2026-10-17)

**Masalah (diamati peneliti):** SQL output terpengaruh nama tabel/kolom/value dari contoh few-shot. Contoh dipilih by cosine similarity pertanyaan **mentah**, jadi yang terpilih cenderung yang *topiknya* mirip (sama-sama menyebut "singer", "country"), bukan yang *struktur SQL*-nya mirip.

**Keputusan peneliti:** ikuti Guo et al. (2023), *Prompting GPT-3.5 for Text-to-SQL with De-semanticization and Skeleton Retrieval* (arXiv:2304.13301), versi disederhanakan: kata domain di pertanyaan di-mask jadi `[MASK]`, dan contoh nanti dipilih berdasarkan kemiripan **skeleton**. LLM tetap menerima pertanyaan dan SQL contoh yang **asli** — skeleton hanya untuk seleksi. Tahap ini **masking saja**; retrieval berbasis skeleton belum disambung ke `few_shot.py` (dipikirkan belakangan). Sebelumnya sempat dicoba masking SQL contoh (bukan pertanyaan), dibatalkan sebelum di-commit.

**Implementasi (kode custom skripsi — bukan dari paper, bukan SPIDER):** `src/skeleton/masking.py`. Token di-mask kalau:
1. angka (POS `NUM` atau digit) — **bukan** `like_num`, karena itu ikut menandai ordinal (`second highest`);
2. value: di dalam entitas spaCy DAN ber-POS NOUN/PROPN, atau entitas NORP (`French`) — bukan "semua noun", karena itu menghapus `number`/`average`;
3. kata isi (NOUN/PROPN/ADJ/VERB/NUM) yang lemma-nya cocok kata di nama tabel/kolom DB pertanyaan itu sendiri (`table_names`/`column_names` di `tables.json`, word-by-word, tanpa sinonim);
4. di dalam tanda kutip (`'Fail'`, `"Homeland Security"`) — **tambahan di luar paper**, pengganti pencocokan isi DB yang dilewati. Sebelum aturan ini, 493 dari 903 pertanyaan ber-kutip masih membawa value yang tidak ter-mask.

`INTENT_WORDS` (number, total, count, average, max/min, sum, most/least, highest/lowest, order, distinct, different, have, be) tidak pernah di-mask oleh aturan 1–3. Alasannya data: di 1030/8034 pertanyaan train+dev, kata intent juga merupakan nama kolom DB-nya (`number` 463, `order` 138, `total` 78, `count` 41 — dari kolom seperti `Number_of_...`, `Order_ID`); lemma-match polos akan menghapusnya. `have`/`be` karena tabel seperti `Has_Pet`/`Is_male` (pola "have … but do not have" = `EXCEPT`). `first`/`last` sengaja TIDAK dilindungi — hampir selalu merujuk `first_name`/`last_name`.

**Penyimpangan dari spec peneliti (md) dan alasannya:**
- Stopword **tidak** dibuang dari kata skema: spaCy menandai `name` sebagai stopword, jadi `names` tidak akan pernah ter-mask. Tidak perlu juga — sisi pertanyaan hanya mencocokkan kata isi, jadi `in`/`of` di nama skema tidak pernah cocok apa pun.
- Tokenizer spaCy memecah `id` seperti kontraksi `I'd` (→ `i`, `d`); aturan khusus itu dihapus di `load_nlp()`. Tanpa ini kata skema berisi `i`/`d` dan skeleton rusak (`Find i[MASK] of`).

**Output:** `data/skeletons/{train,dev}.json` (`{db_id, question, skeleton, query}`, 7000 + 1034 pertanyaan), dihitung lokal (`python src/skeleton/masking.py`, ±20 detik) supaya Kaggle tidak butuh spaCy. Rata-rata 4.2 `[MASK]` per pertanyaan; 0.4% train / 0.2% dev tanpa `[MASK]` sama sekali.

**Keterbatasan yang perlu disebut di metodologi:**
- Noun yang bukan nama skema dan bukan entitas tidak ter-mask: value huruf kecil tanpa kutip (`dog`, `cat`, `fiat`), sinonim (`people` untuk tabel `person`), kata seperti `student` di DB yang tidak punya tabel student.
- Kata kerja domain ikut ter-mask kalau cocok nama tabel/kolom (`hire` dari tabel `hiring`, `won` dari `Winning_Pilot`).
- Angka-angka di poin ini (dan contoh Fig. 1 / skor EX di spec peneliti) dari paper belum dicek ulang terhadap paper asli.

**Verifikasi (lokal, Spider asli):** self-check di `masking.py` (contoh spec peneliti `What are the names of the singers who are not French?` → `What are the [MASK] of the [MASK] who are not [MASK]?`, kata intent selamat walau jadi nama kolom, `id` satu token, value berkutip ter-mask utuh, kutip possessive `singers'` bukan value) dijalankan tiap build. Di seluruh 8034 pertanyaan: 0 artefak tokenizer (satu-satunya `[MASK]` menempel adalah `150cm`), 0 value berkutip yang lolos.

**Langkah 1 — cek retrieval tanpa LLM (Kaggle, BGE-M3, 2026-10-17):** `src/skeleton/compare_retrieval.py`, hasil di `outputs/tables/skeleton_retrieval_check.json`. Untuk tiap pertanyaan dev, top-k contoh train diambil by kemiripan pertanyaan mentah (perilaku `few_shot.py` sekarang) vs skeleton, lalu SQL contoh dibandingkan dengan gold SQL dev. Kriteria lanjut (ditetapkan SEBELUM run): `struct_jaccard` k=3 naik dengan p < 0.05 DAN Fig. 1 terbalik. **Keduanya lolos:**

| k=3 (1034 dev × 7000 train) | pertanyaan | skeleton | Wilcoxon p |
|---|---|---|---|
| `struct_jaccard` (Jaccard fitur keyword SQL — proxy custom) | 0.442 | 0.635 | 1.3e-68 |
| `exact_struct` (set fitur identik) | 0.212 | 0.376 | 7.5e-34 |
| `same_hardness` (`eval_hardness` resmi SPIDER) | 0.449 | 0.570 | 1.6e-19 |

- Konsisten di k=1 (0.461 → 0.656) dan k=5 (0.430 → 0.621).
- Fig. 1: pertanyaan Q1~Q2 = 0.498 < Q1~Q3 = 0.823; skeleton Q1~Q2 = 0.922 > Q1~Q3 = 0.728 — arah sama dengan paper.
- Contoh terpilih hampir seluruhnya berbeda: overlap top-k hanya 2.6% / 5.2% / 6.8% (k=1/3/5), top-1 beda di 1007/1034 pertanyaan. Ini perubahan besar pada isi prompt, jadi EX bisa bergeser ke dua arah.
- Kenaikan `struct_jaccard` per hardness (k=3): easy +0.241, medium +0.218, hard +0.149, extra +0.100 — struktur query sulit (subquery, set operation, JOIN berlapis) kurang terlihat dari kata intent di permukaan.

**Batasan interpretasi:** `struct_jaccard`/`exact_struct` adalah proxy struktural custom, bukan EX, dan menghukum bentuk SQL yang setara (`min(x)` vs `ORDER BY x LIMIT 1`). Retrieval by pertanyaan mentah kadang menang (query identik dari domain berbeda, J=1.00), dan contoh dengan topik mirip juga membawa petunjuk schema linking — jadi kenaikan proxy belum menjamin kenaikan EX. Tidak ada kebocoran data uji: skeleton dev hanya memakai pertanyaan dev + schema DB-nya (tersedia saat inferensi); hardness dari gold SQL hanya untuk analisis.

**Langkah 2 — integrasi (2026-10-17):** `cfg.few_shot_selection` (`"question"` | `"skeleton"`, CLI `--few-shot-selection`, nilai lain ditolak `validate()`). Default awalnya `"question"` sampai A/B EX langkah 3 memutuskan. **Update 2026-10-19 (poin 30):** peneliti menetapkan default `"skeleton"`; `"question"` tetap tersedia untuk A/B langkah 3.
- `build_few_shot_index(train_json, embed_model, cfg)`: mode `skeleton` meng-embed skeleton train dari `cfg.skeleton_dir/train.json` (dicek sinkron dengan `train_spider.json`) dan menyimpan peta pertanyaan dev → skeleton. Contoh yang dikembalikan tetap `FewShotExample` asli, jadi **isi prompt tidak berubah** (`build_prompt()` tidak disentuh). Tanpa `cfg` = mode `question` (panggilan lama tetap jalan).
- `retrieve_few_shot_examples()` error kalau mode index ≠ `cfg.few_shot_selection`, atau pertanyaan tidak ada di `dev.json` skeleton — tidak ada fallback diam-diam ke pertanyaan mentah. Peta di-key teks pertanyaan: 1034 pertanyaan dev semuanya unik.
- Lima pemanggil (`pipeline.py` ×2, `baseline.py`, `ablation.py`, `eval_pipeline.ipynb`) mengoper `cfg`; GraphRAG dan Baseline tetap memakai index yang sama.
- `ablation.py`: `few_shot_selection` jadi kolom CSV dan bagian kunci merge; nama file mode `skeleton` diberi akhiran (`ablation_{mode}_skeleton_*`, `ablation_ex_per_k_{mode}_skeleton.json`), mode `question` memakai nama lama. Rekomendasi k hanya membandingkan baris dengan selection yang sama. Juga dicatat di `model_comparison.csv` dan `comparison_report.txt`.
- Tes lokal (encoder palsu, data Spider asli): `python tests/test_few_shot_selection.py` — mode `question` identik dengan perilaku lama, mode `skeleton` memilih contoh lain tapi prompt tetap berisi teks asli, mismatch/pertanyaan asing gagal keras, run A/B tidak saling menimpa, deteksi leak.

**Langkah 3 — A/B dengan LLM (belum dijalankan):** 4 run `ablation.py --sample 1.0 --k-values 3` (2 mode × 2 selection, subset dev identik karena sampling ber-seed), lalu `src/skeleton/compare_ab.py` → EX/ESM berpasangan (McNemar exact) + leak rate: prediksi yang memakai nama yang tidak ada di schema context/pertanyaannya sendiri tapi ada di contoh few-shot (custom, berbasis teks prompt; alias kolom seperti `AS cnt` ikut terhitung "unknown"). Hasil → `outputs/tables/skeleton_ab.json`.

## 30. Preprocessing GraphRAG tetap; yang dituning hanya threshold tabel & kolom (2026-10-19)

**Keputusan peneliti:** semua langkah schema linking GraphRAG yang lolos trial SLA (`notebooks/graphrag_sla_trial.ipynb`, rekap bagian 9) adalah **preprocessing wajib**, bukan konfigurasi yang bisa dipilih. Yang tetap jadi pilihan hanya `table_similarity_threshold` (T) dan `semantic_similarity_threshold` (K), default **0.60 / 0.70**.

| # | Preprocessing (default `config.py`) | Field |
|---|---|---|
| 1 | Normalisasi nama (`_`/camelCase → spasi, lowercase) | `normalize_identifier()` (selalu) |
| 2 | Teks embed = nama natural anotasi Spider (`StuID` → `student id`); SQL/DDL/node id tetap nama asli | `embed_natural_names=True` |
| 3 | Teks kolom = nama kolom saja, tanpa prefix tabel | `build_schema_index(include_table_in_text=False)` |
| 4 | n-gram 1-2 (awalnya 1-3, diubah di poin 32), buang n-gram yang diawali/diakhiri stopword | `max_ngram=2`, `query_stopword_mode="edge"` |
| 5 | Tanpa batas top-k%, hanya threshold yang menyaring | `top_k_tables_pct=top_k_columns_pct=0` |
| 6 | Value linking teks (exact match), tanpa angka | `use_value_linking=True`, `value_link_numbers=False`, `value_*` |
| 7 | Tabel tanpa PK disambung (`same_table`) di graph traversal | `connect_no_pk_tables=True` |
| 8 | Dari jalur traversal hanya kolom JOIN yang masuk prompt | `traversal_mode="fk_only"` |

**Bukti (rekap trial, T0.60/K0.70, SLA kolom resmi `sla.py`, dev penuh n=1034 untuk G1-G5):** G1 threshold saja P 37.7 / R 84.6 → G2 + stopword `edge` P 39.5 / R 84.0 → G3 + value linking teks P 40.1 / R 87.5 → G4 + angka P 39.8 / R 88.5 (ditolak: R +1.0 tapi lebih banyak FP, mis. tahun yang muncul di dua tabel) → G5 + `fk_only` P 42.3 / R 87.1 → G7 + sambung tabel tanpa PK + nama natural P 44.5 / R 91.8 (dilaporkan peneliti; ukuran sampel run itu belum dipastikan, ulangi dengan `SAMPLE_RATIO = 1`). Oracle traversal (anchor = kolom gold): `full` P 88.7 vs `fk_only` P 99.4, jadi `fk_only` menghapus hampir semua FP yang berasal dari traversal. 42 query dev bergold kosong selalu P = R = 0 di SLA resmi (batas atas recall 95.9%); notebook trial juga menampilkan `col_P_ne`/`col_R_ne` tanpa query itu, sebagai diagnostik, bukan angka yang dilaporkan.

**Konsekuensi implementasi:**
- Default `config.py` diubah ke nilai di tabel; flag-nya **tetap ada** hanya supaya `graphrag_sla_trial.ipynb` bisa mereproduksi trial G1-G7 (riwayat kontribusi tiap langkah, untuk bab hasil). `eval_pipeline.ipynb` hanya mengekspos T dan K.
- `sweep.py`: `best_config()` sekarang hanya mengembalikan `baseline_top_k_tables_pct`. Grid top-k% GraphRAG tetap dicetak untuk referensi, tapi tidak lagi ditulis balik ke `cfg` (termasuk `pipeline.py` tanpa `--skip-sweep`), karena akan melanggar preprocessing 5. Ablation tahap 1 (poin 28) untuk GraphRAG kini = tuning T/K di notebook trial.
- `traversal_graph()` (`retrieval.py`) membangun salinan graph sekali per graph; graph `schema.py` dan DDL tidak berubah (struktur graph tidak disentuh).

**Baseline ikut preprocessing teks schema (keputusan peneliti 2026-10-19):** Baseline = table-level retrieval (poin 18) yang meng-embed `"table <t> columns <c1> <c2> ..."`, jadi nama kolom ikut menentukan tabel yang terpilih. Supaya selisih GraphRAG vs Baseline murni dari cara retrieval (kolom + graph vs tabel), bukan dari kualitas teks schema, preprocessing 1-2 (normalisasi + nama natural) juga dipakai Baseline: `build_table_index(..., use_natural_names=cfg.embed_natural_names)`, nama natural disimpan di node graph tabel (`table_natural`, `columns[*].ColumnNatural`). DDL Baseline tetap nama asli. Preprocessing 3-8 khusus tahap GraphRAG (kolom, n-gram, value linking, traversal) dan tidak punya padanan di Baseline. **Update 2026-10-24 (poin 32):** seleksi tabel Baseline kini memakai n-gram + threshold yang sama dengan Stage 1 GraphRAG.

**Few-shot (keputusan peneliti 2026-10-19):** default `few_shot_selection = "skeleton"` (poin 29), sama untuk kedua pipeline. `few_shot_k` tetap dipilih lewat ablation tahap 2 (EX).

## 31. Bug fix DDL Baseline: arah FOREIGN KEY dan FK ganda antar tabel yang sama (2026-10-19)

**Masalah (ditemukan saat menguji nama natural Baseline):** `build_table_schema_context()` (`baseline.py`) menentukan tabel pemilik FK hanya dari **nama kolom** (`from_col in kolom tabel ini`). Graph tabel Baseline tidak berarah, jadi edge `Has_Pet — Student` terlihat dari kedua tabel; karena `Student` juga punya kolom bernama `StuID` (PK-nya), DDL `Student` ikut mendapat baris palsu `FOREIGN KEY (StuID) REFERENCES Has_Pet(StuID)`. Ini terjadi untuk setiap FK yang nama kolomnya sama dengan PK yang direferensikan, pola yang sangat umum di Spider. Bug kedua: `build_table_graph()` hanya membuat edge `if not G.has_edge(src, tgt)`, jadi tabel dengan beberapa FK ke tabel yang sama (`matches.winner_id`, `matches.loser_id` → `players`) hanya membawa FK pertama ke DDL.

**Bukan masalah dataset:** `tables.json` Spider benar; kesalahan ada di kode yang menulis DDL Baseline ke prompt. GraphRAG tidak terdampak (`build_schema_context()` mengecek PK di sisi tabel lain). SLA tidak terdampak (hanya himpunan kolom yang dihitung).

**Perbaikan:** edge FK menyimpan `fks = [{from_table, from_col, to_col}, ...]` (arah + semua FK antar pasangan tabel); DDL menulis baris FK hanya di tabel `from_table`. `from_col`/`to_col` lama tetap ada (FK pertama). Diuji dengan skema sintetis: tabel penghubung (`Has_Pet`), dua FK ke tabel yang sama, FK ke tabel sendiri (`employee.manager_id`), dan `trace_table_paths()` tidak berubah. `eval_pipeline.ipynb` sel 5b mencetak FK langsung dari `tables.json` di samping DDL Baseline untuk cek di data asli.

**Konsekuensi:** prompt Baseline dari run apa pun **sebelum** perbaikan ini memuat baris FK yang salah/kurang; EX Baseline lama tidak sebanding dengan run sesudahnya.

## 32. Seleksi tabel Baseline disamakan dengan Stage 1 GraphRAG; `max_ngram` 3 → 2 (2026-10-24)

**Keputusan peneliti:** sisi pertanyaan dan pemotongan Baseline disamakan dengan GraphRAG, dan n-gram dibatasi sampai **bigram** (trigram tidak diperlukan).

**Yang berubah:**
- `semantic_linking_table_level()` (`baseline.py`) tidak lagi meng-embed SATU pertanyaan utuh (`"query <pertanyaan>"`, top-k%). Sekarang: pertanyaan dipecah jadi n-gram (`cfg.max_ngram`, `cfg.query_stopword_mode`, fungsi yang sama dengan GraphRAG), skor tabel = max cosine lintas n-gram, tabel lolos kalau skor >= `cfg.table_similarity_threshold`; cadangan 1 tabel terbaik kalau tidak ada yang lolos. Tabel jalur FK (`trace_table_paths`) dan DDL semua-kolom tidak berubah.
- Pemotongan = threshold tabel yang SAMA dengan GraphRAG (satu field `table_similarity_threshold`). `baseline_top_k_tables_pct` default **0.6 → 0.0** dan kini hanya batas atas opsional (`0` = tanpa batas, arti yang sama dengan `top_k_tables_pct`). Kedua batas mati (pct 0 dan threshold <= 0) = semua tabel.
- `max_ngram` default **3 → 2**, berlaku global (satu field): Stage 1/2 GraphRAG, value linking (nilai sel > 2 kata tidak bisa lagi cocok), dan Baseline. `graphrag_sla_trial.ipynb` `MAX_NGRAM = 2`.
- `sweep.best_config()` kini selalu `{}`: tidak ada lagi persentase top-k yang ditulis balik untuk pipeline manapun. Sel sweep (3b) dihapus dari `eval_pipeline.ipynb`; `sweep.py` tetap ada sebagai referensi. Threshold tabel dituning di notebook trial.

**Yang tetap berbeda (sengaja):** unit yang dicocokkan. GraphRAG mencocokkan n-gram ke nama TABEL (Stage 1) lalu ke nama KOLOM (Stage 2); Baseline mencocokkan n-gram ke teks `"table <nama> columns <kolom...>"` dan mengirim seluruh kolom tabel terpilih. Definisi Baseline = table-level retrieval (poin 18) tetap berlaku; yang berubah hanya cara memilih tabelnya.

**Konsekuensi:**
- Angka SLA G1-G7 (dan G7 P 44.5 / R 91.8) dihitung dengan `max_ngram=3`; **harus dijalankan ulang** dengan `max_ngram=2` sebelum dilaporkan.
- Skor n-gram pendek terhadap teks tabel panjang (nama + semua kolom) tidak sebanding dengan skor terhadap nama tabel saja, jadi threshold 0.60 belum tentu optimal untuk Baseline. Baseline belum punya notebook trial sendiri: ukur dulu SLA tabel Baseline di beberapa threshold sebelum memakai angka bersama.
- Run Baseline lama (top-k% dengan satu embedding utuh) tidak sebanding dengan run sesudah perubahan ini.

## 33. Hasil bimbingan 2026-11-02: alur eksperimen, threshold manual, reduksi kolom/token apple-to-apple (2026-11-03)

**Arahan dosen pembimbing (ringkas):** ablation dipecah dua — threshold (tujuan: efisiensi token, dibaca bersama SLA) dan few-shot k (tujuan: EX); best config per eksperimen dipilih menurut tujuannya masing-masing; perbandingan Baseline vs GraphRAG = best setting vs best setting, dengan threshold tabel yang SAMA untuk Baseline; token consumption = total input prompt; analisis penghematan = column reduction vs token reduction vs EX; α TEP perlu justifikasi pricing Qwen (atau model terdekat) + disclaimer; sampling 20% boleh dengan justifikasi dan memperhatikan sampling bias.

**Keputusan peneliti:**
1. **Urutan:** ablation threshold (tanpa LLM) → ablation few-shot k (EX) → perbandingan utama Baseline vs GraphRAG di 6 dimensi → **terakhir** perbandingan model Qwen2.5-Coder **3B / 7B / 14B** (1.5B dibuang dari `llm_model_frame`), hanya dengan best config, kedua pipeline.
2. **Threshold dipilih manual oleh peneliti.** Kode/notebook hanya menjalankan eksperimen dan menyusun tabel. Pemilihan otomatis di `graphrag_sla_trial.ipynb` bagian 9b (recall tertinggi dengan precision ≥ `TARGET_P`) dihapus; diganti tabel GraphRAG `(T, K)` vs Baseline di T yang sama + sel `BEST_T` / `BEST_K` yang diisi peneliti (`best_thresholds.json` mencatat `rule = "dipilih manual oleh peneliti"`). Baris hijau `TARGET_P/TARGET_R` di rekap tetap ada sebagai penanda visual saja.
3. **Seleksi few-shot: `skeleton` langsung**, tanpa A/B `question` vs `skeleton` (poin 29 langkah 3 tidak dijalankan). Justifikasi = literatur (Guo et al., 2023) + cek retrieval tanpa LLM (poin 29 langkah 1). `compare_ab.py` tetap ada, tidak dipakai.
4. **α:** satu sumber global, `PipelineConfig.token_output_weight` (sementara tetap 3.0). Konstanta duplikat `MU = 3.0` di `src/metrics/token_consumption.py` dihapus; `compute_token_consumption()` kini wajib menerima `mu` dari caller (semua caller sudah mengoper `cfg.token_output_weight`). Nilai final dicari peneliti dari pricing Qwen.
5. **Sampling 20% = 20% per tingkat kesulitan (stratified).** Diimplementasi di poin 34 (ablation tetap di dev).

**Definisi apple-to-apple reduksi kolom/token (kode custom skripsi, bukan SPIDER):**
- **Berpasangan per query.** Kedua pipeline menjawab pertanyaan yang sama dengan template prompt yang sama (`build_prompt()`), few-shot index + `few_shot_k` + `few_shot_selection` yang sama — contoh few-shot dipilih dari pertanyaan, tidak bergantung retrieval, jadi isinya identik. Satu-satunya bagian prompt yang berbeda = blok DDL. Dipasangkan lewat `query_id`.
- **Threshold tabel sama.** Baseline hanya punya T (`table_similarity_threshold`, field yang sama dengan Stage 1 GraphRAG); K hanya ada di GraphRAG. Di ablation threshold, setiap baris GraphRAG `(T, K)` dibandingkan dengan SATU baris Baseline di T yang sama — mengganti K hanya menggeser sisi GraphRAG. Catatan: dengan T sama pun himpunan tabel bisa berbeda, karena Baseline mencocokkan n-gram ke teks `table + columns` dan GraphRAG ke nama tabel, lalu value linking / traversal GraphRAG bisa menambah tabel (poin 32). Ini bagian dari metode, dan dipisahkan lewat dekomposisi di bawah.
- **Kolom** = kolom yang benar-benar ditulis di DDL prompt = `predicted_schema` (`table.column`, lowercase, tanpa `*`). GraphRAG: kolom hasil retrieval + traversal + value linking; Baseline: semua kolom tabel terpilih (termasuk tabel jalur FK).
- **Token** dihitung dengan tokenizer LLM generasi pada string mentah (cara yang sama dengan `T_in` di `generate_sql_with_token_count()`), tiga level: `schema_tokens` (DDL saja), `token_input` = T_in (seluruh prompt — angka utama, sesuai arahan "total input prompt"), dan `T_in − schema_tokens` (bagian bersama; harus ≈ sama di kedua pipeline — selisih kecil mungkin dari tokenisasi di batas string). `token_output` TIDAK masuk reduksi (dihasilkan LLM, bukan konteks retrieval); hanya masuk T untuk TEP. Qwen2.5-Coder 3B/7B/14B memakai tokenizer yang sama, jadi hitungan token tidak bergantung ukuran model.
- **Reduksi = 1 − ΣGraphRAG / ΣBaseline** atas query yang sama (rasio total = rasio rata-rata karena n sama). Median reduksi per query dilaporkan di sampingnya — rata-rata rasio per query tidak dipakai sebagai angka utama karena didominasi query ber-prompt Baseline kecil (menjawab kekhawatiran "rata-rata bisa bias").
- **Kenapa reduksi token < reduksi kolom (identitas):** karena bagian non-schema sama, `reduksi T_in = reduksi schema_tokens × (Σschema_B / ΣT_in_B)`. Pangsa schema di prompt Baseline mengecil saat k naik (contoh few-shot menambah bagian bersama), jadi reduksi T_in mengecil dengan k walaupun reduksi kolom tetap. Reduksi schema_tokens juga tidak persis sama dengan reduksi kolom: baris `CREATE TABLE`, tipe kolom, dan baris `FOREIGN KEY` ikut dihitung.
- **Dekomposisi reduksi kolom:** `n_columns_tables_full` = kolom tabel-tabel di prompt kalau dikirim utuh. `(1 − total) = (1 − efek_pilihan_tabel) × (1 − efek_pemangkasan_kolom)`, dengan efek pilihan tabel = `1 − Σfull_G / Σcols_B` (bisa negatif: GraphRAG menyentuh tabel lebih banyak/lebar) dan efek pemangkasan = `1 − Σcols_G / Σfull_G`.
- **Prompt berisi seluruh DB** (fallback saat retrieval kosong, atau DB kecil) dihitung apa adanya, tidak dibuang; frekuensinya dilaporkan per pipeline (`n_columns == n_columns_db`).
- **Ablation threshold (tanpa LLM):** k belum dipilih, jadi token prompt diukur zero-shot (`prompt_tokens_k0`) bersama `schema_tokens`; di run akhir T_in diukur dengan k terpilih.

**Lokasi implementasi:** `src/utils/prompt_stats.py` (`columns_per_table()`, `prompt_stats()` → field raw_logs baru `schema_tokens`, `n_columns_db`, `n_columns_tables_full`), `src/metrics/token_reduction.py` (pairing, reduksi total & median, dekomposisi, full-schema rate), `result_tables.token_reduction()` / `token_reduction_by_difficulty()` (notebook `eval_pipeline.ipynb` bagian hasil + sheet Excel "Token Reduction"), `pipeline.py` `run_comparison()` dan sel loop `eval_pipeline.ipynb` (menulis field baru), `ablation.py` (field yang sama di `*_prompts_k*.jsonl` + `predicted_schema`, kolom CSV `avg_columns`, `avg_schema_tokens`, `table_threshold`, `column_threshold`), `graphrag_sla_trial.ipynb` (tokenizer CPU, kolom `cols_tables_full` / `schema_tokens` / `prompt_tokens_k0` di rekap, bagian 9b baru → `outputs/tables/sla_trial_vs_baseline.csv`, ikut ke sheet Excel "SLA Trial"). raw_logs lama tanpa field baru tetap terbaca (baris schema/dekomposisi dilewati). Tes: `python tests/test_token_reduction.py` (skema sintetis, tanpa model).

## 34. Ablation di dev set, sampel 20% stratified per difficulty (2026-11-03)

**Keputusan peneliti (menutup open item E):** kedua ablation (threshold dan few-shot k) dijalankan pada **pertanyaan dev set**; contoh few-shot tetap diambil dari **train set** (`train_spider.json`), seperti sejak awal. Opsi train set (proposal 3.8.3.6) tidak dipakai.

**Kenapa ini bukan kebocoran data:** contoh few-shot berasal dari train, dan train/dev tidak berbagi satu pun `db_id` (poin 22), jadi tidak ada pertanyaan uji, SQL gold, atau database uji yang masuk ke prompt.

**Keterbatasan yang WAJIB disebut di metodologi:** threshold T/K dan few-shot k dipilih dengan melihat hasil pada dev set, lalu perbandingan akhir Baseline vs GraphRAG juga dilaporkan pada dev set. Spider tidak menyediakan split validasi publik (test set tersembunyi), jadi konfigurasi terpilih bisa sedikit optimistis untuk dev. Mitigasi yang bisa disebut: (1) ablation memakai 20% sampel, sedangkan perbandingan akhir memakai 100% dev; (2) tujuan analisis adalah perbandingan relatif dua pipeline dengan konfigurasi yang sama (T sama, k sama), bukan klaim EX absolut; (3) grid yang diuji kecil (5 T × 5 K, 4 nilai k), sehingga ruang untuk overfit ke dev terbatas.

**Sampling (kode custom skripsi):** `src/utils/sampling.py`. "20%" = 20% dari **tiap** tingkat kesulitan: per tingkat `round(0.2 × n)`, minimal 1, diambil acak tanpa pengembalian dengan RNG `(seed, urutan tingkat)`. Tingkat kesulitan = `Evaluator.eval_hardness()` resmi SPIDER pada field `sql` di `dev.json` (gold SQL yang sudah di-parse pembuat Spider), label yang sama dengan `difficulty` di raw_logs. Dev Spider (easy 248 / medium 446 / hard 174 / extra 166) → sampel 20% ≈ 50 / 89 / 35 / 33 = 207 query. `distribution_table()` menampilkan proporsi dev penuh vs sampel (di notebook trial bagian 3b) sebagai bahan justifikasi sampling bias. Dengan stratifikasi, proporsi difficulty sampel sama dengan populasi (selisih hanya pembulatan), jadi bias yang tersisa hanya di dalam tiap tingkat (mis. distribusi database), dan itu disebut sebagai keterbatasan.

**Satu sampler untuk semua tempat**, jadi ratio + seed yang sama = query yang sama: `graphrag_sla_trial.ipynb` (default `SAMPLE_RATIO` 0.15 → **0.20**), `sweep.py`, `ablation.py`, `pipeline.py` `run_comparison()`, `baseline.py` `run_baseline()`, `eval_pipeline.ipynb`. `ablation_fewshot.ipynb` kini menjalankan `--sample 0.2` (sebelumnya 1.0). Ratio 1.0 = seluruh dev set, tidak berubah. **Sampel lama (acak, tidak stratified) tidak sama** dengan sampel baru: angka trial/ablation yang dijalankan sebelum 2026-11-03 tidak sebanding langsung.

**Tes:** `python tests/test_sampling.py` (skema mainan, parser + `eval_hardness` resmi SPIDER; kalau data nltk `punkt` belum ada di lokal, tes memakai tokenizer regex pengganti).

## 35. Trial threshold melacak EX, persentase tabel/kolom per DB, dan reduksi terhadap DDL penuh (2026-11-05)

**Keputusan peneliti:** ablation threshold juga mencatat EX, persentase tabel & kolom yang di-retrieve dari total database yang dipakai, serta reduksi kolom dan token terhadap DDL penuh database tersebut. Ini tracing tambahan, bukan aturan pilih: threshold tetap dipilih manual oleh peneliti (poin 33). Semua kode di bawah adalah kode custom skripsi; hanya skor EX yang berasal dari `eval_exec_match()` resmi SPIDER lewat `esm_ex_cm.py`.

**Definisi per query** (`_row()` di `graphrag_sla_trial.ipynb`, kedua pipeline dengan cara yang sama):
- `tables_sent` = jumlah tabel unik di `predicted_schema`; `tables_db` = jumlah tabel di database pertanyaan itu.
- `cols_sent` = jumlah kolom di `predicted_schema`; `cols_db` = jumlah kolom database itu, tanpa `*`.
- `schema_tokens_db` = token DDL penuh database; `prompt_tokens_k0_db` = token prompt zero-shot kalau DDL penuh yang dikirim.
- DDL penuh dibangun dengan `build_table_schema_context()` atas semua tabel DB. Satu string pembanding untuk GraphRAG dan Baseline, jadi angka reduksi kedua pipeline bisa dibandingkan langsung. Tokenizer sama dengan T_in (string mentah, poin 33).

**Agregasi per konfigurasi** (`full_db_summary()` di `src/metrics/token_reduction.py`):
- `tables_pct` = rata-rata per query dari `tables_sent / tables_db`; `cols_pct` = rata-rata per query dari `cols_sent / cols_db`. Setiap query berbobot sama, berapa pun ukuran DB-nya.
- `col_reduction` = `1 - Σ cols_sent / Σ cols_db`; `schema_red_db` = `1 - Σ schema_tokens / Σ schema_tokens_db`; `prompt_red_db` = `1 - Σ prompt_tokens_k0 / Σ prompt_tokens_k0_db`. Rasio total, sama seperti reduksi terhadap Baseline (poin 33).
- Karena beda agregasi, `1 - cols_pct` tidak harus sama dengan `col_reduction`: DB besar berbobot lebih di rasio total.
- **Kombinasi alternatif G8** (permintaan peneliti, sesudah run trial pertama): G7 tanpa stopword filter (`none`) dan dengan value linking angka (`teks+angka`), di pasangan `THRESHOLDS` dan, atas permintaan peneliti, juga di seluruh grid T x K (`GRID_PREPROC` di notebook; hapus G8 dari daftar untuk menghemat sekitar 25 run + EX). Di `Trial Thresholds` kedua preprocessing 2-stage dibedakan oleh kolom `Stopwords` dan `Value linking`, yang ikut dibekukan; bagian 9b membandingkan keduanya dengan Baseline di T yang sama, dan `BEST_PREPROC` mencatat preprocessing yang dipilih. Dua knob berubah sekaligus, jadi Δ terhadap G7 adalah efek gabungan, bukan efek satu langkah. Hanya dokumentasi; preprocessing tetap mengikuti poin 30 kecuali peneliti memutuskan lain.
- **Median** (`median_summary()`, keputusan peneliti): distribusi per query miring karena ukuran DB dan fallback seluruh DB. Tabel, kolom, dan token di prompt, ukuran DB, serta persentase dari DB dilaporkan dengan median di samping rata-rata. Kuartil sempat ditambahkan lalu dibuang atas permintaan peneliti. Rata-rata tetap dipakai untuk total, biaya, reduksi, dan TEP (median tidak bisa mengembalikan total). EX (0/1 per query) dan P/R SLA (macro-average, guide) tetap rata-rata saja. Outlier tidak dibuang karena merupakan perilaku dan biaya nyata.

**EX (bagian 9a notebook, `RUN_EX`, kode `src/experiments/trial_ex.py`):**
- **Zero-shot.** k belum dipilih pada tahap ini, dan tanpa contoh few-shot beda EX hanya berasal dari beda schema. Prompt-nya persis prompt yang dihitung di `prompt_tokens_k0`, jadi EX dan token di satu baris berasal dari prompt yang sama. EX absolut lebih rendah daripada run akhir (k > 0), jadi yang dibaca adalah perbandingan antar konfigurasi.
- **Semua baris rekap:** G1-G6 di pasangan `THRESHOLDS`, G7 di tiap `(T, K)`, Baseline di tiap `T`. Maksimum 36 konfigurasi × sampel 20%. G1-G6 hanya dokumentasi preprocessing untuk bab metodologi (kenapa tiap langkah dipakai atau ditolak); preprocessing tetap diputuskan di poin 30 dan tidak dipilih ulang dari angka ini.
- **Tiap prompt unik digenerate sekali** (greedy decoding deterministik), dengan cache JSONL `outputs/tables/sla_trial_ex_cache.jsonl`, sehingga run yang terputus bisa dilanjutkan. Generasi yang gagal dihitung salah, dihitung di `failed`, dan tidak disimpan.
- **Konsekuensi:** tahap threshold kini butuh GPU kalau `RUN_EX = True`; `RUN_EX = False` mengembalikan tabel tanpa LLM. EX ini dihitung di dev, jadi ikut dalam limitation poin 34 kalau dipakai sebagai bahan pertimbangan memilih threshold.

**Output:** kolom baru di `sla_trial_recap.csv`; `ex_G` / `ex_B` / `ex_delta` di `sla_trial_vs_baseline.csv`; sheet Excel trial threshold ada dua: `Trial Preprocessing` (riwayat preprocessing G1-G7 di satu pasangan `THRESHOLDS`, default `(0.50, 0.70)`, tanpa kolom Trial karena barisnya dibedakan oleh kolom pengaturan; baris G7 pada pasangan itu sengaja ada di kedua sheet supaya langkah nama natural ikut terdokumentasi) dan `Trial Thresholds` (G7 di tiap `(T, K)`, Baseline di tiap `T`, dengan kolom `Pipeline`). Perbandingan GraphRAG vs Baseline di T yang sama dan tabel Δ per langkah preprocessing (`preprocessing_steps()`, G5 dibanding G3 karena angka G4 tidak dipakai) tetap ditampilkan di notebook (bagian 9b dan 9a) dan `sla_trial_vs_baseline.csv`, tetapi tidak diekspor ke Excel, atas permintaan peneliti.

**Tampilan workbook (keputusan peneliti, berlaku untuk semua sheet; sebagian digantikan poin 40, label pipeline, sheet Info, dan judul sheet):** tabel `result_tables.py` memberi label pipeline `1-stage` (Baseline) dan `2-stage` (GraphRAG), jadi `eval_pipeline.ipynb` ikut berubah. Excel tidak menulis label G1-G7, seluruh teksnya berbahasa Inggris, tidak punya sheet `Info`, dan tiap sheet langsung dimulai dari tabel di baris 1 tanpa judul atau catatan. Akibatnya definisi metrik, nilai α, dan daftar sumber data tidak lagi ada di workbook, dan kolom alasan skip di sheet `Dimensions` dibuang karena teksnya berbahasa Indonesia (tetap ada di `dimensions_report.txt`). Kode, `raw_logs`, CSV, dan notebook trial tetap memakai baseline/graphrag dan id G1-G7.

**Tes:** `python tests/test_trial_tracing.py` (angka dihitung tangan, cache EX, tabel Excel, CSV lama tanpa kolom baru). Sel notebook belum dijalankan dengan Spider asli.

---

## 36. Alur tiga model: 1-Stage dan 2-Stage, metrik lalu dimensi, lalu simpan (2026-11-05)

**Keputusan peneliti:** eksperimen memakai tiga model Qwen2.5-Coder (3B, 7B, 14B), dijalankan oleh tiga orang yang hanya mengganti model di `eval_pipeline.ipynb`. Output harus berurutan: 6 metrik, lalu dimensi, lalu semua disimpan ke JSON dan Excel, per model dan gabungan.

**Penamaan:** menurut peneliti, `baseline` di kode adalah GraphRAG **1-Stage** dan `graphrag` adalah GraphRAG **2-Stage**. Nama file dan kunci data sengaja tetap (`baseline_log.json`, `graphrag_log.json`, kunci dimensi), karena dipakai di banyak modul. Tabel metrik baru memakai label 1-Stage dan 2-Stage. DAIL-SQL akan menjadi baseline baru dan belum diimplementasikan; saat itu definisi di poin 18 dan nama `baseline` di kode perlu ditinjau ulang.

**Enam metrik** mengikuti subbab `EVALUATION_ANALYSIS_GUIDE.md` Bagian 1: SLA, ESM, EX, CM, Token Consumption + TEP (subbab 1.5), QVT.

**Yang berubah:**
- `cfg.resolve_llm_model("14B")` mengubah nama pendek menjadi nama lengkap.
- `src/experiments/metrics_summary.py` (baru) menulis `metrics_results.json` dari raw_logs. Tidak ada formula baru. TEP dihitung dengan `compute_tep()` yang sama dengan Dimensi 1. QVT hanya dibaca kalau datanya dibangun dari raw_logs run itu, supaya file lama tidak terbaca.
- `run_metrics_analysis()` di `pipeline.py` membangun data QVT dan menulis metrik; `run_dimension_analysis(build_qvt=False)` memakai data QVT yang sama. `run_comparison()` kini juga menulis `hasil_skripsi.xlsx`.
- `eval_pipeline.ipynb`: semua model memakai folder `outputs/models/<model>/` (trial: `outputs/trial/models/<model>/`), **termasuk 7B yang sebelumnya menulis ke `outputs/` dan `data/raw_logs/`**. Sel kode dipendekkan dan diberi komentar per baris; logikanya dipindah ke `src/experiments/notebook_steps.py`, dan loop utama barunya terbukti menghasilkan raw_logs yang sama dengan sel lama (data uji kecil, LLM di-stub).
- Urutan notebook: tampilkan 6 metrik dalam satu tabel (`rt.metrics_summary_table()`, CM tetap per klausa) beserta rinciannya, tampilkan dimensi, baru simpan di sel terakhir. Hanya prediksi dan raw_logs yang disimpan lebih awal (Bagian 12), karena metrik dan dimensi membacanya dan hasil generate tidak boleh hilang kalau langkah berikutnya gagal. `run_metrics_analysis(save=False)` dan `compute_dimension_analysis()` menghitung tanpa menulis file hasil.
- Bug lama diperbaiki: `dim2_tables()` crash kalau ada tingkat kesulitan tanpa query (bisa terjadi pada sampel kecil).
- `export_excel.py`: sheet `M1`-`M6`, urutan sheet metrik -> dimensi -> rincian pendukung.
- `src/experiments/combine_models.py` (baru) menulis `hasil_gabungan.{json,xlsx}` dan memberi peringatan untuk model yang belum ada, run percobaan, dan commit/konfigurasi yang berbeda. Model yang sama muncul dua kali ditolak.

**Yang tetap:** format prompt, greedy decoding, formula metrik, skema raw_logs, dan `pipeline.py --baseline` tanpa `--models` (masih menulis ke `outputs/` dan `data/raw_logs/`, jadi tidak ikut digabung).

**Gabungan dengan poin 33-34:** `notebook_steps.py` memakai `stratified_sample()` dan menulis field `prompt_stats()` yang sama dengan `run_comparison()`; tabel reduksi kolom/token tampil di Bagian 13.7, sheet `Token Reduction` per model, dan `hasil_gabungan.xlsx`. Perbandingan tiga model dijalankan terakhir, dengan best config dari ablation (poin 33).

**Keterbatasan:**
- Dimensi 6 memakai EX per k dari `ablation.py`, yang dijalankan dengan satu model. Angkanya sama di ketiga model, dan sheet D6 diberi catatan tentang hal ini.
- Risiko hasil `ablation.py` tertimpa belum diperbaiki: run dengan sebagian `--k-values` menghapus baris k lain, dan nama file tidak memuat sample atau model.
- Alur ini baru diuji dengan raw_logs sintetis dan library ML yang di-mock, belum dengan GPU. Memori 14B di T4 belum diukur.

## 37. Latensi per tahap sebagai lampiran (2026-11-07)

**Keputusan peneliti:** semua tahap yang bisa diukur dicatat dan masuk Excel sebagai lampiran; yang dilaporkan di skripsi dipilih nanti. Latensi **bukan** salah satu dari enam metrik di `EVALUATION_ANALYSIS_GUIDE.md`, dan formula metrik yang ada tidak berubah. Ini kode custom skripsi, bukan bagian SPIDER.

**Yang dicatat:**
- **Per pertanyaan** (field `latency` di raw_logs, detik): 2-Stage `stage1_tables`, `stage2_columns`, `value_linking`, `traversal`; 1-Stage `table_linking`, `path_tracing`; keduanya `retrieval_search`, `build_ddl`, `few_shot`, `build_prompt`, `prompt_tokenize`, `llm_generate`, `sql_clean`, `count_t_in`, `proxy_eval`, `evaluation`, ditambah `retrieval_total` dan `end_to_end`.
- **Sekali per run** (`tables/latency_run.json`): baca data, graph, muat model, embedding schema (total dan per database), embedding training set, indeks value linking, evaluator, loop utama, evaluator resmi per varian, pembuatan data QVT, metrik, dimensi, simpan JSON/laporan, total waktu, GPU, dan puncak VRAM.
- **Turunan:** token output per detik, token input per detik generation, porsi retrieval dan generation terhadap end-to-end. Mean, median, dan P95 per tahap, keseluruhan dan per tingkat kesulitan.

**Definisi:** `end_to_end` = pencarian schema + DDL + few-shot + prompt + tokenisasi input + generation + pembersihan SQL. Evaluasi proxy, penghitungan T_in, dan evaluasi SQL tidak ikut, karena bukan bagian dari menjawab pertanyaan.

**Agar tidak bias:** statistik membuang pertanyaan pertama (pemanasan model) dan pertanyaan tanpa generate (`token_input = 0`), tetapi sheet per pertanyaan tetap menampilkan pertanyaan pertama. Indeks value linking dibuat saat setup, supaya tidak masuk latensi pertanyaan pertama tiap database; isi indeks dan hasil retrieval tidak berubah. `torch.cuda.synchronize()` dipanggil di batas tiap tahap saat pencatatan aktif. 2-Stage tetap selalu berjalan lebih dulu per pertanyaan. `gpu` masuk metadata, dan `combine_models.py` memberi peringatan kalau GPU antarmodel berbeda.

**Implementasi:** `src/utils/timing.py`. `timing.step()` tidak melakukan apa pun tanpa `collect()` aktif, jadi `ablation.py`, `sweep.py`, dan signature `run_single()` tidak berubah. Tampilan di `result_tables.latency_tables()` dan `latency_per_query()`, sheet `Latency` dan `Latency Per Query`, serta sheet `Latency` di `hasil_gabungan.xlsx`.

**Keterbatasan:** tahap yang sangat singkat tetap berderau; angka yang paling bisa diandalkan adalah total retrieval, generation, dan end-to-end. Waktu menulis Excel dan zip hanya dicetak di notebook, karena tidak bisa dicatat di dalam file itu sendiri. Masking skeleton berjalan lokal sebelum run, jadi tidak terukur. Jalur CLI `run_comparison()` mencatat latensi per pertanyaan, tetapi hanya sebagian tahap sekali-jalan. Belum diuji dengan GPU.

## 38. Nama tampilan: GraphRAG 1-Stage dan GraphRAG 2-Stage (2026-11-07)

**Keputusan peneliti:**
- **GraphRAG 1-Stage** (`baseline` di kode) dan **GraphRAG 2-Stage** (`graphrag` di kode) adalah **dua varian metode peneliti**, bukan baseline dan metode.
- **Baseline skripsi adalah DAIL-SQL (state of the art)**, yang dikerjakan nanti dan belum diimplementasikan.
- Nama "Baseline" dan "GraphRAG" di semua output diganti menjadi GraphRAG 1-Stage dan GraphRAG 2-Stage. Ini melanjutkan poin 36, yang baru mengganti label di tabel metrik baru.

**Yang berubah:** tabel notebook dan Excel, CSV evaluator resmi, teks interpretasi dan laporan dimensi, pesan konsol, serta teks ketiga notebook. Tabel konsol yang lebarnya tetap memakai singkatan `1S` dan `2S`.

**Yang sengaja tetap:** identifier dan kontrak kode, yaitu `baseline.py`, `run_single_baseline()`, `--baseline`, `--mode baseline`, `baseline_log.json`, kunci JSON `baseline` dan `graphrag`, kolom CSV `mode`, serta nama file `graphrag_sla_trial.ipynb`. Dokumen `context/` dan komentar kode juga tidak ditulis ulang. Mengganti semua itu tidak mengubah hasil, tetapi berisiko merusak pembacaan file antarmodul.

**Yang tidak berubah:** definisi teknis di poin 18, retrieval, prompt, dan semua formula. Di dokumen lama, "Baseline" berarti GraphRAG 1-Stage dan "GraphRAG" berarti GraphRAG 2-Stage.

**Status hasil saat ini:** semua metrik, dimensi, dan TEP yang dihasilkan kode membandingkan dua varian metode peneliti (2-Stage terhadap 1-Stage). Hasil ini belum merupakan perbandingan dengan baseline skripsi, jadi perbandingan terhadap DAIL-SQL tetap perlu ditambahkan (open item F).

## 39. Stage 1 GraphRAG 1-Stage disamakan dengan 2-Stage: head-to-head, varian sebagai ablation (2026-11-08)

**Temuan:** teks embed tabel berbeda antar varian. 2-Stage meng-embed nama tabel saja (`retrieval.build_schema_index`), sedangkan 1-Stage meng-embed `"table <nama> columns <kolom...>"` (`baseline.build_table_index`), dengan threshold tabel yang sama (0.60). Skor cosine n-gram pendek terhadap teks panjang lebih rendah, jadi threshold yang dituning untuk nama tabel terlalu ketat untuk 1-Stage dan banyak tabel gold jatuh ke fallback 1 tabel. Dugaan ini (belum terbukti, `raw_logs` belum ada) menjelaskan recall kolom 1-Stage 69.5% di bawah 2-Stage 89.5% pada trial awal, padahal 1-Stage mengirim semua kolom tabel terpilih. Poin 32 sudah mencatat risiko ini.

**Keputusan peneliti:** perbandingan utama harus head-to-head, jadi Stage 1 harus identik di kedua varian. Varian lain dijalankan sebagai ablation terpisah.

**Perubahan:**
- Field baru `baseline_embed_columns` di `PipelineConfig`, default `False`: 1-Stage meng-embed **nama tabel saja**, persis seperti Stage 1 2-Stage (nama natural Spider tetap dipakai di keduanya). `build_table_index(..., include_columns=...)` dipanggil dari `baseline.py`, `pipeline.py`, `ablation.py`, `sweep.py`, dan `notebook_steps.py`.
- `True` = varian **1-Stage+** (`"table <nama> columns <kolom...>"`), baseline tabel yang lebih kuat. Skornya terencerkan, jadi threshold tabelnya harus dituning sendiri.
- Flag CLI baru (berlaku di `pipeline.py` dan `ablation.py`): `--baseline-embed-columns true|false` dan `--value-linking true|false`.

**Ablation yang perlu dijalankan (satu faktor per run, semua tanpa mengubah faktor lain):**

| Run | `baseline_embed_columns` | `use_value_linking` | Menjawab |
|---|---|---|---|
| Utama (default) | False | True (2-Stage) | Perbandingan sesuai desain peneliti |
| Head-to-head murni | False | False | Selisih murni dari tahap kolom |
| 1-Stage+ | True (threshold dituning sendiri) | True | Baseline tabel yang lebih kuat |

**Catatan:** value linking tetap hanya ada di 2-Stage (poin 30), jadi run utama masih mengandung perbedaan itu. Run "head-to-head murni" yang mematikan value linking adalah pembandingnya. Semua varian menulis ke folder output yang sama kalau dijalankan tanpa memisahkan hasil, jadi simpan atau ganti nama `outputs/` dan `data/raw_logs/` antar run.

**Dampak ke hasil lama:** run yang dibuat sebelum perubahan ini memakai teks embed tabel dengan kolom, jadi tidak sebanding dengan run sesudahnya (SLA tabel dan kolom 1-Stage akan berubah).

## 40. Penggabungan `feat/three-model-eval` dengan `main` (2026-11-08)

**Konteks:** `main` (poin 35: trial threshold melacak EX, tabel Excel trial, label `1-stage`/`2-stage`) dan branch `feat/three-model-eval` (poin 36-39) mengubah `result_tables.py`, `export_excel.py`, `eval_pipeline.ipynb`, dan dokumen yang sama. Nomor poin 35 dipakai dua kali.

**Keputusan peneliti:**
- Penamaan pipeline di semua keluaran, termasuk Excel dan tes: **GraphRAG 1-Stage** dan **GraphRAG 2-Stage** (poin 38). Label `1-stage`/`2-stage` dari `main` tidak dipakai.
- Excel memakai susunan branch: sheet `Info` (sumber data, parameter, definisi), `Summary`, `M1`-`M6`, judul dan catatan per sheet. Sheet `Trial Preprocessing` dan `Trial Thresholds` dari `main` ditambahkan. Ekspor parsial tanpa `raw_logs` dan metrik (mis. hanya trial) tidak memuat sheet `Info`.
- Nomor poin 35 tetap milik `main` (dirujuk dari `token_reduction.py`, `trial_ex.py`, dan notebook trial). Poin branch digeser menjadi 36-39.

**Yang berubah di kode:** `export_excel.py` versi branch + dua sheet trial dan pembacaan `sla_trial_recap.csv` saja (pembacaan `sla_trial_T*_K*.csv` dan `sla_trial_vs_baseline.csv` dihapus, mengikuti `main`). `result_tables.py` memakai label branch dan isi `main` (kolom `Few-shot selection`, tabel trial dengan median dan EX, header reduksi). `tests/test_trial_tracing.py` disesuaikan: label, tabel tidak lagi harus di sel A1, dan workbook kosong hanya memuat `Info`.

**Belum diverifikasi:** `tests/test_few_shot_selection.py` gagal di mesin ini pada `test_question_mode_is_unchanged`. File yang menyentuh jalur itu tidak diubah oleh merge, tetapi belum dicek di HEAD sebelum merge karena data Spider tidak ikut ter-checkout. Notebook trial belum dijalankan setelah penggantian nama.

## Belum diputuskan / open items

### A. `LEFT JOIN` / `RIGHT JOIN` / `INNER JOIN` tidak didukung parser resmi SPIDER

✅ **Diselesaikan (2026-08-25) — lihat poin 11 di atas.** Ditemukan bahwa `INNER`/`CROSS JOIN` juga crash (bukan cuma `LEFT`/`RIGHT`), dan EX (bukan cuma ESM/CM) juga ikut rusak. Semua dinormalisasi ke `JOIN` polos HANYA untuk salinan teks yang di-parse — jalur in-process (`esm_ex_cm.py`) dapat fix penuh untuk semua join type; jalur subprocess (`evaluation.py` CLI) dapat fix penuh untuk `--etype match` tapi cuma `INNER`/`CROSS` untuk `--etype exec` (residual limitation, lihat poin 11 untuk alasan arsitekturnya). Teks asli di bawah dipertahankan sebagai catatan historis.

**Temuan (2026-08-08):** `process_sql.py`'s `parse_from()` cuma mengenali token `join` (bare), tidak ada branch untuk `left`/`right`/`inner`. Predicted SQL yang pakai keyword-keyword itu GAGAL di-parse (`KeyError: 'left'` dkk, sudah diverifikasi langsung), jatuh ke fallback `_empty_sql()` yang sama dengan predicted SQL yang benar-benar rusak → ESM=0 otomatis, EX biasanya ikut 0 (karena `p_val_units` jadi kosong).

**Dampak potensial:** karena Qwen2.5-Coder (atau LLM manapun) sangat mungkin menghasilkan `LEFT JOIN` secara alami (idiom SQL yang sangat umum, kadang justru pilihan yang lebih tepat secara semantik untuk pertanyaan "which X have no Y"), ini berpotensi jadi sumber false-negative yang LEBIH besar dan lebih sistematis daripada isu order-sensitivity di poin 5.

**Catatan teknis:** `INNER JOIN` → `JOIN` aman dinormalisasi sebelum parsing (100% setara secara semantik di SQL standar). `LEFT JOIN`/`RIGHT JOIN` TIDAK aman dinormalisasi ke `JOIN` biasa — keduanya mempertahankan baris yang tidak match dengan `NULL`, beda perilaku dari inner join, jadi normalisasi buta akan mengubah semantik yang diukur, bukan cuma perbaikan kompatibilitas parser.

**Status (historis, sebelum poin 11):** belum diputuskan mau diapakan (dibiarkan sebagai known limitation vs investigasi seberapa sering LLM benar-benar memakai keyword ini di praktik).

### B. `requirements.txt` vs `pipeline.py --baseline`: kontradiksi soal "metrics jalan di mana"

**Ditemukan (2026-09-12),** saat sync `notebooks/compiled/graphrag_text2sql.ipynb` (poin 22). `requirements.txt` menyatakan eksplisit: *"Requirements untuk evaluation pipeline (src/metrics/, src/dimensions/) — dijalankan secara lokal, bukan di Kaggle. Pipeline utama (src/core, src/retrieval, src/generation, src/experiments) jalan di Kaggle Notebook..."* — implikasinya `src/metrics/` tidak pernah perlu importable di lingkungan Kaggle.

**Tapi** `src/experiments/pipeline.py`'s `run_comparison()` (dipanggil via `python src/experiments/pipeline.py --baseline`, yang memproduksi `data/raw_logs/{baseline,graphrag}_log.json` — satu-satunya sumber data buat Dimensi 1/2/3/5 dan `build_qvt_variations.py`) memanggil `src.metrics.esm_ex_cm` (`evaluate_single_query`, `build_kmaps`, `build_schema_for_db`) **inline, di proses yang sama** dengan retrieval+generation LLM (yang wajib jalan di GPU/Kaggle). Ini berarti `src/metrics/esm_ex_cm.py` (dan transitif: `external/spider_eval/evaluation.py`+`process_sql.py`) **harus** importable di lingkungan Kaggle supaya `pipeline.py --baseline` bisa jalan sama sekali — bertentangan langsung dengan klaim `requirements.txt` di atas.

**Belum diputuskan:** apakah `requirements.txt`-nya yang perlu diperbarui (akui `src/metrics/esm_ex_cm.py` minimal harus ada di Kaggle juga untuk jalur `--baseline`), atau `run_comparison()`-nya yang perlu dipisah (pisahkan step retrieval+generation dari step evaluasi ESM/EX/CM+raw_logs jadi dua proses/dua environment berbeda, sesuai niat awal requirements.txt). Belum ada dampak konkret ke hasil manapun sejauh ini — cuma inkonsistensi dokumentasi/arsitektur yang perlu diklarifikasi peneliti sebelum run Kaggle sungguhan.

### C. `src/core/config.py` mengikat SELURUH lapisan dimensi ke `torch` demi satu default dtype

🟡 **Sebagian (2026-11-25, poin 49):** `import torch` di `config.py` sekarang opsional (varian opsi 3 tanpa menyentuh jalur GPU), jadi `PipelineConfig` bisa di-import tanpa torch. Belum dicek: apakah Dimensi 1 di `run_all_dimensions.py` sekarang jalan lokal (pesan skip torch di file itu belum diubah).

**Ditemukan (2026-09-17),** saat mengisi `run_all_dimensions.py` (poin 24).

`src/core/config.py` baris 5 `import torch`, dipakai HANYA untuk satu default field: `bnb_compute_dtype: torch.dtype = torch.float16`. Tapi `src/dimensions/dim1_efficiency.py` `import PipelineConfig` dari situ (untuk μ = `token_output_weight`), jadi **Dimensi 1 tidak bisa jalan di environment tanpa torch** — padahal `requirements.txt` menyatakan lapisan `src/metrics/` + `src/dimensions/` justru dirancang jalan LOKAL, bukan di Kaggle. Lima dimensi lain tidak terpengaruh (tidak ada yang butuh `cfg`).

Efek nyata: dijalankan lokal apa adanya sekarang, `run_all_dimensions.py` melaporkan `Dimensi 1: DILEWATI (torch tidak ada)` — dan Dimensi 1 itu yang menjawab RM1, hasil headline skripsi.

**Opsi:**
1. `pip install torch` versi CPU di environment lokal (paling cepat, tidak menyentuh kode; ~200MB untuk satu konstanta dtype).
2. Tambahkan `torch` ke `requirements.txt` — mengakui lapisan evaluasi memang butuh torch, konsisten dengan opsi 1.
3. Decouple `config.py` dari torch: simpan dtype sebagai string (`"float16"`) dan resolve ke `torch.dtype` di `generation.py` saat load model. Paling bersih secara arsitektur, TAPI menyentuh jalur GPU yang sudah jalan (`load_model_and_tokenizer()`) — perlu diuji ulang di Kaggle sebelum dipercaya.
4. Biarkan; jalankan Dimensi 1 di Kaggle bersama pipeline, lima dimensi lain lokal.

**Belum diputuskan.** Terkait erat dengan open item B (kontradiksi "metrics jalan di mana") — sebaiknya diputuskan bersamaan, karena dua-duanya soal batas environment lokal vs Kaggle untuk lapisan evaluasi.

### D. EX per k untuk Dimensi 6 tidak tersimpan machine-readable

✅ **Diselesaikan (2026-09-26) — opsi 2, lihat poin 28.** `ablation.py` menilai tiap prediksi in-process dan menulis `avg_ex`/`avg_esm` ke `ablation_results.csv` + `outputs/tables/ablation_ex_per_k_{mode}.json` (dipakai langsung oleh `--ex-per-k-file`). Teks asli di bawah dipertahankan sebagai catatan historis.

**Ditemukan (2026-09-17),** saat mengisi `run_all_dimensions.py` (poin 24).

`run_dimension_6()` butuh `ex_per_k` = `{0: EX, 1: EX, 3: EX, 5: EX}` (skala 0–100). Tidak ada file di project yang menyimpannya:
- `outputs/tables/ablation_results.csv` (ditulis `_save_csv()` di `ablation.py`) punya `avg_recall`, `avg_precision`, `avg_prompt_tokens`, `avg_output_tokens`, `avg_token_consumption`, `n_samples` — **tidak ada kolom EX/ESM**.
- EX per k dihitung `_run_ablation_evals()` dengan memanggil Spider `evaluation.py` sebagai **subprocess** per file prediksi; hasilnya ke stdout/log, tidak di-parse dan tidak disimpan.

Untuk sekarang `run_all_dimensions.py` menerima angkanya manual (`--ex-per-k` / `--ex-per-k-file`) dan men-skip Dimensi 6 dengan penjelasan kalau tidak diberikan (poin 24c).

**Belum diputuskan:** (1) tambahkan kolom `ex`/`esm` ke `ablation_results.csv` dengan cara meng-capture + parse stdout `evaluation.py` di `_run_ablation_evals()`; atau (2) pindahkan evaluasi ablation ke `esm_ex_cm.evaluate_single_query()` in-process (seperti yang sudah dilakukan `run_comparison()` di `pipeline.py`) supaya EX per k langsung tersedia sebagai angka, sekaligus menutup gap "`ablation.py` belum memproduksi raw_logs" yang sudah tercatat di CLAUDE.md; atau (3) biarkan manual — peneliti copy angka dari output Spider eval sekali saja setelah run ablation. Opsi 2 paling menyelesaikan akar masalah tapi menyentuh `ablation.py` yang jalan di Kaggle, jadi butuh konfirmasi peneliti dulu.

## 41. Review PR #17: tiga bug dan tampilan Excel `main` (2026-11-08)

**Tampilan workbook (keputusan peneliti, menggantikan bagian tampilan di poin 40):** susunan `main` dipakai lagi. Tidak ada sheet `Info`, tiap sheet langsung dimulai dari tabel di baris 1 tanpa judul atau catatan, dan label pipeline di semua tabel `result_tables.py` adalah `1-stage` (GraphRAG 1-Stage) dan `2-stage` (GraphRAG 2-Stage). Urutan sheet branch (`Summary`, `M1`-`M6`, dimensi, lalu rincian, latensi) tetap. Akibatnya catatan D6 (EX per k dari satu model) dan catatan latensi tidak ada lagi di workbook per model. Di `hasil_gabungan.xlsx` peringatan dan daftar run pindah ke sheet `Warnings`, dan catatan D6 ikut sebagai satu baris peringatan. Pesan konsol, teks notebook, dan teks dimensi tetap memakai nama poin 38.

**Bug yang diperbaiki:**
- **Trial notebook mengabaikan saklar teks tabel 1-Stage.** Bagian 7 dan 9 kini memakai `baseline_embed_columns` (`BASELINE_EMBED_COLUMNS` di bagian 3). `BASELINE_TEXTS` di bagian 9 bisa menjalankan nama saja (`GraphRAG 1-Stage | T..`) dan nama + kolom (`GraphRAG 1-Stage+ | T..`) di rekap yang sama; bagian 9b membandingkan dengan varian `BASELINE_EMBED_COLUMNS`.
- **Baris 1-Stage hilang dari sheet `Trial Thresholds`.** Branch mengganti id trial menjadi `GraphRAG 1-Stage | T..`, tetapi `sla_trial_tables()` hanya mengenali `Baseline | T..`. Kini keduanya dikenali. Rekap lama `Baseline | T..` ditampilkan sebagai `1-stage+`, karena sebelum poin 39 1-Stage selalu meng-embed nama + kolom.
- **Run percobaan menimpa raw_logs run penuh.** `model_run_dirs()` dengan `out_root` selain `outputs/` (percobaan, `outputs/trial/`) kini menaruh raw_logs dan data QVT di dalam folder model itu sendiri.
- **Gabungan model tidak memeriksa saklar varian.** `run_metadata()` mencatat `baseline_embed_columns`, `use_value_linking`, dan knob preprocessing lain (`VARIANT_KEYS`), dan `combine_models.py` memperingatkan kalau nilainya berbeda antar model. Hasil lama tanpa field ini terbaca `None`.

**Belum ditangani dari review:** latensi pertanyaan pemanasan bisa ikut statistik kalau pertanyaan pertama gagal, `torch.cuda.synchronize()` di tiap tahap, akhir baris campuran di `CLAUDE.md`, dan `tests/test_few_shot_selection.py` yang dilaporkan gagal (butuh data Spider).

## 42. Notebook trial dipecah: semua kombinasi preprocessing, dan grid threshold dengan saklar (2026-11-08)

**Keputusan peneliti:**
- `graphrag_sla_trial.ipynb` dipecah jadi dua notebook dan dihapus:
  - `notebooks/trial_preprocessing.ipynb`: **semua kombinasi** lima langkah preprocessing 2-Stage (stopword, value linking, traversal, tabel tanpa PK, nama embed) di satu pasangan (T, K), default T 0.50 / K 0.70. Default 2 x 3 x 2 x 2 x 2 = 48 kombinasi (`PREPROC_OPTIONS`; `remove` untuk stopword bisa ditambahkan). Menggantikan tangga G1-G8. EDA, walk-through, error analysis, statistik value linking, dan oracle traversal ikut di notebook ini.
  - `notebooks/trial_thresholds.ipynb`: grid T x K 2-Stage dengan **saklar on/off** preprocessing (`STOPWORD_FILTER`, `VALUE_LINKING`, `VALUE_NUMBERS`, `FK_ONLY`, `CONNECT_NO_PK`, `NATURAL_NAMES`; default = `config.py`), opsional `EXTRA_PREPROC` untuk preprocessing tambahan di grid yang sama, dan 1-Stage di tiap T. `BEST_T` / `BEST_K` / `BEST_PREPROC` tetap dipilih peneliti.
- **1-Stage di trial = nama tabel saja** (poin 39). Varian 1-Stage+ (nama + kolom) tidak dijalankan di trial; `BASELINE_TEXTS` dari poin 41 ikut hilang bersama notebook lama.
- Peneliti setuju 1-Stage di trial threshold dijalankan ulang, karena angka `hasil_trial.xlsx` lama memakai teks tabel nama + kolom.

**Implementasi:** kode bersama di `src/experiments/trial_steps.py` (kode custom skripsi): sampel stratified, gold schema (`extract_ground_truth_schema()`), satu baris per pertanyaan (SLA, kolom, token, DDL penuh; sama dengan `_row()` notebook lama), rangkuman per konfigurasi (`summarize()`, sama dengan `_summarize()`), run dengan cache, EX zero-shot (`ExScorer`, cache `sla_trial_ex_cache.jsonl` dipakai bersama kedua notebook), dan perbandingan 2-Stage vs 1-Stage di T yang sama. Tidak ada formula baru.

**Output:** `outputs/tables/trial_preprocessing_recap.csv` -> sheet `Trial Preprocessing` (semua kombinasi) dan `Trial Effects` (`preprocessing_effects()`); `outputs/tables/trial_thresholds_recap.csv` -> sheet `Trial Thresholds`; `trial_thresholds_vs_1stage.csv` (pengganti `sla_trial_vs_baseline.csv`). Rekap punya kolom `pipeline` (`graphrag`/`baseline`), jadi baris tidak lagi dikenali dari nama trial. `sla_trial_recap.csv` lama masih dibaca kalau dua file baru belum ada.

**Efek tiap langkah (`Trial Effects`):** untuk tiap nilai sebuah langkah, rata-rata EX, recall dan precision kolom (non-empty gold), dan token prompt atas semua kombinasi yang memakai nilai itu, ditambah selisih terhadap nilai pertama langkah itu di `PREPROC_OPTIONS` (acuan "mati"). Pada desain faktorial penuh, selisih ini sama dengan efek utama: rata-rata efek mengganti satu langkah sementara langkah lain bervariasi. Efek interaksi tidak dihitung; kombinasinya bisa dibaca langsung di `Trial Preprocessing`. Hanya angka, tidak memilih.

**Pembaruan (keputusan peneliti, setelah merge PR #17):** sheet `Trial Effects`, `preprocessing_effects()`, dan bagian efek di notebook preprocessing dihapus; bagian 10 notebook kini hanya mengurutkan kombinasi menurut EX. Di kedua sheet trial, kolom P dan R kolom (non-empty gold) dipindah tepat setelah EX, supaya EX dan SLA mudah dibandingkan. `Trial Thresholds` hanya membekukan `Pipeline`, T, dan K.

**Biaya:** 48 kombinasi x sampel 20% (sekitar 207 pertanyaan) = sampai sekitar 9.900 generasi untuk EX, dikurangi prompt yang sama. Belum diukur di Kaggle.

**Tes:** `python tests/test_trial_steps.py` (skema sintetis dengan SQLite untuk value linking, embedder palsu; gold schema ditulis tangan karena parser Spider butuh data NLTK). Sel kedua notebook juga dijalankan di data sintetis yang sama. Belum dijalankan dengan Spider asli maupun GPU.

## 43. Baseline DAIL-SQL: arsitektur asli, hanya LLM diganti, evaluasi sama dengan `eval_pipeline` (2026-11-11)

**Keputusan peneliti:**
- DAIL-SQL (Gao et al., 2023; `github.com/beachwang/DAIL-SQL`) dipakai **apa adanya** sebagai baseline skripsi. Konfigurasi = DAIL-SQL di `run_dail_sql.sh`: representasi `SQL` (CREATE TABLE seluruh DB dari `sqlite_master`), organisasi `QA`, pass 1 `EUCDISQUESTIONMASK` untuk SQL awal lalu pass 2 `EUCDISMASKPRESKLSIMTHR` (DAIL Selection, threshold skeleton 0.85), k = 9, embedding `all-mpnet-base-v2`, pool contoh `train_spider` + `train_others`, cleaner SQL `ask_llm.py`. Tidak dituning ulang ("best config" DAIL sendiri, dibandingkan dengan best config 1-Stage/2-Stage).
- Yang diganti hanya LLM: GPT-4 -> Qwen2.5-Coder sesuai `MODEL`, **untuk kedua pass** (SQL awal juga dari Qwen, bukan GPT-4/Graphix). Self-consistency tidak dipakai.
- Evaluasi mengikuti `eval_pipeline.ipynb` supaya semua metrik apple-to-apple.
- Pilihan B (dari diskusi 2026-11-11): DAIL punya notebook sendiri dulu; `eval_pipeline.ipynb` dan modul evaluasinya tidak diubah. Penggabungan tiga kondisi dalam satu run/Excel/dimensi menyusul (pilihan A).

**Implementasi (branch `feat/dail-sql`):**
- `external/dail_sql/`: salinan DAIL commit `2061f68` (2025-03-07) tanpa `.git`, `img/`, `results/`. **Tidak diubah**, sama seperti `external/spider_eval/`.
- `src/retrieval/dail.py` (kode custom): import paket DAIL (`utils`, `prompt`), dataset DAIL dengan path ke data skripsi dan `data/dail/`, lalu `run_single_dail()` per pertanyaan: pass 1 -> SQL awal -> `sql2skeleton()` -> pass 2 -> SQL final. Kelas prompt/selector DAIL dipanggil langsung (bukan lewat `generate_question.py`/`ask_llm.py`), jadi sampel stratified yang sama dengan run kita bisa dipakai dan pass 2 tidak butuh file hasil seluruh dev set. Generate: prompt mentah tanpa chat template, greedy, `cfg.max_new_tokens`, stop `;` (`dail_stop_strings`, mode completion DAIL `llm/chatgpt.py`), karena prompt DAIL diakhiri `SELECT `. Kalau SQL awal tidak bisa dibuat skeleton-nya, skeleton kosong dan dicatat (`pre_skeleton_error`).
- `src/experiments/dail_preprocess.py`: memanggil `schema_linking_producer()` DAIL apa adanya dengan path skripsi, menulis `data/dail/{train_spider_and_others.json, enc/*_schema-linking.jsonl}`, dan memeriksa jumlah baris linking = jumlah pertanyaan (DAIL mencocokkannya per posisi).
- `src/experiments/dail_steps.py` + `notebooks/eval_dail.ipynb`: alur seperti `eval_pipeline.ipynb`.
- `config.py`: field `dail_*` (nilai DAIL asli). Nilai yang sudah ada tidak berubah.

**Kesebandingan evaluasi:** `load_dev_questions()`, `write_gold_file()`, `load_model_and_tokenizer()`, `SqlEvaluator`, `_log_entry()` (skema raw_logs sama, ditambah field `dail`), `prompt_stats()`, agregasi `metrics_summary.py` (`_sla`, `_accuracy`, `_cm`, `_token`, `_qvt`, `_tep`), `build_groups()`/`join_with_raw_logs()` untuk QVT, `_run_spider_for()` untuk evaluator resmi, `Sheet` dari `export_excel.py`. Tidak ada formula baru.
- **Token:** T_in dan T_out = pass 1 + pass 2 (DAIL memanggil LLM dua kali); rincian per pass disimpan di `dail.passes`.
- **SLA:** `predicted_schema` = semua kolom DB (`tables.json`), karena DAIL mengirim seluruh schema. `schema_tokens` dihitung dari blok CREATE TABLE yang benar-benar masuk prompt DAIL.
- **TEP:** rumus yang sama dengan **DAIL-SQL sebagai B**, untuk 1-Stage dan 2-Stage, hanya kalau `baseline_log.json`/`graphrag_log.json` model yang sama ada dengan pertanyaan yang sama persis (query_id, db_id, gold SQL, urutan).
- **Latensi:** nama tahap sama (`build_ddl` = ambil CREATE TABLE, `few_shot` = masking + seleksi contoh, `build_prompt`, `prompt_tokenize`, `llm_generate`, `sql_clean`), dijumlah atas kedua pass; `retrieval_search` tidak ada (0). `build_prompt` diukur di sekitar `format()` DAIL lalu dikurangi `build_ddl` dan `few_shot` (`dail.finish_latency()`), supaya `end_to_end` tidak menghitung dua kali. Tambahan `dail_pass1`/`dail_pass2` (total per pass, tidak dijumlah ke `end_to_end`). Sekali-jalan: `dail_setup` (baca dev/train + linking, index mpnet kedua pass).
- **File terpisah:** `predictions/dail_predictions.txt`, `predictions/dail_prompts.jsonl`, `raw_logs/dail_log.json`, `tables/dail/` (`dail_metrics_results.json`, `hasil_dail.xlsx`, `spider_official_eval.csv`, `latency_run.json`), `qvt_variations/dail_qvt.json`. Tidak menimpa hasil 1-Stage/2-Stage.

**Dependensi:** run butuh `sentence-transformers`, `sql_metadata<3`, `sqlparse`, nltk `stopwords`. **`sql_metadata` 3.x mengubah API token dan membuat `sql2skeleton()` DAIL crash** (diverifikasi), jadi dipin ke 2.x. Preprocessing butuh Java + CoreNLP 2018-10-05, `stanford-corenlp`, `torchtext` (GloVe 42B ~5 GB), `bpemb`: dijalankan sekali di environment terpisah, hasilnya di-upload sebagai Kaggle Dataset (`DAIL_DATA_DIR`). **Diganti poin 44:** preprocessing jalan otomatis di notebook, tanpa GloVe/torchtext.

**Perbedaan yang harus ditulis di metodologi:** pool contoh DAIL = `train_spider` + `train_others` (1-Stage/2-Stage: `train_spider`); embedding seleksi DAIL = mpnet (bukan BGE-M3); DDL DAIL dari file `.sqlite`, SLA tetap dari `tables.json`; `max_new_tokens` 256 (DAIL 200) dan stop `;`; konfigurasi DAIL dicari untuk GPT-4, belum tentu optimal untuk Qwen.

**Tes:** smoke test lokal dengan kode prompt/selector DAIL asli, data Spider asli, linking sintetis, encoder dan LLM palsu (torch tidak ada di mesin lokal): prompt pass 1/pass 2 (9 contoh, diakhiri `SELECT `), skeleton SQL awal, cleaner, token per pass, latensi tanpa hitung ganda, raw_logs, metrik, TEP, tabel, dan Excel. **Belum dijalankan:** preprocessing asli (CoreNLP), mpnet asli, Qwen di GPU.

**Belum diputuskan (pilihan A):** satu run/Excel/`combine_models.py` untuk tiga kondisi, Dimensi 1-6 dengan DAIL, dan pasangan TEP yang dilaporkan.

**Ablation k DAIL (2026-11-13, permintaan peneliti):** `DAIL_K_SHOT` di `eval_dail.ipynb` (`cfg.dail_k_shot`) bisa diganti untuk mencoba k lain. Baseline skripsi tetap k = 9. Hasil k selain 9 disimpan di subfolder `dail_k<k>` (prediksi, raw_logs, tabel, zip `hasil_dail_<MODEL>_k<k>`), jadi tidak menimpa run k = 9 dan tidak dibandingkan otomatis dengan 1-Stage/2-Stage. Pada k = 0 hanya satu pass yang dijalankan: tanpa contoh, skeleton SQL awal tidak berpengaruh, sehingga pass 1 hanya mengulang prompt yang sama dan menggandakan token. Kode DAIL sendiri sudah mendukung k = 0 (`prompt_factory`); yang diperbaiki hanya pembungkusnya (`load_dail` tidak membungkus `get_examples` yang tidak ada di kelas zero-shot). Tes: `python tests/test_dail_k_shot.py`.

## 44. Preprocessing DAIL otomatis di Kaggle, tanpa GloVe/torchtext (2026-11-20)

**Masalah:** run pertama `eval_dail.ipynb` di Kaggle berhenti di `load_dail()` karena `data/dail/` (hasil preprocessing, poin 43) belum ada dan tidak ada di repo. Rencana poin 43 (preprocessing di environment terpisah, upload sebagai Kaggle Dataset) merepotkan karena butuh `torchtext` + GloVe 42B (~5 GB).

**Temuan dari kode DAIL sendiri:** `SpiderEncoderV2Preproc` (`utils/linking_process.py`) hanya memanggil `word_emb.tokenize()` dan `word_emb.tokenize_for_copying()`; vocab builder-nya dikomentari. Kedua method `GloVe` (`utils/pretrained_embeddings.py`) hanya memanggil CoreNLP (`tokenize`, `ssplit`, `lemma`). Vektor GloVe dimuat tapi tidak pernah dibaca, jadi tidak memengaruhi `sc_link`/`cv_link` yang dipakai masking DAIL.

**Perubahan (kode custom; `external/dail_sql/` tetap tidak diubah):**
- `src/experiments/dail_preprocess.py` tidak lagi meng-import `data_preprocess.py` DAIL (file itu meng-import torchtext di baris atas). Isi `schema_linking_producer()` dijalankan baris per baris dengan kelas DAIL yang sama, dan `GloVe(kind='42B', lemmatize=True)` diganti `CoreNLPTokenizer`: salinan persis `tokenize()`/`tokenize_for_copying()` (lemmatize=True) yang memanggil `annotate()` milik DAIL, tanpa memuat vektor. Hasil linking sama.
- Script memasang Java lewat `apt-get` kalau belum ada, mengunduh CoreNLP 2018-10-05 ke `data/dail_cache/` kalau `CORENLP_HOME` belum di-set, dan mengunduh nltk `stopwords` kalau belum ada. `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` di-set di awal script karena `corenlp-protobuf` dibuat dengan protoc lama dan ditolak protobuf >= 4 (diverifikasi).
- `dail_steps.load_dail(cfg)` menjalankan `dail_preprocess.py` sebagai proses terpisah (setelan protobuf tidak memengaruhi kernel notebook) kalau `DAIL_DATA_DIR` belum berisi hasil linking, menampilkan log-nya, lalu lanjut seperti biasa. Notebook: sel `RUN_PREPROCESS` dihapus, `stanford-corenlp` ditambahkan ke `pip install` setup. Butuh Internet = On; sekali per sesi Kaggle. Folder hasil boleh disimpan sebagai Kaggle Dataset supaya run berikutnya melewati langkah ini.

**Tes:** data Spider mini sintetis (1 DB, 2 dev, 2 train) dengan CoreNLP 3.9.2 (versi yang sama dengan rilis 2018-10-05, dari Maven Central, karena nlp.stanford.edu tidak bisa diakses dari mesin uji): token ter-lemma (`were held` -> `be hold`), `sc_link` (CEM/CPM/TEM), `cv_link` (`glebe`/`park` EXACTMATCH, `2014` NUMBER), jumlah baris cocok, `check_preprocessed()` lolos, server CoreNLP berhenti setelah proses selesai. Jalur `load_dail()` -> `run_preprocess()` juga dites. **Belum dijalankan:** unduhan CoreNLP dari nlp.stanford.edu dan `apt-get` Java di Kaggle, dan Spider asli (waktu proses belum diukur).

## 45. TEP dengan DAIL-SQL sebagai B, di notebook sendiri (`eval_tep.ipynb`) (2026-11-20)

**Keputusan peneliti:** TEP di `eval_pipeline.ipynb` salah sejak baseline skripsi diganti DAIL-SQL (poin 38, 43): B di rumus masih GraphRAG 1-Stage. TEP yang benar adalah **2-Stage vs DAIL-SQL** dan **1-Stage vs DAIL-SQL**, untuk tiap model (3B, 7B, 14B). TEP dikeluarkan dari `eval_pipeline` dan dihitung di notebook baru dari hasil run yang sudah disimpan, jadi run GPU tidak perlu diulang.

**Rumus tidak berubah.** `compute_tep()` (`src/metrics/tep.py`) dan `metrics_summary._tep()` tetap dipakai; argumennya diganti nama menjadi `b_logs`/`c_logs`. B = DAIL-SQL, c = 1-Stage atau 2-Stage, T = T_in + α × T_out per pertanyaan lalu dirata-rata (α = `cfg.token_output_weight`, sama untuk ketiga kondisi, dihitung ulang dari token mentah).

**Yang dihapus dari `eval_pipeline` (TEP 2-Stage vs 1-Stage):**
- `metrics_summary.build_metrics_results()`: blok `token_tep` tidak lagi berisi `tep`. Nama kunci `token_tep` sengaja tetap, supaya `metrics_results.json` lama (run 7B, masih berisi `tep`) tetap terbaca oleh `combine_models.py` dan `export_excel.py`; `tep` lama itu diabaikan.
- `result_tables.py`: baris `TEP (2-stage vs 1-stage)` di tabel ringkasan, tabel TEP di metrik 5, dan tabel TEP Dimensi 1. Sheet `M5 Token TEP` menjadi `M5 Token`.
- **Dimensi 1** (`dim1_efficiency.py`): langkah 3 guide (TEP + interpretasi) tidak lagi dihitung di sini, karena Dimensi 1 di `eval_pipeline` hanya punya 1-Stage dan 2-Stage. Langkah 1-2 (Token, EX) tetap. Langkah 3 ada di `eval_tep.ipynb`, dengan urutan kolom yang sama (EX dan T mentah dulu, baru TEP).
- `combine_models.py`: kolom `TEP (2-stage vs 1-stage)`.
- `tep.py`: teks interpretasi TEP < 0 dikembalikan ke kalimat guide ("dibanding baseline"; baseline = DAIL-SQL), dan pesan error ΔT = 0 tidak lagi menyebut 1-Stage. Rumus dan EPSILON tidak berubah.

**Yang baru:** `src/experiments/tep_steps.py` (kode custom) + `notebooks/eval_tep.ipynb`, tanpa GPU:
- **Sumber:** hasil zip yang diekstrak (`hasil_<MODEL>.zip` ke `outputs/models/`, `hasil_dail_<MODEL>.zip` ke `outputs/models/<model>/`): metadata dari `tables/metrics_results.json` / `tables/dail/dail_metrics_results.json`, raw_logs dari `raw_logs/` di sebelahnya. Kalau zip tidak ada, sheet `Per Query` dari Excel unduhan (`hasil_skripsi_<MODEL>.xlsx`, `hasil_dail_<MODEL>.xlsx` di `outputs/tables/`), yang memuat EX, T_in, T_out per pertanyaan. Zip diutamakan karena metadatanya bisa dicek. Dua sumber sejenis untuk model dan kondisi yang sama = dilewati dengan catatan.
- **Pengecekan:** model sama (ukuran; nama lengkap kalau ada metadata), pertanyaan sama persis (`query_id`, `db_id`, gold SQL, jadi `SAMPLE_RATIO` dan seed sama), DAIL-SQL dengan k = `cfg.dail_k_shot` (9). Run DAIL ablation k lain diabaikan dengan catatan. Yang gagal tetap tampil sebagai baris `skipped` dengan alasan; model yang belum punya hasil juga. Run percobaan dan sumber Excel diberi peringatan di kolom `Note`.
- **k few-shot tidak disyaratkan sama.** DAIL memakai k = 9 dan seleksi contohnya sendiri, 1-Stage/2-Stage memakai `few_shot_k` hasil ablation (run 7B: k = 0). Ini disengaja (poin 43: best config vs best config), jadi k hanya ditampilkan (`Few-shot k`, `DAIL k`). Akibatnya ΔT terhadap DAIL memuat selisih token contoh few-shot dan schema penuh DAIL, bukan hanya selisih retrieval. **Wajib disebut di metodologi.**
- **Output:** satu tabel (model × pipeline): EX dan T DAIL-SQL dan pipeline, ΔEX (pp), ΔT, ΔT relatif, TEP, k, catatan, sumber. Disimpan ke `outputs/tables/hasil_tep.{json,xlsx}` (sheet `TEP`, `Sources`). Tanpa kolom interpretasi, sama dengan `result_tables.py`.
- **Catatan interpretasi:** tabel interpretasi guide (Dimensi 1) mengasumsikan ΔT < 0. Kalau pipeline memakai token lebih banyak dari DAIL-SQL (ΔT > 0), TEP > 0 berarti EX naik, bukan trade-off. Tanda ΔEX dan ΔT ditampilkan di tabel supaya ini terbaca; teks guide tidak diubah.

**Yang tetap:** `eval_dail.ipynb` masih menampilkan TEP terhadap DAIL-SQL untuk satu model kalau raw_logs 1-Stage/2-Stage ada di folder yang sama (fungsi yang sama, poin 43). `eval_tep.ipynb` adalah tempat TEP ketiga model dalam satu tabel. Prompt, retrieval, dan metrik lain tidak berubah.

**Tes:** `python tests/test_tep_vs_dail.py` (sintetis: zip, Excel dari `rt.per_query()` + `Sheet`, prioritas zip, DAIL k = 5 diabaikan, pertanyaan berbeda, DAIL belum ada, ΔT = 0, simpan JSON/Excel). `tests/test_metrics_summary.py` disesuaikan. Notebook dijalankan lokal atas `outputs/tables/hasil_skripsi_7B.xlsx` (run 7B peneliti): 1-Stage EX 70.50% dan T 419.1 sama dengan sheet `Summary` run itu; semua baris `skipped` karena hasil DAIL-SQL belum ada.
## 46. Threshold terpilih untuk ablation few-shot dan run final (2026-11-10, merge PR #21 2026-11-23)

**Keputusan peneliti** (dari `hasil_trial_thresholds.xlsx`, `trial_thresholds.ipynb`, sampel stratified 20% = 207 query, EX zero-shot, 7B):
- **GraphRAG 1-Stage: T = 0.65.** EX 70.5%, tertinggi di antara 1-Stage (T 0.50-0.70: 69.1-70.5%).
- **GraphRAG 2-Stage: T = 0.60, K = 0.70.** EX 66.2%, recall kolom (gold tidak kosong) 93.8%, token prompt zero-shot −30.9% terhadap DDL penuh. Ini bukan EX 2-Stage tertinggi (68.1% di T0.55-0.60/K0.55-0.60). Pilihan ini menukar sekitar 2 pp EX dengan token yang lebih sedikit; pada n = 207, 2 pp setara kira-kira 4 query.
- **Value linking teks + angka** (`value_link_numbers = True`): semua baris 2-Stage di trial itu memakai angka, jadi ablation dan run final memakai preprocessing yang sama. Ini menggantikan bagian "angka mati" di poin 30 (trial G4).

**Yang berubah:**
- Field baru `baseline_table_similarity_threshold` (default 0.65; `None` = sama dengan `table_similarity_threshold`), dibaca lewat `cfg.baseline_table_threshold()` di `baseline.py`. Stage 1 2-Stage tetap `table_similarity_threshold` (0.60). Kedua pipeline tetap memakai teks tabel nama saja (poin 39); yang berbeda hanya batas skornya.
- `trial_steps.one_stage_trial()` memakai `baseline_table_similarity_threshold=None`, jadi 1-Stage di grid trial tetap mengikuti T tiap baris.
- CLI: `--baseline-table-threshold` dan `--value-link-numbers true|false` (`pipeline.py`, `ablation.py`).
- Laporan: `ablation_results.csv` kolom `table_threshold` berisi threshold efektif per mode, tabel konfigurasi notebook menampilkan keduanya, dan `run_metadata()` mencatat `baseline_table_similarity_threshold` sehingga `combine_models.py` memperingatkan kalau berbeda antar model.
- Notebook: `ablation_fewshot.ipynb` (T 1-Stage / 2-Stage, K, angka) dan `eval_pipeline.ipynb` (`BASELINE_TABLE_THRESHOLD`); `trial_thresholds.ipynb` default `VALUE_NUMBERS = True` mengikuti `config.py`.

**Konsekuensi:** run dengan default config sebelum perubahan ini (1-Stage di T 0.60, angka mati) tidak sebanding dengan run sesudahnya.

**Tes:** `python tests/test_table_threshold.py` (embedder palsu: tabel dengan skor sekitar 0.62 lolos di 2-Stage, tidak lolos di 1-Stage; `None` mengikuti T 2-Stage; flag CLI).

**Pembaruan (merge PR #21 ke `main`, keputusan peneliti 2026-11-23): value linking angka tetap MATI** (`value_link_numbers = False`), berbeda dengan butir "teks + angka" di atas. Alasannya, run penuh 7B `eval_pipeline` (`notebooks/eval-pipeline-7b.ipynb`, `hasil_skripsi_7B.xlsx`) sudah dijalankan dengan teks saja, jadi 3B dan 14B harus sama supaya ketiga model sebanding tanpa run ulang 7B. Konsekuensi yang perlu disebut di metodologi: T/K 2-Stage dipilih di trial yang memakai teks + angka, sedangkan run final memakai teks saja. `ablation_fewshot.ipynb` juga memakai teks saja (`VALUE_NUMBERS = False`). `trial_thresholds.ipynb` tetap tercatat apa adanya (dijalankan dengan `VALUE_NUMBERS = True`).

**Threshold 1-Stage di `eval_pipeline.ipynb`:** `main` sebelumnya menerapkan `BASELINE_TABLE_THRESHOLD` dengan mengganti fungsi pilih tabel 1-Stage di memori notebook (commit `72686f7`). Setelah merge, notebook memakai field `baseline_table_similarity_threshold` dari PR ini, yang dibaca `baseline.py` lewat `cfg.baseline_table_threshold()`. Hasilnya sama (1-Stage memakai 0.65, 2-Stage 0.60), tanpa mengganti fungsi di memori. `metrics_summary.baseline_table_threshold(cfg)` sekarang memanggil method itu.


## 47. Stop string generate 1-Stage/2-Stage: berhenti di penutup ```` ``` ```` (2026-11-24)

**Masalah:** run `eval_pipeline` 3B di Kaggle ~25 detik per pertanyaan (1-Stage + 2-Stage), sedangkan run 7B ~5,8 detik. Generate hanya berhenti di EOS atau `max_new_tokens` = 256; tidak ada stop string. Prompt berakhir dengan `### Answer` + ```` ```sql ````, jadi model harus menutup blok lalu berhenti sendiri. Kalau model melanjutkan (penjelasan, `### Question` karangan), `_clean_sql()` membuang teks itu sehingga SQL di log tetap rapi, tapi tokennya ikut dihitung di T_out dan memakan waktu. Polanya sama dengan DAIL (stop string `/*`, `config.py` `dail_stop_strings`). Kecepatan 3B cocok dengan ~256 token per pipeline; dugaan ini belum dikonfirmasi dari T_out run 3B.

**Perubahan:** `cfg.sql_stop_strings = ["```"]`, dioper ke `model.generate()` di `generate_sql_with_token_count()` (dipakai `eval_pipeline`, `pipeline.py`, `ablation.py`, `trial_steps.py`). ```` ```sql ```` di ujung prompt tidak memicu stop (stop string hanya dicek di ujung urutan token, dan prompt berakhir dengan baris baru setelahnya).

**SQL tidak berubah:** `_clean_sql()` membuang semua teks setelah SQL (baris kosong, fence baru, `###`), jadi teks yang terpotong di ```` ``` ```` penutup menghasilkan SQL yang sama. Diuji 25 kombinasi SQL x lanjutan (penjelasan, `### Question` baru, blok ```` ```sql ```` kedua, `;`): 0 beda. Satu-satunya kasus yang bisa berbeda adalah teks yang menempel di baris yang sama setelah ```` ``` ```` (mis. ```` ```Explanation ````); sebelumnya teks itu ikut masuk SQL, jadi ini memperbaiki, bukan memperburuk. Mekanisme `StopStringCriteria` transformers dites dengan tokenizer BPE lokal: tidak menyala pada prompt, menyala tepat setelah ```` ``` ```` penutup. Model Qwen asli belum dites (HuggingFace tidak bisa diakses dari mesin uji).

**Efek ke metrik:** EX/ESM/CM/SLA tidak berubah. T_out hanya berubah untuk pertanyaan yang modelnya tidak berhenti sendiri; T_out kini hanya SQL + ```` ``` ````. Run 7B dan 14B yang sudah selesai dijalankan tanpa stop string; kalau modelnya sudah berhenti sendiri setelah ```` ``` ````, T_out-nya sama dengan yang akan dihasilkan sekarang.

## 48. TEP untuk beberapa pasangan k few-shot: K0 vs K9, K0 vs K0, K9 vs K9 (2026-11-25)

**Keputusan peneliti:** selain run utama (GraphRAG k = 0 dari ablation, DAIL-SQL k = 9), GraphRAG juga dijalankan dengan k = 9 untuk ketiga model (`hasil_skripsi_<MODEL>_K9.xlsx`), dan DAIL-SQL akan dijalankan dengan k = 0. TEP dihitung untuk tiga pasangan (k GraphRAG, k DAIL-SQL): **(0, 9)**, **(0, 0)**, **(9, 9)**. (0, 9) adalah best config vs best config (poin 43, 45); (0, 0) dan (9, 9) menyamakan jumlah contoh few-shot, sehingga ΔT tidak lagi didominasi token contoh DAIL.

**Masalah sebelumnya:** `tep_steps.find_runs()` hanya menyimpan satu run per model x kondisi. Dua Excel 1-Stage/2-Stage untuk model yang sama (`hasil_skripsi_7B.xlsx` dan `_K9`) dianggap duplikat, jadi baris 7B dan 14B dilewati; untuk 3B, file `_K9` dipakai sebagai satu-satunya hasil tanpa diketahui k-nya; DAIL k selain 9 selalu dibuang sebagai ablation.

**Perubahan (`src/experiments/tep_steps.py`, kode custom; rumus TEP tidak berubah):**
- Satu run = model x kondisi x k. k dari metadata zip (`few_shot_k`, `dail.dail_k_shot`); untuk Excel dari akhiran nama file `_K<k>` (huruf besar/kecil sama saja). Excel tanpa akhiran memakai `EXCEL_DEFAULT_K` dari notebook (GraphRAG 0, DAIL `cfg.dail_k_shot` = 9), sesuai file yang sudah ada. k yang tidak diketahui = run dilewati dengan catatan. Dua sumber sejenis untuk model x kondisi x k yang sama tetap dilewati.
- Perbandingan ditulis peneliti di `COMPARISONS` (sel konfigurasi `eval_tep.ipynb`), bukan dipilih kode. `tep_rows(runs, alpha, comparisons, models)` menghasilkan satu baris per model x perbandingan x pipeline (3 x 3 x 2 = 18), dengan kolom baru `Comparison` (mis. `GraphRAG K0 vs DAIL-SQL K9`). Pasangan yang belum punya hasil = baris `skipped` dengan alasan dan cara melengkapinya.
- `unused_runs()`: run yang ditemukan tapi tidak dipakai perbandingan mana pun dicatat (menggantikan catatan "DAIL ablation tidak dipakai"). Sheet `Sources` punya kolom `k from` (`metadata`, `nama file`, `default`). `hasil_tep.json` menyimpan daftar perbandingan, bukan satu `dail_k`.
- Zip dengan k berbeda isinya bernama sama (`raw_logs/dail_log.json`, folder model), jadi harus diekstrak ke folder terpisah; ditulis di notebook dan `RESEARCHER_TODO.md`.

**Hasil di file yang ada (2026-11-25, dari Excel):** 10 dari 18 baris terisi. Yang kurang (8 baris): GraphRAG 3B k = 0 (`hasil_skripsi_3B.xlsx`, 4 baris 3B: K0 vs K9 dan K0 vs K0) dan DAIL-SQL k = 0 untuk 7B dan 14B (4 baris K0 vs K0). Angka K0 vs K9 sama dengan perhitungan sebelumnya (7B: 1-Stage 0.0884, 2-Stage 0.1627).

**Tes:** `python tests/test_tep_vs_dail.py`: tiga perbandingan dari Excel dengan akhiran `_K9`/`_k0` dan tanpa akhiran (TEP tiap pasangan dicek terhadap `compute_tep()`), k tidak diketahui tanpa default, dua Excel dengan k sama, prioritas zip, pasangan yang hasilnya belum ada, run tidak terpakai.

**Pembaruan 2026-11-26 (struktur folder hasil):** Excel hasil dipindah ke `outputs/tables/result_ourmethod/k0|k9/` (`hasil_skripsi_<MODEL>_k<k>.xlsx`) dan `outputs/tables/result_dail/k0|k9/` (`hasil_dail_<MODEL>_k<k>.xlsx`). Kode pencarian tidak berubah (sudah mencari di subfolder, k dari akhiran nama file); `INPUT_DIRS` di notebook dan `DEFAULT_INPUT_DIRS` di `tep_steps.py` sekarang menunjuk langsung ke kedua folder itu (plus `outputs/models/`), supaya Excel lain di `outputs/tables/` tidak ikut terbaca sebagai duplikat. Dengan file 2026-11-26 ke-18 baris terisi.

## 49. `config.py` bisa di-import tanpa torch (2026-11-25)

**Masalah:** `eval_tep.ipynb` di laptop peneliti gagal di `from src.core.config import PipelineConfig` (`ModuleNotFoundError: torch`), padahal notebook itu hanya membaca α (`token_output_weight`), k DAIL (`dail_k_shot`), dan daftar model dari config lalu menghitung dari Excel. torch di `config.py` hanya dipakai untuk satu default: `bnb_compute_dtype = torch.float16` (open item C).

**Perubahan:** `import torch` dibungkus `try/except ImportError` (`torch = None`), dan `bnb_compute_dtype` = `torch.float16` kalau torch ada, `None` kalau tidak. Dengan torch terpasang (Kaggle, run GPU) nilainya tetap `torch.float16`, jadi `generation.py` dan semua run GPU tidak berubah. Tanpa torch, nilai lain di config tetap terbaca; yang tidak bisa hanya memuat LLM, yang memang butuh torch. Nilai config tidak di-hardcode ulang di notebook (alasan yang sama dengan poin 24(d)).

**Tes:** sel `eval_tep.ipynb` dijalankan dengan torch diblokir (`sys.modules["torch"] = None`): 10 dari 18 baris `ok`, sama dengan run dengan torch. Dengan torch, `PipelineConfig().bnb_compute_dtype == torch.float16`. Tes lokal (`test_tep_vs_dail`, `test_metrics_summary`, `test_table_threshold`, `test_trial_steps`, `test_token_reduction`, `test_sampling`, `test_trial_tracing`, `test_dail_k_shot`) lulus.

## 50. SLA untuk query tanpa kolom gold: dibiarkan, dicatat sebagai keterbatasan (2026-11-28)

**Ditemukan:** recall kolom DAIL-SQL di sheet `Summary` 95.94%, padahal DAIL mengirim seluruh schema. Penyebabnya, 42 dari 1034 pertanyaan dev punya SQL gold tanpa kolom spesifik (mis. `SELECT count(*) FROM singer`). `extract_ground_truth_schema()` membuang `*` (`__all__`, `_col_id_to_table_column()`), jadi ground truth kosong, dan `compute_sla()` mengisi precision/recall/F1 = 0 untuk pembagian dengan nol (guide 1.1, sudah tertulis di docstring). 992/1034 = 0.9594. Di populasi *non-empty gold schema*, recall kolom DAIL = 1.0.

**Efek yang sama di level tabel:** tabel gold diturunkan dari kolom gold (`compute_sla()`, `level="table"`); tabel di `FROM` tanpa kolom terpilih tidak dicatat (`_collect_col_ids()` hanya membuka `table_units` bertipe subquery). Akibatnya `singer` pada contoh di atas tidak dianggap tabel gold walaupun terkirim, dan query itu tetap mendapat recall tabel 0. Recall tabel DAIL juga 95.94%. Query dengan JOIN tidak terdampak, karena kolom di `ON` ikut tercatat.

**Keputusan peneliti (Opsi A):** `sla.py` tidak diubah. Untuk laporan, angka SLA yang dipakai adalah populasi *non-empty gold schema* (sheet `M1 SLA` / `Retrieval`). 42 query ini disebut sebagai keterbatasan di bab metodologi. Untuk DAIL, populasi non-empty hanya tersedia di level kolom, jadi SLA tabel DAIL tetap dari populasi semua query.

**Alasan:** efeknya kecil (42 dari 1034) dan sama arahnya di ketiga metode, jadi urutan tidak berubah (7B k9, F1 kolom all → non-empty: DAIL 24.25 → 25.27, 1-Stage 31.50 → 32.84, 2-Stage 53.33 → 55.59), dan kesimpulan Dimensi 5 (F1 < 80% untuk semua) tetap. Opsi B (tabel gold juga dari `FROM`) mengubah definisi metrik custom ini dan butuh evaluasi ulang dari raw_logs untuk 18 hasil, sedangkan level kolom untuk `count(*)` tetap tidak bisa dinilai.

**Lokasi:** `src/metrics/sla.py` (tidak berubah); catatan untuk pembaca di `notebooks/rangkuman_insight.ipynb` bagian 3. Analisis recall per query di notebook yang sama (D5.3) membuang query dengan `Gold columns == 0`.

**Diganti untuk level tabel oleh poin 51.**

## 51. SLA level tabel: tabel gold juga dari `FROM` (2026-11-30)

**Masalah (poin 50):** 42 query tanpa kolom gold (mis. `SELECT count(*) FROM singer`) tidak punya tabel gold, jadi precision dan recall tabelnya 0 walaupun tabelnya terkirim. Peneliti memutuskan query seperti ini tidak boleh dibuang dari SLA.

**Keputusan peneliti:**
- **Level tabel (Opsi B):** tabel gold = tabel dari kolom gold + tabel di `FROM` (termasuk subquery dan INTERSECT/UNION/EXCEPT), lewat `extract_ground_truth_tables()` di `src/metrics/sla.py`. Semua 1034 query dinilai.
- **Level kolom:** dua populasi ditampilkan berdampingan: semua 1034 query (42 query tanpa kolom gold bernilai 0, perilaku lama) dan 992 query yang punya kolom gold. `count(*)` memang tidak membutuhkan kolom, jadi SLA kolom tidak terdefinisi untuk 42 query itu.

**Cara hitung ulang:** tanpa run ulang. Retrieval tidak bergantung pada model dan k (dicek: `predicted_schema` identik di keenam run GraphRAG di `outputs/models/result_graphrag/`), jadi SLA sama di 18 hasil. DAIL selalu mengirim seluruh schema DB (`dail_steps.py`), jadi yang terkirim diambil dari `tables.json`. `python src/experiments/recompute_sla_tables.py --raw-logs outputs/models/result_graphrag/k0/7B/raw_logs` → `outputs/tables/sla_recomputed.csv` (9 baris: 3 metode × tabel / kolom semua / kolom non-empty).

**Pengecekan:** baris level kolom sama persis dengan sheet `M1 SLA` / `Retrieval` lama untuk ketiga metode, termasuk DAIL (jadi `tables.json` = schema yang dikirim DAIL). Tabel gold berubah di 44 query: 42 tanpa kolom gold, dan 2 query `INTERSECT` yang memakai alias `T1`/`T2` di kedua bagian (`Friend` sebelumnya tidak tercatat karena parser SPIDER memetakan alias untuk seluruh query, sehingga kolom `T1.student_id` terbaca milik tabel lain). Hasil (Precision / Recall / F1, lama → baru): 1-Stage 56.62 / 90.88 / 66.11 → 58.88 / 94.94 / 68.85; 2-Stage 59.26 / 93.71 / 68.90 → 61.79 / 97.57 / 71.84; DAIL 38.64 / 95.94 / 52.08 → 39.84 / 100.00 / 53.85.

**Belum diubah:** pemanggil lama (`metrics_summary.py`, `result_tables.py`, `dim5_bottleneck.py`, `sweep.py`, `trial_steps.py`) masih menurunkan tabel gold dari `gold_schema`, jadi sheet SLA di Excel lama tetap berisi angka lama.

## 52. Prompt baru (branch `changeprompt`): run ulang semua, hasil Excel saja, satu sheet satu tabel (2026-12-01)

**Konteks:** prompt di `src/generation/generation.py` dipendekkan (commit `f8f8301`, instruksi 6 butir jadi 4). Prompt ini dipakai trial preprocessing, trial threshold, ablation few-shot, dan `eval_pipeline` (1-Stage dan 2-Stage), jadi semuanya di-run ulang. DAIL-SQL memakai prompt DAIL sendiri (`src/retrieval/dail.py`), jadi hasilnya tidak berubah.

**Keputusan peneliti:**
- Semua notebook yang meng-clone repo memakai `REPO_BRANCH = "changeprompt"`.
- **Hasil berupa Excel, tidak ada CSV:** `trial_*_recap`, `trial_thresholds_vs_1stage`, `ablation_results`, `spider_official_eval`, `sla_recomputed`, `fewshot_difficulty_k9`, `train_difficulty` sekarang `.xlsx`. `export_excel._read_csv()` membaca `.xlsx` dulu, lalu `.csv` run lama kalau `.xlsx` belum ada. CSV di repo dikonversi ke `.xlsx` (isi diperiksa sama). Masih CSV: `model_comparison.csv`, `baseline_results.csv`, `sweep_results.csv` dari CLI `pipeline.py` / `sweep.py` yang tidak dipakai notebook.
- **Satu sheet = satu tabel:** `Sheet` di `export_excel.py` membuka sheet baru `<nama> 2`, `<nama> 3`, ... untuk tabel berikutnya, alih-alih menumpuknya. Berlaku untuk semua Excel (hasil_skripsi, hasil_dail, hasil_tep, hasil_gabungan, trial, ablation). Sheet pertama tiap grup tetap tabel yang sama, jadi pembaca lama (`Summary`, `Per Query`, `Token Reduction` di `rangkuman_insight.ipynb`, `tep_steps.py`) tidak berubah.
- **Nama unduhan eval_pipeline dari konfigurasi:** `eval_pipeline_<model>_k<k>.xlsx` dan `.zip` (mis. `eval_pipeline_7b_k0`), dari `MODEL` dan `few_shot_k` di metadata run (`notebook_steps.download_name()`), menggantikan `hasil_skripsi_<MODEL>.xlsx` / `hasil_<MODEL>.zip`. `eval_tep` (`tep_steps.py`) membaca nama baru dan lama; `rangkuman_insight.ipynb` membaca `result_ourmethod/k<k>/eval_pipeline_<model>_k<k>.xlsx`. Ablation menyalin angka mentah ke `ablation_results_<seleksi>.xlsx`; `rangkuman_insight` membaca `ablation_results_question.xlsx` dan `ablation_results_skeleton.xlsx` (file lama `ablation_results.xlsx` diganti nama jadi `_question`).
- **Excel notebook hanya berisi hasil run itu:** `export_excel.py --sheets` membatasi grup sheet. Trial preprocessing hanya `Trial Preprocessing`, trial threshold hanya `Trial Thresholds`, ablation hanya `Ablation`, supaya file lama di `outputs/tables/` repo tidak ikut masuk.

## 53. SLA cara baru (poin 51) langsung di pipeline (2026-12-01)

**Keputusan peneliti:** karena semua di-run ulang (poin 52), SLA level tabel di pipeline langsung memakai tabel gold baru, tidak lagi lewat hitung ulang terpisah.
- raw_logs mendapat field `gold_tables` = `extract_ground_truth_tables()` (tabel di `FROM` + tabel kolom gold), ditulis `notebook_steps.py` (eval_pipeline), `dail_steps.py` (eval_dail), dan `pipeline.py`.
- `sla.gold_for_level()` memilih gold per level: tabel = `gold_tables`, kolom = `gold_schema`. Dipakai `metrics_summary.py` (sheet M1 SLA, Summary), `result_tables.py` (sheet Retrieval, Mean gold items), dan `dim5_bottleneck.py` (Dimensi 5). raw_logs lama tanpa `gold_tables` tetap memakai cara lama.
- `trial_steps.py` (kedua notebook trial) menghitung F1 tabel dengan tabel gold baru.
- Level kolom sudah dua populasi di pipeline (`All queries` dan `Non-empty gold schema`), tidak berubah.
- **Pengecekan:** raw_logs 7B k0 diberi `gold_tables`, lalu `retrieval_metrics()` dibandingkan dengan `sla_recomputed.xlsx`: kesembilan baris (1-stage, 2-stage, DAIL x tabel, kolom semua, kolom tanpa 42) sama (selisih maks 1e-14). Dimensi 5 2-stage F1 tabel: 68.90 (lama) -> 71.84.
- Tidak diubah: `sweep.py` (ablation tahap 1, tidak dipakai sejak poin 30/32).
- **`rangkuman_insight.ipynb` bagian 8:** SLA 1-stage dan 2-stage dibaca dari sheet `Retrieval` Excel `eval_pipeline_7b_k0.xlsx`. SLA DAIL-SQL dihitung di notebook dari `tables.json` (schema yang dikirim DAIL, sama dengan `predicted_schema` log DAIL) dan `gold_tables`/`gold_schema` raw_logs run 7B k0; Excel DAIL tidak dipakai karena dibuat sebelum poin ini (level tabel cara lama). Keputusan peneliti: tanpa run ulang DAIL. Dicek dengan simulasi: kesembilan baris sama persis dengan `sla_recomputed.xlsx`.
- `src/experiments/recompute_sla_tables.py` dan `outputs/tables/sla_recomputed.xlsx` dihapus (digantikan di atas).

### F. Baseline DAIL-SQL belum diimplementasikan

🟡 **Sebagian.** Pembanding TEP diputuskan 2026-11-20 (poin 45): B = DAIL-SQL untuk 1-Stage dan 2-Stage, di `eval_tep.ipynb`. Yang masih terbuka: Dimensi 2-6 dengan DAIL dan satu Excel gabungan tiga kondisi. Status 2026-11-11 (poin 43): DAIL-SQL sudah bisa dijalankan dan dievaluasi lewat `notebooks/eval_dail.ipynb`; penggabungan tiga kondisi (Excel, dimensi, `combine_models.py`) belum. Teks asli di bawah dipertahankan sebagai catatan historis.

**Dicatat (2026-11-07, poin 38).** Baseline skripsi adalah DAIL-SQL, dikerjakan nanti. Belum diputuskan: cara DAIL-SQL dijalankan, model dan few-shot yang dipakai supaya sebanding, metrik apa saja yang dibandingkan, dan pembanding TEP (saat ini `B` di rumus = GraphRAG 1-Stage). `combine_models.py` dan kode lain belum punya tempat untuk kondisi ketiga.

### E. Ablation (threshold + few-shot k) di dev atau di train?

✅ **Diselesaikan (2026-11-03) — dev set, lihat poin 34.** Teks asli di bawah dipertahankan sebagai catatan historis.

**Ditemukan (2026-11-03),** saat bimbingan (poin 33). Proposal (3.8.3.6) menulis ablation few-shot di **20% train set, stratified per difficulty**; kode sekarang memakai sampel acak (tidak stratified) dari **dev set**, set yang sama dengan yang dilaporkan.

- **Dev:** sederhana, tapi pemilihan T/K/k dan pelaporan memakai data yang sama (tuning on test) — keterbatasan yang sudah disebut di poin 28.
- **Train:** tidak tuning di data uji, tapi pool few-shot = train, jadi pertanyaan train bisa menemukan dirinya sendiri / saudara satu DB-nya sebagai contoh (kebocoran). Mitigasi: untuk ablation, keluarkan semua contoh dengan `db_id` yang sama dari pool few-shot (leave-one-database-out). Karena train dan dev tidak berbagi DB (poin 22), ini meniru kondisi evaluasi dev persis.

**Belum diputuskan.** Stratified 20% per difficulty sudah disetujui peneliti (poin 33.5) dan akan diimplementasi bersamaan dengan keputusan ini.
