# Rekap Skripsi: Metode, Alur, Hasil, dan Selisih dari Proposal

> Dokumen bantu menulis laporan skripsi lengkap. Disusun 2026-11-26 dari `CLAUDE.md`,
> `context/EVALUATION_ANALYSIS_GUIDE.md`, `context/IMPLEMENTATION_DECISIONS.md` (poin 1-49),
> `context/RESEARCHER_TODO.md`, `context/proposal-metrics-dimension/`, kode di `src/`, dan
> file hasil di `outputs/tables/result_ourmethod/` dan `outputs/tables/result_dail/`.
> Angka di Bagian 6 dibaca langsung dari sheet `Summary` Excel tersebut (dev set penuh, n = 1034).
> "poin N" = nomor keputusan di `IMPLEMENTATION_DECISIONS.md`.

---

## 1. Inti penelitian (untuk Bab 1)

**Judul:** Graph-Based Retrieval-Augmented Generation untuk Text-to-SQL.

**Masalah:** LLM Text-to-SQL biasanya diberi seluruh schema database di prompt. Itu boros token,
dan schema yang tidak relevan bisa mengganggu model. Penelitian ini mengukur trade-off antara
**performa SQL** dan **konsumsi token** kalau schema yang dikirim dipangkas lewat retrieval berbasis graph.

**Rumusan masalah (proposal):**
- **RM1:** Apakah GraphRAG berhasil menekan konsumsi token tanpa menurunkan performa sistem?
- **RM2:** Bagaimana dampak pemangkasan token terhadap kualitas SQL dan ketahanan sistem?

**Tiga kondisi yang dibandingkan:**

| Kondisi | Nama di kode | Peran | Schema di prompt |
|---|---|---|---|
| DAIL-SQL (Gao et al., 2023) | `dail` | **Baseline skripsi** (SOTA) | Seluruh schema DB |
| GraphRAG 1-Stage | `baseline` | Metode peneliti, varian 1 | Tabel terpilih + **semua kolomnya** |
| GraphRAG 2-Stage | `graphrag` | Metode peneliti, varian 2 | Hanya **kolom relevan** + kolom JOIN hasil traversal |

`baseline` di kode adalah nama lama untuk 1-Stage, bukan baseline skripsi (poin 38).

**Dataset:** Spider. Dev set 1034 pertanyaan dari 20 DB (dipakai untuk evaluasi). Train set 7000 pertanyaan
dari 140 DB (hanya sumber contoh few-shot). Train dan dev tidak berbagi `db_id` sama sekali (poin 22),
jadi contoh few-shot tidak membocorkan data uji.

**Model:** Qwen2.5-Coder-Instruct 3B / 7B / 14B, kuantisasi 4-bit NF4 (BitsAndBytes), greedy decoding
(temperature 0), `max_new_tokens` 256. Embedding: BAAI/bge-m3 (schema linking + few-shot).
Lingkungan: Kaggle, GPU T4.

---

## 2. Representasi schema sebagai graph (Bab 3)

Dibangun dari `tables.json` Spider (`src/core/schema.py`):

- **Node** = satu kolom, id `{database}.{table}.{column}`. Atribut: database, table, column, tipe, `is_pk`,
  serta nama natural anotasi Spider (`table_natural`, `column_natural`, mis. `StuID` → "student id").
- **Edge `belongs_to_pk`**: kolom non-PK → PK tabelnya sendiri.
- **Edge `foreign_key`**: kolom FK → kolom PK di tabel lain.
- Total 4.503 node, 3.847 edge (3.055 `belongs_to_pk`, 792 `foreign_key`) dari `tables.json` (166 database); database dev saja 441 node, 379 edge. Sumber: `notebooks/analysis/exploratory_data_analysis.ipynb` bagian 3.
- Salinan untuk traversal (`traversal_graph()`): tabel tanpa PK (tabel penghubung, mis. `Has_Pet`)
  kolom-kolomnya disambung dengan edge `same_table`, supaya graph tidak putus. Graph asli tidak diubah.
- 1-Stage memakai graph **level tabel** (`baseline.py`): node = tabel, edge = relasi FK (dengan arah dan semua FK antar pasangan tabel, poin 31).

---

## 3. Alur metode

### 3.1 GraphRAG 2-Stage (`src/retrieval/retrieval.py`)

```
Pertanyaan
  │
  ├─[1] Preprocessing pertanyaan: n-gram 1-2 kata, buang n-gram yang diawali/diakhiri stopword (mode "edge")
  │
  ├─[2] Stage 1 — pilih TABEL
  │      embed n-gram & nama natural tabel (BGE-M3), skor tabel = max cosine lintas n-gram
  │      lolos jika skor ≥ T = 0.65  (fallback: 1 tabel terbaik)
  │
  ├─[3] Stage 2 — pilih KOLOM dari tabel kandidat
  │      skor kolom = max cosine lintas n-gram (teks = nama natural kolom saja)
  │      lolos jika skor ≥ K = 0.65  (fallback: 1 kolom terbaik)
  │
  ├─[4] Value linking (value_linking.py): n-gram yang PERSIS sama dengan nilai sel di DB (teks + angka/tahun)
  │      → kolomnya ditambahkan sebagai anchor (bukan PK/FK/kolom *id)
  │
  ├─[5] Graph traversal: shortest path antar anchor di schema graph
  │      mode full → semua node di jalur ditambahkan (kolom JOIN + PK perantara)
  │
  ├─[6] Schema context builder: CREATE TABLE hanya berisi kolom terpilih + anotasi FOREIGN KEY
  │
  ├─[7] Few-shot (few_shot.py): contoh dari train_spider dipilih by kemiripan SKELETON pertanyaan
  │
  ├─[8] Prompt builder (generation.py) → [9] Qwen (greedy) → [10] SQL cleaner
  ▼
SQL prediksi → evaluasi
```

**Delapan preprocessing tetap GraphRAG** (poin 30, bukan konfigurasi yang dipilih per run):
1. Normalisasi nama (`_`/camelCase → spasi, lowercase).
2. Teks embed = nama natural Spider. SQL, DDL, node id tetap nama asli.
3. Teks kolom = nama kolom saja, tanpa prefix tabel.
4. n-gram 1-2 (`max_ngram=2`, poin 32) dengan filter stopword `edge`.
5. Tanpa batas top-k%, hanya threshold yang menyaring.
6. Value linking teks + angka (exact match). Angka dinyalakan lagi 2026-12-06 dari trial preprocessing 51% (sebelumnya mati, poin 46).
7. Tabel tanpa PK disambung (`same_table`).
8. Semua kolom di jalur traversal masuk prompt (`full`, sejak 2026-12-06; sebelumnya `fk_only`).

Kontribusi tiap langkah tercatat di `trial_preprocessing.ipynb` dan sheet Excel `Trial Preprocessing`
(bahan subbab "kenapa tiap langkah dipakai/ditolak"). Contoh dari trial (T0.60/K0.70, `max_ngram=3`,
harus dikutip dari run ulang `max_ngram=2`): threshold saja P 37.7 / R 84.6 → + stopword → + value linking teks
→ + `fk_only` → + tabel tanpa PK + nama natural P 44.5 / R 91.8. Oracle traversal: `fk_only` P 99.4 vs `full` P 88.7.

**Trial preprocessing ulang (2026-12-06, dev 51% = 527 query, 7B, T0.50/K0.70, EX zero-shot, 48 kombinasi):**
peneliti memilih stopword `edge`, value linking teks + angka, traversal `full`, tabel tanpa PK disambung,
nama natural (EX 68.31%, tertinggi). Dibandingkan berpasangan (empat saklar lain sama): teks + angka > teks
di 16/16 pasangan (+5 query), natural > original 24/24 (+8), `full` > `fk_only` 24/24 (+4, sekitar +0.4 kolom
dan +3 token per prompt), disambung >= tidak 24/24 (+2.6). Stopword `edge` vs `none` praktis seri di EX
(`none` rata-rata +1.25 query, `edge` hanya menang 3/24), `edge` dipilih karena presisi kolom lebih tinggi
dan kolom yang dikirim lebih sedikit. Sumber: `outputs/tables/hasil_trial_preprocessing.xlsx`.
Konsekuensi: run dengan `fk_only`/tanpa angka tidak sebanding dengan run setelah perubahan ini.

### 3.2 GraphRAG 1-Stage (`src/retrieval/baseline.py`)

1. **Pilih tabel** dengan cara yang sama persis dengan Stage 1 2-Stage (n-gram, nama tabel saja, max cosine),
   threshold sendiri **T = 0.65** (`baseline_table_similarity_threshold`, poin 39, 46).
2. **Table path tracing:** shortest path antar tabel terpilih lewat edge FK di graph level tabel.
3. **DDL:** semua kolom tabel terpilih (termasuk tabel jalur FK), tanpa pruning.
4. Few-shot, prompt, LLM, cleaner: identik dengan 2-Stage.

Jadi beda 1-Stage vs 2-Stage = tahap kolom (Stage 2), value linking, dan traversal level kolom.
Varian ablation: "1-Stage+" (embed `table <nama> columns <kolom...>`) dan "head-to-head murni"
(value linking 2-Stage dimatikan), poin 39. Cek apakah keduanya akan dilaporkan.

### 3.3 Komponen bersama 1-Stage dan 2-Stage

**Few-shot berbasis skeleton** (`src/skeleton/masking.py`, poin 29; mengikuti Guo et al., 2023, disederhanakan):
- Kata domain di pertanyaan diganti `[MASK]`: angka, entitas/value (spaCy NER + NOUN/PROPN, NORP),
  kata yang lemma-nya cocok nama tabel/kolom DB-nya, dan teks dalam tanda kutip (tambahan peneliti).
- Kata intent (`number`, `count`, `average`, `most`, `have`, dst.) tidak pernah di-mask.
- Contoh: "What are the names of the singers who are not French?" → "What are the [MASK] of the [MASK] who are not [MASK]?"
- Contoh dipilih by cosine skeleton (BGE-M3), tetapi prompt tetap berisi pertanyaan + SQL contoh **asli**.
- Bukti tanpa LLM (`skeleton_retrieval_check.json`, k=3): kemiripan struktur SQL contoh ke gold
  (`struct_jaccard`) 0.442 → 0.635, hardness sama 0.449 → 0.570, Wilcoxon p ≪ 0.05.

**Prompt** (`generation.py`, format hybrid ASP + CRP + TRP + ODP):
```
### Task            Generate a valid SQLite query ...
### Database Schema (DDL hasil retrieval)
(### Examples)      (few-shot, jika k > 0)
### Question
### Instructions    6 aturan: hanya pakai schema, alias AS T1/T2 saat JOIN, tanpa alias di tabel tunggal,
                    COUNT(*), INTERSECT/EXCEPT, output SQL saja
### Answer
```sql
```
Generasi berhenti di penutup ```` ``` ```` (poin 47). SQL cleaner membuang markdown, teks setelah SQL,
dan memperbaiki quirk dialek.

### 3.4 DAIL-SQL (`src/retrieval/dail.py`, poin 43-44)

Kode asli `github.com/beachwang/DAIL-SQL` (commit 2061f68, di `external/dail_sql/`, tidak diubah).
Konfigurasi = `run_dail_sql.sh` DAIL sendiri; **hanya LLM yang diganti** (GPT-4 → Qwen, untuk kedua pass).

1. **Preprocessing** (`dail_preprocess.py`): schema linking CoreNLP DAIL (`sc_link`, `cv_link`). GloVe dilewati karena vektornya tidak pernah dibaca (poin 44).
2. **Representasi schema:** `SQL` = CREATE TABLE seluruh DB dari `sqlite_master`.
3. **Pass 1:** contoh dipilih `EUCDISQUESTIONMASK` (kemiripan pertanyaan ter-mask) → SQL awal.
4. SQL awal → skeleton SQL (`sql2skeleton`).
5. **Pass 2:** DAIL Selection `EUCDISMASKPRESKLSIMTHR` (kemiripan pertanyaan ter-mask + skeleton SQL, threshold 0.85), organisasi `QA`, **k = 9** → SQL final.
6. Embedding seleksi `all-mpnet-base-v2`, pool contoh `train_spider` + `train_others`, stop `;`, tanpa self-consistency.
7. Run ablation DAIL k = 0 (satu pass saja).

Token DAIL = pass 1 + pass 2. SLA DAIL = seluruh kolom DB (karena DAIL mengirim schema penuh).

**Perbedaan dengan metode peneliti yang wajib ditulis di metodologi:** pool contoh, model embedding seleksi,
DDL dari `.sqlite` (bukan `tables.json`), dua pass, dan konfigurasi DAIL yang dituning untuk GPT-4 (belum tentu optimal untuk Qwen).

---

## 4. Alur eksperimen (urutan yang benar-benar dijalankan)

| # | Tahap | Data | Yang dipilih / dihasilkan | Kriteria | Notebook / script |
|---|---|---|---|---|---|
| 0 | Trial preprocessing | dev 51% stratified (527 query), 7B, T0.50/K0.70 | edge, teks + angka, `full`, tabel tanpa PK disambung, nama natural (dipilih peneliti 2026-12-06) | SLA + EX zero-shot | `trial_preprocessing.ipynb` |
| 1 | Ablation threshold | dev 51% stratified (527 query), 7B, zero-shot | 1-Stage T = 0.65; 2-Stage T = 0.65, K = 0.65 (dipilih 2026-12-06) | SLA + EX zero-shot + reduksi token, **dipilih manual** | `trial_thresholds.ipynb` |
| 2 | Ablation few-shot k | dev, 7B, k ∈ {0,1,3,5} | k = 0 (zero-shot) | EX rata-rata kedua pipeline | `ablation.py`, `ablation_fewshot.ipynb` |
| 3 | Run utama 1-Stage vs 2-Stage | dev penuh, 3B/7B/14B, k = 0 (+ run k = 9) | raw_logs, 6 metrik, 6 dimensi, Excel per model | – | `eval_pipeline.ipynb` |
| 4 | DAIL-SQL | dev penuh, 3B/7B/14B, k = 9 (+ k = 0) | raw_logs, metrik, Excel | – | `eval_dail.ipynb` |
| 5 | TEP vs DAIL | dari hasil 3 & 4 | TEP per model × pasangan k × pipeline | rumus TEP | `eval_tep.ipynb` |
| 6 | Gabungan model | dari hasil 3 | `hasil_gabungan.{json,xlsx}` | – | `combine_models.py` |

**Alasan pilihan threshold (trial 51%, 527 query, 7B, zero-shot, dipilih 2026-12-06):** satu aturan untuk kedua pipeline:
**pilih threshold tertinggi (paling hemat token) yang recall-nya masih sekitar 95%.** Recall di sini = recall tabel dan
recall kolom pada query yang gold-nya berisi kolom (`Table R`, `Column R (non-empty gold)` di Excel); `Column R` biasa
menghitung semua query dan ada di sekitar 0.90, jadi selalu sebut yang mana.

| Konfigurasi | Recall tabel | Recall kolom (gold berisi kolom) | EX | Token prompt (k=0) | Reduksi token vs DDL penuh |
|---|---|---|---|---|---|
| 1-Stage T0.60 | 0.989 | 0.988 | 70.97% | 366 | −8.2% |
| **1-Stage T0.65** | **0.950** | **0.948** | **69.64% (367)** | **322** | **−19.2%** |
| 1-Stage T0.70 | 0.921 | 0.914 | 68.69% | 297 | −25.6% |
| 2-Stage T0.60/K0.65 | 0.993 | 0.972 | 69.07% | 299 | −25.1% |
| **2-Stage T0.65/K0.65** | **0.974** | **0.951** | **68.31% (360)** | **280** | **−29.8%** |
| 2-Stage T0.65/K0.70 | 0.970 | 0.927 | 67.74% | 266 | −33.4% |
| 2-Stage T0.70/K0.65 | 0.954 | 0.925 | 66.98% | 265 | −33.5% |

0.65 adalah langkah terakhir sebelum recall turun jelas di bawah 95% (semua tetangga ke arah threshold lebih tinggi
jatuh ke 0.91-0.93). Aturan yang sama dipakai untuk kedua pipeline, jadi threshold tidak dipilih supaya salah satu menang.

Yang **tidak** diklaim: EX tertinggi. EX tertinggi ada di threshold lebih rendah (2-Stage 70.78% di T0.55/K0.60;
1-Stage 70.97% di T0.55/T0.60). Pembenaran per pipeline:
- 2-Stage: T0.65/K0.65 ada di Pareto frontier EX vs token. Di token yang sama (sekitar 280) T0.60/K0.70 EX-nya lebih rendah
  (67.93%), dan K0.70 → K0.75 kehilangan 19 query hanya untuk 13 token.
- 1-Stage: lebih lemah kalau dilihat dari EX saja. T0.60 → T0.65 kehilangan 7 query (−1.33 pp) untuk hemat 44 token.
  Pembenarannya dari aturan recall di atas dan reduksi token terhadap DDL penuh (−19.2% vs −8.2% di T0.60).

Keterbatasan (sebut di bab keterbatasan): batas sekitar 95% ditentukan peneliti setelah melihat hasil trial di dev set,
bukan sebelumnya. Wajar untuk tuning, tapi ini tuning di dev. Satu nilai 0.65 juga membuat Stage 1 kedua pipeline identik.

**Sampling** (`src/utils/sampling.py`, poin 34): 20% dari **tiap** tingkat kesulitan (label `eval_hardness` resmi Spider).
Dev: easy 248 / medium 446 / hard 174 / extra 166 → sampel ≈ 50 / 89 / 35 / 33 = 207. Seed sama di semua notebook.

**Pasangan TEP (poin 48) dan tujuan masing-masing (disepakati peneliti 2026-12-06):** tiap pasangan menjawab
pertanyaan yang berbeda, supaya insight tidak hanya menyebut naik atau turunnya angka.
- **k=0 vs k=9:** membandingkan kedua metode pada konfigurasi terbaiknya masing-masing, yaitu berapa token yang
  dihemat GraphRAG dan berapa EX yang dikorbankan.
- **k=0 vs k=0:** melihat pengaruh schema linking berbasis graf terhadap EX dan penghematan token, tanpa pengaruh
  contoh few-shot. Termasuk apakah penurunan EX disebabkan oleh kolom yang tidak terkirim atau oleh kesalahan
  pembuatan SQL.
- **k=9 vs k=9:** melihat pengaruh penambahan contoh few-shot setara DAIL-SQL (9 contoh), yaitu apakah selisih EX
  kedua metode mengecil atau membesar dibandingkan pada k=0.

---

## 5. Metrik dan enam dimensi analisis

### 5.1 Metrik

| Metrik | Mengukur | Rumus / cara | Sumber kode |
|---|---|---|---|
| **SLA** | Ketepatan retrieval schema sebelum generasi | P/R/F1 `table.column` prediksi vs gold (gold di-parse parser Spider), level tabel dan kolom terpisah, macro-average per query | custom (`sla.py`) |
| **ESM** | Kesetaraan struktur SQL (set per klausa, literal diabaikan) | `Evaluator.eval_exact_match()` | resmi Spider |
| **EX** | Hasil eksekusi sama dengan gold | `eval_exec_match()`, order-sensitive (poin 5) | resmi Spider |
| **CM** | Akurasi per klausa | `eval_partial_match()` + set-op custom | resmi + custom |
| **Token Consumption** | Biaya per query | T = T_in + α·T_out, α = 3 (tokenizer Qwen, T_out sebelum post-processing) | custom |
| **TEP** | Elastisitas EX terhadap token | TEP = (ΔEX/EX_B) / (ΔT/T_B), B = DAIL-SQL | custom (novelty) |
| **QVT** | Konsistensi terhadap parafrase | Rata-rata proporsi variasi benar per gold SQL, hanya grup dengan ≥ 1 variasi benar; benar = EX (poin 10) | custom (Li et al., 2024) |
| Token/column reduction | Penghematan schema | 1 − Σ2-Stage/Σ1-Stage berpasangan per query (poin 33) | custom |
| Latensi | Waktu per tahap (lampiran) | poin 37 | custom |

QVT memakai parafrase **alami** di `dev.json` Spider (470 gold SQL punya ≥ 2 pertanyaan), bukan parafrase buatan (poin 21).

### 5.2 Enam dimensi (`src/dimensions/`)

| Dimensi | Pertanyaan | Metrik | Aturan interpretasi (proposal) |
|---|---|---|---|
| D1 Efisiensi | RM1 | T, EX (+ TEP di `eval_tep`) | TEP < 0 ideal; ≈ 0 netral; > 0 trade-off |
| D2 Struktur SQL | RM2 | ESM + EX berpasangan | 4 kombinasi naik/turun EX dan ESM |
| D3 Komponen SQL | RM2 | CM per klausa | Klausa dengan penurunan terbesar |
| D4 Robustness | RM2 | QVT (+ silang ESM) | ΔQVT ≥ +2% naik; ±2% stabil; < −2% turun |
| D5 Bottleneck | Sumber kegagalan | F1 SLA × EX | Ambang F1 80%, EX 65% (4 kuadran) |
| D6 Ablation few-shot | k optimal | EX vs k | Pola transisi antar k |

D5 hanya dijalankan kalau D2 jatuh ke "EX rendah, ESM rendah" (dibaca arah turun/turun, poin 12).

---

## 6. Hasil yang sudah ada (bahan Bab 4)

### 6.1 1-Stage vs 2-Stage (k = 0, dev penuh)

| Model | EX 1S | EX 2S | ΔEX (pp) | ESM 1S | ESM 2S | T 1S | T 2S | QVT 1S | QVT 2S |
|---|---|---|---|---|---|---|---|---|---|
| 3B | 59.77 | 55.03 | −4.74 | 51.35 | 46.62 | 427.9 | 382.3 | 88.59 | 86.23 |
| 7B | 70.50 | 65.86 | −4.64 | 65.18 | 61.80 | 419.1 | 370.2 | 91.51 | 88.39 |
| 14B | 74.66 | 71.57 | −3.09 | 68.57 | 64.89 | 430.0 | 383.2 | 91.91 | 89.11 |

Dengan k = 9: ΔEX 3B −0.87, 7B −4.94, 14B −2.80 pp.

**SLA** (sama untuk semua model, karena retrieval tidak bergantung LLM):

| | Tabel F1 | Kolom P | Kolom R | Kolom F1 |
|---|---|---|---|---|
| 1-Stage | 66.1 | 20.5 | 90.9 | 31.5 |
| 2-Stage | 68.9 | 42.5 | 89.5 | 53.3 |
| DAIL-SQL (schema penuh) | 52.1 | 14.9 | 95.9 | 24.2 |

**Reduksi 2-Stage terhadap 1-Stage** (berpasangan, 1034 query; sama untuk semua model):
kolom di prompt 15.9 → 7.3 (**−53.9%**), token DDL 133.1 → 84.5 (**−36.5%**), T_in 320.7 → 272.1 (**−15.1%**),
T **−11.7%**. Bagian non-schema prompt (instruksi dll.) 187.6 token, identik di keduanya. Itulah sebabnya reduksi
token jauh lebih kecil daripada reduksi kolom (identitas di poin 33).

**Per difficulty (7B):** ΔEX easy −3.2, medium −4.3, hard −4.6, **extra −7.8 pp**. Penurunan membesar seiring kesulitan query.

**D2 (7B):** EX dan ESM sama-sama turun → kombinasi "EX rendah, ESM rendah" (arah) → D5 dijalankan.

**D3 (7B):** penurunan CM terbesar justru di **SELECT (−2.0 pp)**, lalu FROM (−1.35), WHERE dan Keywords (−0.97).
Ini berbeda dengan dugaan proposal (WHERE/JOIN). Kemungkinan karena kolom yang dibutuhkan di SELECT ikut terpangkas.

**D4:** ΔQVT 3B −2.4, 7B −3.1, 14B −2.8 pp. Semuanya < −2%, jadi menurut tabel proposal: indikasi pemangkasan berlebih.

**D5 (7B):** F1 SLA < 80% di semua level, EX ≥ 65% (2-Stage 65.86% tipis di atas ambang; 3B di bawah 65%).
Recall tinggi (89-94%), precision rendah, jadi F1 rendah terutama karena noise (lebih bisa ditoleransi menurut guide),
bukan karena schema gold hilang.

**D6 (ablation, 7B, `ablation_results.csv`):**

| k | EX 2-Stage | EX 1-Stage | T 2-Stage | T 1-Stage |
|---|---|---|---|---|
| 0 | **67.31** | **70.50** | 371.7 | 419.1 |
| 1 | 66.83 | 68.18 | 417.1 | 464.6 |
| 3 | 64.60 | 67.41 | 510.7 | 558.4 |
| 5 | 63.83 | 67.12 | 606.4 | 654.0 |

EX **turun** saat k naik → pola "EX turun di k besar = context overload / over-prompting". k final = 0.
Hipotesis awal (lonjakan k = 0 → 1) **tidak terbukti**.

### 6.2 Terhadap DAIL-SQL

| Model | EX DAIL k9 | EX DAIL k0 | T DAIL k9 | T DAIL k0 |
|---|---|---|---|---|
| 3B | 66.05 | 60.64 | 1800.7 | 448.2 |
| 7B | 75.63 | 73.11 | 1796.0 | 438.3 |
| 14B | 80.66 | 79.50 | 1802.3 | 438.4 |

**TEP (B = DAIL-SQL, α = 3), dihitung ulang dari Excel:**

| Model | Pasangan | 1-Stage ΔEX / ΔT rel / TEP | 2-Stage ΔEX / ΔT rel / TEP |
|---|---|---|---|
| 3B | G K0 vs D K9 | −6.29 pp / −76% / 0.125 | −11.03 pp / −79% / 0.212 |
| 3B | G K0 vs D K0 | −0.87 / −5% / 0.316 | −5.61 / −15% / 0.629 |
| 3B | G K9 vs D K9 | −6.58 / −51% / 0.196 | −7.45 / −54% / 0.210 |
| 7B | G K0 vs D K9 | −5.13 / −77% / 0.088 | −9.77 / −79% / 0.163 |
| 7B | G K0 vs D K0 | −2.61 / −4% / 0.815 | −7.25 / −16% / 0.639 |
| 7B | G K9 vs D K9 | −4.35 / −51% / 0.112 | −9.28 / −54% / 0.227 |
| 14B | G K0 vs D K9 | −6.00 / −76% / 0.098 | −9.09 / −79% / 0.143 |
| 14B | G K0 vs D K0 | −4.84 / −2% / 3.145 | −7.93 / −13% / 0.792 |
| 14B | G K9 vs D K9 | −5.13 / −51% / 0.124 | −7.93 / −54% / 0.182 |

Cara membaca:
- Semua TEP > 0 dengan ΔT < 0 → kategori **trade-off** (token turun, EX ikut turun).
- Pada best vs best (K0 vs K9) elastisitasnya kecil, 0.09-0.21: token turun ~76-79%, EX relatif turun ~7-15%.
- Pada K0 vs K0 token hampir sama (DAIL zero-shot hanya ~440 token), jadi ΔT kecil dan TEP membesar
  (14B 1-Stage 3.1). Angka TEP dengan penyebut kecil tidak stabil; sebut ini di pembahasan.
- DAIL-SQL lebih tinggi EX di semua model dan semua pasangan k. Keunggulan token metode peneliti
  terutama berasal dari tidak adanya 9 contoh dan pass kedua DAIL, bukan hanya dari pemangkasan schema.

Angka 7B K0 vs K9 cocok dengan `IMPLEMENTATION_DECISIONS.md` poin 48 (1-Stage 0.0884, 2-Stage 0.1627).
`outputs/tables/hasil_tep.json` yang ada sekarang masih versi lama (10/18 baris). Jalankan ulang `eval_tep.ipynb`
dengan file di `result_ourmethod/` dan `result_dail/` supaya tabel resminya lengkap 18 baris.

### 6.3 Jawaban sementara RM

- **RM1:** 2-Stage menekan token (kolom −54%, T_in −15% vs 1-Stage; −76-79% T vs DAIL k9), tetapi **dengan** penurunan EX
  (−3 s.d. −5 pp vs 1-Stage; −5 s.d. −11 pp vs DAIL). Jadi tujuan "tanpa menurunkan performa" belum tercapai. Hasilnya trade-off
  dengan elastisitas rendah.
- **RM2:** penurunan lebih besar di query hard/extra. CM turun paling banyak di SELECT/FROM. QVT turun > 2 pp. Bottleneck bukan
  recall retrieval (recall ~90%) melainkan kombinasi kolom yang terlewat di sebagian query dan kemampuan generasi model kecil.
  Model lebih besar memperkecil gap 2-Stage vs 1-Stage (14B −3.1 pp).

---

## 7. Selisih implementasi dari proposal (WAJIB dicek dan ditulis ulang di Bab 3)

| # | Proposal | Implementasi sekarang | Sumber |
|---|---|---|---|
| 1 | B = Skenario 3 "full schema bypass" (table-level, tanpa graph) | B = **DAIL-SQL**. Table-level menjadi GraphRAG 1-Stage (varian metode peneliti, tetap memakai path tracing FK) | poin 18, 38, 43 |
| 2 | Qwen2.5-Coder-7B via Ollama | HuggingFace transformers, 4-bit NF4, tiga model 3B/7B/14B | poin 33, 36 |
| 3 | Ablation few-shot di 20% **train** set stratified | 20% **dev** set stratified (contoh tetap dari train). Keterbatasan tuning di dev wajib disebut | poin 34 |
| 4 | Tahap retrieval top-k | Top-k% dibuang. Hanya threshold T (tabel) dan K (kolom), dipilih manual dari trial | poin 28, 30, 32, 33 |
| 5 | Tidak ada | Tambahan preprocessing: nama natural, stopword edge, value linking teks + angka, traversal `full`, sambung tabel tanpa PK | poin 30, trial 2026-12-06 |
| 6 | Few-shot by cosine pertanyaan | Few-shot by **skeleton** (de-semanticization, Guo et al. 2023). A/B dengan EX tidak dijalankan | poin 29, 33 |
| 7 | Hipotesis elbow di k = 1 | k terbaik = 0; EX turun saat k naik | `ablation_results.csv` |
| 8 | TEP: GraphRAG vs Baseline | TEP: 1-Stage dan 2-Stage masing-masing vs DAIL, tiga pasangan k | poin 45, 48 |
| 9 | QVT: variasi pertanyaan perlu disiapkan | Parafrase alami `dev.json` | poin 21 |
| 10 | EX dibandingkan sebagai set baris | EX resmi Spider (order-sensitive). Selisihnya dicatat di confound diagnostics | poin 5, 20 |
| 11 | μ = 3 | α = 3 tetap, tetapi **justifikasi pricing Qwen belum ada** | poin 1, 33 |
| 12 | Lima metrik | Enam metrik + token/column reduction + latensi (lampiran) | poin 33, 37 |
| 13 | Threshold 2-Stage dipilih di trial dengan value linking angka | Sempat dimatikan (poin 46); sejak 2026-12-06 angka nyala lagi, run lama tanpa angka perlu di-rerun | poin 46, trial 2026-12-06 |

---

## 8. Keterbatasan yang perlu ditulis

1. Threshold dan k dipilih di dev set, lalu hasil juga dilaporkan di dev (Spider tidak punya split validasi publik). Mitigasi: ablation di sampel 20%, grid kecil, fokus perbandingan relatif (poin 34).
2. Ablation threshold dan few-shot hanya dengan 7B. D6 sama untuk ketiga model.
3. DAIL dikonfigurasi untuk GPT-4; pool contoh dan embedding seleksi berbeda dengan metode peneliti.
4. ΔT vs DAIL K9 memuat token contoh few-shot dan pass kedua, bukan hanya selisih retrieval.
5. SLA memberi 0 untuk 42 query dev yang gold schema-nya kosong (mis. `SELECT count(*) FROM t`); batas atas recall 95.9%.
6. Normalisasi outer JOIN → JOIN untuk parsing ESM (poin 11); 1 baris rusak encoding di `wta_1.sqlite` (0.19% dev, poin 16).
7. Skeleton masking punya kebocoran value huruf kecil tanpa kutip dan sinonim (poin 29).
8. EX bisa false positive (dua query beda logika dengan hasil sama, mis. tabel kosong).
9. α = 3 perlu justifikasi harga.

---

## 9. Yang masih harus dikerjakan / dicek sebelum menulis final

- [ ] Jalankan ulang `eval_tep.ipynb` atas `result_ourmethod/` + `result_dail/` → `hasil_tep.xlsx` 18 baris.
- [ ] **Cek konsistensi seleksi few-shot di ablation:** `ablation_results.csv` mencatat `few_shot_selection = question`,
      sedangkan default run final `skeleton`. EX 2-Stage k0 ablation (67.31) juga berbeda dengan run final (65.86).
      Pastikan setelan mana yang dipakai di tiap run sebelum menulis D6 dan metodologi few-shot.
- [ ] Putuskan cara menampilkan tiga kondisi di Dimensi 2-6 (open item F): sekarang D2-D5 hanya 1-Stage vs 2-Stage.
- [ ] Cari harga input/output Qwen (atau model terdekat) untuk justifikasi α.
- [ ] Angka trial preprocessing yang dikutip harus dari run `max_ngram = 2` (poin 32).
- [ ] Putuskan apakah ablation "1-Stage+" dan "head-to-head murni" (value linking off) dijalankan/dilaporkan (poin 39).
- [ ] `combine_models.py` untuk tabel tiga model.
- [ ] Atribusi kode: tandai jelas mana evaluator resmi Spider dan mana kode custom (lihat `CLAUDE.md`).

---

## 10. Peta bab ke sumber

| Bab / subbab | Ambil dari |
|---|---|
| 1 Latar belakang, RM | Bagian 1 di atas, proposal |
| 2 Landasan teori metrik | `context/proposal-metrics-dimension/01-*.md`, `METRICS_EXPLAINED.md` |
| 2 DAIL-SQL | `context/DAIL_SQL_EXPLAINED.md` |
| 3 Data & sampling | Bagian 1 dan 4, poin 34 |
| 3 Arsitektur metode | Bagian 2-3 |
| 3 Skenario & ablation | Bagian 4, `proposal-metrics-dimension/02-*.md` (sesuaikan dengan Bagian 7) |
| 3 Metrik & dimensi | Bagian 5, `EVALUATION_ANALYSIS_GUIDE.md`, `DIMENSIONS_EXPLAINED.md` |
| 4 Hasil trial | `hasil_trial_preprocessing.xlsx`, `hasil_trial_thresholds.xlsx`, `TRIAL_COLUMNS_EXPLAINED.md` |
| 4 Hasil utama & dimensi | Bagian 6, Excel di `outputs/tables/result_*` |
| 4 TEP | Bagian 6.2, `hasil_tep.xlsx` (setelah dijalankan ulang) |
| 5 Kesimpulan, saran | Bagian 6.3, 8 |
