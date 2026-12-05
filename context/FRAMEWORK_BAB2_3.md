# Framework Penulisan Bab 2 dan Bab 3

> Disusun 2026-12-01 dari tiga sumber: proposal (`[R1] PreThesis_Text-to-SQL.pdf`), kode di `src/` + `config.py`,
> dan `reports/metodologi_graphrag.html`. Kalau ketiganya berbeda, **kode dan hasil run yang berlaku**;
> proposal hanya dipakai untuk teks yang masih valid.
>
> Kode sumber di kolom "Sumber": **P** = proposal (nomor halaman PDF), **H** = `metodologi_graphrag.html` (nama bagian),
> **K** = file kode, **R** = `context/THESIS_RECAP.md`.
> Status: **Tetap** · **Padatkan** (isi sama, lebih pendek) · **Ubah** (isi diganti) · **Baru** · **Potong** (sebagian besar dibuang).

---

## 0. Anggaran halaman dan aturan umum

| Bab | Target |
|---|---|
| Bab 1 | 5 |
| Bab 2 | **20** |
| Bab 3 | **28** |
| Bab 4–5 | 10 |
| Subtotal | 63 |
| Sisa | 17 (untuk Bab 4; atau daftar pustaka/lampiran kalau ikut dihitung dalam 80) |

**Pembagian Bab 2 vs Bab 3:** Bab 2 = teori dan penelitian orang lain (*apa itu X, kenapa X dipakai di literatur*).
Bab 3 = apa yang **kamu** lakukan dan dengan nilai berapa, jadi porsinya paling besar. Bab 3 menulis prosedur dan nilai
yang dipilih; **bukti** pemilihannya (tabel trial, grafik ablation) masuk Bab 4 atau lampiran.

**Istilah wajib konsisten di seluruh laporan:**

| Pakai | Jangan pakai | Catatan |
|---|---|---|
| DAIL-SQL (baseline) | – | Satu-satunya "baseline" |
| GraphRAG 1-Stage | "baseline", "baseline RAG" | Di kode namanya `baseline`; jangan bawa ke laporan |
| GraphRAG 2-Stage | "GraphRAG" saja | Di kode namanya `graphrag` |
| ESM | EM | Metrik yang dipakai Exact **Set** Match |
| α (bobot token output) | μ | Proposal masih memakai μ |
| D. Gao et al. (2023) = DAIL-SQL | Gao et al. (2024) – DAIL | Bedakan dari Y. Gao et al. (2024) = survei RAG |
| Zhu et al. (2025) = EllieSQL | Cao et al. (2024) – EllieSQL | Cao et al. (2024) itu RSL-SQL |
| Yu et al. (satu tahun saja) | campur 2018/2019 | Daftar pustaka proposal 2019, H menulis 2018 |

**Referensi yang perlu ditambah ke daftar pustaka:** Wang et al. (2020) RAT-SQL; Dettmers et al. (2023) QLoRA (NF4);
sumber harga token untuk α = 3 (belum ada). Yu et al. (Spider), Guo et al. (2023), Chen et al. (2024) BGE-M3,
Hui et al. (2024) Qwen2.5-Coder, dan Zhu et al. (2025) sudah ada di proposal.

---

## 1. Bab 2 — Tinjauan Referensi (±20 hlm, proposal ±53)

### 1.1 Ringkasan struktur

| Subbab | Subsubbab | Asal proposal | Status | Tabel / Gambar | Target hlm |
|---|---|---|---|---|---|
| 2.1 Text-to-SQL | – | 2.1, 2.1.1, 2.1.2 (hlm 14–17) | Padatkan | Gambar contoh pertanyaan → SQL (opsional) | 1 |
| 2.2 Relational Database dan SQL | – | 2.2.1–2.2.3 (hlm 17–21) | Padatkan | Gambar ERD kecil + tabel klausa SQL | 0,75 |
| 2.3 Schema Linking | 2.3.1 Name-based dan Value-based Linking | 2.3.1 + 2.3.2 (hlm 21–22) | Ubah | Gambar contoh n-gram → kolom/nilai (opsional) | 0,75 |
| | 2.3.2 Schema Linking Semantic dan Hybrid | 2.3.3 (hlm 22–23) | Ubah | – | 0,5 |
| | 2.3.3 Graph-Based Schema Linking | 2.3.4 (hlm 23–24) | Padatkan | – | 0,5 |
| 2.4 Large Language Model | 2.4.1 Transformer dan Instruction Tuning | 2.4.1 + 2.4.2 (hlm 24–25) | Padatkan | – | 0,5 |
| | 2.4.2 Quantization 4-bit (NF4) | 2.4.4 (hlm 26–27) | Ubah kecil | – | 0,5 |
| | 2.4.3 Qwen2.5-Coder-Instruct (3B, 7B, 14B) | 2.4.5 (hlm 27–28) | Ubah | Tabel tiga ukuran model | 0,5 |
| 2.5 Prompt Engineering | 2.5.1 Zero-Shot dan Few-Shot Prompting | 2.5.1 + 2.5.2 (hlm 28–29) | Padatkan | – | 0,75 |
| | 2.5.2 Pemilihan Contoh: Kemiripan Pertanyaan vs Skeleton | – | Baru | Tabel contoh pertanyaan vs skeleton | 0,75 |
| | 2.5.3 Instruction-Based dan Structured Prompt | 2.5.3 + 2.5.4 (hlm 29–31) | Padatkan | – | 0,5 |
| | 2.5.4 Context Window, Token, dan Konteks Berlebih | 2.5.5 + 2.4.3 (hlm 25–26, 31–32) | Padatkan | – | 0,5 |
| | 2.5.5 Representasi Prompt pada Text-to-SQL | 2.5.6 (hlm 32–33) | Padatkan | Tabel lima representasi | 0,5 |
| 2.6 Retrieval-Augmented Generation | 2.6.1 Arsitektur RAG | 2.6.1 (hlm 33–34) | Padatkan | Gambar alur RAG | 0,5 |
| | 2.6.2 Semantic Retrieval dan Cosine Similarity | 2.6.2 + 2.6.3 (hlm 34–37) | Padatkan | Rumus cosine | 0,75 |
| | 2.6.3 Threshold Filtering pada Retrieval | – | Baru | Gambar top-k vs threshold (opsional) | 0,75 |
| 2.7 Graph | 2.7.1 Dasar Graph dan Knowledge Graph | 2.7.1 + 2.7.2 (hlm 37–39) | Padatkan | Rumus G = (V, E) | 0,5 |
| | 2.7.2 Representasi Schema sebagai Graph | 2.7.3 (hlm 39–40) | Tetap | Gambar contoh schema graph | 0,75 |
| 2.8 GraphRAG | 2.8.1 Konsep GraphRAG | 2.8 + 2.8.1 (hlm 40–43) | Potong | – | 0,75 |
| | 2.8.2 Granularitas Retrieval Schema: Tabel vs Kolom | menggantikan 2.8.3 (hlm 44–45) | Ubah | Tabel perbandingan tabel vs kolom | 0,75 |
| 2.9 Evaluasi Sistem Text-to-SQL | 2.9.1 Schema Linking Accuracy (SLA) | 2.9.1 (hlm 45–46) | Padatkan | Rumus P, R, F1 | 0,75 |
| | 2.9.2 Exact Set Match (ESM) | 2.9.2 (hlm 47) | Tetap | – | 0,5 |
| | 2.9.3 Execution Accuracy (EX) | 2.9.3 (hlm 47–48) | Padatkan | Rumus EX | 0,5 |
| | 2.9.4 Component Match (CM) | 2.9.4 (hlm 48–49) | Padatkan | – (rujuk tabel klausa di 2.2) | 0,5 |
| | 2.9.5 Token Consumption dan TEP | 2.9.5 (hlm 49–50) | Ubah | Rumus T dan TEP + tabel tanda TEP | 0,75 |
| | 2.9.6 Query Variance Testing (QVT) | 2.9.6 (hlm 50–52) | Padatkan | Rumus QVT | 0,5 |
| 2.10 Penelitian Terdahulu | 2.10.1 Pendekatan Berbasis LLM dan RAG | 2.10.1 + 2.10.2 (hlm 52–55) | Padatkan | – | 0,5 |
| | 2.10.2 DAIL-SQL | sebagian 2.10.1 | Baru | Gambar alur DAIL dua pass | 1,25 |
| | 2.10.3 Pendekatan Berbasis Graph | 2.10.3 + 2.8.2 (hlm 43–44, 55–57) | Padatkan | – | 0,5 |
| 2.11 Tabel Ringkasan Penelitian Terdahulu | – | 2.11 (hlm 58–65) | Padatkan | Tabel ringkasan (boleh dipindah ke lampiran) | 1 |
| 2.12 Research Gap | – | 2.12 (hlm 66) | Ubah | – | 0,5 |
| **Total** | | | | | **20** |

### 1.2 Isi per subbab

**2.1 Text-to-SQL** — Sumber: P 14–17.
- NLP dan semantic parsing cukup satu paragraf: teks diubah jadi representasi formal yang bisa dieksekusi.
- Definisi Text-to-SQL; tantangan: bahasa user beda dengan nama schema, cross-domain (DB uji belum pernah dilihat), query kompleks (JOIN, nested). Detail Spider ada di Bab 3.

**2.2 Relational Database dan SQL** — Sumber: P 17–21.
- Tabel, kolom, PK, FK, schema. Tekankan PK/FK karena graph dibangun dari situ.
- Satu tabel klausa (SELECT, WHERE, GROUP BY, HAVING, ORDER BY, JOIN, set operation). Tabel ini dirujuk lagi oleh CM.

**2.3 Schema Linking** — Sumber: P 21–24, K `external/dail_sql/utils/linking_utils/`, K `src/retrieval/value_linking.py`.
- 2.3.1 **(Ubah)**: buka dengan definisi schema linking (satu paragraf; L. Shi et al., 2025). Lalu linking **leksikal**: pertanyaan dipecah jadi n-gram, dicocokkan (exact/partial match) ke **nama** tabel/kolom (*name-based*) dan ke **isi sel** DB (*value-based*). Asalnya RAT-SQL (Wang et al., 2020). DAIL-SQL memakai cara ini hanya untuk me-mask pertanyaan saat memilih contoh, bukan untuk memangkas schema. CoreNLP di DAIL hanya untuk tokenisasi dan lemma. Kelemahan: gagal untuk sinonim ("older than" vs `age`).
- 2.3.2 **(Ubah)**: linking **semantic** dengan embedding (paragraf BERT/RoBERTa dari 2.3.2 lama dipindah ke sini). Tutup dengan pendekatan **hybrid**: semantic untuk nama (menangkap sinonim) + exact match untuk nilai (nilai sel tidak punya padanan di nama kolom).
- 2.3.3: padatkan (Zhang et al., 2023). DCG-SQL cukup satu kalimat; detailnya di 2.10.3.

**2.4 Large Language Model** — Sumber: P 24–28.
- 2.4.1: self-attention singkat + arti label "Instruct".
- 2.4.2: konsep 4-bit; tambahkan NF4 dan double quantization (Dettmers et al., 2023). Parameter detailnya di Bab 3.
- 2.4.3 **(Ubah)**: keluarga Qwen2.5-Coder-Instruct (Hui et al., 2024). Alasan memakai **tiga ukuran**: melihat apakah trade-off berubah dengan kapasitas model; ketiganya muat di GPU T4 16 GB setelah 4-bit. Hapus kalimat "7B dipilih karena…".
- Halusinasi (2.4.3 lama) dipindah ke 2.5.4.

**2.5 Prompt Engineering** — Sumber: P 25–33.
- 2.5.1: definisi zero-shot, few-shot, dan ICL. Run utama zero-shot (k = 0). Pertahankan Chang & Fosler-Lussier (2023) (penyajian schema berpengaruh besar) dan Tang et al. (2025) (terlalu banyak contoh tidak selalu lebih baik).
- 2.5.2 **(Baru)**: kemiripan pertanyaan mentah cenderung memilih contoh yang **topiknya** sama ("singer"), bukan yang **struktur SQL**-nya sama. De-semanticization (Guo et al., 2023): kata domain di-mask, retrieval dilakukan pada kerangka pertanyaan. DAIL Selection (D. Gao et al., 2023) adalah versi dua tahap: pertanyaan ter-mask + kemiripan skeleton SQL. Cukup konsepnya; aturan masking milikmu di Bab 3.
- 2.5.3: instruksi eksplisit (format output, dialek SQLite) + structured prompt (delimiter, header `###`).
- 2.5.4: trade-off kelengkapan konteks vs token; lost in the middle (Liu et al., 2024); konteks berlebih memicu halusinasi (Gurawa & Dharmik, 2025). Ini motivasi pemangkasan schema.
- 2.5.5: BSP, TRP, ODP, CRP, ASP dalam bentuk tabel. Dirujuk oleh DAIL-SQL (CRP) dan prompt hybrid milikmu.

**2.6 Retrieval-Augmented Generation** — Sumber: P 33–37.
- 2.6.1: retriever, augmentation, generator; Naive/Advanced/Modular RAG (Y. Gao et al., 2024; perbaiki tahun sitasi). Advanced RAG menyebut filter threshold (jembatan ke 2.6.3).
- 2.6.2: dense embedding, bi-encoder, rumus cosine, BGE-M3 (Chen et al., 2024). Contoh few-shot dipilih dari kemiripan **skeleton**, bukan pertanyaan mentah.
- 2.6.3 **(Baru)**: top-k tetap memaksa jumlah item yang sama untuk setiap pertanyaan, padahal kebutuhan tabel/kolom berbeda-beda. Threshold membuat jumlahnya adaptif. Skala skor cosine tergantung model embedding, jadi nilai threshold harus dituning secara empiris. Kaitkan ke trade-off recall–precision (Glass et al., 2025) dan filter post-retrieval di Advanced RAG. Nilai T/K yang dipakai **jangan** ditulis di sini.

**2.7 Graph** — Sumber: P 37–40.
- 2.7.1: G = (V, E), path, shortest path (dasar traversal); knowledge graph satu paragraf.
- 2.7.2: schema graph (node = kolom, edge = keanggotaan PK dan FK); Fey et al. (2024), Campêlo et al. (2023), Safdarian et al. (2025).

**2.8 GraphRAG** — Sumber: P 40–45.
- 2.8.1 **(Potong)**: konsep GraphRAG dan tiga kelemahan vector RAG (Edge et al., 2025; Han et al., 2025; Gupta et al., 2024). Pipeline Microsoft (chunking, Leiden, map-reduce) cukup satu kalimat karena tidak dipakai. Isi 2.8.2 lama (DCG-SQL) pindah ke 2.10.3.
- 2.8.2 **(Ubah)**: granularitas retrieval schema. Level **tabel**: semua kolom tabel terpilih ikut, recall aman, token lebih banyak. Level **kolom**: hanya kolom relevan, hemat token, risiko kolom tertinggal. Ini landasan teori 1-Stage vs 2-Stage. Pijakan: DTS-SQL (filtering tabel), DCG-SQL (schema pruning tabel+kolom).

**2.9 Evaluasi** — Sumber: P 45–52.
- 2.9.1: P, R, F1; recall lebih penting daripada precision. Tegaskan SLA **bukan** metrik resmi Spider.
- 2.9.2–2.9.4: padatkan. CM merujuk tabel klausa di 2.2.
- 2.9.5 **(Ubah)**: pakai α, bukan μ. Interpretasi TEP harus mengikuti arah perubahan token. EllieSQL menambah token (ΔT > 0), jadi di sana TEP tinggi berarti baik. Penelitian ini mengurangi token (ΔT < 0), jadi: TEP < 0 ideal (lebih akurat **dan** lebih hemat), ≈ 0 netral, > 0 trade-off (hemat, tapi akurasi turun). Hapus kalimat "semakin tinggi TEP semakin efisien".
- 2.9.6: rumus dua lapis (Li et al., 2024).

**2.10 Penelitian Terdahulu** — Sumber: P 52–57.
- 2.10.1: DIN-SQL (multi-pass, boros token) dan RAGSQL (retrieval konteks) masing-masing satu paragraf; buang detail training RAGSQL.
- 2.10.2 **(Baru)**: DAIL-SQL sebagai baseline.
  - Representasi: CRP, cukup rujuk ke 2.5.5.
  - Organisasi contoh: FI_O / SQL_O / DAIL_O (pertanyaan + SQL tanpa schema).
  - Seleksi: DAIL Selection dua tahap.
  - Hasil SOTA di Spider; kelemahannya mengirim seluruh schema ditambah banyak contoh, sehingga tokennya besar.
- 2.10.3: RAT-SQL/Graphix sebagai pendahulu; DCG-SQL (schema pruning, retrieval demonstrasi berbasis graph).

**2.11 Tabel Ringkasan** — Sumber: P 58–65.
- Sisakan baris yang benar-benar dirujuk: DAIL-SQL, DESEM, DCG-SQL, EllieSQL, NL2SQL360, DTS-SQL, RAGSQL, Edge GraphRAG.
- Perbaiki sitasi EllieSQL dan tahun DAIL. Font kecil atau landscape; boleh dipindah ke lampiran kalau halaman kurang.

**2.12 Research Gap (Ubah)**
- Celah: (1) trade-off token vs akurasi jarang diukur secara eksplisit; (2) belum ada perbandingan granularitas retrieval schema berbasis graph (tabel vs kolom) terhadap baseline SOTA yang mengirim schema penuh; (3) QVT jarang dipakai untuk sistem RAG; (4) model open-source kecil–menengah (3B–14B).
- Usulan: GraphRAG 1-Stage dan 2-Stage dibandingkan dengan DAIL-SQL pada Qwen2.5-Coder 3B/7B/14B, dengan SLA, ESM, EX, CM, T, TEP, dan QVT.
- Hapus "dijalankan secara lokal" (eksperimen berjalan di Kaggle).

---

## 2. Bab 3 — Metode Penelitian (±28 hlm, proposal ±46)

Urutan judul 3.x mengikuti template proposal (Data → Pra-pemrosesan → EDA → Feature Engineering → Arsitektur Model → Desain Penelitian → Aplikasi).
Retrieval (proposal 3.4.2–3.4.4) dipindah dari "Pra-pemrosesan" ke "Arsitektur Model", karena dijalankan per pertanyaan saat inferensi.
Yang tersisa di 3.4 hanya langkah yang dijalankan **sekali** sebelum eksperimen (graph, indeks, skeleton, preprocessing DAIL).

### 2.1 Ringkasan struktur

| Subbab | Subsubbab | Asal proposal | Status | Tabel / Gambar | Target hlm |
|---|---|---|---|---|---|
| 3.1 Kerangka Berpikir | – | 3.1 (hlm 67–68) | Ubah | Gambar kerangka berpikir | 1 |
| 3.2 Pengumpulan dan Deskripsi Data | 3.2.1 Deskripsi dan Struktur Dataset | 3.2.1 (hlm 69–71) | Padatkan | Tabel file dataset dan kegunaannya | 1 |
| | 3.2.2 Tingkat Kesulitan Query | 3.2.2 (hlm 71) | Tetap | Tabel distribusi kesulitan | 0,5 |
| | 3.2.3 Pengambilan Sampel Data | – | Baru | Tabel sampel per tingkat kesulitan | 0,5 |
| | 3.2.4 Protokol Evaluasi Spider | 3.2.3 (hlm 71–73) | Padatkan | – | 0,5 |
| | 3.2.5 Alasan Pemilihan Spider | 3.2.4 (hlm 73–74) | Padatkan | – | 0,25 |
| 3.3 Arsitektur Sistem | – | 3.3 (hlm 74–76) | Ubah | Gambar arsitektur + tabel perbandingan tiga metode | 1,5 |
| 3.4 Pra-pemrosesan Data | 3.4.1 Konstruksi Schema Graph | 3.4.1 (hlm 76–79) | Padatkan | Gambar graph concert_singer | 1,5 |
| | 3.4.2 Preprocessing Pertanyaan dan Nama Schema | – | Baru | Tabel langkah preprocessing + contoh | 0,5 |
| | 3.4.3 Skeleton Pertanyaan untuk Few-Shot | sebagian 3.4.4 (hlm 82–84) | Baru | Tabel contoh pertanyaan → skeleton | 0,75 |
| | 3.4.4 Preprocessing DAIL-SQL | – | Baru | – | 0,5 |
| 3.5 Analisis Data Eksploratif | – | 3.5 (hlm 84–86) | Padatkan | Tabel statistik graph + 1 grafik | 1 |
| 3.6 Feature Engineering | – | 3.6 (hlm 86–87) | Padatkan | – | 0,25 |
| 3.7 Arsitektur Model | 3.7.1 GraphRAG 1-Stage | – | Baru | Gambar alur 1-Stage + contoh DDL | 1 |
| | 3.7.2 GraphRAG 2-Stage | 3.4.2 (hlm 79–81) | Ubah | Gambar Stage 1 dan Stage 2 + tabel parameter | 2 |
| | 3.7.3 Graph Traversal | 3.4.3 (hlm 81–82) | Ubah | Gambar simulasi traversal (21 → 14 → 6 kolom) | 1 |
| | 3.7.4 Retrieval Contoh Few-Shot | 3.4.4 (hlm 82–84) | Ubah | Tabel parameter few-shot | 0,5 |
| | 3.7.5 DAIL-SQL sebagai Baseline | – | Baru | Gambar alur DAIL + tabel konfigurasi | 1,5 |
| | 3.7.6 Konstruksi Prompt | 3.7.1.1–3.7.1.2 (hlm 87–92) | Padatkan | Tabel contoh DDL + tabel struktur prompt | 2 |
| | 3.7.7 Inferensi LLM dan Quantization | 3.7.1.3–3.7.1.5 (hlm 92–93) | Ubah | Tabel parameter LLM + quantization | 1 |
| | 3.7.8 Post-processing SQL | 3.7.2 (hlm 93–96) | Padatkan | Tabel contoh sebelum → sesudah (opsional) | 1 |
| 3.8 Desain Penelitian | 3.8.1 Skenario dan Protokol Eksperimen | 3.8.1 (hlm 96–97) | Ubah | Gambar/tabel tahap eksperimen | 1,5 |
| | 3.8.2 Metrik Evaluasi | 3.8.2 (hlm 97–100) | Ubah | Tabel metrik: rumus, kode, resmi/custom | 1,5 |
| | 3.8.3 Analisis Hasil Evaluasi (6 Dimensi) | 3.8.3 (hlm 100–109) | Padatkan | Tabel 3.9–3.13 lama (TEP disesuaikan) | 3,5 |
| 3.9 Desain Aplikasi dan Deployment | – | 3.9 (hlm 109–112) | Ubah | Use case, wireframe, arsitektur deployment, tabel eksperimen vs demo | 2 |
| **Total** | | | | | **28,25** |

### 2.2 Isi per subbab

**3.1 Kerangka Berpikir (Ubah)** — Sumber: P 67–68, R §1.
- Alur: schema penuh boros token dan bisa mengganggu → retrieval selektif berbasis graph → dua varian granularitas (1-Stage: tabel, 2-Stage: kolom) → dibandingkan dengan DAIL-SQL (SOTA, schema penuh) → diukur dengan metrik akurasi + token + konsistensi.
- Ganti "dibandingkan dengan baseline RAG". Satu diagram kerangka cukup.

**3.2.1 Deskripsi Dataset** — Sumber: P 69–71, H "Data & database".
- Spider (Yu et al.; pilih satu tahun): 10.181 pertanyaan, 200 DB, 138 domain.
- Yang dipakai: train_spider 7.000 / 140 DB (pool contoh GraphRAG), train_others 1.659 (tambahan pool DAIL, total 8.659), dev 1.034 / 20 DB (set uji), file `.sqlite` (eksekusi + value linking).
- Train dan dev tidak berbagi DB (0 `db_id` sama), jadi contoh few-shot tidak membocorkan data uji.
- `tables.json` menyimpan nama asli dan nama natural (anotasi Spider). Test set tidak dipakai.

**3.2.2 Tingkat Kesulitan** — label `eval_hardness` resmi. Dev: easy 248 / medium 446 / hard 174 / extra 166.

**3.2.3 Pengambilan Sampel (Baru)** — Sumber: K `src/utils/sampling.py`, H "Cara pengambilan data uji".
- Run final: seluruh 1.034 pertanyaan dev, tiga metode × tiga model, ID pertanyaan tetap.
- Trial threshold: 20% stratified per tingkat kesulitan (±207: 50/89/35/33), seed 42, satu sampler untuk semua notebook.
- Ablation few-shot: dev **penuh** (bukan 20% train seperti di proposal).
- Keterbatasan (dirangkum di Bab 5): parameter dipilih di dev dan hasil juga dilaporkan di dev, karena Spider tidak punya split validasi publik.

**3.2.4 Protokol Evaluasi Spider** — Sumber: P 71–73, CLAUDE.md "Atribusi kode".
- Evaluator resmi (`evaluation.py`, `process_sql.py`) dipanggil apa adanya untuk ESM, EX, CM, dan hardness.
- Kode custom: pembungkus per query, CM set operation, SLA, T, TEP, QVT.
- Satu kalimat soal normalisasi outer JOIN untuk parsing ESM dan data rusak `wta_1` (0,19% dev).

**3.2.5 Alasan Spider** — benchmark cross-domain paling banyak dipakai, evaluator resmi tersedia, ada parafrase alami untuk QVT, bisa dijalankan lokal (SQLite).

**3.3 Arsitektur Sistem (Ubah)** — Sumber: H "Alur besar" (diagram 5 baris).
- Satu gambar: Data → Persiapan → **tiga metode** (DAIL-SQL, 1-Stage, 2-Stage) → Generasi bersama (prompt builder, Qwen, cleaner) → Evaluasi (7 metrik → 6 dimensi).
- Paragraf: komponen yang **sama** untuk ketiga metode (LLM, decoding, set uji, evaluator) vs yang **berbeda** (schema yang dikirim, cara memilih contoh). Tabel "Aspek" di H "Tiga metode" bisa langsung dipakai.

**3.4.1 Konstruksi Schema Graph** — Sumber: P 76–79, K `src/core/schema.py`, H "Graf skema".
- Graph kolom (2-Stage): node `db.tabel.kolom` dengan atribut; edge `belongs_to_pk` dan `foreign_key`; edge `same_table` untuk tabel tanpa PK, hanya di salinan graph untuk traversal.
- Graph tabel (1-Stage): node = tabel, edge = FK.
- DAIL tidak memakai graph.
- Gambar contoh `concert_singer` dari H.
- ⚠️ Statistik graph harus dihitung ulang dari `schema.py`. Proposal menulis 4.503 node / 3.847 edge, sedangkan CLAUDE.md dan H menulis 8.747 node / 2.854 edge.

**3.4.2 Preprocessing Pertanyaan dan Nama Schema (Baru)** — Sumber: K `retrieval.py` (`_extract_phrases`), config.
- Normalisasi nama (underscore/camelCase → spasi, lowercase).
- Teks embedding memakai nama natural Spider (`StuID` → "student id"); DDL tetap nama asli.
- Pertanyaan → n-gram 1–2 kata; mode stopword `edge` dengan daftar kustom (bukan NLTK, karena NLTK membuang kata seperti "from" dan "before").
- Indeks embedding BGE-M3 nama tabel/kolom dan indeks nilai sel (value linking) dibangun sekali per DB, disimpan di memori, tanpa vector database.
- Sebut bahwa langkah-langkah ini **dibekukan** setelah trial preprocessing (hasilnya di Bab 4), bukan dituning per run.

**3.4.3 Skeleton Pertanyaan (Baru)** — Sumber: K `src/skeleton/masking.py`, H "Few-shot".
- Empat aturan mask (spaCy): angka; entitas/kebangsaan; kata yang lemma-nya sama dengan nama tabel/kolom DB pertanyaan itu sendiri; teks dalam kutip (tambahan peneliti).
- Kata penentu operator (count, average, most, have, dst.) tidak pernah di-mask.
- Contoh: "What are the names of the singers who are not French?" → "What are the [MASK] of the [MASK] who are not [MASK]?"
- Dijalankan sekali untuk train dan dev. Bedanya dengan Guo et al.: disederhanakan, tanpa tahap skeleton SQL.

**3.4.4 Preprocessing DAIL-SQL (Baru)** — Sumber: K `src/experiments/dail_preprocess.py`.
- Schema linking ala RAT-SQL dengan Stanford CoreNLP 3.9.2 (tokenisasi + lemma) → `sc_link` / `cv_link` untuk masking pertanyaan.
- GloVe dilewati karena vektornya tidak pernah dibaca kode DAIL (hasil linking sama).
- Pool contoh = train_spider + train_others.

**3.5 EDA** — Sumber: P 84–86.
- Pertahankan statistik graph (angka baru, lihat 3.4.1) dan distribusi kesulitan.
- Distribusi panjang pertanyaan dan frekuensi klausa: pertahankan hanya kalau dirujuk di Bab 4 (mis. klausa yang paling sering turun di CM).

**3.6 Feature Engineering** — satu paragraf: tidak ada feature engineering manual; perannya digantikan schema linking dan prompt engineering.

**3.7.1 GraphRAG 1-Stage (Baru)** — Sumber: K `src/retrieval/baseline.py`, H "Tiga metode".
- Langkah: n-gram → skor tabel = cosine maksimum n-gram vs nama natural tabel → pilih tabel dengan skor ≥ **T = 0,65** (tanpa batas jumlah) → table path tracing (shortest path antar tabel terpilih lewat FK; tabel di jalur ikut) → DDL semua kolom tabel terpilih + FOREIGN KEY.
- Satu panggilan LLM. Contoh DDL dari H.

**3.7.2 GraphRAG 2-Stage (Ubah)** — Sumber: K `src/retrieval/retrieval.py`, `value_linking.py`, H.
- Stage 1: tabel dengan skor ≥ **T = 0,60**; kalau tidak ada yang lolos, ambil 1 tabel terbaik.
- Stage 2: kolom di tabel kandidat, teks embed = nama natural kolom saja, skor ≥ **K = 0,70**; fallback 1 kolom terbaik.
- Value linking: n-gram yang sama persis dengan nilai sel teks (bukan PK/FK/`*id`; `*_code` ikut; nilai yang muncul di > 3 kolom diabaikan; maks. 5 kolom per pertanyaan; angka **tidak** dipakai) → kolomnya ditambahkan sebagai anchor.
- Hapus dari proposal: top-k dan grid threshold 0,2–0,7. Tabel 3.1 proposal diganti tabel parameter baru.

**3.7.3 Graph Traversal (Ubah)** — Sumber: P 81–82, H "Simulasi".
- Shortest path untuk setiap pasangan anchor di graph kolom.
- Mode `fk_only`: dari jalur itu hanya kedua ujung edge `foreign_key` (kolom JOIN) yang ditambahkan; mode `full` tidak dipakai.
- DDL berisi anchor + kolom JOIN, dengan anotasi FOREIGN KEY.
- Simulasi 3 langkah dari H (21 → 14 → 6 kolom) cocok sebagai gambar.

**3.7.4 Retrieval Contoh Few-Shot (Ubah)** — Sumber: P 82–84, K `few_shot.py`.
- Skeleton train di-embed BGE-M3 sekali; skeleton pertanyaan uji di-embed; ambil k contoh dengan cosine tertinggi.
- Prompt berisi pertanyaan dan SQL **asli** contoh tersebut.
- 1-Stage dan 2-Stage memakai indeks dan k yang sama.
- Hapus paragraf "masih memakai question similarity".

**3.7.5 DAIL-SQL sebagai Baseline (Baru)** — Sumber: K `src/retrieval/dail.py`, H "Tiga metode" tab DAIL.
- Kode asli (commit 2061f68) dipakai tanpa diubah; hanya LLM yang diganti (GPT-4 → Qwen) untuk kedua pass.
- Alur: representasi SQL (CREATE TABLE seluruh DB dari `sqlite_master`), organisasi QA. Pass 1: pertanyaan ter-mask (`<mask>`/`<unk>`), mpnet, jarak Euclidean, 9 contoh → SQL awal → skeleton SQL. Pass 2: DAIL Selection (skeleton mirip, Jaccard ≥ 0,85, didahulukan) → SQL final.
- k = 9 (konfigurasi asli) dan k = 0 (satu pass). Tanpa self-consistency. Token = pass 1 + pass 2.
- Perbedaan yang sengaja dibiarkan: pool 8.659 vs 7.000, mpnet vs BGE-M3, dua pass, konfigurasi yang dituning untuk GPT-4. Jadi yang dibandingkan adalah best config vs best config.

**3.7.6 Konstruksi Prompt** — Sumber: P 87–92, K `generation.py`, H "Bentuk prompt".
- Format hybrid ASP + CRP + TRP + ODP (rujuk 2.5.5). Header: Task, Database Schema, Examples (kalau k > 0), Question, Instructions (**6 aturan**), Answer + ```` ```sql ````.
- Prompt dikirim mentah tanpa chat template; generasi berhenti di ```` ``` ````.
- Contoh prompt DAIL berdampingan (dari H).
- Pertahankan Tabel 3.5 (contoh DDL) dan 3.6 (struktur final prompt), diperbarui.

**3.7.7 Inferensi LLM dan Quantization (Ubah)** — Sumber: P 92–93, H "Konfigurasi lengkap".
- Qwen2.5-Coder-Instruct 3B/7B/14B lewat HuggingFace Transformers (bukan Ollama).
- Greedy (temperature 0, `do_sample=False`), `max_new_tokens` 256 (DAIL asli 200), NF4 + double quant + float16, Kaggle T4.
- Tabel 3.7 dan 3.8 proposal tetap, ditambah baris ukuran model.

**3.7.8 Post-processing SQL** — Sumber: P 93–96.
- Buang markdown, ambil SELECT pertama, potong penjelasan, buang sintaks non-SQLite (NULLS LAST, ILIKE, `::text`), hapus alias di query satu tabel.
- DAIL memakai cleaner aslinya. T_out dihitung **sebelum** dirapikan.

**3.8.1 Skenario dan Protokol Eksperimen (Ubah)** — Sumber: H "Protokol eksperimen", R §4.
- Hapus "full schema bypass".
- Lima tahap berurutan:
  1. Trial preprocessing (tanpa LLM, diukur dengan SLA) → kombinasi dibekukan.
  2. Trial threshold (20%, 7B, zero-shot; EX + recall kolom + reduksi token) → 1-Stage T = 0,65; 2-Stage T = 0,60 / K = 0,70. Dipilih peneliti, menukar ±2 pp EX dengan token lebih sedikit.
  3. Ablation few-shot (dev penuh, 7B, k ∈ {0, 1, 3, 5}, seleksi skeleton) → k = 0. **Aturan keputusan:** EX hampir datar antar k (selisih ≤ 1,7 pp), sedangkan token naik ±50 per contoh, jadi dipilih k dengan token terkecil. Jangan menulis "k dengan EX tertinggi": rata-rata EX tertinggi justru di k = 5.
  4. Run final: 3 metode × 3 model × dev penuh, GraphRAG k = 0 (+ k = 9), DAIL k = 9 (+ k = 0).
  5. Evaluasi: 7 metrik per query → 6 dimensi → TEP tiga pasangan (G K0 vs D K9 = best vs best, K0 vs K0, K9 vs K9).
- Catat bahwa trial threshold dijalankan dengan value linking angka, sedangkan run final teks saja (supaya 3B/7B/14B sebanding).

**3.8.2 Metrik Evaluasi (Ubah)** — Sumber: P 97–100, H "Metrik".
- Untuk setiap metrik: cara implementasi dan label RESMI/CUSTOM. Teori sudah di 2.9.
  - SLA: `table.column`, gold di-parse parser Spider, macro per query.
  - EX: order-sensitive, `eval_exec_match` apa adanya.
  - CM: resmi + set operation custom.
  - T: tokenizer Qwen, α = 3, DAIL dua pass dijumlah. ⚠️ Sumber harga untuk α belum ada.
  - TEP: B = DAIL.
  - QVT: parafrase alami `dev.json`, benar = EX, grup tanpa variasi benar dibuang.
- Pelengkap: reduksi kolom/token berpasangan per query; latensi per tahap masuk lampiran.

**3.8.3 Analisis 6 Dimensi** — Sumber: P 100–109.
- Tabel 3.9 (pemetaan dimensi–metrik–RM) tetap.
- Tabel interpretasi tetap: 3.10 TEP (sesuaikan dengan B = DAIL), 3.11 EX×ESM 4 kombinasi, 3.12 QVT ±2%, 3.13 bottleneck (ambang F1 80% dan EX 65%; D5 hanya dijalankan kalau D2 turun/turun).
- D6: ablation di dev penuh, bukan 20% train.
- ⚠️ Perlu diputuskan: D2–D5 sekarang hanya 1-Stage vs 2-Stage; DAIL ikut atau tidak.

**3.9 Desain Aplikasi dan Deployment (Ubah)** — Sumber: P 109–112, H "Web demo", repo `deploy/`.
- Use case dan wireframe disesuaikan dengan demo yang benar-benar dibuat.
- Tabel "Eksperimen vs Web demo" dari H: demo memakai 1-Stage (EX tertinggi dari dua varian), k = 0, Qwen2.5-Coder-**32B** via Cloudflare Workers AI (varian 7B tidak tersedia serverless), 6 DB Spider.
- ⚠️ Tentukan backend yang ditulis: `deploy/backend/app/main.py` (FastAPI) + frontend React, atau `gradio_app.py`.

---

## 3. Keputusan yang masih terbuka (sebelum menulis final)

| # | Hal | Dipakai di | Status |
|---|---|---|---|
| 1 | Sumber harga token untuk α = 3 | 2.9.5, 3.8.2 | Belum ada |
| 2 | Statistik graph final (4.503/3.847 vs 8.747/2.854) | 3.4.1, 3.5 | Hitung ulang dari `schema.py` |
| 3 | Backend aplikasi yang dideskripsikan | 3.9 | Pilih FastAPI+React atau Gradio |
| 4 | DAIL ikut di Dimensi 2–5 atau tidak | 3.8.3 | Open item F |
| 5 | Ablation "1-Stage+" dan "value linking off" dilaporkan atau tidak | 3.8.1 | Belum diputuskan |
| 6 | Angka trial preprocessing dari run `max_ngram = 2` | Bab 4 | Perlu run ulang/cek |
| 7 | D6 di `THESIS_RECAP.md` masih memakai ablation lama (`question`) | Bab 4 | Ganti dengan `ablation_results_skeleton.csv` |
| 8 | Tahun sitasi Spider (2018 vs 2019) | 2.1, 3.2.1 | Pilih satu |
