# Draft Dimensi 7: Latensi

Status: **draft, keputusan peneliti sudah lengkap (bagian 7), belum diimplementasi**. Ini bukan bagian dari enam dimensi di proposal. Kalau dipakai, wajib ditulis sebagai selisih dari proposal di Bab 3 (`context/THESIS_RECAP.md` bagian 7). Keputusan peneliti ada di bagian 7.

---

## 1. Pertanyaan yang dijawab

> Apakah penghematan token GraphRAG juga mempercepat waktu respon, dan berapa biaya waktu tiap metode dibanding DAIL-SQL?

Dimensi 2 (efisiensi token, D2 di `rangkuman_insight.ipynb` setelah renumbering 2026-12-05) mengukur efisiensi dalam token. Dimensi 7 mengukur efisiensi dalam detik. Keduanya bisa berbeda arah, karena satu token input dan satu token output tidak memakan waktu yang sama (lihat bagian 4).

## 2. Apa yang diukur

Bukan metrik baru dengan formula. Ini waktu yang dicatat `src/utils/timing.py` (kode custom skripsi, bukan SPIDER; `IMPLEMENTATION_DECISIONS.md` poin 37).

| Ukuran | Definisi |
|---|---|
| **End-to-end** (utama) | Waktu per pertanyaan dari mulai retrieval sampai SQL bersih. Tidak termasuk evaluasi ESM/EX/CM, hitung T_in, dan proxy evaluation |
| Retrieval | Pencarian schema + bangun DDL (`Total retrieval (search + DDL)`) |
| Few-shot retrieval | Pemilihan contoh few-shot |
| LLM generation | `model.generate()` saja |
| DAIL pass 1 / pass 2 | DAIL di k > 0 memanggil LLM dua kali: pass 1 membuat SQL awal untuk memilih contoh, pass 2 SQL final |
| Output tokens per second | Total T_out / total waktu LLM generation, untuk membandingkan antar model |

Statistik yang dilaporkan: **mean, median, P95**. Median dan P95 penting karena distribusinya miring ke kanan (pertanyaan Extra hard jauh lebih lama).

Yang **tidak** masuk latensi per pertanyaan:
- Pertanyaan pertama tiap run (warm-up model), sudah dibuang di kode.
- Langkah sekali jalan: load model, build index schema, build index value linking, setup DAIL. Dilaporkan terpisah di tabel "One-time steps".
- Preprocessing DAIL (schema linking CoreNLP, `dail_preprocess.py`). Ini offline, di luar run.

## 3. Sumber data

Sudah tercatat di setiap run, jadi **tidak perlu run tambahan di Kaggle**.

| File | Sheet | Isi |
|---|---|---|
| `eval_pipeline_<model>_k<k>.xlsx` (dulu `hasil_skripsi_<MODEL>_k<k>.xlsx`) | `Latency Per Query` | Satu baris per pertanyaan × varian (1-stage, 2-stage), detik per tahap |
| sama | `Per Query` | T_in, T_out, EX, ESM per pertanyaan, untuk digabung dengan latensi |
| sama | `Latency` … `Latency 4` | Ringkasan yang sudah jadi: one-time steps, per tahap, derived, per difficulty |
| `hasil_dail_<MODEL>_k<k>.xlsx` | sheet yang sama | DAIL-SQL |

Kunci gabung: `Query ID` (+ `Variant` untuk file GraphRAG).

Usul: hitung semua tabel D7 dari `Latency Per Query` + `Per Query`, bukan dari sheet ringkasan. Alasannya, sheet ringkasan di file lama masih bertumpuk dan di file baru terpecah jadi `Latency 2`, `Latency 3`, dst. Sheet per pertanyaan bentuknya sama di keduanya.

## 4. Temuan awal (data prompt lama, 2 × Tesla T4)

Angka ini dari run lama, hanya untuk merancang dimensi. Angka final diambil dari rerun.

**End-to-end rata-rata (detik per pertanyaan):**

| Model | k | 1-stage | 2-stage | DAIL-SQL |
|---|---|---|---|---|
| 3B | 0 | 3.92 | 4.03 | 3.82 |
| 7B | 0 | 3.06 | 3.05 | 3.48 |
| 14B | 0 | 5.76 | 5.79 | 5.27 |
| 3B | 9 | 4.04 | 4.05 | 8.27 |
| 7B | 9 | 4.20 | 4.19 | 7.49 |
| 14B | 9 | 6.29 | 6.29 | 13.38 |

**a. Latensi hampir seluruhnya ditentukan T_out.** Regresi per pertanyaan (7B, k=0):

```
end-to-end ≈ 0.10 s + 0.0011 s × T_in + 0.080 s × T_out      R² = 0.998 (kedua varian)
```

Korelasi end-to-end dengan T_out 0.998, dengan T_in hanya 0.32 (1-stage) dan 0.44 (2-stage).

**b. 2-stage tidak lebih cepat dari 1-stage.** Selisih berpasangan per pertanyaan (7B, k=0): mean −0.012 s, median +0.006 s, Wilcoxon p = 0.13 (n = 1033). Penghematan T_in dari 2-stage nyata di token, tapi hampir tidak terasa di detik, karena T_out kedua varian hampir sama.

**c. Retrieval murah.** 2-stage ~0.08 s, 1-stage ~0.04 s per pertanyaan, 1–3% dari end-to-end. LLM generation 97–99%.

**d. DAIL di k=9 sekitar 2× lebih lambat.** Itu karena dua panggilan LLM (pass 1 ~3.7 s di 7B), plus pemilihan few-shot ~0.35 s (GraphRAG ~0.03 s). Di k=0 DAIL hanya satu pass dan setara GraphRAG.

**e. Kecepatan per token tidak mengikuti ukuran model.** Output tokens per second (k=0, 2-stage): 3B 9.3, 7B 11.1, 14B 6.5. Hipotesis: dengan batch 1 dan kuantisasi 4-bit bitsandbytes, waktu per token lebih ditentukan jumlah layer daripada jumlah parameter (Qwen2.5 3B 36 layer, 7B 28, 14B 48; **cek dulu di `config.json` model**). Rasio 28/36 dan 28/48 cocok dengan rasio kecepatannya. Akibatnya, membandingkan detik mentah antar model menyesatkan.

## 5. Alur analisis yang diusulkan (section D7 di `rangkuman_insight.ipynb`)

| Bagian | Isi | Bentuk |
|---|---|---|
| D7.1 | End-to-end per metode × model × k: mean, median, P95 | Tabel |
| D7.2 | Rincian per tahap: retrieval, few-shot, LLM generation (DAIL: pass 1 dan pass 2) | Tabel + stacked bar per metode |
| D7.3 | Latensi vs token: regresi end-to-end ~ T_in + T_out per metode, koefisien dan R² | Tabel + scatter end-to-end vs T_out |
| D7.4 | Selisih berpasangan per pertanyaan: 2-stage vs 1-stage, 2-stage vs DAIL, 1-stage vs DAIL (mean, median; Wilcoxon signed-rank sebagai informasi pendukung, tanpa ambang). Dibaca kualitatif oleh peneliti | Tabel selisih |
| D7.5 | Per difficulty | Tabel |
| D7.6 | Efek k (k=0 → k=9) dan ukuran model: detik mentah dan output tokens per second, berdampingan | Tabel |
| D7.7 | Jawaban D7 | Teks |

Catatan keadilan perbandingan:
- 1-stage dan 2-stage jalan di sesi yang sama, bergantian per pertanyaan. Perbandingan keduanya paling bersih.
- DAIL jalan di sesi Kaggle lain. GPU sama (2 × T4), tapi beban mesin bisa beda. Selisih kecil terhadap DAIL perlu dibaca hati-hati; selisih 2× di k=9 jauh di atas noise itu.

## 6. Yang perlu diubah di kode

- **Tidak ada perubahan di pipeline atau notebook Kaggle.** Data sudah dicatat.
- `rangkuman_insight.ipynb`: tambah bagian baca data latensi di Bagian A dan section D7 di Bagian B.
- Tidak ada `src/dimensions/dim7_latency.py` dan tidak ada sheet baru di Excel run (keputusan 2).
- Dokumentasi: poin baru di `IMPLEMENTATION_DECISIONS.md`, selisih dari proposal di `THESIS_RECAP.md` bagian 7.

## 7. Keputusan peneliti

1. ✅ **Posisi:** Dimensi 7 sendiri, bukan sub-bagian dimensi efisiensi token (waktu itu D1, sekarang D2) (diputuskan peneliti 2026-12-03).
2. ✅ **Di mana dihitung:** hanya di `rangkuman_insight.ipynb`. Format Excel run tidak berubah.
3. ✅ **Ambang "bermakna":** tidak ada ambang tetap. Selisih dibaca kualitatif oleh peneliti setelah hasil rerun ada; kode hanya menampilkan angka.
4. ✅ **Antar model:** keduanya, detik mentah dan output tokens per second.
5. ✅ **Perbandingan waktu token output vs input:** tidak dibahas di D7. `token_output_weight` α = 3.0 dari proposal tidak diubah.
