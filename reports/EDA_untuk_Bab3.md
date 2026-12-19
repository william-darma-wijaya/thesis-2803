# Isi Subbab EDA (Bab 3) sebagai Bukti untuk Bab 4

Semua angka berasal dari `notebooks/analysis/exploratory_data_analysis.ipynb`. Gambar ada di `outputs/plots/eda/`.

Tabel di notebook memakai titik desimal. Saat ditempel ke Word, ganti ke koma desimal.

## A. Wajib dimasukkan

### 1. Gambaran dataset (notebook bagian 2)

- Train: 7.000 pertanyaan dari 140 database. Dev: 1.034 pertanyaan dari 20 database.
- Tidak ada database yang sama di train dan dev (0).
- Membuktikan: Subbab 4.1 (1.034 pertanyaan, 20 database), dan bahwa contoh few-shot dari train bukan kebocoran soal evaluasi.

### 2. Sebaran tingkat kesulitan (bagian 4, tabel + `eda_02_tingkat_kesulitan.png`)

| Tingkat kesulitan | Train (jumlah) | Train (%) | Dev (jumlah) | Dev (%) |
|---|---|---|---|---|
| Easy | 1.694 | 24,20 | 248 | 23,98 |
| Medium | 2.777 | 39,67 | 446 | 43,13 |
| Hard | 1.461 | 20,87 | 174 | 16,83 |
| Extra hard | 1.068 | 15,26 | 166 | 16,05 |
| Total | 7.000 | 100,00 | 1.034 | 100,00 |

- Label dihitung dengan `eval_hardness` resmi Spider.
- Membuktikan: Tabel 4.7 (kolom Jumlah pertanyaan) dan Lampiran I.1 (baris "Sebaran pada train").

### 3. Ukuran skema database dev (bagian 3, tabel + profil 20 DB + `eda_01_ukuran_skema.png`)

| Kelompok | Jumlah DB | Tabel rata-rata | Kolom rata-rata | FK rata-rata |
|---|---|---|---|---|
| Dev | 20 | 4,05 | 22,05 | 3,20 |
| Train | 140 | 5,26 | 27,50 | 4,85 |

- Database dev terbesar punya 56 kolom.
- Membuktikan: Subbab 4.4.2 (skema Spider kecil, jadi penghematan dari pemangkasan skema terbatas), serta Subbab 4.9.3 dan 4.9.5.
- **Subbab 4.9.3 dan 4.9.5 sekarang merujuk "Subbab 3.x" (highlight hijau). Isi dengan nomor subbab EDA ini.**

### 4. Kolom yang dibutuhkan SQL gold (bagian 6, tabel + `eda_03_kolom_dibutuhkan.png`)

- 42 pertanyaan SQL gold-nya tanpa kolom (misalnya `COUNT(*)`), jadi tersisa 992 pertanyaan.
- Rata-rata satu pertanyaan hanya butuh 15,51% kolom database (median 12,00%).

| Tingkat kesulitan | Jumlah pertanyaan | Kolom gold rata-rata | % kolom DB yang dibutuhkan (rata-rata) |
|---|---|---|---|
| Easy | 206 | 1,54 | 8,67 |
| Medium | 446 | 2,85 | 15,68 |
| Hard | 174 | 3,21 | 19,08 |
| Extra hard | 166 | 4,20 | 19,80 |
| Semua | 992 | 2,87 | 15,51 |

- Angka 15,51% sama persis dengan precision kolom DAIL-SQL. Itu wajar, karena DAIL-SQL mengirim seluruh skema.
- Membuktikan: Subbab 4.6 dan 4.7 (angka 992 dari 1.034), Tabel 4.12 (precision DAIL-SQL 15,51%), serta Tabel 4.13 dan 4.14.

### 5. Kelompok parafrase untuk QVT (bagian 8)

- Ada 470 kelompok, masing-masing berisi 2 pertanyaan. Totalnya 940 dari 1.034 pertanyaan (90,91%).
- Per tingkat kesulitan: Easy 117, Medium 205, Hard 81, Extra hard 67 kelompok.
- Membuktikan: Tabel 4.11. Kelompok yang dievaluasi (361 sampai 392) adalah bagian dari 470 kelompok ini.
- **Catatan (wajib ditulis):** satu kelompok = database sama dan teks SQL gold yang persis sama. Sisa 94 pertanyaan tidak punya pasangan dengan SQL gold yang identik, jadi tidak ikut QVT. Contohnya, dua pertanyaan dengan maksud sama tetapi SQL gold-nya ditulis beda (`year >= 2014` vs `year > 2013`, beda huruf kapital, atau beda urutan kolom). Contoh kalimat untuk Bab 3:

  > "Sebanyak 940 dari 1.034 pertanyaan (90,91%) membentuk 470 pasangan parafrase dengan SQL gold identik; 94 pertanyaan sisanya tidak memiliki pasangan dengan SQL gold yang sama persis sehingga tidak diikutkan dalam QVT."

## B. Pendukung (masukkan kalau ruang cukup)

### 6. Komponen SQL gold per tingkat kesulitan (bagian 7)

Persentase pertanyaan dev yang memakai tiap komponen:

| Komponen | Easy (%) | Medium (%) | Hard (%) | Extra hard (%) | Semua (%) | Semua (jumlah) |
|---|---|---|---|---|---|---|
| WHERE | 43,55 | 40,81 | 54,02 | 56,63 | 46,23 | 478 |
| GROUP BY | 8,06 | 29,82 | 22,41 | 47,59 | 26,21 | 271 |
| HAVING | 8,06 | 9,87 | 2,87 | 3,61 | 7,25 | 75 |
| ORDER BY | 8,87 | 16,82 | 31,61 | 47,59 | 22,34 | 231 |
| JOIN (lebih dari 1 tabel) | 1,61 | 41,70 | 31,03 | 80,72 | 36,56 | 378 |
| Subquery | 0,81 | 0,00 | 22,99 | 24,70 | 8,03 | 83 |
| INTERSECT / UNION / EXCEPT | 0,00 | 0,00 | 24,14 | 20,48 | 7,35 | 76 |

- Konteks untuk Tabel 4.7 (selisih EX melebar di Medium sampai Extra hard) dan Tabel 4.10 (F1 per klausa).

### 7. Jumlah tabel di FROM (bagian 6)

- 1 tabel: 654 pertanyaan (63,25%). 2 tabel: 325 (31,43%). 3 tabel atau lebih: 53 (5,13%). Hanya subquery: 2 (0,19%).
- Konteks untuk peran traversal graph (jalur FK untuk JOIN).

### 8. Ukuran schema graph (bagian 3)

Masukkan hanya kalau Bab 3 menjelaskan graph.

- Seluruh `tables.json` (166 database): 4.503 node, 3.847 edge (3.055 `belongs_to_pk`, 792 `foreign_key`).
- Database dev: 441 node, 379 edge.
- Kalau ada draft lama yang memakai 8.747 node / 2.854 edge, ganti. Angka itu tidak bisa direproduksi.

## C. Tidak perlu dimasukkan

Korelasi tabel vs FK, panjang pertanyaan dan panjang SQL, dan estimasi token dari notebook EDA lama (`graphrag-text-to-sql-eda.ipynb`). Semuanya tidak dipakai di Bab 4.
