# BAB 4 HASIL DAN PEMBAHASAN

Bab ini menyajikan hasil eksperimen GraphRAG 1-Stage dan GraphRAG 2-Stage yang dibandingkan dengan DAIL-SQL sebagai baseline. Pembahasan dimulai dari pengaturan eksperimen dan penentuan konfigurasi, dilanjutkan dengan hasil utama, analisis efisiensi token (RM-1), kualitas SQL (RM-2), sumber kesalahan, dan waktu respon. Seluruh hasil utama memakai model Qwen2.5-Coder-7B-Instruct, kecuali Subbab 4.6.3 yang membandingkan ukuran model.

## 4.1 Lingkungan dan Pengaturan Eksperimen

Seluruh eksperimen dijalankan di Kaggle Notebook dengan GPU 2 × Tesla T4. LLM yang dipakai adalah Qwen2.5-Coder-Instruct ukuran 3B, 7B, dan 14B, dimuat dengan kuantisasi 4-bit NF4 (bobot model disimpan dalam 4 bit agar muat di memori GPU). Decoding memakai greedy decoding (temperature 0), yaitu di setiap langkah LLM memilih token yang paling mungkin, sehingga hasilnya deterministik. Evaluasi utama memakai seluruh dev set Spider, yaitu 1034 pertanyaan dari 20 database. Tahap penentuan konfigurasi memakai sampel 527 pertanyaan (51% dev set) yang diambil secara proporsional per tingkat kesulitan; ukuran ini adalah ukuran minimum menurut rumus Cochran untuk tingkat keyakinan 95% dan margin of error 3%.

DAIL-SQL dijalankan dengan kode aslinya tanpa perubahan. Satu-satunya perbedaan adalah LLM-nya diganti dengan Qwen2.5-Coder agar ketiga metode memakai model yang sama. Tabel 4.1 merangkum konfigurasi akhir ketiga metode; tanda – berarti metode tidak memakai komponen tersebut. GraphRAG memilih contoh few-shot berdasarkan kemiripan skeleton, yaitu pertanyaan yang kata-kata khusus domainnya disamarkan (Guo et al., 2023).

Tabel 4.1 Konfigurasi akhir tiap metode

| Komponen | GraphRAG 1-Stage | GraphRAG 2-Stage | DAIL-SQL |
| --- | --- | --- | --- |
| Schema di prompt | Semua kolom dari tabel terpilih | Kolom terpilih dan kolom jalur traversal | Seluruh schema database |
| Threshold tabel / kolom | 0,65 / – | 0,65 / 0,65 | – |
| Pemilihan contoh few-shot | Kemiripan skeleton (BGE-M3) | Kemiripan skeleton (BGE-M3) | DAIL Selection (all-mpnet-base-v2) |
| Jumlah contoh (k) | 0 dan 9 | 0 dan 9 | 0 dan 9 |
| Panggilan LLM per pertanyaan | 1 | 1 | 1 (k=0), 2 (k=9) |

## 4.2 Hasil Penentuan Konfigurasi

Konfigurasi pada Tabel 4.1 ditentukan dalam dua tahap berurutan: threshold tabel dan kolom, lalu jumlah contoh few-shot. Langkah preprocessing schema linking GraphRAG 2-Stage sudah ditetapkan sebelumnya dan dijelaskan pada Bab 3. Kedua tahap memakai sampel 527 pertanyaan dan model 7B. Pada sampel ini satu pertanyaan bernilai sekitar 0,19 poin persen (pp) EX, sehingga selisih satu atau dua pertanyaan dianggap tidak berbeda. Hasil lengkap setiap tahap terdapat di Lampiran A dan B.

### 4.2.1 Trial Threshold

Threshold tabel (T) dan threshold kolom (K) menentukan berapa banyak schema yang masuk ke prompt. GraphRAG 2-Stage diuji pada 25 pasangan T dan K (T = 0,50 sampai 0,70 dan K = 0,55 sampai 0,75), dan GraphRAG 1-Stage pada lima nilai T. Dari konfigurasi dengan recall kolom sekitar 94% (93 sampai 96%), dipilih yang memakai token schema (rata-rata token DDL di prompt) paling sedikit tanpa menurunkan EX. Tabel 4.2 menunjukkan konfigurasi GraphRAG 2-Stage dalam rentang recall tersebut.

Tabel 4.2 Konfigurasi GraphRAG 2-Stage dengan recall kolom 93 sampai 96%

| Threshold tabel (T) | Threshold kolom (K) | Token schema | Kolom terkirim (% kolom database) | Recall kolom (%) | EX (%) |
| --- | --- | --- | --- | --- | --- |
| 0,70 | 0,60 | 89,2 | 44,28 | 93,32 | 66,98 |
| 0,60 | 0,70 | 92,2 | 35,90 | 94,69 | 67,93 |
| **0,65 (dipilih)** | **0,65 (dipilih)** | **92,8** | **40,31** | **95,13** | **68,31** |
| 0,70 | 0,55 | 99,4 | 51,39 | 93,80 | 68,69 |
| 0,55 | 0,70 | 101,7 | 37,88 | 95,77 | 68,31 |
| 0,50 | 0,70 | 103,0 | 38,20 | 95,77 | 68,31 |
| 0,65 | 0,60 | 107,8 | 51,02 | 95,94 | 68,88 |

Konfigurasi dengan token lebih sedikit daripada T = 0,65 dan K = 0,65 memiliki EX lebih rendah. Konfigurasi dengan EX yang sama (K = 0,70 dengan T = 0,55 atau 0,50) memakai 9 sampai 10 token lebih banyak meskipun mengirim lebih sedikit kolom, karena T yang lebih rendah meloloskan lebih banyak tabel beserta baris CREATE TABLE dan anotasi key-nya. Kenaikan EX 0,38 pp dan 0,57 pp membutuhkan 6,6 dan 15,1 token tambahan, padahal 0,38 pp hanya setara 2 dari 527 pertanyaan. Karena itu T = 0,65 dan K = 0,65 dipilih, dengan 92,8 token schema, atau 56,14% lebih sedikit daripada DDL seluruh database (211,5 token). [[Peneliti: pastikan kriteria ini (recall sekitar 94%, lalu token schema paling sedikit) sesuai dengan alasan pemilihan T dan K.]]

GraphRAG 1-Stage hanya memakai threshold tabel, karena semua kolom dari tabel terpilih ikut dikirim (Tabel 4.3).

Tabel 4.3 Pengaruh threshold tabel (T) pada GraphRAG 1-Stage

| Threshold tabel (T) | Token schema | Kolom terkirim (% kolom database) | Recall kolom (%) | EX (%) |
| --- | --- | --- | --- | --- |
| 0,50 | 208,6 | 98,62 | 100,00 | 70,59 |
| 0,55 | 202,4 | 96,51 | 100,00 | 70,97 |
| 0,60 | 178,8 | 86,87 | 98,77 | 70,97 |
| **0,65 (dipilih)** | **134,8** | **70,53** | **94,77** | **69,64** |
| 0,70 | 109,2 | 59,32 | 91,44 | 68,69 |

Pada T = 0,50 dan 0,55, hampir semua kolom database terkirim, sehingga hampir sama dengan mengirim seluruh schema. Dengan kriteria yang sama, T = 0,65 adalah satu-satunya nilai dengan recall sekitar 94% (94,77%), dengan 134,8 token schema dan EX 69,64%, atau 1,33 pp (sekitar 7 pertanyaan) di bawah EX tertinggi. Grid lengkap kedua metode ada di Lampiran A.

### 4.2.2 Ablation Jumlah Contoh Few-Shot

Tahap terakhir menguji jumlah contoh few-shot k = 0, 1, 3, dan 5 untuk kedua metode GraphRAG, dengan contoh dipilih berdasarkan kemiripan skeleton. Gambar 4.1 menunjukkan EX dan ESM, dan Gambar 4.2 menunjukkan token consumption untuk setiap k.

![Gambar 4.1 EX dan ESM terhadap jumlah contoh few-shot (model 7B, 527 pertanyaan)](gambar_bab4/gambar_4_1_ex_esm_fewshot.png)

![Gambar 4.2 Token consumption terhadap jumlah contoh few-shot (model 7B, 527 pertanyaan)](gambar_bab4/gambar_4_2_token_fewshot.png)

EX hampir tidak berubah terhadap jumlah contoh. EX tertinggi ada di k = 5 (GraphRAG 1-Stage 70,21% dan 2-Stage 68,69%), tetapi hanya kurang dari 0,6 pp di atas k = 0 (69,64% dan 68,31%), atau sekitar 2 sampai 3 pertanyaan. ESM naik sekitar 1,1 sampai 1,5 pp di k = 3 dan k = 5. Sebaliknya, token naik terus, dari 417,9 menjadi 671,5 (1-Stage) dan dari 377,9 menjadi 628,9 (2-Stage). Sebagai pembanding, jika contoh dipilih berdasarkan kemiripan pertanyaan apa adanya (tanpa skeleton), EX justru turun terus sampai k = 5 (Lampiran B).

Tidak ditemukan titik diminishing returns, karena EX justru turun di k = 1 dan tidak naik berarti di k mana pun. Kenaikan ESM juga tidak sebanding dengan tambahan token. Oleh karena itu k = 0 dipilih sebagai konfigurasi terbaik GraphRAG. GraphRAG k = 9 tetap dijalankan pada evaluasi utama sebagai pembanding yang setara dengan DAIL-SQL, yang memakai 9 contoh.

## 4.3 Hasil Utama: GraphRAG dibandingkan dengan DAIL-SQL

Tabel 4.4 menyajikan hasil utama ketiga metode pada 1034 pertanyaan dev set. Token consumption (T) adalah rata-rata token per pertanyaan, T = T_in + 3 × T_out. Subbab 4.4 sampai 4.7 merujuk ke tabel ini.

Tabel 4.4 EX, ESM, dan token consumption tiap metode (model 7B, 1034 pertanyaan)

| Metode | k | EX (%) | ESM (%) | Token consumption (T) |
| --- | --- | --- | --- | --- |
| DAIL-SQL | 0 | 73,11 | 69,15 | 438,3 |
| GraphRAG 1-Stage | 0 | 70,02 | 64,70 | 416,3 |
| GraphRAG 2-Stage | 0 | 68,86 | 64,70 | 373,7 |
| **DAIL-SQL** | **9** | **75,63** | **72,73** | **1796,0** |
| GraphRAG 1-Stage | 9 | 71,28 | 68,28 | 873,0 |
| GraphRAG 2-Stage | 9 | 68,76 | 64,80 | 829,6 |

![Gambar 4.3 Trade-off EX terhadap token consumption (model 7B)](gambar_bab4/gambar_4_3_tradeoff_ex_token.png)

DAIL-SQL k = 9 mencapai EX tertinggi (75,63%), tetapi juga memakai token paling banyak (1796,0 per pertanyaan). GraphRAG k = 0 hanya memakai 416,3 token (1-Stage) dan 373,7 token (2-Stage), sekitar seperempat sampai seperlima token DAIL-SQL k = 9, dengan EX 70,02% dan 68,86%. Gambar 4.3 memperlihatkan posisi ini: titik GraphRAG berada di sisi kiri (hemat token) dan sedikit di bawah DAIL-SQL.

Perbandingan pada subbab berikutnya dibaca melalui tiga pasangan jumlah contoh, yaitu k = 0 vs k = 9, k = 0 vs k = 0, dan k = 9 vs k = 9, sesuai cara baca pada Subbab 3.x [[Peneliti: isi nomor subbab cara baca tiga pasangan k di Bab 3]].

## 4.4 Efisiensi Token dan Performa (RM-1)

Subbab ini menjawab RM-1: seberapa besar token yang dihemat GraphRAG, berapa EX yang dikorbankan, dan dari bagian prompt mana penghematan itu berasal.

### 4.4.1 Token Elasticity of Performance (TEP)

TEP membandingkan perubahan EX relatif dengan perubahan token relatif terhadap DAIL-SQL (rumus di Subbab 3.x [[Peneliti: isi nomor subbab]]). TEP di atas 0,05 berarti trade-off, yaitu token turun tetapi EX ikut turun. Signifikansi selisih EX diuji dengan uji McNemar, yang membandingkan jumlah pertanyaan yang hanya benar di salah satu metode. Pada Tabel 4.5, angka negatif berarti GraphRAG lebih rendah daripada DAIL-SQL, dan p < 0,05 berarti selisih EX signifikan.

Tabel 4.5 TEP GraphRAG terhadap DAIL-SQL (model 7B)

| Pasangan k (GraphRAG vs DAIL-SQL) | Metode | Perubahan EX (pp) | Perubahan token (%) | TEP | p (McNemar) |
| --- | --- | --- | --- | --- | --- |
| **0 vs 9** | **1-Stage** | **−5,61** | **−76,82** | **0,10** | **< 0,001** |
| 0 vs 9 | 2-Stage | −6,77 | −79,19 | 0,11 | < 0,001 |
| 0 vs 0 | 1-Stage | −3,09 | −5,02 | 0,84 | 0,017 |
| 0 vs 0 | 2-Stage | −4,26 | −14,74 | 0,39 | 0,002 |
| 9 vs 9 | 1-Stage | −4,35 | −51,39 | 0,11 | < 0,001 |
| 9 vs 9 | 2-Stage | −6,87 | −53,81 | 0,17 | < 0,001 |

Semua TEP berada di atas 0,05, sehingga keenam perbandingan masuk kategori trade-off, dan semua selisih EX signifikan. GraphRAG tetap menjawab benar 61 sampai 74 pertanyaan yang salah dijawab DAIL-SQL, tetapi pertanyaan yang hanya benar di DAIL-SQL jauh lebih banyak, yaitu 101 sampai 139 (Lampiran C). Pada konfigurasi terbaik (k = 0 vs k = 9), GraphRAG menghemat 76,82% dan 79,19% token dengan penurunan EX 5,61 dan 6,77 pp. TEP-nya (0,10 dan 0,11) adalah yang terendah, artinya setiap 1% token yang dihemat dibayar dengan penurunan EX relatif sekitar 0,1%.

Tanpa contoh (k = 0 vs k = 0), penghematan token hanya 5,02% dan 14,74%, sedangkan EX sudah turun 3,09 dan 4,26 pp. TEP 1-Stage (0,84) tampak paling besar bukan karena EX-nya turun paling banyak, tetapi karena penghematan tokennya sangat kecil. Pada jumlah contoh yang sama (k = 9 vs k = 9), GraphRAG masih menghemat sekitar 51 sampai 54% token, tetapi selisih EX membesar menjadi 4,35 dan 6,87 pp.

### 4.4.2 Asal Penghematan Token

Tabel 4.6 memecah token consumption menjadi tiga bagian: schema, bagian prompt selain schema (instruksi, pertanyaan, dan contoh few-shot), serta output. DAIL-SQL k = 9 memanggil LLM dua kali (SQL awal, lalu SQL final), sehingga schema dan outputnya terhitung dua kali.

Tabel 4.6 Rincian token consumption per bagian (model 7B)

| Metode | k | Schema | Instruksi, pertanyaan, dan contoh | Output (3 × T_out) | Total T |
| --- | --- | --- | --- | --- | --- |
| DAIL-SQL | 0 | 316,7 | 30,6 | 91,0 | 438,3 |
| GraphRAG 1-Stage | 0 | 133,1 | 187,6 | 95,6 | 416,3 |
| GraphRAG 2-Stage | 0 | 90,3 | 187,6 | 95,8 | 373,7 |
| DAIL-SQL | 9 | 633,4 | 979,5 | 183,1 | 1796,0 |
| GraphRAG 1-Stage | 9 | 133,1 | 649,2 | 90,7 | 873,0 |
| GraphRAG 2-Stage | 9 | 90,3 | 649,2 | 90,1 | 829,6 |

Penghematan GraphRAG k = 0 terhadap DAIL-SQL k = 9 terutama datang dari tidak adanya contoh few-shot dan tahap kedua DAIL-SQL. Bagian prompt selain schema turun dari 979,5 menjadi 187,6 token, sedangkan pemangkasan schema per prompt hanya menghemat sekitar 184 token (1-Stage) dan 226 token (2-Stage) dibandingkan schema satu prompt DAIL-SQL (316,7 token).

Pada k = 0, schema GraphRAG jauh lebih kecil (133,1 dan 90,3 token dibandingkan 316,7), tetapi instruksi GraphRAG lebih panjang (187,6 dibandingkan 30,6 token). Akibatnya penghematan 1-Stage hampir habis, dan hanya 2-Stage yang jelas lebih hemat. Hal ini terjadi karena schema database Spider relatif kecil. Pemangkasan kolom pada 2-Stage sendiri menghemat sekitar 43 token per pertanyaan dibandingkan 1-Stage.

Pada jumlah contoh yang sama (k = 9 vs k = 9), penghematan terbesar justru berasal dari schema. GraphRAG mengirim sekitar 500 token (1-Stage) dan 543 token (2-Stage) schema lebih sedikit, karena DAIL-SQL mengirim seluruh schema dua kali, sedangkan bagian prompt selain schema hanya berbeda sekitar 330 token.

### 4.4.3 Tingkat Kesulitan Pertanyaan yang Terdampak

Tabel 4.7 membandingkan EX per tingkat kesulitan pada konfigurasi terbaik tiap metode.

Tabel 4.7 EX per tingkat kesulitan pada konfigurasi terbaik (model 7B)

| Tingkat kesulitan | Jumlah pertanyaan | GraphRAG 1-Stage k=0 (%) | GraphRAG 2-Stage k=0 (%) | DAIL-SQL k=9 (%) |
| --- | --- | --- | --- | --- |
| Easy | 248 | 87,50 | 86,69 | 87,90 |
| Medium | 446 | 71,52 | 69,06 | 78,48 |
| Hard | 174 | 58,05 | 58,05 | 66,67 |
| Extra hard | 166 | 52,41 | 53,01 | 59,04 |

Pada pertanyaan Easy, GraphRAG hampir setara dengan DAIL-SQL (selisih 0,40 dan 1,21 pp). Selisih muncul pada pertanyaan Medium ke atas, yaitu 6,02 sampai 9,42 pp, dan paling besar pada Medium untuk 2-Stage (9,42 pp) serta Hard untuk kedua metode (8,62 pp). Selisih ini dapat dipecah menjadi bagian yang sudah ada tanpa contoh (GraphRAG k = 0 dibandingkan DAIL-SQL k = 0) dan bagian dari kenaikan DAIL-SQL berkat contoh (DAIL-SQL k = 0 ke k = 9). Pada Hard, hampir seluruh selisih (8,05 dari 8,62 pp) sudah ada tanpa contoh, sehingga berasal dari pemangkasan schema. Pada Medium, selisihnya datang dari dua arah: GraphRAG sudah lebih rendah 2,91 pp (1-Stage) dan 5,38 pp (2-Stage) pada k = 0, lalu DAIL-SQL masih naik 4,04 pp berkat contoh. Dengan demikian, penghematan token GraphRAG dibayar terutama pada pertanyaan dengan tingkat kesulitan sedang dan tinggi.

## 4.5 Kualitas SQL yang Dihasilkan (RM-2)

Subbab ini menjawab RM-2 dari tiga sisi: kebenaran struktur SQL, ketepatan tiap klausa, dan konsistensi terhadap parafrase. Analisis hanya memakai pasangan k = 0 vs k = 0 dan k = 9 vs k = 9 (Subbab 3.x).

### 4.5.1 Struktur SQL dan Jenis Kesalahan

ESM GraphRAG lebih rendah daripada DAIL-SQL (Tabel 4.4). Tabel 4.8 menunjukkan selisih ESM dan hasil uji McNemar-nya, dengan cara yang sama seperti pada EX tetapi berdasarkan kebenaran struktur SQL. ESM DAIL-SQL adalah 69,15% pada k = 0 dan 72,73% pada k = 9.

Tabel 4.8 Uji McNemar ESM GraphRAG terhadap DAIL-SQL (model 7B, 1034 pertanyaan)

| Pasangan k (GraphRAG vs DAIL-SQL) | Metode | Selisih ESM (pp) | p (McNemar) |
| --- | --- | --- | --- |
| 0 vs 0 | 1-Stage | −4,45 | 0,001 |
| 0 vs 0 | 2-Stage | −4,45 | 0,002 |
| 9 vs 9 | 1-Stage | −4,45 | 0,002 |
| 9 vs 9 | 2-Stage | −7,93 | < 0,001 |

Pada k = 0, ESM kedua metode GraphRAG 64,70%, atau 4,45 pp di bawah DAIL-SQL. Selisihnya sama karena pada kedua metode, pertanyaan yang hanya benar di DAIL-SQL lebih banyak 46 pertanyaan daripada yang hanya benar di GraphRAG (Lampiran C). Pada k = 9 selisihnya 4,45 pp (1-Stage) dan 7,93 pp (2-Stage). Keempat selisih signifikan (p ≤ 0,002). Karena EX dan ESM sama-sama turun, GraphRAG masuk kategori "EX turun, ESM turun" pada Tabel 3.11 [[Peneliti: cek nomor tabel Bab 3]]. Untuk melihat jenis kesalahannya, setiap pertanyaan dikelompokkan berdasarkan kombinasi EX dan ESM pada Tabel 4.9. "Struktur lain" berarti hasil eksekusinya benar tetapi SQL ditulis dengan struktur berbeda dari gold, sedangkan "nilai salah" berarti struktur sama dengan gold tetapi hasil eksekusinya salah, biasanya karena nilai literal di WHERE.

Tabel 4.9 Jumlah pertanyaan menurut kombinasi EX dan ESM (model 7B, dari 1034)

| Metode | k | Benar total (EX=1, ESM=1) | Struktur lain (EX=1, ESM=0) | Nilai salah (EX=0, ESM=1) | Salah total (EX=0, ESM=0) |
| --- | --- | --- | --- | --- | --- |
| DAIL-SQL | 0 | 679 | 77 | 36 | 242 |
| GraphRAG 1-Stage | 0 | 634 | 90 | 35 | 275 |
| GraphRAG 2-Stage | 0 | 631 | 81 | 38 | 284 |
| DAIL-SQL | 9 | 724 | 58 | 28 | 224 |
| GraphRAG 1-Stage | 9 | 666 | 71 | 40 | 257 |
| GraphRAG 2-Stage | 9 | 632 | 79 | 38 | 285 |

Perbedaan terbesar ada pada kelompok salah total. Pada k = 0, DAIL-SQL salah total di 242 pertanyaan, sedangkan GraphRAG 1-Stage di 275 dan 2-Stage di 284. Kesalahan nilai literal hampir sama di ketiga metode (28 sampai 40 pertanyaan). Jadi EX GraphRAG turun karena SQL-nya salah secara keseluruhan, bukan karena salah menulis nilai. Dari k = 0 ke k = 9, salah total berkurang 18 pertanyaan pada DAIL-SQL dan 1-Stage, tetapi tidak berkurang pada 2-Stage (284 menjadi 285).

### 4.5.2 Komponen SQL per Klausa

Tabel 4.10 menunjukkan F1 Component Matching (CM) untuk enam klausa yang paling sering dipakai di SQL gold, pada pasangan k = 0 vs k = 0, diurutkan dari selisih 2-Stage terhadap DAIL-SQL yang paling besar. Evaluator resmi Spider tidak menyediakan F1 untuk klausa FROM, sehingga F1 FROM dihitung dengan kode tambahan peneliti yang mengikuti aturan F1 evaluator tersebut; klausa lain memakai F1 evaluator resmi Spider.

Tabel 4.10 F1 Component Matching per klausa (model 7B, k = 0)

| Klausa | DAIL-SQL (%) | GraphRAG 1-Stage (%) | GraphRAG 2-Stage (%) |
| --- | --- | --- | --- |
| GROUP BY | 82,2 | 73,0 | 70,9 |
| ORDER BY | 86,7 | 79,9 | 80,9 |
| SELECT | 91,2 | 88,7 | 87,6 |
| Keywords | 85,7 | 83,0 | 83,6 |
| FROM | 86,8 | 84,6 | 85,2 |
| WHERE | 76,9 | 73,1 | 76,1 |

GraphRAG lebih rendah daripada DAIL-SQL di semua klausa. Selisih terbesar ada di GROUP BY (9,2 pp untuk 1-Stage dan 11,3 pp untuk 2-Stage), disusul ORDER BY (6,8 dan 5,8 pp). Di klausa lain selisihnya 0,8 sampai 3,8 pp. Dua dugaan awal tidak terbukti. Pertama, CM WHERE memang termasuk yang terendah, tetapi juga pada DAIL-SQL (76,9%), dan selisih WHERE 2-Stage terhadap DAIL-SQL hanya 0,8 pp, sehingga rendahnya WHERE bukan akibat pemangkasan schema. Kedua, selisih FROM, klausa tempat tabel-tabel yang di-JOIN dinilai, hanya 2,2 pp (1-Stage) dan 1,6 pp (2-Stage), sehingga GraphRAG jarang salah memilih tabel yang digabung.

Membandingkan kolom 1-Stage dan 2-Stage memperlihatkan efek pemangkasan kolom. Pada k = 0, 2-Stage lebih rendah di GROUP BY (2,1 pp) dan SELECT (1,1 pp), tetapi lebih tinggi di WHERE (3,0 pp). Sebagian besar selisih GROUP BY terhadap DAIL-SQL sudah ada di 1-Stage, padahal 1-Stage mengirim semua kolom dari tabel terpilih, sehingga selisih itu bukan terutama akibat pemangkasan kolom. Setelah diberi 9 contoh, selisih GROUP BY dan ORDER BY mengecil, tetapi 2-Stage tertinggal lebih jauh di WHERE (6,6 pp di bawah DAIL-SQL), karena CM WHERE 2-Stage turun 3,6 pp dari k = 0 ke k = 9. Tabel CM untuk k = 9 dan perubahan CM dari k = 0 ke k = 9 terdapat di Lampiran E.

### 4.5.3 Konsistensi terhadap Parafrase

Konsistensi diukur dengan QVT pada grup pertanyaan yang memiliki SQL gold sama tetapi kalimatnya berbeda. Selisih QVT lebih dari 2 pp di bawah DAIL-SQL berarti GraphRAG kurang konsisten (Tabel 3.12 [[Peneliti: cek nomor tabel Bab 3]]). QVT hanya menghitung grup yang minimal satu pertanyaannya dijawab benar, yaitu 361 sampai 392 dari 470 grup, tergantung metode dan k.

Tabel 4.11 QVT tiap metode (model 7B)

| Metode | QVT k=0 (%) | QVT k=9 (%) |
| --- | --- | --- |
| DAIL-SQL | 92,88 | 91,07 |
| GraphRAG 1-Stage | 91,32 | 88,71 |
| GraphRAG 2-Stage | 90,03 | 88,08 |

Ketiga metode tetap konsisten pada sekitar 88 sampai 93%. Pada k = 0, GraphRAG 1-Stage tergolong stabil (1,56 pp di bawah DAIL-SQL), sedangkan 2-Stage kurang konsisten (2,85 pp di bawah). Karena kedua metode GraphRAG hanya berbeda pada pemangkasan kolom, tambahan sensitivitas 2-Stage sejalan dengan pemangkasan tersebut. Pada k = 9, kedua metode GraphRAG berada sedikit di atas batas 2 pp (2,36 dan 2,99 pp). Penurunan QVT dari k = 0 ke k = 9 tidak dibaca sebagai efek contoh few-shot, karena grup yang ikut dihitung berbeda antara kedua k.

## 4.6 Analisis Sumber Kesalahan: Retrieval atau Generation

Subbab ini menelusuri asal selisih EX GraphRAG terhadap DAIL-SQL: apakah dari kolom yang tidak terkirim ke prompt (retrieval), atau dari SQL yang salah walaupun kolomnya lengkap (generation).

### 4.6.1 Akurasi Schema Linking

Tabel 4.12 menunjukkan Schema Linking Accuracy level kolom. Sebanyak 42 pertanyaan yang SQL gold-nya tidak memakai kolom (misalnya SELECT count(*) FROM singer) tidak dihitung, sehingga tersisa 992 pertanyaan. Schema linking berjalan sebelum LLM, sehingga nilainya sama untuk k = 0 dan k = 9.

Tabel 4.12 Schema Linking Accuracy level kolom (992 pertanyaan)

| Metode | Precision (%) | Recall (%) | F1 (%) |
| --- | --- | --- | --- |
| DAIL-SQL | 15,51 | 100,00 | 25,27 |
| GraphRAG 1-Stage | 21,39 | 94,78 | 32,84 |
| GraphRAG 2-Stage | 36,88 | 94,96 | 49,91 |

F1 kolom ketiga metode berada di bawah batas 80% (Glass et al., 2025), tetapi EX ketiganya di atas 65%. DAIL-SQL bahkan memiliki F1 terendah sekaligus EX tertinggi. Hal ini menunjukkan bahwa precision rendah, yaitu mengirim kolom yang tidak dibutuhkan, tidak menghalangi LLM menjawab benar. Yang membedakan GraphRAG dari DAIL-SQL adalah recall: DAIL-SQL selalu mengirim seluruh kolom (recall 100%), sedangkan GraphRAG kehilangan sekitar 5% kolom yang dibutuhkan. GraphRAG 2-Stage jauh lebih presisi daripada 1-Stage dengan recall yang hampir sama. Karena 1-Stage mengirim semua kolom dari tabel terpilih, kolom yang hilang pada 1-Stage berasal dari tabel yang tidak terpilih; recall level tabel 1-Stage 94,72%, sedangkan 2-Stage 97,61%. Pada 2-Stage, recall tabel lebih tinggi tetapi recall kolomnya hampir sama, sehingga sebagian kolom yang hilang berasal dari kolom yang terpangkas di dalam tabel yang sudah terpilih.

### 4.6.2 Kolom yang Hilang dan Asal Selisih EX

Pertanyaan dibagi dua: kolom lengkap, yaitu semua kolom yang dibutuhkan SQL gold ada di prompt, dan kolom hilang, yaitu minimal satu kolom yang dibutuhkan tidak terkirim. Kolom "Sumbangan" pada Tabel 4.13 menunjukkan berapa bagian selisih EX terhadap DAIL-SQL yang berasal dari tiap kelompok, yaitu selisih jumlah jawaban benar GraphRAG dan DAIL-SQL di kelompok itu dibagi 992. Jumlah sumbangan kedua kelompok sama dengan selisih EX total.

Tabel 4.13 EX menurut kelengkapan kolom di prompt (model 7B, k = 0, 992 pertanyaan)

| Metode | Kelompok | Jumlah pertanyaan | EX GraphRAG (%) | EX DAIL-SQL (%) | Sumbangan ke selisih EX (pp) |
| --- | --- | --- | --- | --- | --- |
| GraphRAG 1-Stage | Kolom lengkap | 922 | 73,43 | 73,75 | −0,30 |
| GraphRAG 1-Stage | Kolom hilang | 70 | 8,57 | 52,86 | −3,12 |
| GraphRAG 2-Stage | Kolom lengkap | 893 | 73,01 | 74,47 | −1,31 |
| GraphRAG 2-Stage | Kolom hilang | 99 | 19,19 | 52,53 | −3,33 |

Ketika semua kolom yang dibutuhkan terkirim, EX GraphRAG hampir setara dengan DAIL-SQL (73,43% dibandingkan 73,75% untuk 1-Stage). Ketika ada kolom yang hilang, EX GraphRAG anjlok ke 8,57% dan 19,19%, sedangkan DAIL-SQL masih benar pada sekitar 53% pertanyaan yang sama. Sebagian besar selisih EX berasal dari kelompok kolom hilang: −3,12 dari −3,43 pp (1-Stage) dan −3,33 dari −4,64 pp (2-Stage). Jadi, tanpa contoh few-shot, kelemahan utama GraphRAG ada pada recall retrieval.

Pada k = 9 polanya bergeser. Selisih total membesar menjadi −4,64 pp (1-Stage) dan −7,16 pp (2-Stage), dan sebagian besar tambahannya muncul di kelompok kolom lengkap, yaitu dari tahap pembuatan SQL (tabel k = 9 terdapat di Lampiran F). Perlu dicatat bahwa secara keseluruhan sebagian besar jawaban salah GraphRAG tetap terjadi walaupun kolomnya lengkap; yang kolomnya hilang hanya sekitar 21 sampai 22% (1-Stage) dan 25 sampai 26% (2-Stage) dari seluruh jawaban salah. Sekitar 65 sampai 71% jawaban salah dengan kolom lengkap itu juga salah dijawab DAIL-SQL, yang menerima seluruh schema (Lampiran F). Jadi, kesalahan pembuatan SQL umumnya terjadi pada pertanyaan yang sulit bagi semua metode, sedangkan yang membuat GraphRAG tertinggal dari DAIL-SQL, terutama pada k = 0, adalah kolom yang hilang.

### 4.6.3 Efek Ukuran Model

Tabel 4.14 membandingkan EX ketiga metode untuk model 3B, 7B, dan 14B pada k = 0. Angkanya dihitung dari 992 pertanyaan yang memiliki kolom gold, agar dapat dikaitkan dengan kelengkapan kolom, sehingga angka 7B sedikit berbeda dari Tabel 4.4. Tabel untuk k = 9 terdapat di Lampiran G.

Tabel 4.14 EX per ukuran model (k = 0, 992 pertanyaan)

| Model | DAIL-SQL (%) | GraphRAG 1-Stage (%) | GraphRAG 2-Stage (%) |
| --- | --- | --- | --- |
| 3B | 59,17 | 57,86 | 58,17 |
| 7B | 72,28 | 68,85 | 67,64 |
| 14B | 78,73 | 73,89 | 73,19 |

EX ketiga metode naik seiring ukuran model, tetapi selisih GraphRAG terhadap DAIL-SQL justru melebar: dari sekitar 1 pp pada 3B menjadi 4,84 pp (1-Stage) dan 5,54 pp (2-Stage) pada 14B. Model yang lebih besar terutama mengurangi kesalahan pembuatan SQL. Pada 1-Stage, jawaban salah dengan kolom lengkap turun dari 353 (3B) menjadi 199 (14B), sedangkan jawaban salah karena kolom hilang hanya turun dari 65 menjadi 60. Akibatnya, porsi jawaban salah yang disebabkan kolom hilang naik dari 15,55% (3B) menjadi 23,17% (14B) pada 1-Stage, dan dari 21,93% menjadi 27,82% pada 2-Stage (Lampiran G). Jadi, semakin besar model, semakin besar bagian kesalahan GraphRAG yang berasal dari retrieval, sementara DAIL-SQL yang selalu mengirim seluruh schema mendapat manfaat penuh dari model yang lebih besar.

## 4.7 Waktu Respon

Subbab ini membandingkan waktu yang dibutuhkan untuk menjawab satu pertanyaan pada konfigurasi terbaik tiap metode. Semua run memakai GPU yang sama (2 × Tesla T4). Pertanyaan pertama setiap run (pemanasan model) tidak dihitung, sehingga tersisa 1033 pertanyaan. P95 pada Tabel 4.15 berarti 95% pertanyaan selesai di bawah waktu tersebut.

Tabel 4.15 Waktu end-to-end per pertanyaan (model 7B)

| Metode | k | Rata-rata (detik) | Median (detik) | P95 (detik) |
| --- | --- | --- | --- | --- |
| DAIL-SQL | 9 | 7,49 | 6,51 | 14,21 |
| GraphRAG 1-Stage | 0 | 3,58 | 2,97 | 6,96 |
| GraphRAG 2-Stage | 0 | 3,58 | 3,04 | 6,97 |

![Gambar 4.4 Rata-rata waktu per tahap pada konfigurasi terbaik tiap metode (model 7B)](gambar_bab4/gambar_4_4_waktu_per_tahap.png)

GraphRAG k = 0 sekitar dua kali lebih cepat daripada DAIL-SQL k = 9 (3,58 dibandingkan 7,49 detik rata-rata). Pola yang sama terjadi pada model 3B dan 14B (Lampiran H). Gambar 4.4 menunjukkan bahwa hampir seluruh waktu dipakai oleh LLM generation. Retrieval GraphRAG hanya membutuhkan 42 ms (1-Stage) dan 87 ms (2-Stage), sedangkan DAIL-SQL k = 9 memanggil LLM dua kali dan membutuhkan 329 ms untuk memilih contoh few-shot. Dengan demikian, dugaan bahwa tahap retrieval membuat GraphRAG lebih lambat tidak terbukti pada konfigurasi yang akan dipakai. Namun, pada jumlah contoh yang sama (k = 0), GraphRAG justru lebih lambat daripada DAIL-SQL di ketiga ukuran model, yaitu 3,58 dibandingkan 3,48 detik pada 7B, dengan selisih yang lebih besar pada 3B dan 14B (Lampiran H). Jadi, keunggulan waktu GraphRAG berasal dari tidak adanya contoh few-shot dan panggilan LLM kedua DAIL-SQL, bukan dari tahap retrieval-nya.

## 4.8 Pembahasan

**Jawaban RM-1.** GraphRAG berhasil menekan konsumsi token, tetapi EX ikut turun secara signifikan. Pada konfigurasi terbaik, GraphRAG memakai 77 sampai 79% lebih sedikit token daripada DAIL-SQL dengan EX lebih rendah 5,61 sampai 6,77 pp (Tabel 4.5). Penghematan terbesar berasal dari tidak dipakainya contoh few-shot dan tahap kedua DAIL-SQL, bukan dari pemangkasan schema (Tabel 4.6). Pada database Spider yang schema-nya kecil (rata-rata 316,7 token), pemangkasan schema saja hanya menghemat 5 sampai 15% token tetapi sudah menurunkan EX 3 sampai 4 pp. Penurunan EX terutama terjadi pada pertanyaan Medium, Hard, dan Extra hard (Tabel 4.7).

**Jawaban RM-2.** Pemangkasan schema menurunkan kebenaran struktur SQL sejak k = 0 (ESM 4,45 pp di bawah DAIL-SQL, signifikan), dan pada 2-Stage selisihnya membesar setelah contoh ditambahkan (Tabel 4.8). Kesalahan yang bertambah adalah SQL yang salah total, bukan kesalahan nilai literal (Tabel 4.9). Per klausa, ketertinggalan GraphRAG paling besar di GROUP BY, sedangkan di FROM (tabel yang di-JOIN) hanya sekitar 2 pp (Tabel 4.10). Konsistensi terhadap parafrase tetap tinggi, dengan GraphRAG 2-Stage sedikit kurang konsisten daripada DAIL-SQL (Tabel 4.11).

**Kaitan dengan penelitian lain.** Hasil ini menunjukkan bahwa F1 schema linking yang rendah tidak selalu berarti EX rendah: DAIL-SQL memiliki F1 terendah tetapi EX tertinggi, karena yang menentukan adalah recall (Tabel 4.12 dan 4.13). Kolom yang hilang hampir selalu membuat jawaban salah, sedangkan kolom berlebih jarang mengganggu LLM. [[Peneliti: kaitkan dengan temuan DAIL-SQL (Gao et al.) soal pengaruh contoh few-shot dan dengan penelitian schema linking lain yang dirujuk di Bab 2.]]

**Implikasi untuk GraphRAG.** Data memperlihatkan dua hal untuk pengembangan GraphRAG. Pertama, kelemahan utamanya ada pada recall retrieval: pada pertanyaan yang kolomnya hilang, EX GraphRAG hanya 8,57 sampai 19,19%, sedangkan pada pertanyaan dengan kolom lengkap EX-nya hampir setara DAIL-SQL (Tabel 4.13). Peningkatan recall retrieval adalah arah perbaikan yang paling jelas dari hasil ini. Kedua, schema database Spider kecil (rata-rata 316,7 token per prompt), sehingga pemangkasan schema hanya menghemat sedikit token. Pada database produksi dengan schema yang jauh lebih besar, penghematan dari pemangkasan schema berpotensi lebih besar, tetapi risiko kolom yang hilang juga dapat meningkat. Kedua kemungkinan ini belum diuji dalam penelitian ini.

**Keterbatasan.** Hasil penelitian ini perlu dibaca dengan beberapa keterbatasan berikut.

- LLM dijalankan dengan kuantisasi 4-bit dan repetition penalty bawaan Qwen2.5-Coder.
- DAIL-SQL dijalankan dengan Qwen2.5-Coder, bukan dengan model GPT seperti pada paper aslinya.
- Threshold dan jumlah contoh dipilih dari sampel dev set, yaitu set yang juga dipakai pada evaluasi akhir, dan ablation few-shot hanya dilakukan pada model 7B.
- F1 klausa FROM dihitung dengan kode tambahan peneliti, bukan skor resmi evaluator Spider.
- Schema database Spider relatif kecil, sehingga besarnya penghematan token belum tentu sama pada database dengan schema besar.
- Satu baris data di database wta_1 rusak encoding-nya, berpengaruh pada 0,19% dev set.
