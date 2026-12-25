# Review `draft_full_skripsi.docx`

Diperiksa 24 Desember 2026. File Word tidak diubah. Cari lokasi dengan Ctrl+F memakai kutipan yang ditulis di tiap poin.

Yang dicek: seluruh isi Bab 1 sampai Lampiran J, angka Bab 4 terhadap tabelnya sendiri, dan beberapa klaim terhadap Excel hasil run (`outputs/tables/result_ourmethod`, `result_dail`).
Yang belum dicek: isi tiap paper yang disitasi (kecuali yang disebut di sini), tata letak halaman, dan data mentah kuesioner.

**Kesimpulan singkat.** Angka Bab 4 yang dicek hampir semuanya konsisten. Masalah terbesarnya ada di penalaran: baseline yang belum didefinisikan dengan jelas di Bab 1, dan beberapa kesimpulan yang lebih kuat atau berbeda dari buktinya.

---

## A. Penalaran: wajib dibereskan

### A1. "RAG konvensional" belum dijelaskan sebagai DAIL-SQL
- **Keputusan peneliti (24 Desember 2026):** DAIL-SQL dianggap sebagai RAG konvensional. Judul dan rumusan masalah tidak perlu diganti.
- **Yang masih kurang:** Bab 1 tidak menyebut DAIL-SQL, dan 1.1 (hal. 2) menggambarkan baseline sebagai retrieval **schema** berbasis vektor. DAIL-SQL mengirim seluruh schema, yang di-retrieve adalah **contoh few-shot**. Bab 2 (hal. 20) juga menempatkan DAIL-SQL dan "pendekatan berbasis RAG" sebagai dua hal berbeda.
- **Perbaikan:** Gambarkan cara kerja baseline di 1.1 tanpa menyebut nama, lalu sebut DAIL-SQL sebagai baseline RAG konvensional di Bab 2. Sesuaikan gambaran baseline, dan ubah kalimat di hal. 20. Sebut juga bahwa DAIL-SQL k = 0 tidak melakukan retrieval, jadi hanya pembanding tambahan. Bagian 1.6 menyebut "dua metode", padahal ada tiga.
- **Contoh Bab 1:** "Baseline RAG konvensional dalam penelitian ini mengambil contoh few-shot berdasarkan kemiripan embedding dan menyertakan seluruh schema database ke dalam prompt."
- **Contoh Bab 2 (hal. 20):** "Dalam penelitian ini, DAIL-SQL digunakan sebagai baseline RAG konvensional karena contoh few-shot-nya diambil secara dinamis berdasarkan kemiripan embedding."

### A2. Hipotesis 2 tidak menjawab rumusan masalah 2
- **Masalah utama:** Rumusan masalah 2 menanyakan dampak pemangkasan token GraphRAG terhadap akurasi, latensi, dan ketahanan. Hipotesis 2 malah membandingkan 2-Stage dengan 1-Stage.
- **Usulan Hipotesis 2:** "Pemangkasan token pada GraphRAG (1-Stage dan 2-Stage) tidak menurunkan ketepatan struktur query (ESM) secara signifikan dibandingkan baseline, menghasilkan CM dan QVT yang mendekati baseline, serta menurunkan latensi end-to-end." EX tidak diulang karena sudah ada di Hipotesis 1. Kata "signifikan" hanya untuk ESM karena CM dan QVT tidak diuji.
- **Kalau diganti, 4.9.2 (hal. 70) disesuaikan begini:**
  1. **Awal paragraf 1**, ganti kalimat pembuka: "Pada rumusan masalah kedua, Hipotesis 2 hanya terbukti sebagian. Bagian latensi terbukti pada konfigurasi terbaik: GraphRAG k = 0 membutuhkan 3,58 detik per pertanyaan, sedangkan DAIL-SQL k = 9 membutuhkan 7,49 detik, karena GraphRAG tidak melakukan pemilihan contoh few-shot dan panggilan LLM kedua. Sebaliknya, bagian ketepatan struktur query tidak terbukti."
  2. **Sisa paragraf 1** (ESM, klausa, QVT) tetap, karena semuanya sudah lawan DAIL-SQL.
  3. **Awal paragraf 2**, ganti "Jika GraphRAG 2-Stage dibandingkan langsung dengan 1-Stage, Hipotesis 2 juga hanya terbukti sebagian. Sesuai dugaan, 2-Stage mampu ..." menjadi "Sebagai analisis tambahan, GraphRAG 2-Stage juga dibandingkan langsung dengan 1-Stage. 2-Stage mampu ..."
  4. **Akhir paragraf 2**, hapus "sekitar dua kali lebih cepat dibandingkan DAIL-SQL k = 9 yang butuh 7,49 detik" karena sudah dipindah ke paragraf 1.
- Tabel uji di bawah menjadi opsional.

**Kalau Hipotesis 2 tetap seperti sekarang:**
- **Masalah:** Hipotesis 2 membandingkan 2-Stage dengan 1-Stage "tanpa penurunan yang signifikan". Semua uji McNemar di draft hanya melawan DAIL-SQL. Subbab 4.9.2 menyimpulkan "terbukti sebagian" dari selisih angka saja.
- **Hasil uji yang gw hitung (McNemar exact, 1.034 pertanyaan, 2-Stage dikurangi 1-Stage):**

| Model | k | Selisih EX (pp) | p EX | Selisih ESM (pp) | p ESM |
|---|---|---|---|---|---|
| 3B | 0 | +0,19 | 0,935 | -0,87 | 0,512 |
| 7B | 0 | -1,16 | 0,299 | 0,00 | 1,000 |
| 14B | 0 | -0,68 | 0,520 | -0,68 | 0,525 |
| 3B | 9 | -0,58 | 0,646 | -0,10 | 1,000 |
| 7B | 9 | -2,51 | 0,015 | -3,48 | < 0,001 |
| 14B | 9 | -0,77 | 0,422 | -1,84 | 0,067 |

- **Artinya:** Pada k = 0 (konfigurasi utama), penurunan EX dan ESM 2-Stage terhadap 1-Stage tidak signifikan di ketiga model. Bagian akurasi EX dan ESM pada Hipotesis 2 justru didukung di k = 0. Yang signifikan hanya 7B pada k = 9.
- **Perbaikan:** Tambahkan tabel ini dan ubah 4.9.2. Saran di 4.9.4 ("1-Stage k = 0 lebih cocok saat akurasi EX ... diutamakan") juga perlu dilunakkan. CM dan QVT tetap dilaporkan sebagai selisih deskriptif karena tidak diuji.

### A3. "Selalu diikuti penurunan EX yang signifikan" hanya berlaku di 7B
- **Lokasi:** 4.9.1 (hal. 69), "penghematan ini selalu diikuti penurunan EX yang signifikan ... di seluruh pasangan uji".
- **Masalah:** Tabel 4.5 hanya berisi 7B. Pada 3B dengan k = 0 lawan k = 0, penurunannya tidak signifikan: 1-Stage -1,06 pp (p = 0,539) dan 2-Stage -0,87 pp (p = 0,619). Pasangan lain di 3B dan 14B signifikan.
- **Perbaikan:** Tulis "pada model 7B" atau masukkan uji ketiga model ke lampiran.

### A4. "Selisih melebar seiring ukuran model" tidak berlaku di k = 9
- **Lokasi:** 4.7 (hal. 68) dan 4.9.4 (hal. 72) ("melebarnya jarak EX ... Tabel 4.14 dan Lampiran G.1").
- **Masalah:** Lampiran G.1 (k = 9) tidak mendukungnya. Selisih 1-Stage: 6,25, lalu 4,64, lalu 5,44 pp. Selisih 2-Stage: 6,75, lalu 7,16, lalu 6,25 pp.
- **Kenapa k = 9 berbeda:** Contoh few-shot dan putaran kedua paling banyak membantu DAIL-SQL di model kecil, sedangkan EX GraphRAG hampir tidak berubah. Jadi selisih di 3B sudah besar sejak awal (1.034 pertanyaan):

| Model | EX DAIL-SQL, k = 0 ke k = 9 | 1-Stage | 2-Stage |
|---|---|---|---|
| 3B | +5,13 pp | +0,19 pp | -0,58 pp |
| 7B | +2,51 pp | +1,26 pp | -0,10 pp |
| 14B | +1,16 pp | +0,58 pp | +0,48 pp |

- **Penyebab pelebaran di k = 0 juga perlu diperbaiki.** Draft mengaitkannya dengan kolom yang hilang. Datanya menunjukkan sebagian besar pelebaran datang dari pertanyaan yang kolomnya **lengkap** (kontribusi ke selisih EX, 992 pertanyaan):

| Varian | Kelompok | 3B | 14B | Pelebaran |
|---|---|---|---|---|
| 1-Stage | Kolom lengkap | +0,91 | -1,81 | 2,72 pp |
| 1-Stage | Kolom hilang | -2,22 | -3,02 | 0,81 pp |
| 2-Stage | Kolom lengkap | +2,32 | -1,51 | 3,83 pp |
| 2-Stage | Kolom hilang | -3,33 | -4,03 | 0,71 pp |

- **Perbaikan:** Batasi klaim ke k = 0, jelaskan pola k = 9 dalam 1-2 kalimat di 4.7, dan hapus rujukan ke G.1 di 4.9.4. Di 4.9.4, jangan pakai pelebaran selisih sebagai bukti hambatan retrieval. Pakai porsi kesalahan dari kelompok kolom hilang, yang naik dari 3B ke 14B di kedua k dan kedua varian. Ganti juga kalimat terakhir 4.7 ("DAIL-SQL ... bisa terus membaik tanpa terhambat kolom yang hilang").
- **Contoh untuk 4.7:** "Pola ini tidak muncul pada k = 9. Pada model 3B, konfigurasi k = 9 menaikkan EX DAIL-SQL sebesar 5,13 pp, sedangkan EX GraphRAG hampir tidak berubah, sehingga selisihnya sudah besar sejak model terkecil dan tidak terus melebar hingga 14B (Lampiran G.1)."

### A5. Penghematan schema tidak semuanya berasal dari pemangkasan
- **Lokasi:** 4.4.2 dan 4.9.1, serta 3.8.1 ("mengisolasi dampak pemangkasan schema").
- **Masalah 1, format DDL:** DAIL-SQL dan GraphRAG menulis DDL dengan format berbeda. Pada 527 pertanyaan yang sama, schema penuh memakan 323,0 token dalam format DAIL-SQL dan 211,5 token dalam format GraphRAG. Jadi 111,5 token hilang hanya karena format.

| Varian (527 pertanyaan) | Total hemat vs DAIL-SQL | Karena format | Karena pemangkasan |
|---|---|---|---|
| 1-Stage (134,8 token) | 188,2 | 111,5 | 76,7 |
| 2-Stage (92,8 token) | 230,2 | 111,5 | 118,7 |

- **Sumber angka:** 211,5, 134,8, dan 92,8 dari `outputs/tables/hasil_trial_thresholds.xlsx` (kolom `Avg schema tokens, full DDL` dan `Avg schema tokens`, baris T = 0,65 dan K = 0,65). Angka 323,0 dihitung dari `outputs/tables/result_dail/k0/hasil_dail_7B_k0.xlsx` (sheet `Per Query`, kolom `Schema tokens`), dirata-rata untuk 527 pertanyaan trial yang sama. Angka 323,0 belum ada di skripsi.
- **Asal beda format:** DAIL-SQL menyalin DDL asli SQLite (tanda kutip di tiap nama, baris `PRIMARY KEY` terpisah). GraphRAG menyusun DDL sendiri yang lebih ringkas.
- **Contoh untuk 4.4.2:** "Penghematan token skema tidak seluruhnya berasal dari pemangkasan. Pada 527 pertanyaan trial, skema penuh membutuhkan 323,0 token dalam format DDL DAIL-SQL dan 211,5 token dalam format DDL GraphRAG. Dengan demikian, 111,5 token dihemat dari format yang lebih ringkas, sedangkan pemangkasan skema menghemat 76,7 token pada 1-Stage dan 118,7 token pada 2-Stage."

- **Masalah 2, putaran kedua:** Untuk k = 9 lawan k = 9, tertulis penghematan "didominasi pemangkasan skema sebesar 500,3 token". Dari angka itu, 316,7 token adalah schema putaran kedua DAIL-SQL. Pengurangan per prompt hanya 183,6 token, lebih kecil dari selisih non-schema 330,3 token. Pada 0 lawan 9, schema dihitung per prompt, sedangkan pada 9 lawan 9 dihitung dua putaran, jadi cara hitungnya tidak seragam.
- **Masalah 3, k = 0 lawan k = 0 tidak mengisolasi schema:** Instruksi prompt, format DDL, dan pembersihan SQL juga berbeda.
- **Perbaikan:** Ganti "mengisolasi" menjadi "mengurangi pengaruh contoh few-shot dan panggilan LLM kedua". Pecah penghematan menjadi format, pemangkasan, dan panggilan kedua. Akui perbedaan prompt sebagai keterbatasan di 4.9.5.

### A6. Klaim kecepatan bertentangan
- **Lokasi:** Awal 4.9.2 (hal. 70, bandingkan dengan 4.8 di hal. 69), "pemangkasan skema pada GraphRAG menurunkan ... tetapi menghasilkan waktu respons end-to-end yang jauh lebih cepat".
- **Masalah:** 4.8 menyimpulkan sebaliknya: kecepatan "bukan berasal dari pemangkasan skema". Pada k = 0 lawan k = 0, GraphRAG malah sedikit lebih lambat (3,58 lawan 3,48 detik), dan waktu generasinya juga tidak lebih cepat (3,532 dan 3,495 lawan 3,470 detik).
- **Dampak ke hipotesis:** Bagian latensi Hipotesis 2 hanya didukung oleh selisih generasi 0,037 detik antara 2-Stage dan 1-Stage, sekitar 1%. Tulis terus terang bahwa efeknya sangat kecil.
- **Yang diubah hanya kalimat pembuka 4.9.2.** Isi 4.8 sudah benar. Ganti "tetapi menghasilkan waktu respons end-to-end yang jauh lebih cepat pada konfigurasi terbaik" menjadi "sedangkan pada konfigurasi terbaik, waktu respons GraphRAG jauh lebih cepat karena tidak ada pemilihan contoh few-shot dan panggilan LLM kedua".
- Kalimat di 4.9.3 bahwa berkurangnya token "langsung mempercepat waktu end-to-end" perlu dibatasi dengan alasan yang sama.

### A7. Perbandingan dengan recall 94% RSL-SQL tidak setara
- **Lokasi:** 4.9.3 (hal. 71), "target recall sekitar 94% seperti pada RSL-SQL".
- **Masalah:** Angka 94% di RSL-SQL adalah *strict recall*, yaitu persentase pertanyaan yang **semua** kolomnya terambil ([Cao et al.](https://arxiv.org/html/2411.00073v2), bagian IV-B4, Persamaan 6, nilai di Tabel III). Angka 94,78% dan 94,96% di skripsi adalah rata-rata recall per pertanyaan. Strict recall GraphRAG, dari Tabel 4.13, adalah 922/992 = **92,94%** (1-Stage) dan 893/992 = **90,02%** (2-Stage). Datasetnya juga berbeda (BIRD dan Spider).
- **Tidak perlu run ulang.** Strict recall tinggal dibagi dari angka yang sudah ada di Tabel 4.13. Tabel 4.12 tetap memakai rata-rata recall.
- **Contoh untuk 4.9.3:** "Dengan ukuran yang sama seperti RSL-SQL, yaitu persentase pertanyaan yang seluruh kolom gold-nya terambil (strict recall), GraphRAG mencapai 92,94% (1-Stage) dan 90,02% (2-Stage). Nilai ini tidak dapat dibandingkan langsung dengan 94% pada RSL-SQL karena datasetnya berbeda (Spider dan BIRD)."
- **Perbaikan:** Pakai strict recall saat membandingkan. Metrik ini juga menjelaskan kenapa 2-Stage punya lebih banyak pertanyaan dengan kolom hilang walaupun rata-rata recall-nya lebih tinggi.
- **Dampak ke threshold (4.2.1):** Threshold tidak perlu diubah selama rentang 93-96% dinyatakan sebagai **rata-rata recall** dan tidak dikaitkan dengan 94% RSL-SQL. Kalau rentang yang sama dipakai untuk strict recall, 2-Stage 0,65/0,65 tidak lolos: strict recall-nya 90,36% (450/498) di sampel trial. 1-Stage 0,65 masih lolos, 93,37% (465/498). Strict recall konfigurasi lain tidak tersimpan di Excel trial.
- **Alasan yang masih kurang:** 4.2.1 belum menjelaskan asal rentang 93-96%. Rentang ini berpengaruh: 2-Stage 0,65/0,70 lebih hemat (78,1 token) dengan EX hanya 0,57 pp lebih rendah (67,74%), dan tersisih karena recall-nya 92,65%.
- **Pendukung pilihan sekarang:** Dari 25 konfigurasi 2-Stage, 0,65/0,65 memakai token paling sedikit di antara yang EX-nya minimal 68,31%. Ini tidak bergantung pada definisi recall.
- **Contoh untuk 4.2.1 (sesuaikan dengan alasan kalian yang sebenarnya):** "Recall pada tahap ini adalah rata-rata recall kolom per pertanyaan. Rentang 93% hingga 96% merupakan batas yang ditetapkan dalam penelitian ini agar sebagian besar kolom yang dibutuhkan tetap terambil, dan bukan nilai yang setara dengan strict recall pada penelitian lain."

**Paper pendukung untuk 4.2.1 (halaman paper dibuka 25 Desember 2026):**

| Paper | Yang didukung | Catatan |
|---|---|---|
| [Glass et al. (2025)](https://arxiv.org/html/2501.17174v1), sudah disitasi | Memilih threshold dengan mengutamakan recall. F6 (sangat condong ke recall) berkorelasi 0,991 dengan EX di Spider dev, F1 malah -0,487 (Tabel 7) | Tidak memberi angka batas recall |
| [Song et al. (2025), JOLT-SQL](https://arxiv.org/html/2505.14305), belum disitasi | Threshold rendah untuk mengutamakan recall. EX di Spider dev memuncak di threshold 0,05, lalu turun saat threshold lebih longgar lagi | Recall mereka 98,12%. Mereka menduga recall DTS-SQL 94,15% yang kurang tinggi ikut menurunkan EX |
| [Lee et al. (2025), DCG-SQL](https://arxiv.org/html/2505.19956), sudah disitasi | Recall kolom hasil pruning 95,5% (Tabel 6) | Dataset dan cara merata-ratakan tidak disebut di tabel. Modelnya dilatih khusus |
| [Cao et al. (2024), RSL-SQL](https://arxiv.org/html/2411.00073v2), sudah disitasi | Tabel III mencatat CHESS: non-strict recall 94,00%, strict recall 89,70% | Dataset BIRD |

- **Tidak ada paper yang menetapkan 93-96% sebagai batas standar.** Tulis rentang itu sebagai pilihan penelitian, dan pakai paper di atas untuk alasan mengutamakan recall dan sebagai pembanding.
- **Pembanding yang setara dengan non-strict recall** (total kolom gold terambil dibagi total kolom gold, 992 pertanyaan): 94,09% (1-Stage) dan 94,44% (2-Stage).
- **Contoh untuk 4.2.1:** "Pemilihan threshold mengutamakan recall karena kolom yang hilang lebih merugikan daripada kolom berlebih (Glass et al., 2025; Song et al., 2025). Rentang rata-rata recall 93% hingga 96% ditetapkan dalam penelitian ini sebagai batas kerja. Sebagai gambaran, recall kolom sebesar 94,15% dan 95,5% juga dilaporkan untuk DTS-SQL (Song et al., 2025) dan DCG-SQL (Lee et al., 2025), meskipun metode dan pengaturannya berbeda."

### A8. Penyebab recall 2-Stage lebih tinggi salah
- **Lokasi:** 4.6.1, "kemungkinan terjadi karena pencarian kolom dan jalur traversal graf ... dapat menarik tabel relevan yang sempat terlewat".
- **Masalah:** Menurut 3.7.2, pencarian kolom hanya berjalan di tabel yang sudah lolos Stage 1, jadi tidak bisa menarik tabel baru. Yang bisa adalah value linking ("ditambahkan ke anchor meskipun tabelnya tidak lolos Stage 1"), lalu traversal.
- **Bukti:** Recall tabel 97,52% di 2-Stage dan 94,94% di 1-Stage (sheet `M1 SLA`).

### A9. "Satu-satunya perbedaan kedua varian terletak pada penyaringan kolom"
- **Lokasi:** 4.5.4.
- **Masalah:** 2-Stage juga memakai value linking dan graph kolom. Selisih QVT dan CM tidak bisa dikaitkan ke pemangkasan kolom saja. Kalimat serupa ada di 4.5.3 ("pemangkasan kolom menurunkan GROUP BY ... menaikkan WHERE"). Kenaikan WHERE bisa jadi berasal dari value linking.
- **Perbaikan:** "Perbedaan utama kedua varian adalah penyaringan kolom dan value linking, sehingga ..."

### A10. Evaluasi pengguna memakai model yang tidak diuji
- **Masalah:** Aplikasi demo memakai Qwen2.5-Coder-**32B** lewat Cloudflare dengan mode chat. Eksperimen memakai 3B, 7B, dan 14B 4-bit tanpa chat template. Ini tertulis di 3.9.2 tetapi tidak disebut di 4.10, padahal 4.10.3 menyatakan hasilnya "konsisten dengan hasil evaluasi otomatis".
- **Perbaikan:** Sebutkan perbedaan ini di 4.10 dan hapus klaim konsisten itu. Skor SUS menilai aplikasi, bukan akurasi model yang diuji.
- **Terkait:** Evaluasi pengguna tidak muncul di rumusan masalah, tujuan, ruang lingkup, maupun sistematika Bab 1. Semua 18 responden berlatar IT/data, sedangkan 1.1 menyebut pengguna nonteknis. Masukkan ke keterbatasan 4.9.5.

---

## B. Penalaran: perlu dirapikan

Dipilah ulang 25 Desember 2026 dengan mencocokkan tiap poin ke teks draft. Dari 19 poin awal: 8 perlu diubah, 7 opsional, 4 dihapus.

### B1. Perlu diubah (tulisan bertentangan, kurang tepat, atau belum dipenuhi)

1. **3.3, "konfigurasi asli terbaiknya".** Bertentangan dengan 2.2.1, karena DAIL-SQL terbaik memakai self-consistency (86,6%) dan kalian tidak. Ganti: "agar baseline beroperasi pada konfigurasi aslinya tanpa self-consistency."
2. **3.7.5, "Kode aslinya dipakai tanpa diubah".** Bertentangan dengan 3.7.8 ("Satu penyesuaian ditambahkan"). Ganti: "Kode aslinya dipakai dengan satu penyesuaian pada pembersihan output (Subbab 3.7.8). Selain itu, yang diganti hanya LLM-nya, ..." Di tabel perbandingan 3.3, pemotongan pada ```` ``` ```` juga bukan kode asli DAIL.
3. **3.8.3, ambang 2,0 poin persentase dan pita netral TEP 0,05 (hal. 49).** Ambang 2,0 tidak pernah dipakai di 4.2.2, jadi hapus. Pita 0,05 dinyatakan sebagai ketetapan penelitian.
4. **Tabel 4.9, 4.5.1, 4.9.2, dan 3.8.3, label "nilai salah" / "nilai literal salah".** Evaluator Spider juga mengabaikan DISTINCT. Pada k = 0, perbedaan DISTINCT muncul di 9 dari 35 kasus (1-Stage) dan 11 dari 38 (2-Stage). Ganti label menjadi "Struktur cocok, hasil salah".
5. **4.5.3 dan 4.9.2, "GraphRAG jarang keliru/salah memilih tabel".** Selisih kecil terhadap DAIL-SQL tidak berarti jarang salah (F1 FROM 84,6% dan 85,2%). Ganti: "GraphRAG hampir setepat DAIL-SQL dalam memilih tabel yang digabung (JOIN)."
6. **3.8.3 menjanjikan SLA tingkat tabel, tetapi Bab 4 hanya berisi tingkat kolom.** Tambahkan di 4.6.1: "Pada tingkat tabel, GraphRAG 1-Stage mencapai precision 58,88%, recall 94,94%, dan F1 68,85%, sedangkan 2-Stage mencapai precision 62,25%, recall 97,52%, dan F1 72,58%."
7. **3.8.1, pengujian awal preprocessing.** Disebut di 3.2.3, 4.9.5, dan Lampiran J, tetapi tidak ada di empat tahap eksperimen. Tambahkan sebelum Tahap 1: "Rancangan preprocessing pada GraphRAG 2-Stage ditetapkan lebih dahulu melalui pengujian awal pada 527 sampel yang sama (Lampiran J)."
8. **Lampiran D, H.2, H.3, I.1, dan I.2 tidak pernah dirujuk di Bab 4.** Tambahkan di 4.3: "Perubahan EX dari k = 0 ke k = 9 per tingkat kesulitan dan berdasarkan tingkat kesulitan contohnya disajikan pada Lampiran D, I.1, dan I.2." Di 4.8: "Rincian waktu per tahap untuk seluruh nilai k dan waktu per tingkat kesulitan disajikan pada Lampiran H.2 dan H.3."

### B2. Opsional (bukan kesalahan, bahan jaga-jaga untuk sidang)

1. **3B lebih lambat dari 7B (Lampiran H.1).** 3B: 3,82/4,30/4,37 detik, 7B: 3,48/3,58/3,58 detik. Kemungkinan penyebab: output 3B lebih panjang (33,6-36,0 lawan 30,3-31,9 token) dan layer 3B lebih banyak (36 lawan 28).
2. **TEP "paling rendah (0,10 dan 0,11)" (4.4.1).** 1-Stage pada 9 lawan 9 juga 0,11. Lebih tepat: "paling rendah untuk masing-masing varian".
3. **Tuning di dev set yang sama (4.9.5).** Pada 507 pertanyaan di luar sampel tuning, selisih EX terhadap DAIL-SQL k = 9 tetap -5,72 pp (1-Stage) dan -6,71 pp (2-Stage).
4. **Retrieval atau generasi yang utama?** 4.6.2 sudah membedakan: retrieval untuk mendekati DAIL-SQL, generasi untuk akurasi total. Pembedaan ini bisa diulang singkat di 4.9.4.
5. **Rentang QVT.** Setiap kelompok berisi dua pertanyaan dan minimal satu benar, jadi nilainya hanya bisa 50% sampai 100%.
6. **Repetition penalty 7B (1,1) berbeda dari 3B dan 14B (1,05).** Sudah disebut di 3.3. Bisa ditambahkan satu kalimat di 4.9.5.
7. **Rata-rata foreign key.** 3.2.1 menulis 8,8 (Yu et al., seluruh Spider), 3.5.1 menulis 3,20 (dev) dan 4,85 (train). Siapkan penjelasan kalau ditanya.

---

## C. Rumus, angka, dan rujukan yang salah

| Lokasi | Tertulis | Seharusnya |
|---|---|---|
| 2.1.9, Persamaan (7) F1 | penyebut Precision · Recall | Precision **+** Recall |
| 2.1.9, Persamaan (9) token | T = Tin + Tout, dan "dan  merupakan faktor pengali" | T = Tin + **α** · Tout, "dan **α** merupakan faktor pengali" |
| 2.1.9, rumus EX | tanpa nomor | (8), karena nomor meloncat dari (7) ke (9) |
| 2.1.9, rata-rata token | T = T/N | T̄ = ΣT / N |
| 2.1.9, ESM | "rata-rata 2,5% hingga 8,1% pada kasus terburuk" | "rata-rata 2,5% dan mencapai 8,1% pada kasus terburuk" |
| 3.4.1 | "[N] node dan [E] edge" | 4.503 node dan 3.847 edge (sama dengan 3.5.1) |
| 3.5.4 | "membentuk 470 parafrase" | "membentuk 470 kelompok parafrase" |
| 3.2.4 | "dinormalisasi menjadi JOIN khusus pada salinan query" | "dinormalisasi menjadi JOIN, khusus pada salinan query" |
| 3.2.3 | keterbatasan "dicatat pada Bab 5" | Subbab 4.9.5 |
| 4.5.1 | "Tabel 3.15" | Tabel 3.19 kalau urutan tabel tidak berubah |
| 4.7 | selisih 2-Stage 3B "1,00 pp" | 1,01 pp (Lampiran G.2) |
| 2.1.5.5, 2.1.6.2 | Subbab 2.5.2 | Subbab 2.1.5.2 |
| 2.1.8 | Subbab 2.7 | Subbab 2.1.7 |
| 3.8.2, 3.8.3 | Subbab 2.9 | Subbab 2.1.9 |

---

## D. Bagian yang belum jadi

- **Abstrak** (Indonesia dan Inggris) masih contoh template tentang klasterisasi forum.
- **Bab 5** kosong.
- **Daftar Pustaka** seluruhnya masih contoh template tentang struktur data. Tidak ada satu pun sumber yang disitasi di Bab 1-4 yang tercantum. Daftarnya ada di bagian F.
- **Kolom "Hasil Utama"** pada tabel penelitian terdahulu kosong di semua baris.
- **Daftar isi, tabel, dan gambar** masih template.
- **Teks pengisi:** "lalalalal" (awal Bab 2), "Placeholder biar 3 aja" (awal Bab 3), "(citation)" (1.1), dan judul "METODE PENELITIAN/DESKRIPSI UMUM" (pilih yang pertama).
- **Kode LaTeX mentah** di 3.2.3, tabel 3.3, 3.7.1, 3.7.2, 3.8 (banyak), dan 4.10.1.
- **Nomor tabel dan gambar** masih "x", "X", atau "b/c/d": 31 kali "Tabel 3.x", 8 kali "Tabel 4.x", 8 kali "Tabel 2.x".
- **Kata pengantar dan riwayat hidup** masih contoh template. Halaman instruksi template dan semua komentar perlu dihapus sebelum dikumpulkan.
- **Urutan nama penulis.** Template meminta urut NIM, jadi William (2702218645) seharusnya paling atas.
- **Watermark "miro"** terlihat di gambar arsitektur sistem, alur eksperimen, use case, dan deployment. Di gambar arsitektur, beberapa label panah terpotong dan terlalu kecil.

---

## E. Penulisan

### Istilah yang perlu diseragamkan
Pilih satu bentuk, lalu Find & Replace.

| Istilah | Kondisi sekarang | Saran |
|---|---|---|
| schema / skema | Bab 2-3 dominan "schema", Bab 4 dominan "skema" (52 lawan 16) | satu bentuk di semua bab |
| query / kueri | tercampur, "kueri" paling banyak di Bab 2 | query |
| database / basis data | tercampur di Bab 2 dan 4 | database |
| graph / graf | Bab 2 paling tercampur | graph |
| quantization / kuantisasi | tercampur di Bab 2 dan 3 | satu bentuk |
| SPIDER / Spider | Bab 1 dan 2.1.9 memakai "SPIDER" | Spider |
| ground truth / gold | Bab 2 "ground truth", Bab 4 "gold" | satu bentuk, definisikan sekali |

### Ejaan dan kalimat
- "Efisiensi Token dan **Proforma**" (judul 4.4) → Performa
- "dimana" → "dengan", "ketika", atau "yang" sesuai kalimat (2.1.9 dan 3.2.1)
- "mengkonsumsi" → mengonsumsi (4.2.1)
- "Table 3.x" dan "Table 4.12" → Tabel
- "(Model 7B" pada judul Tabel 4.11: kurung tutup hilang
- "95% pertanyaan, Nilai ini" (4.8) → titik, bukan koma
- "3.8.1" di akhir 4.3: titik penutup hilang
- "Zero-Shot **and** Few-Shot Prompting" → dan
- "System Usability **Score**" (judul 4.10.1) → Scale
- "Adapun pemilihan contoh few-shot pada GraphRAG **yang** didasarkan ..." (4.1) → hapus "yang"
- "berpotensi **dalam menghadirkan**" (3.1) → berpotensi menghadirkan
- "relasi yang **diwakilkan**" (3.1) → diwakili
- "Efisiensi yang dianalisis difokuskan pada penggunaan token ... mencakup aspek waktu komputasi" (1.4.1) → "Efisiensi yang dianalisis mencakup konsumsi token dan waktu komputasi selama inferensi."
- "Metrik evaluasi **ketiga**" pada CM (2.1.9): CM ada di urutan keempat

### Pengulangan
- **4.10.1:** cara hitung SUS dijelaskan dua kali, sebelum dan sesudah rumus. Hapus salah satu.
- **3.3 dan 3.7.5:** dua tabel membandingkan DAIL-SQL dan GraphRAG dengan isi yang hampir sama.
- **3.4.3 dan 3.7.4** (skeleton) serta **3.4.2 dan 3.7.2** (aturan value linking) mengulang hal yang sama.
- **4.9.1 dan 4.9.2** mengulang banyak angka dari 4.4-4.8. Cukup angka kunci, lalu fokus ke arti hasilnya.
- **Paragraf terlalu panjang:** 4.4.1, 4.8, 4.9.2, dan 2.2.1. Pecah per gagasan.

### Format
- Judul tabel Bab 4 ada di bawah tabel, sedangkan Bab 2-3 di atas. Samakan (umumnya di atas tabel, di bawah gambar).
- Tanda minus di Bab 4 bercampur "−" dan "-".
- Istilah asing perlu dicetak miring secara konsisten.

---

## F. Sitasi

**Perlu dibetulkan**
- **Paper DAIL-SQL** disitasi sebagai "D. Gao et al., 2023" dan "2024", kadang "Gao et al., 2024" tanpa inisial. Pakai satu tahun dan selalu dengan inisial, karena ada juga Y. Gao et al.
- **Paper Spider** disitasi sebagai Yu et al. 2018 dan 2019. Pastikan apakah memang dua sumber.
- **"Chen et al., 2024"** dipakai untuk BGE-M3 dan untuk klaim schema berlebih menurunkan akurasi. Kalau dua paper berbeda, bedakan dengan inisial.
- **"Li et al." dan "Shi et al."** di Bab 1 tanpa inisial, sedangkan bab lain memakai "B. Li", "L. Shi", dan "J. Shi".
- **Nahid et al.** muncul sebagai 2025 dan 2026. Pastikan.
- **GraphRAG 1-Stage di 1.1** disitasi ke Pourreza & Rafiei (2024), sehingga terbaca seperti metode mereka. Tulis "mengadaptasi gagasan ...".

**Sumber yang harus masuk Daftar Pustaka**

Anuyah 2024; Barkund 2022; Brooke 1996; Brown 2020; Campêlo 2023; Cao 2024; Chang & Fosler-Lussier 2023; Chen 2024 (cek satu atau dua); Cochran 1977; Dettmers 2023; Dong 2024; Edge 2025; Fey 2024; D. Gao 2024; Y. Gao 2024; Glass 2025; Google 2023, 2025; Guo 2023; Gupta 2024; Gurawa & Dharmik 2025; Han 2025, 2026; Hodrien & Fernando 2021; Hui 2024; Hyzy 2022; ISO 2023; Jiang 2023; Lee 2025; J. R. Lewis 2018; P. Lewis 2020; B. Li 2024; Liu 2024; Manning 2014; Marshall 2013; Microsoft 2022; Mohammadjafari 2025; Nahid 2025/2026; Parthasarathy 2024; Peng 2023; Pennington 2014; Pourreza & Rafiei 2023, 2024; Safdarian 2025; Sahoo 2025; Scholak 2021; Sharma 2025; J. Shi 2025; L. Shi 2025; Steck 2024; Supriyono 2024; Talaei 2024; Tang 2025; Taori 2023; Vaswani 2017; Vichev & Marchev 2024; Vlachogianni & Tselios 2022; Wang 2020; Ye 2025; Yu 2018/2019; Zhang 2023; Zhao 2022, 2026; Zhong 2020; Zhu 2025.

---

## Urutan pengerjaan yang disarankan

1. Definisikan DAIL-SQL sebagai RAG konvensional di Bab 1 (A1).
2. Perbaiki kesimpulan 4.9 (A2-A7) sebelum menulis Bab 5.
3. Betulkan rumus dan rujukan (C).
4. Isi Bab 5, abstrak, dan Daftar Pustaka (D, F).
5. Terakhir, seragamkan istilah dan format (E).
