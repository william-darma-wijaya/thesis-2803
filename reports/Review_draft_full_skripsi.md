# Review `draft_skripsi_full.docx`

Diperiksa 24 Desember 2026, dicek ulang 26 Desember 2026 terhadap `draft_skripsi_full.docx` (versi 26 Desember, 00.05). Yang sudah masuk ke draft dipindah ke bagian Solved. File Word tidak diubah. Cari lokasi dengan Ctrl+F memakai kutipan yang ditulis di tiap poin.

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

### A5. Subbab 3.7.6 "Penyusunan DDL Schema" belum ada di draft
- **Status (26 Desember 2026):** teks untuk 3.8.1, 4.4.2, 4.9.1, 4.9.4, 4.9.5, dan Lampiran K sudah masuk. Tinggal subbab baru di Bab 3.
- **Kenapa penting:** 4.4.2 merujuk ke "Subbab 3.7.6" untuk penjelasan format DDL, tetapi 3.7.6 di draft sekarang adalah "Konstruksi Prompt".
- **Setelah subbab ini ditambahkan,** ubah juga rujukan di 3.7.5: "pembersihan output (Subbab 3.7.8)" menjadi "(Subbab **3.7.9**)", karena Post-Processing SQL bergeser satu nomor.

#### 1. Subbab 3.7.6 baru (hal. 42), TAMBAH "Penyusunan DDL Schema"
**Letak:** 3.7.6, setelah "DAIL-SQL sebagai Baseline" (3.7.5) dan sebelum "Konstruksi Prompt" (jadi 3.7.7). Inferensi LLM jadi 3.7.8 dan Post-Processing jadi 3.7.9.

> Hasil retrieval GraphRAG berupa daftar tabel atau kolom, sehingga perlu diubah menjadi teks sebelum dimasukkan ke bagian Database Schema pada prompt. Teks tersebut ditulis sebagai DDL (Data Definition Language), yaitu perintah CREATE TABLE yang memuat nama tabel, nama kolom, tipe data, primary key, dan foreign key. GraphRAG menyusun sendiri DDL ini dari metadata tables.json Spider dengan langkah berikut.
>
> 1. Pengelompokan kolom. Kolom terpilih dikelompokkan menurut tabelnya, dan setiap tabel ditulis sebagai satu blok CREATE TABLE. Pada 1-Stage, blok memuat seluruh kolom tabel terpilih. Pada 2-Stage, blok hanya memuat kolom hasil retrieval dan graph traversal.
> 2. Penulisan kolom. Setiap kolom ditulis dalam satu baris berisi nama asli kolom tanpa tanda kutip dan tipe datanya menurut tables.json (misalnya text dan number).
> 3. Penandaan primary key. Penanda PRIMARY KEY ditulis langsung di baris kolomnya, bukan di baris terpisah.
> 4. Penulisan foreign key. Baris FOREIGN KEY ditambahkan di akhir blok untuk kolom foreign key yang terpilih, agar LLM mengetahui kolom yang dipakai untuk JOIN.
>
> DAIL-SQL tidak menyusun DDL, tetapi menyalin perintah CREATE TABLE asli yang tersimpan di berkas SQLite untuk seluruh tabel. Pada DDL asli tersebut, nama tabel dan kolom umumnya diapit tanda kutip, primary key ditulis di baris terpisah, dan sebagian kolom memuat keterangan tambahan seperti NOT NULL dan DEFAULT. Tabel 3.x menunjukkan perbedaannya pada tabel concert dari database concert_singer.
>
> Tabel 3.x Contoh DDL tabel concert pada setiap metode

| DAIL-SQL (60 token) | GraphRAG 1-Stage (45 token) | GraphRAG 2-Stage (16 token) |
|---|---|---|
| `CREATE TABLE "concert" (`<br>`"concert_ID" int,`<br>`"concert_Name" text,`<br>`"Theme" text,`<br>`"Stadium_ID" text,`<br>`"Year" text,`<br>`PRIMARY KEY ("concert_ID"),`<br>`FOREIGN KEY ("Stadium_ID") REFERENCES "stadium"("Stadium_ID")`<br>`)` | `CREATE TABLE concert (`<br>`concert_ID number PRIMARY KEY,`<br>`concert_Name text,`<br>`Theme text,`<br>`Stadium_ID text,`<br>`Year text,`<br>`FOREIGN KEY (Stadium_ID) REFERENCES stadium(Stadium_ID)`<br>`);` | `CREATE TABLE concert (`<br>`concert_ID number PRIMARY KEY,`<br>`Year text`<br>`);` |

> Keterangan: contoh 2-Stage memakai kondisi ketika kolom yang terpilih dari tabel concert hanya concert_ID dan Year.
>
> Kolom DAIL-SQL dan 1-Stage pada Tabel 3.x memuat kolom dan relasi yang sama, tetapi jumlah tokennya berbeda karena format penulisannya. Oleh karena itu, selisih token skema antara GraphRAG dan DAIL-SQL berasal dari dua hal, yaitu format DDL yang lebih ringkas dan pemangkasan skema. Untuk memisahkan keduanya, skema penuh setiap database juga ditulis dengan format DDL GraphRAG dan dihitung tokennya (Lampiran K). Selisih antara skema penuh format DAIL-SQL dan skema penuh format GraphRAG merupakan pengaruh format, sedangkan selisih antara skema penuh format GraphRAG dan skema hasil retrieval merupakan pengaruh pemangkasan. Hasilnya dibahas pada Subbab 4.4.2.

### A7. Perbandingan dengan recall 94% RSL-SQL tidak setara
- **Status: menunggu jawaban dosen pembimbing.** Di draft 26 Desember, perbandingan dengan RSL-SQL sudah dihapus dari 4.9.3, dan rentang 93-96% di 4.2.1 sudah ditulis sebagai batas kerja penelitian (dengan sitasi Glass et al., 2025). Yang tersisa hanya konfirmasi dosen soal rentang itu.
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

---

## B. Penalaran: opsional

Bukan kesalahan, hanya bahan jaga-jaga untuk sidang. Poin B lain sudah selesai.

1. **3B lebih lambat dari 7B (Lampiran H.1).** 3B: 3,82/4,30/4,37 detik, 7B: 3,48/3,58/3,58 detik. Kemungkinan penyebab: output 3B lebih panjang (33,6-36,0 lawan 30,3-31,9 token) dan layer 3B lebih banyak (36 lawan 28).
2. **Rata-rata foreign key.** 3.2.1 menulis 8,8 (Yu et al., seluruh Spider), 3.5.1 menulis 3,20 (dev) dan 4,85 (train). Siapkan penjelasan kalau ditanya.
3. **Angka 507 pertanyaan di 4.9.5 (-5,72 pp dan -6,71 pp) belum punya sumber di skripsi.** Angkanya benar (dihitung ulang 26 Desember 2026: model 7B, GraphRAG k = 0 lawan DAIL-SQL k = 9), tetapi tidak ada tabel atau lampiran yang memuatnya. Tambahkan satu baris di lampiran, atau hapus angkanya.

---

## C. Rumus, angka, dan rujukan yang salah

| Lokasi | Tertulis | Seharusnya |
|---|---|---|
| 2.1.9, rumus EX | tanpa nomor | (8), karena nomor meloncat dari (7) ke (9) |
| 2.1.9, rata-rata token | T = T/N | T̄ = ΣT / N |
| 2.1.9, ESM | "rata-rata 2,5% hingga 8,1% pada kasus terburuk" | "rata-rata 2,5% dan mencapai 8,1% pada kasus terburuk" |
| 4.5.1 | "Tabel 3.x" (tadinya 3.15) | isi nomornya, Tabel 3.19 kalau urutan tabel tidak berubah |
| 4.9.3 | Han et al. (2026) | samakan dengan 2.1.9, yang sekarang menulis Han et al. (2025) untuk temuan yang sama. Cek tahun yang benar |
| 2.1.5.5, 2.1.6.2 | Subbab 2.5.2 | Subbab 2.1.5.2 |
| 2.1.8 | Subbab 2.7 | Subbab 2.1.7 |
| 3.8.2, 3.8.3 | Subbab 2.9 | Subbab 2.1.9 |

---

## D. Bagian yang belum jadi

- **Abstrak** (Indonesia dan Inggris) masih contoh template tentang klasterisasi forum.
- **Bab 5** kosong.
- **Daftar Pustaka** seluruhnya masih contoh template tentang struktur data. Tidak ada satu pun sumber yang disitasi di Bab 1-4 yang tercantum. Daftarnya ada di bagian F.
- **Daftar isi, tabel, dan gambar** masih template.
- **Teks pengisi:** "lalalalal" (awal Bab 2), "Placeholder biar 3 aja" (awal Bab 3 dan sekarang juga awal Bab 4), "(citation)" (1.1), dan judul "METODE PENELITIAN/DESKRIPSI UMUM" (pilih yang pertama).
- **Kode LaTeX mentah** (teks dengan tanda $) di 2.1.6.2, 2.1.7, 3.2.3, tabel 3.3, 3.7.1, 3.7.2, 3.8 (banyak), 3.9.2, 4.3, 4.8, 4.9.5, dan 4.10.1. Beberapa di antaranya baru muncul di versi 26 Desember.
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
- "dimana" → "dengan", "ketika", atau "yang" sesuai kalimat (tersisa di 2.1.9, dua kali)
- "Table 3.x" (judul tabel daftar berkas dataset, 3.2.1) → Tabel
- "berpotensi **dalam menghadirkan**" (3.1) → berpotensi menghadirkan
- "relasi yang **diwakilkan**" (3.1) → diwakili
- "Efisiensi yang dianalisis difokuskan pada penggunaan token ... mencakup aspek waktu komputasi" (1.4.1) → "Efisiensi yang dianalisis mencakup konsumsi token dan waktu komputasi selama inferensi."
- "Metrik evaluasi **ketiga**" pada CM (2.1.9): CM ada di urutan keempat

### Pengulangan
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
2. Tambahkan Subbab 3.7.6 (A5) dan konfirmasi A7 ke dosen sebelum menulis Bab 5.
3. Betulkan rumus dan rujukan (C).
4. Isi Bab 5, abstrak, dan Daftar Pustaka (D, F).
5. Terakhir, seragamkan istilah dan format (E).

---

## Solved

### A2. Hipotesis 2 tidak menjawab rumusan masalah 2
- **Masalah utama:** Rumusan masalah 2 menanyakan dampak pemangkasan token GraphRAG terhadap akurasi, latensi, dan ketahanan. Hipotesis 2 malah membandingkan 2-Stage dengan 1-Stage.
- **Hipotesis 2 versi peneliti (25 Desember 2026), dengan dua perubahan kecil:** "Pemangkasan token pada GraphRAG (1-Stage dan 2-Stage) tidak menurunkan ketepatan struktur query (Exact Set Match/ESM) secara signifikan dibandingkan baseline, mempertahankan kesesuaian komponen query (Component Match/CM) serta ketahanan terhadap variasi pertanyaan (Query Variance Testing/QVT) pada tingkat yang sebanding dengan baseline, serta menurunkan latensi end-to-end sistem dibandingkan baseline." Nama DAIL-SQL dihapus karena baru dijelaskan di Bab 2, dan pembanding latensi diperjelas.
- **Hasilnya: terbukti sebagian.** ESM tidak terbukti (turun signifikan di k = 0 dan k = 9). CM tidak sebanding di GROUP BY dan ORDER BY (k = 0). QVT selalu lebih rendah, 1,56 sampai 2,99 pp. Latensi terbukti pada 0 lawan 9 dan 9 lawan 9, tetapi tidak pada 0 lawan 0.
- **Ganti paragraf 1 di 4.9.2 (hal. 70) seluruhnya:**

> Pada rumusan masalah kedua, Hipotesis 2 hanya terbukti sebagian. Bagian ketepatan struktur query tidak terbukti karena skor ESM kedua varian GraphRAG lebih rendah secara signifikan sejak k = 0 dengan selisih 4,45 pp (p = 0,001 dan p = 0,002), dan pada k = 9 selisih 2-Stage melebar menjadi 7,93 pp (p < 0,001) (Tabel 4.8). Penurunan EX yang berjalan seiring dengan turunnya ESM ini terutama berasal dari bertambahnya kueri yang salah total (EX = 0, ESM = 0), bukan dari kueri yang strukturnya cocok tetapi hasil eksekusinya salah (EX = 0, ESM = 1) (Tabel 4.9). Kesesuaian komponen query juga belum sebanding di semua klausa. Pada k = 0 (Tabel 4.10), GraphRAG paling tertinggal di klausa GROUP BY (9,2 pp pada 1-Stage dan 11,3 pp pada 2-Stage) dan ORDER BY (6,8 pp dan 5,8 pp), sedangkan empat klausa lainnya hanya terpaut 0,8 hingga 3,8 pp. Saat sembilan contoh ditambahkan (k = 9), jarak pada GROUP BY dan ORDER BY mengecil, tetapi 2-Stage tertinggal 6,6 pp pada klausa WHERE karena skornya turun 3,6 pp dibandingkan k = 0 (Lampiran E.1 dan E.2). Dari sisi ketahanan terhadap parafrase, QVT GraphRAG cukup dekat dengan DAIL-SQL tetapi selalu lebih rendah, yaitu 1,56 pp (1-Stage) dan 2,85 pp (2-Stage) pada k = 0 serta 2,36 pp dan 2,99 pp pada k = 9 (Tabel 4.11). Sementara itu, bagian latensi terbukti pada konfigurasi terbaik masing-masing metode, yaitu 3,58 detik pada GraphRAG k = 0 dibandingkan 7,49 detik pada DAIL-SQL k = 9 (Tabel 4.15). Namun, penurunan ini berasal dari tidak adanya pemilihan contoh few-shot dan panggilan LLM kedua, bukan dari pemangkasan skema, karena pada k = 0 yang sama GraphRAG justru sedikit lebih lambat (3,58 dibandingkan 3,48 detik, Lampiran H.1).

- **Ganti paragraf 2 di 4.9.2 seluruhnya:**

> Sebagai analisis tambahan, GraphRAG 2-Stage juga dibandingkan langsung dengan 1-Stage. 2-Stage mampu memangkas 42,8 token skema lebih banyak daripada 1-Stage (90,3 dibandingkan 133,1 token pada Tabel 4.6) dan meningkatkan SLA kolom secara nyata (precision naik dari 21,39% menjadi 36,88% dan F1 naik dari 32,84% menjadi 49,91%, Tabel 4.12). Dari sisi latensi pada k = 0, tahap retrieval 2-Stage sedikit lebih lama daripada 1-Stage (0,087 detik dibandingkan 0,042 detik), tetapi waktu generasi LLM-nya sedikit lebih singkat (3,495 detik dibandingkan 3,532 detik), sehingga total waktu end-to-end keduanya hampir sama di 3,58 detik (Tabel 4.15 dan Tabel 4.16). Namun, tambahan penghematan token pada 2-Stage diikuti EX yang lebih rendah daripada 1-Stage (68,86% dibandingkan 70,02% pada k = 0; 68,76% dibandingkan 71,28% pada k = 9), skor GROUP BY dan SELECT yang lebih rendah, serta QVT yang sedikit lebih rendah.

- Tabel uji di bawah menjadi opsional.

**Hanya berlaku untuk Hipotesis 2 versi lama (tidak perlu dikerjakan):**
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

- **Yang harus diubah di `draft_full_skripsi.docx`:**

#### 1. Subbab 4.7 (hal. 68), GANTI paragraf setelah Tabel 4.14
**Cari paragraf yang diawali:** "EX ketiga metode naik tajam dari model 3B ke 14B ..."

**Ganti seluruh paragraf menjadi:**

> EX ketiga metode naik tajam dari model 3B ke 14B, dengan kenaikan terbesar dari 3B ke 7B. Pada k = 0, selisih GraphRAG terhadap DAIL-SQL semakin melebar, dari 1,31 pp (1-Stage) dan 1,00 pp (2-Stage) pada 3B menjadi 4,84 pp dan 5,54 pp pada 14B. Pola ini tidak muncul pada k = 9. Selisihnya sudah besar sejak model 3B, yaitu 6,25 pp (1-Stage) dan 6,75 pp (2-Stage), dan tidak terus melebar hingga 14B (5,44 pp dan 6,25 pp, Lampiran G.1). Hal ini karena konfigurasi k = 9 lebih banyak membantu DAIL-SQL, terutama pada model kecil. Pada model 3B, EX DAIL-SQL naik dari 59,17% menjadi 64,31%, sedangkan pada 14B hanya naik dari 78,73% menjadi 79,94%. Sebaliknya, EX GraphRAG pada model 3B hampir tidak berubah (57,86% menjadi 58,06% pada 1-Stage dan 58,17% menjadi 57,56% pada 2-Stage).
>
> Dari sisi kesalahan GraphRAG, model yang lebih besar terutama mengurangi jawaban salah pada pertanyaan yang kolomnya sudah lengkap. Pada 1-Stage dengan k = 0, jawaban salah di kelompok kolom lengkap turun dari 353 (3B) menjadi 199 (14B), sedangkan di kelompok kolom hilang hanya turun dari 65 menjadi 60. Akibatnya, porsi jawaban salah dari kelompok kolom hilang naik dari 15,55% (3B) menjadi 23,17% (14B) pada 1-Stage, dan dari 21,93% menjadi 27,82% pada 2-Stage (Lampiran G.2). Artinya, semakin besar ukuran model, semakin besar pula porsi kesalahan GraphRAG yang terkait dengan *retrieval*, karena kolom yang hilang dari *prompt* tidak dapat digantikan oleh kemampuan model.

#### 2. Subbab 4.9.4 (hal. 72), GANTI paragraf pertama
**Cari paragraf yang diawali:** "Berdasarkan hasil eksperimen, ada tiga arah utama ..."

**Ganti seluruh paragraf menjadi:**

> Berdasarkan hasil eksperimen, ada tiga arah utama untuk pengembangan dan penerapan GraphRAG pada sistem Text-to-SQL. Pertama, peningkatan *recall* pada tahap *retrieval* perlu menjadi prioritas utama sebelum mengejar *precision*. Pada k = 0, performa EX GraphRAG hampir menyamai DAIL-SQL ketika seluruh kolom *gold* tersedia, dan sebagian besar selisih EX berasal dari kelompok kolom hilang (Tabel 4.13). Hambatan ini makin terasa pada model yang lebih besar, terlihat dari naiknya porsi jawaban salah yang berasal dari kelompok kolom hilang, yaitu dari 15,55% pada 3B menjadi 23,17% pada 14B untuk 1-Stage dan dari 21,93% menjadi 27,82% untuk 2-Stage (k = 0, Lampiran G.2). Karena itu, menaikkan *recall* mendekati 100% menjadi langkah paling penting karena peningkatan ukuran LLM tetap terhambat ketika kolom relevan hilang dari *prompt*.

### A6. Klaim kecepatan bertentangan
- **Masalah:** 4.9.3 menulis bahwa berkurangnya token "langsung mempercepat waktu end-to-end". Subbab 4.8 menyimpulkan sebaliknya: GraphRAG lebih cepat karena tidak ada pemilihan contoh few-shot dan panggilan LLM kedua, bukan karena pemangkasan skema.
- **Bukti (Lampiran H.1, rata-rata detik):** pada k = 0 lawan k = 0, token GraphRAG lebih sedikit, tetapi waktunya tidak lebih cepat di ketiga ukuran model.

| Model | DAIL-SQL k = 0 | 1-Stage k = 0 | 2-Stage k = 0 | DAIL-SQL k = 9 |
|---|---|---|---|---|
| 3B | 3,82 | 4,30 | 4,37 | 8,40 |
| 7B | 3,48 | 3,58 | 3,58 | 7,49 |
| 14B | 5,27 | 5,99 | 6,00 | 13,38 |

- **Kalimat pembuka 4.9.2** punya masalah yang sama, tetapi sudah diperbaiki lewat teks baru di A2 (Solved).
- **Isi 4.8 sudah benar**, tidak perlu diubah.

#### Subbab 4.9.3, GANTI satu paragraf
**Cari paragraf yang diawali:** "Pada tingkat klausa SQL, pola bahwa WHERE dan GROUP BY ..."

**Ganti seluruh paragraf menjadi:**

> Pada tingkat klausa SQL, pola bahwa WHERE dan GROUP BY menjadi dua klausa dengan skor F1 terendah di ketiga metode (Tabel 4.10) sesuai dengan evaluasi Yu et al. (2019) pada *benchmark* Spider. Dari sisi efisiensi, keberhasilan GraphRAG k = 0 hampir menyamai DAIL-SQL k = 9 pada pertanyaan *Easy* dengan sekitar seperempat hingga seperlima konsumsi token mendukung pengamatan Zhu et al. (2025) bahwa memakai alur kerja berat secara seragam untuk semua pertanyaan termasuk pertanyaan yang mudah menyebabkan pemborosan token. Dari sisi latensi, hasil penelitian ini sejalan dengan Nahid et al. (2026) bahwa metode dengan panggilan LLM lebih sedikit memiliki latensi lebih rendah. GraphRAG k = 0 yang memanggil LLM satu kali membutuhkan rata-rata 3,58 detik, sedangkan DAIL-SQL k = 9 yang memanggil LLM dua kali membutuhkan 7,49 detik (Tabel 4.15). Namun, berbeda dengan temuan Zhu et al. (2025), pengurangan token saja belum mempercepat waktu *end-to-end* pada penelitian ini. Pada k = 0, ketika kedua metode sama-sama memanggil LLM satu kali, GraphRAG memakai token lebih sedikit (Tabel 4.5) tetapi waktunya tidak lebih cepat daripada DAIL-SQL (3,58 dibandingkan 3,48 detik, Lampiran H.1). Sementara itu, meskipun tahap *retrieval* berbasis graf memang sedikit lebih lambat daripada pembacaan skema penuh sebagaimana dicatat Han et al. (2026), waktunya (0,042 dan 0,087 detik) sangat kecil dibandingkan durasi generasi LLM (3,495 hingga 3,532 detik) sehingga pengaruhnya terhadap waktu respons akhir pada konfigurasi terbaik sangat kecil (Tabel 4.16).

### A8. Penyebab recall 2-Stage lebih tinggi salah
- **Masalah:** 4.6.1 menyebut "pencarian kolom dan jalur traversal graf" menarik tabel yang terlewat di 1-Stage. Menurut 3.7.2, pencarian kolom hanya berjalan di tabel yang sudah lolos Stage 1, jadi tidak bisa menarik tabel baru. Yang bisa adalah **value linking**, lalu traversal menyambungkan kolomnya.
- **Bukti di skripsi (Lampiran J):** dengan empat langkah lain yang sama (Edge, Penuh, Disambung, Natural), recall kolom 91,58% saat value linking mati dan 95,77% saat memakai teks + angka. Ini diukur pada 527 pertanyaan dengan ambang 0,50/0,70, jadi dipakai sebagai pendukung, bukan angka eksperimen utama.
- **Cek tambahan dari raw_logs 7B k = 0 (tidak perlu ditulis di skripsi):**
  - Recall 2-Stage lebih tinggi di 40 pertanyaan (+1,95 pp) dan lebih rendah di 55 pertanyaan (-1,78 pp). Selisihnya +0,18 pp.
  - Di 40 pertanyaan, 2-Stage memuat tabel gold yang tidak ada di 1-Stage. Pada 37 pertanyaan tabelnya berasal langsung dari value linking, dan pada 3 sisanya lewat traversal dari kolom hasil value linking.

#### Subbab 4.6.1, GANTI satu paragraf
**Cari paragraf yang diawali:** "GraphRAG berhasil memangkas banyak kolom yang tidak relevan ..."

**Ganti seluruh paragraf menjadi:**

> GraphRAG berhasil memangkas banyak kolom yang tidak relevan. Pada 1-Stage, *precision* naik dari 15,51% menjadi 21,39% (F1 32,84%), sedangkan penyaringan kolom pada 2-Stage mendorong *precision* hingga 36,88% dan hampir menggandakan F1 menjadi 49,91%. Di sisi lain, pemangkasan ini membuat sekitar 5% kolom *gold* terlewat, dengan *recall* sebesar 94,78% pada 1-Stage dan 94,96% pada 2-Stage. Meskipun menyaring kolom lebih ketat, *recall* kolom 2-Stage sedikit lebih tinggi dibandingkan 1-Stage (selisih 0,18 pp). Hal ini karena 2-Stage memakai *value linking*, yang dapat menambahkan kolom dari tabel yang tidak lolos Stage 1 ketika pertanyaan menyebut nilai datanya, lalu *graph traversal* menyambungkan kolom tersebut dengan tabel lain (Subbab 3.7.2). Hal ini didukung oleh hasil pengujian awal pada Lampiran J. Tanpa *value linking*, *recall* kolom 2-Stage hanya 91,58%. Setelah *value linking* ditambahkan tanpa mengubah langkah lainnya, *recall* kolom naik menjadi 95,77%.

### A9. "Satu-satunya perbedaan kedua varian terletak pada penyaringan kolom"
- **Masalah:** 2-Stage juga memakai value linking dan penelusuran graf tingkat kolom, sedangkan 1-Stage tidak (Bab 3 sudah menulisnya). Jadi beda hasil 1-Stage dan 2-Stage tidak bisa dikaitkan ke pemangkasan kolom saja. Ada di 4.5.4 (QVT) dan 4.5.3 (klausa SQL).
- **Cek dari raw_logs 7B k = 0 (tidak perlu ditulis di skripsi):** jumlah pertanyaan yang klausa WHERE-nya cocok dengan gold (skor cocok atau tidak per pertanyaan, bukan F1).

| Pertanyaan yang punya WHERE | Jumlah | 1-Stage cocok | 2-Stage cocok | Selisih |
|---|---|---|---|---|
| Ada kolom dari value linking | 320 | 223 | 235 | +12 |
| Tidak ada | 173 | 127 | 123 | -4 |

- Jadi kenaikan WHERE hanya muncul di pertanyaan yang memakai value linking. Ini indikasi kuat, tetapi bukan uji langsung, karena value linking tidak pernah dimatikan pada run utama. Karena itu di skripsi ditulis "kemungkinan".

#### 1. Subbab 4.5.3, GANTI satu paragraf
**Cari paragraf yang diawali:** "Perbandingan 1-Stage dan 2-Stage pada k = 0 menunjukkan bahwa pemangkasan kolom ..."

**Ganti seluruh paragraf menjadi:**

> Perbandingan kedua varian pada k = 0 menunjukkan bahwa skor GROUP BY dan SELECT pada 2-Stage lebih rendah 2,1 pp dan 1,1 pp daripada 1-Stage, sedangkan skor WHERE lebih tinggi 3,0 pp. Kenaikan pada WHERE kemungkinan terkait dengan *value linking* yang hanya dipakai 2-Stage, karena langkah ini mencocokkan nilai yang disebut di pertanyaan dengan kolom yang memuatnya, dan kolom tersebut umumnya dipakai sebagai filter di klausa WHERE. Sementara itu, sebagian besar ketertinggalan GROUP BY terhadap DAIL-SQL sudah terjadi sejak 1-Stage yang tetap mengirim seluruh kolom dari tabel terpilih, sehingga pemangkasan kolom bukan penyebab utamanya. Saat sembilan contoh *few-shot* ditambahkan (k = 9), selisih pada GROUP BY dan ORDER BY menyempit, tetapi 2-Stage tertinggal lebih jauh pada WHERE sebesar 6,6 pp di bawah DAIL-SQL karena skornya turun 3,6 pp dibandingkan k = 0 (Lampiran E.1 dan E.2).

#### 2. Subbab 4.5.4, GANTI satu paragraf
**Cari paragraf yang diawali:** "Nilai QVT ketiga metode berada pada rentang 88,08% hingga 92,88% ..."

**Ganti seluruh paragraf menjadi:**

> Nilai QVT ketiga metode berada pada rentang 88,08% hingga 92,88%, dengan kedua varian GraphRAG lebih rendah daripada DAIL-SQL pada kedua nilai k. Pada k = 0, QVT 1-Stage lebih rendah 1,56 pp dan 2-Stage lebih rendah 2,85 pp. Berbeda dengan 1-Stage, 2-Stage juga menyaring kolom dan memakai *value linking*, sehingga skema yang dikirim lebih bergantung pada kata yang dipakai di pertanyaan. Hal ini kemungkinan membuat 2-Stage lebih sensitif terhadap perubahan susunan kalimat. Pada k = 9, selisihnya menjadi 2,36 pp pada 1-Stage dan 2,99 pp pada 2-Stage. Karena QVT hanya menghitung kelompok yang minimal satu pertanyaannya dijawab benar, nilainya perlu dibaca bersama EX. Pada kedua nilai k, EX GraphRAG juga lebih rendah daripada DAIL-SQL (Tabel 4.5). Artinya, GraphRAG menjawab benar lebih sedikit pertanyaan, dan pada kelompok yang dapat dijawab pun hasilnya kurang konsisten terhadap perubahan kalimat. Sementara itu, nilai QVT k = 9 yang lebih rendah dari k = 0 di ketiga metode tidak dapat diartikan sebagai dampak negatif contoh *few-shot*. Jumlah kelompok yang ikut dihitung bertambah sebanyak 8 hingga 20 kelompok pada k = 9, sehingga himpunan yang dievaluasi pada kedua konfigurasi tersebut tidak sama.

### A5 (sebagian). Teks penghematan skema di 3.8.1, 4.4.2, 4.9.1, 4.9.4, 4.9.5, dan Lampiran K
- **Masalah:** DAIL-SQL dan GraphRAG menulis DDL dengan format berbeda, dan DAIL-SQL k = 9 mengirim schema dua kali. Draft menyebut semua selisihnya "pemangkasan skema".
- **Yang harus diubah di `draft_full_skripsi.docx`** (halaman = nomor cetak di draft; istilah miring sudah ditandai di teksnya):

| No | Subbab | Hal. draft | Yang dilakukan | Sudah ada di naskah Bab 4? |
|---|---|---|---|---|
| 1 | 3.7.6 (baru) | 42 | **Tambah** subbab sebelum "Konstruksi Prompt" | Tidak, ini Bab 3 |
| 2 | 3.8.1 | 46 | **Ganti** satu butir | Tidak, ini Bab 3 |
| 3 | 4.4.2 | 62 | **Ganti** satu paragraf menjadi dua | Sudah |
| 4 | 4.9.1 | 69 | **Ganti** paragraf kedua | Sudah |
| 5 | 4.9.4 | 72 | **Ganti** paragraf kedua | Sudah |
| 6 | 4.9.5 | 73 | **Tambah** satu paragraf di akhir | Sudah |
| 7 | Lampiran K (baru) | setelah Lampiran J | **Tambah** judul, paragraf, dan tabel | Sudah |

Nomor 3 sampai 7 paling mudah disalin dari `Bab4_Hasil_dan_Pembahasan.docx`, supaya format miring dan tabelnya ikut.

- **Angka (1.034 pertanyaan, model 7B, sama dengan dasar Tabel 4.6):**

| Asal penghematan skema per prompt (token) | 1-Stage | 2-Stage |
|---|---|---|
| Format DDL lebih ringkas (316,7 → 206,0) | 110,7 | 110,7 |
| Pemangkasan skema (206,0 → 133,1 / 90,3) | 72,9 | 115,7 |
| **Selisih per prompt** | **183,6** | **226,4** |

- **Sumber angka:** 316,7, 133,1, dan 90,3 dari Tabel 4.6. Angka 206,0 dari Lampiran K (nomor 7 di bawah). Angka versi 527 pertanyaan (323,0 / 211,5) tidak dipakai supaya semua perbandingan setara.

#### 2. Subbab 3.8.1 (hal. 46), GANTI satu butir
**Cari butir:** "GraphRAG k = 0 vs. DAIL-SQL k = 0, mengisolasi dampak pemangkasan schema."

**Ganti seluruh butir menjadi:**

> GraphRAG k = 0 vs. DAIL-SQL k = 0, membandingkan kedua metode tanpa pengaruh contoh *few-shot* dan panggilan LLM kedua.

#### 3. Subbab 4.4.2 (hal. 62), GANTI satu paragraf menjadi dua
**Cari paragraf setelah Tabel 4.6, yang diawali:** "Penghematan utama GraphRAG (k = 0) terhadap DAIL-SQL (k = 9) berasal dari ketiadaan contoh few-shot ..."

**Hapus seluruh paragraf itu, ganti menjadi dua paragraf ini:**

> Selisih ukuran skema per *prompt* antara GraphRAG dan DAIL-SQL berasal dari dua hal, yaitu format DDL dan pemangkasan skema (Subbab 3.7.6). Skema penuh membutuhkan rata-rata 316,7 token dalam format DDL DAIL-SQL (Tabel 4.6). Skema penuh yang sama hanya membutuhkan 206,0 token jika ditulis dalam format DDL GraphRAG (Lampiran K), sehingga 110,7 token dihemat dari format penulisan saja, tanpa ada tabel atau kolom yang dibuang. Pemangkasan skema kemudian menghemat 72,9 token pada 1-Stage (206,0 menjadi 133,1 token) dan 115,7 token pada 2-Stage (206,0 menjadi 90,3 token). Dengan demikian, pemangkasan menyumbang sekitar 40% dari penghematan skema per *prompt* pada 1-Stage dan 51% pada 2-Stage, sedangkan sisanya berasal dari format DDL.
>
> Pada konfigurasi terbaik (k = 0 terhadap k = 9), penghematan terbesar berasal dari komponen non-skema, yang turun dari 979,5 menjadi 187,6 token karena GraphRAG tidak memakai contoh *few-shot* dan hanya memanggil LLM satu kali. Komponen skema menghemat 500,3 token pada 1-Stage dan 543,1 token pada 2-Stage, tetapi 316,7 token di antaranya berasal dari pengiriman skema kedua pada DAIL-SQL. Pada skenario tanpa contoh (k = 0 terhadap k = 0), keunggulan ukuran skema tergerus oleh instruksi GraphRAG yang lebih panjang 157,0 token (187,6 dibandingkan 30,6 token). Selisih instruksi ini lebih besar daripada penghematan dari pemangkasan saja (72,9 dan 115,7 token), sehingga total token GraphRAG tetap lebih rendah karena terbantu format DDL yang lebih ringkas. Pada jumlah contoh yang sama (k = 9 terhadap k = 9), penghematan skema sebesar 500,3 token (1-Stage) dan 543,1 token (2-Stage) lebih besar daripada penghematan non-skema sebesar 330,3 token. Namun, lebih dari separuh penghematan skema tersebut (316,7 token) kembali berasal dari pengiriman skema kedua pada DAIL-SQL, bukan dari pemangkasan.

#### 4. Subbab 4.9.1 (hal. 69), GANTI paragraf kedua
**Cari paragraf yang diawali:** "Meski demikian, rincian token pada Tabel 4.6 menunjukkan ..."

**Ganti seluruh paragraf menjadi:**

> Meski demikian, rincian token pada Tabel 4.6 menunjukkan bahwa penghematan terbesar sebenarnya bukan berasal dari pemangkasan skema, melainkan karena GraphRAG k = 0 tidak menyertakan contoh *few-shot* dan tidak melakukan panggilan LLM kedua seperti DAIL-SQL k = 9. Penghematan skemanya pun tidak seluruhnya berasal dari pemangkasan. Format DDL GraphRAG yang lebih ringkas menghemat 110,7 token per *prompt*, sedangkan pemangkasan menghemat 72,9 token pada 1-Stage dan 115,7 token pada 2-Stage (Subbab 4.4.2). Pada perbandingan tanpa contoh (k = 0 dibandingkan k = 0), sebagian besar penghematan skema tersebut tertutup oleh teks instruksi *prompt* GraphRAG yang jauh lebih panjang (187,6 token dibandingkan 30,6 token pada DAIL-SQL). Hal ini terjadi karena skema basis data Spider memang berukuran kecil (rata-rata 316,7 token di DAIL-SQL). Akibatnya, penghematan bersih hanya tersisa 5,02% pada 1-Stage dan 14,74% pada 2-Stage, padahal EX sudah turun 3,09 pp dan 4,26 pp (Tabel 4.5). Selain itu, pada konfigurasi terbaik (Tabel 4.7), penurunan EX tidak terjadi secara merata di semua tingkat kesulitan. Pada kategori *Easy*, GraphRAG hampir menyamai DAIL-SQL dengan selisih 0,40 pp dan 1,21 pp, sedangkan pada kategori *Medium* hingga *Extra hard* selisihnya melebar menjadi 6,02 hingga 9,42 pp. Dengan kata lain, penghematan token GraphRAG relatif aman untuk pertanyaan sederhana, tetapi mulai mengorbankan akurasi pada pertanyaan yang lebih rumit.

Paragraf pertama 4.9.1 jangan ikut ditimpa dari naskah Bab 4, karena perbaikan A3 belum ada di sana.

#### 5. Subbab 4.9.4 (hal. 72), GANTI paragraf kedua
**Cari paragraf yang diawali:** "Kedua, teks instruksi prompt perlu disederhanakan ..."

**Ganti seluruh paragraf menjadi:**

> Kedua, teks instruksi *prompt* perlu disederhanakan dan pengujian lanjutan perlu dilakukan pada basis data berskema besar. Pada Spider yang skemanya relatif kecil, bagian non-skema GraphRAG yang panjang (187,6 dibandingkan 30,6 token pada DAIL-SQL k = 0) menambah token lebih banyak daripada yang dihemat oleh pemangkasan skema (Subbab 4.4.2). Merampingkan teks instruksi menjadi langkah paling langsung agar skenario *zero-shot* jauh lebih hemat. Selain itu, pemangkasan skema GraphRAG berpeluang memberi penghematan jauh lebih besar pada basis data dunia nyata yang memiliki lebih banyak tabel dan kolom, meskipun risiko hilangnya kolom relevan juga dapat meningkat sehingga perlu diuji secara langsung.

#### 6. Subbab 4.9.5 (hal. 73), TAMBAH paragraf di akhir
**Letak:** setelah paragraf yang diawali "Ketiga, terdapat perbedaan metode perhitungan ...", sebelum Subbab 4.10 User Evaluation.

**Tambahkan paragraf ini:**

> Keempat, DAIL-SQL dijalankan dengan rancangan aslinya, sehingga format DDL, teks instruksi, dan pembersihan SQL-nya berbeda dengan GraphRAG. ... (versi baru yang dipakai di draft, lihat 4.9.5)

#### 7. Lampiran K baru, TAMBAH setelah Lampiran J
**Sumber:** `outputs/tables/token_skema_penuh.xlsx` (run Kaggle `full_schema_tokens.ipynb`), dihitung rata-ratanya di `laporan_bab_4.ipynb`. Angkanya sudah dicocokkan.

> Lampiran K Token Skema Penuh per Database dalam Dua Format DDL
>
> Lampiran K memuat jumlah token skema penuh setiap database pada development set Spider dalam format DDL DAIL-SQL dan format DDL GraphRAG. Kedua format memuat seluruh tabel dan kolom database, tanpa pemangkasan. Token dihitung dengan tokenizer Qwen2.5-Coder. Rata-rata per pertanyaan diperoleh dengan mengalikan token setiap database dengan jumlah pertanyaannya, lalu membagi totalnya dengan 1.034 pertanyaan.

| Database | Jumlah pertanyaan | Token format DAIL-SQL | Token format GraphRAG |
|---|---|---|---|
| battle_death | 16 | 172 | 136 |
| car_1 | 92 | 301 | 211 |
| concert_singer | 45 | 234 | 168 |
| course_teach | 30 | 132 | 96 |
| cre_Doc_Template_Mgt | 84 | 226 | 167 |
| dog_kennels | 82 | 651 | 392 |
| employee_hire_evaluation | 38 | 199 | 145 |
| flight_2 | 80 | 144 | 112 |
| museum_visit | 18 | 151 | 109 |
| network_1 | 56 | 124 | 107 |
| orchestra | 40 | 247 | 188 |
| pets_1 | 42 | 152 | 116 |
| poker_player | 40 | 111 | 87 |
| real_estate_properties | 4 | 545 | 350 |
| singer | 30 | 108 | 78 |
| student_transcripts_tracking | 78 | 838 | 556 |
| tvshow | 62 | 220 | 177 |
| voter_1 | 15 | 183 | 97 |
| world_1 | 120 | 436 | 170 |
| wta_1 | 62 | 343 | 268 |
| **Rata-rata per pertanyaan** | **1.034** | **316,7** | **206,0** |

> Rata-rata format DAIL-SQL = 327.503 / 1.034 = 316,7 token
>
> Rata-rata format GraphRAG = 213.049 / 1.034 = 206,0 token

### A10. Evaluasi pengguna memakai model yang tidak diuji
- **Masalah:** Aplikasi demo memakai Qwen2.5-Coder-**32B** lewat Cloudflare dengan mode chat. Eksperimen memakai 3B, 7B, dan 14B 4-bit tanpa chat template. Ini tertulis di 3.9.2 tetapi tidak disebut di 4.10, padahal 4.10.3 menyatakan hasilnya "konsisten dengan hasil evaluasi otomatis".
- **Perbaikan:** Sebutkan perbedaan ini di 4.10 dan hapus klaim konsisten itu. Skor SUS menilai aplikasi, bukan akurasi model yang diuji.
- **Terkait:** Evaluasi pengguna tidak muncul di rumusan masalah, tujuan, ruang lingkup, maupun sistematika Bab 1. Semua 18 responden berlatar IT/data, sedangkan 1.1 menyebut pengguna nonteknis. Masukkan ke keterbatasan 4.9.5.

### B1. Perlu diubah (tulisan bertentangan, kurang tepat, atau belum dipenuhi)

1. **3.3, "konfigurasi asli terbaiknya".** Bertentangan dengan 2.2.1, karena DAIL-SQL terbaik memakai self-consistency (86,6%) dan kalian tidak. Ganti: "agar baseline beroperasi pada konfigurasi aslinya tanpa self-consistency."
2. **3.7.5, "Kode aslinya dipakai tanpa diubah".** Bertentangan dengan 3.7.8 ("Satu penyesuaian ditambahkan"). Ganti: "Kode aslinya dipakai dengan satu penyesuaian pada pembersihan output (Subbab 3.7.8). Selain itu, yang diganti hanya LLM-nya, ..." Di tabel perbandingan 3.3, pemotongan pada ```` ``` ```` juga bukan kode asli DAIL.
3. **3.8.3, ambang 2,0 poin persentase dan pita netral TEP 0,05 (hal. 49).** Ambang 2,0 tidak pernah dipakai di 4.2.2, jadi hapus. Pita 0,05 dinyatakan sebagai ketetapan penelitian.
4. **Tabel 4.9, 4.5.1, 4.9.2, dan 3.8.3, label "nilai salah" / "nilai literal salah".** Evaluator Spider juga mengabaikan DISTINCT. Pada k = 0, perbedaan DISTINCT muncul di 9 dari 35 kasus (1-Stage) dan 11 dari 38 (2-Stage). Ganti label menjadi "Struktur cocok, hasil salah".
5. **4.5.3 dan 4.9.2, "GraphRAG jarang keliru/salah memilih tabel".** Selisih kecil terhadap DAIL-SQL tidak berarti jarang salah (F1 FROM 84,6% dan 85,2%). Ganti: "GraphRAG hampir setepat DAIL-SQL dalam memilih tabel yang digabung (JOIN)."
6. **3.8.3 menjanjikan SLA tingkat tabel, tetapi Bab 4 hanya berisi tingkat kolom.** Tambahkan di 4.6.1: "Pada tingkat tabel, GraphRAG 1-Stage mencapai precision 58,88%, recall 94,94%, dan F1 68,85%, sedangkan 2-Stage mencapai precision 62,25%, recall 97,52%, dan F1 72,58%."
7. **3.8.1, pengujian awal preprocessing.** Disebut di 3.2.3, 4.9.5, dan Lampiran J, tetapi tidak ada di empat tahap eksperimen. Tambahkan sebelum Tahap 1: "Rancangan preprocessing pada GraphRAG 2-Stage ditetapkan lebih dahulu melalui pengujian awal pada 527 sampel yang sama (Lampiran J)."
8. **Lampiran D, H.2, H.3, I.1, dan I.2 tidak pernah dirujuk di Bab 4.** Tambahkan di 4.3: "Perubahan EX dari k = 0 ke k = 9 per tingkat kesulitan dan berdasarkan tingkat kesulitan contohnya disajikan pada Lampiran D, I.1, dan I.2." Di 4.8: "Rincian waktu per tahap untuk seluruh nilai k dan waktu per tingkat kesulitan disajikan pada Lampiran H.2 dan H.3."

### B2. Opsional yang sudah ditambahkan ke draft

2. **TEP "paling rendah (0,10 dan 0,11)" (4.4.1).** 1-Stage pada 9 lawan 9 juga 0,11. Lebih tepat: "paling rendah untuk masing-masing varian".
3. **Tuning di dev set yang sama (4.9.5).** Pada 507 pertanyaan di luar sampel tuning, selisih EX terhadap DAIL-SQL k = 9 tetap -5,72 pp (1-Stage) dan -6,71 pp (2-Stage).
4. **Retrieval atau generasi yang utama?** 4.6.2 sudah membedakan: retrieval untuk mendekati DAIL-SQL, generasi untuk akurasi total. Pembedaan ini bisa diulang singkat di 4.9.4.
5. **Rentang QVT.** Setiap kelompok berisi dua pertanyaan dan minimal satu benar, jadi nilainya hanya bisa 50% sampai 100%.
6. **Repetition penalty 7B (1,1) berbeda dari 3B dan 14B (1,05).** Sudah disebut di 3.3. Bisa ditambahkan satu kalimat di 4.9.5.

### C. Rumus, angka, dan rujukan yang sudah dibetulkan

| Lokasi | Tertulis | Seharusnya |
|---|---|---|
| 2.1.9, Persamaan (7) F1 | penyebut Precision · Recall | Precision **+** Recall |
| 2.1.9, Persamaan (9) token | T = Tin + Tout, dan "dan  merupakan faktor pengali" | T = Tin + **α** · Tout, "dan **α** merupakan faktor pengali" |
| 3.4.1 | "[N] node dan [E] edge" | 4.503 node dan 3.847 edge (sama dengan 3.5.1) |
| 3.5.4 | "membentuk 470 parafrase" | "membentuk 470 kelompok parafrase" |
| 3.2.4 | "dinormalisasi menjadi JOIN khusus pada salinan query" | "dinormalisasi menjadi JOIN, khusus pada salinan query" |
| 3.2.3 | keterbatasan "dicatat pada Bab 5" | Subbab 4.9.5 |
| 4.7 | selisih 2-Stage 3B "1,00 pp" | 1,01 pp (Lampiran G.2) |

### D dan E. Bagian dan penulisan yang sudah dibetulkan

- **Kolom "Hasil Utama"** pada tabel penelitian terdahulu kosong di semua baris.
- "Efisiensi Token dan **Proforma**" (judul 4.4) → Performa
- "mengkonsumsi" → mengonsumsi (4.2.1)
- "(Model 7B" pada judul Tabel 4.11: kurung tutup hilang
- "95% pertanyaan, Nilai ini" (4.8) → titik, bukan koma
- "3.8.1" di akhir 4.3: titik penutup hilang
- "Zero-Shot **and** Few-Shot Prompting" → dan
- "System Usability **Score**" (judul 4.10.1) → Scale
- "Adapun pemilihan contoh few-shot pada GraphRAG **yang** didasarkan ..." (4.1) → hapus "yang"
- **4.10.1:** cara hitung SUS dijelaskan dua kali, sebelum dan sesudah rumus. Hapus salah satu.
