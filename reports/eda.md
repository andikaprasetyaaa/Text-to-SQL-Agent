# Exploratory Data Analysis (EDA) — IDSpider Text-to-SQL

Dokumen ini dihasilkan otomatis oleh `src/t2s/data/eda.py` pada dataset versi `v1` (`git commit: db965dbcb7f32bb51abb9fbddec372bd8b927c8c`).

## 1. Sumber Data, Lisensi & Provenance (`data/manifest.json`)

- **DOI Target (PRD §2)**: `doi:10.7910/DVN/C5AO0A` (Harvard Dataverse)
  - Status probe Dataverse API: `unavailable` (`http_status=429`, `HTTP 429 from https://dataverse.harvard.edu/api/datasets/:persistentId/`)
  - Fallback resmi yang dipakai: Official author GitHub release (mfazrinizar/mfazrinizar v1.0.0), linked from airlab-unsri/Spider-Dataset-Conversion-Indonesian README.md
- **SQLite Databases**: `166` file `.sqlite` terverifikasi di `data/raw/spider/database` (100% `db_id` di dataset memiliki file SQLite yang bisa dibuka read-only).
- **Lisensi**:
  - IDSpider mewarisi lisensi Spider asli (**CC BY-SA 4.0**); repositori konversi `airlab-unsri/Spider-Dataset-Conversion-Indonesian` berlisensi **MIT**.
  - Seluruh checksum SHA-256 artefak mentah tercatat di `data/manifest.json`.

## 2. Akuntansi 100% Data & Struktur Split

- **Total baris mentah**: **9693** (`train`: 8659, `dev` resmi sebagai `test`: 1034)
- **Total baris tercatat status**: **9693** (`accounting_100pct_ok=True`)

| Status (Saling Lepas) | Jumlah Baris | Persentase | Keterangan |
| --- | ---: | ---: | --- |
| `sft+grpo` | 7011 | 72.33% | Train valid, gold SQL non-kosong |
| `sft_only` | 1616 | 16.67% | Train valid, gold SQL menghasilkan 0 baris (tidak masuk GRPO) |
| `repaired` | 29 | 0.30% | Train berhasil diperbaiki secara deterministik |
| `quarantined` | 3 | 0.03% | Train tetap gagal dieksekusi setelah perbaikan |
| `eval` | 1034 | 10.67% | Split `dev` resmi (test set, tidak pernah dilatih) |
| **TOTAL** | **9693** | **100.00%** | **Nol sampling / nol baris hilang** |

**Eligibilitas Training Efektif (termasuk baris `repaired`)**:
- Masuk **SFT + GRPO**: **7040** baris
- Masuk **SFT-only** (hasil kosong): **1616** baris
- Tidak dilatih (`eval` + `quarantined`): **1037** baris

![Status & Split](figures/split_and_status.png)

## 3. Distribusi Database & Tingkat Kesulitan SQL

- **Database unik**: 166 total (`train`: 146, `dev`: 20).
- **Baris per database**: min=4, median=42.0, max=569.

| Tingkat Kesulitan | Train | Dev (Test) |
| --- | ---: | ---: |
| `easy` | 3098 | 419 |
| `medium` | 2923 | 335 |
| `hard` | 1564 | 212 |
| `extra` | 1074 | 68 |

![Difficulty Distribution](figures/difficulty_distribution.png)

![Top Databases](figures/top_databases.png)

## 4. Distribusi Panjang Token (Estimasi)

| Komponen | Min | Mean | P50 | P90 | P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pertanyaan (ID) | 1 | 11.5 | 11 | 17 | 19 | 45 |
| Schema DDL (+3 sampel/kolom) | 105 | 536.5 | 418 | 1034 | 1243 | 3492 |
| Gold SQL | 4 | 26.1 | 19 | 51 | 64 | 132 |
| **Total Estimasi** | 117 | 574.1 | 465 | 1081 | 1279 | 3615 |

- Baris yang estimasi panjangnya melampaui `max_seq_length=4096`: **0** baris (akan ditangani pada Fase 2 dengan pemangkasan bertahap contoh nilai -> kolom tidak relevan tanpa pernah memotong SQL target).

![Token Lengths](figures/token_lengths.png)

## 5. Duplikat & Kebocoran Antar Split (`train` vs `dev`)

- **Kebocoran `db_id` (`train ∩ dev`)**: **0** database (`[]`)
- **Irisan pertanyaan persis (`train ∩ dev`)**: **6** (umumnya pertanyaan generik lintas-domain seperti *"Berapa banyak ...?"* pada database berbeda)
- **Irisan SQL persis (`train ∩ dev`)**: **4**
- **Duplikat `(db_id, question)` dalam seluruh dataset**: **167** pasangan (parafrase/pengulangan bawaan Spider)
- **Duplikat `(db_id, query)` dalam seluruh dataset**: **4413** pasangan (beberapa pertanyaan berbeda memetakan ke gold SQL yang sama, karakteristik normal Spider)

## 6. Audit Eksekusi Gold SQL & Audit Terjemahan (IDSpider vs Spider Asli)

### Hasil Eksekusi Mentah (Sebelum Perbaikan)
- **Train**: `{'ok_empty': 1628, 'ok_nonempty': 7028, 'error': 3}`
- **Dev (Test)**: `{'ok_nonempty': 985, 'ok_empty': 49}`

### Audit Terjemahan (Eksekusi IDSpider Gold vs Spider Asli pada SQLite Sama)
- Baris dengan string SQL berbeda antara IDSpider & Spider asli: **37**
- Baris dengan hasil eksekusi berbeda (`translation_audit_match == False`): **29**
- Baris terdeteksi korup literal akibat lokalisasi/terjemahan: **29**
- Baris train berhasil diperbaiki (`repaired`): **29**
- Baris train dikarantina (`quarantined`): **3**

**Temuan Mismatch & Perbaikan (maks. 10 contoh):**
- `train_04663` (`sakila_1`): raw=`ok_nonempty` vs spider_en=`ok_nonempty`, repair=`restored_corrupted_literal_from_spider_en`
  - IDSpider SQL: `SELECT first_name FROM customer WHERE customer_id NOT IN( SELECT customer_id FROM rental WHERE rental_date  >  '23-08-2005 02:06:01' )`
  - Spider EN SQL: `SELECT first_name FROM customer WHERE customer_id NOT IN( SELECT customer_id FROM rental WHERE rental_date  >  '2005-08-23 02:06:01' )`
- `train_04664` (`sakila_1`): raw=`ok_nonempty` vs spider_en=`ok_nonempty`, repair=`restored_corrupted_literal_from_spider_en`
  - IDSpider SQL: `SELECT first_name FROM customer WHERE customer_id NOT IN( SELECT customer_id FROM rental WHERE rental_date  >  '23-08-2005 02:06:01' )`
  - Spider EN SQL: `SELECT first_name FROM customer WHERE customer_id NOT IN( SELECT customer_id FROM rental WHERE rental_date  >  '2005-08-23 02:06:01' )`
- `train_05098` (`hr_1`): raw=`ok_nonempty` vs spider_en=`ok_nonempty`, repair=`restored_corrupted_literal_from_spider_en`
  - IDSpider SQL: `SELECT * FROM employees WHERE hire_date  >  '07-09-1987'`
  - Spider EN SQL: `SELECT * FROM employees WHERE hire_date  >  '1987-09-07'`
- `train_05099` (`hr_1`): raw=`ok_nonempty` vs spider_en=`ok_nonempty`, repair=`restored_corrupted_literal_from_spider_en`
  - IDSpider SQL: `SELECT * FROM employees WHERE hire_date  >  '07-09-1987'`
  - Spider EN SQL: `SELECT * FROM employees WHERE hire_date  >  '1987-09-07'`
- `train_05979` (`tracking_grants_for_research`): raw=`ok_nonempty` vs spider_en=`ok_nonempty`, repair=`restored_corrupted_literal_from_spider_en`
  - IDSpider SQL: `SELECT T1.grant_amount FROM Grants AS T1 JOIN Documents AS T2 ON T1.grant_id  =  T2.grant_id WHERE T2.sent_date  <  '26-08-1986 20:49:27' INTERSECT SELECT grant_amount FROM grants WHERE grant_end_date  >  '16-03-1989 18:27:16'`
  - Spider EN SQL: `SELECT T1.grant_amount FROM Grants AS T1 JOIN Documents AS T2 ON T1.grant_id  =  T2.grant_id WHERE T2.sent_date  <  '1986-08-26 20:49:27' INTERSECT SELECT grant_amount FROM grants WHERE grant_end_date  >  '1989-03-16 18:27:16'`
- `train_05980` (`tracking_grants_for_research`): raw=`ok_nonempty` vs spider_en=`ok_nonempty`, repair=`restored_corrupted_literal_from_spider_en`
  - IDSpider SQL: `SELECT T1.grant_amount FROM Grants AS T1 JOIN Documents AS T2 ON T1.grant_id  =  T2.grant_id WHERE T2.sent_date  <  '26-08-1986 20:49:27' INTERSECT SELECT grant_amount FROM grants WHERE grant_end_date  >  '16-03-1989 18:27:16'`
  - Spider EN SQL: `SELECT T1.grant_amount FROM Grants AS T1 JOIN Documents AS T2 ON T1.grant_id  =  T2.grant_id WHERE T2.sent_date  <  '1986-08-26 20:49:27' INTERSECT SELECT grant_amount FROM grants WHERE grant_end_date  >  '1989-03-16 18:27:16'`
- `train_06035` (`tracking_grants_for_research`): raw=`ok_nonempty` vs spider_en=`ok_nonempty`, repair=`restored_corrupted_literal_from_spider_en`
  - IDSpider SQL: `SELECT count(*) FROM Project_Staff WHERE role_code  =  'leader' OR date_from  <  '24-04-1989 23:51:54'`
  - Spider EN SQL: `SELECT count(*) FROM Project_Staff WHERE role_code  =  'leader' OR date_from  <  '1989-04-24 23:51:54'`
- `train_06036` (`tracking_grants_for_research`): raw=`ok_nonempty` vs spider_en=`ok_nonempty`, repair=`restored_corrupted_literal_from_spider_en`
  - IDSpider SQL: `SELECT count(*) FROM Project_Staff WHERE role_code  =  'leader' OR date_from  <  '24-04-1989 23:51:54'`
  - Spider EN SQL: `SELECT count(*) FROM Project_Staff WHERE role_code  =  'leader' OR date_from  <  '1989-04-24 23:51:54'`
- `train_06051` (`tracking_grants_for_research`): raw=`ok_empty` vs spider_en=`ok_nonempty`, repair=`restored_corrupted_literal_from_spider_en`
  - IDSpider SQL: `SELECT role_code FROM Project_Staff WHERE date_from  >  '19-04-2003 15:06:20' AND date_to  <  '15-03-2016 00:33:18'`
  - Spider EN SQL: `SELECT role_code FROM Project_Staff WHERE date_from  >  '2003-04-19 15:06:20' AND date_to  <  '2016-03-15 00:33:18'`
- `train_06052` (`tracking_grants_for_research`): raw=`ok_empty` vs spider_en=`ok_nonempty`, repair=`restored_corrupted_literal_from_spider_en`
  - IDSpider SQL: `SELECT role_code FROM Project_Staff WHERE date_from  >  '19-04-2003 15:06:20' AND date_to  <  '15-03-2016 00:33:18'`
  - Spider EN SQL: `SELECT role_code FROM Project_Staff WHERE date_from  >  '2003-04-19 15:06:20' AND date_to  <  '2016-03-15 00:33:18'`

**Baris Dikarantina (maks. 10 contoh):**
- `train_04812` (`assets_maintenance`): `no such table: Ref_Company_Types` — SQL: `SELECT T1.company_name FROM Third_Party_Companies AS T1 JOIN Maintenance_Contracts AS T2 ON T1.company_id  =  T2.maintenance_contract_company_id JOIN Ref_Company_Types AS T3 ON T1.company_type_code  =  T3.company_type_code ORDER BY T2.contract_end_date DESC LIMIT 1`
- `train_06172` (`document_management`): `ORDER BY clause should come after INTERSECT not before` — SQL: `SELECT document_name FROM documents GROUP BY document_type_code ORDER BY count(*) DESC LIMIT 3 INTERSECT SELECT document_name FROM documents GROUP BY document_structure_code ORDER BY count(*) DESC LIMIT 3`
- `train_06173` (`document_management`): `ORDER BY clause should come after INTERSECT not before` — SQL: `SELECT document_name FROM documents GROUP BY document_type_code ORDER BY count(*) DESC LIMIT 3 INTERSECT SELECT document_name FROM documents GROUP BY document_structure_code ORDER BY count(*) DESC LIMIT 3`

## 7. Audit Manual 100 Sampel Acak Mutu Bahasa Indonesia

Audit manual terhadap **100 sampel acak** (`seed=42`, berkas `reports/id_quality_sample_100.json` & `reports/id_quality_audit_100.json`):

| Kategori Mutu Bahasa Indonesia | Jumlah | Persentase |
| --- | ---: | ---: |
| `good_natural` | 75 | 75.0% |
| `mistranslation_semantic` | 11 | 11.0% |
| `entity_literal_translated` | 6 | 6.0% |
| `awkward_calque_or_minor` | 8 | 8.0% |

**Ringkasan temuan:** Dari 100 sampel acak (87 train, 13 dev), 75% tergolong jelas dan alami, 11% mengalami kesalahan makna/terjemahan mesin (mis. 'bats'->'kelelawar', 'papers'->'koran'), 6% menerjemahkan literal nilai DB ke Bahasa Indonesia (mis. 'Australian Open'->'Australia Terbuka', 'on-hold'->'ditahan') sementara isi SQLite tetap Bahasa Inggris, dan 8% memiliki calque kaku atau inkonsistensi bawaan Spider. Temuan ini menegaskan pentingnya menyertakan 3 contoh nilai kolom asli SQLite pada prompt DDL di Fase 2 agar model mampu menjembatani nilai Bahasa Indonesia ke literal SQL Bahasa Inggris.

**Contoh temuan representatif:**
- **`train_01291`** (`academic`, kategori `mistranslation_semantic`): "kembalikan saya kata kunci di koran "Universitas Michigan"." *(EN: "return me the keywords in the papers of " University of Michigan " .")* — 'papers' diterjemahkan menjadi 'koran' alih-alih 'makalah', plus entitas 'University of Michigan' ikut diterjemahkan.
- **`train_01307`** (`academic`, kategori `awkward_calque_or_minor`): "kembalikan saya makalah di konferensi VLDB dengan lebih dari 200 kutipan." *(EN: "return me the paper in VLDB conference with more than 200 citations .")* — Terjemahan kaku/calque 'kembalikan saya makalah...' dari 'return me'.
- **`train_02045`** (`flight_1`, kategori `mistranslation_semantic`): "Berapa jumlah semua penerbangan yang datang dari Los Angeles?" *(EN: "What are the numbers of all flights coming from Los Angeles?")* — 'numbers of all flights' (nomor penerbangan flno) diterjemahkan 'jumlah semua penerbangan' (seperti COUNT).
- **`train_05313`** (`baseball_1`, kategori `mistranslation_semantic`): "Hitung jumlah pemain yang lahir di AS dan memiliki informasi kelelawar 'R'." *(EN: "Count the number of players who were born in USA and have bats information 'R'.")* — 'bats' (baseball) diterjemahkan keliru menjadi 'kelelawar'.
- **`train_05977`** (`club_1`, kategori `entity_literal_translated`): "Ambil usia rata-rata anggota klub "Klub Tenis"." *(EN: "Retrieve the average age of members of the club "Tennis Club".")* — Nilai kolom 'Tennis Club' ikut diterjemahkan menjadi 'Klub Tenis'.
- **`train_06216`** (`company_office`, kategori `mistranslation_semantic`): "Sebutkan nama-nama bangunan berdasarkan urutan tinggi bangunan." *(EN: "List the names of buildings in descending order of building height.")* — Arah pengurutan 'descending' (menurun) hilang pada terjemahan Indonesia.
- **`train_06227`** (`company_office`, kategori `entity_literal_translated`): "Temukan nama-nama bangunan dalam status "ditahan", dan urutkan berdasarkan tingkat bangunan." *(EN: "Find the names of the buildings in "on-hold" status, and sort them in ascending order of building stories.")* — Nilai status 'on-hold' diterjemahkan menjadi 'ditahan' sementara isi kolom Status di DB adalah 'on-hold'.
- **`dev_00276`** (`employee_hire_evaluation`, kategori `mistranslation_semantic`): "Produk nomor toko manakah yang di atas rata-rata? Beri aku nama tokonya." *(EN: "Which shops' number products is above the average? Give me the shop names.")* — Susunan kalimat terbalik ('Produk nomor toko manakah...') dari 'Which shops' number products'.
- **`dev_00466`** (`wta_1`, kategori `entity_literal_translated`): "Siapa nama pemenang dengan poin peringkat terbanyak yang mengikuti turnamen Australia Terbuka?" *(EN: "What is the name of the winner with the most rank points who participated in the Australian Open tournament?")* — Nama turnamen 'Australian Open' diterjemahkan 'Australia Terbuka' sementara DB menyimpan 'Australian Open'.
