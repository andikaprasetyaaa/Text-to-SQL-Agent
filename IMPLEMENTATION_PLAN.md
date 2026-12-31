# IMPLEMENTATION_PLAN.md — Text-to-SQL Agent Bahasa Indonesia (GRPO)

Dokumen rencana implementasi per fase berdasarkan [PRD.md](./PRD.md).  
Status: **Disetujui pengguna — masuk eksekusi Fase 0 (Keputusan terkunci: Tracking = MLflow, Final Run = 100% `train + val` penuh, Target GPU = Colab Pro `A100` dengan fallback `L4`).**

---

## 1. Hasil Audit Lingkungan Awal (Fakta Terverifikasi)

Pemeriksaan read-only pada workstation saat ini menunjukkan:

| Komponen | Hasil Observasi Aktual | Implikasi untuk Fase 0 |
| --- | --- | --- |
| Workspace root | `d:\Try New Automated` (kosong sebelum `PRD.md` & dokumen ini dibuat; belum `git init`) | Inisialisasi repo Git langsung di root workspace ini. Perhatikan bahwa path mengandung spasi (`Try New Automated` -> `/mnt/d/Try New Automated`), sehingga seluruh `Makefile` dan script wajib menggunakan path relatif & quoting ketat. |
| OS Host | Windows + Git `2.43.0.windows.1`, Python `3.9.13`, `uv`/`make`/`rclone` belum terpasang di Windows | `google-colab-cli` hanya mendukung Linux/macOS; eksekusi pipeline `make` dan `colab` dijalankan di WSL2. |
| WSL2 | Distro `Debian` tersedia (WSL2, kernel `6.18.33.2-microsoft-standard-WSL2`), user `andikaprasetya` memiliki akses `sudo` dan `/usr/bin/apt-get`, namun `python3`, `uv`, `make`, `git`, `curl`, `rclone`, dan `colab` belum terpasang di dalam WSL Debian | Fase 0 akan memasang tooling dasar di WSL Debian (`make`, `git`, `curl`, `ca-certificates`, `uv`, Python modern via `uv`, `google-colab-cli` via `uv tool install google-colab-cli`, dan `rclone` sebagai fallback Drive). |

---

## 2. Prinsip Arsitektur & Kontrak Teknis Lintas Fase

Sebelum merinci tiap fase, kontrak inti berikut akan ditegakkan di seluruh repo:

1. **Struktur Direktori & Batas Dependensi (PRD §9.2)**:
   - Layout mengikuti persis PRD §9.2 (`configs/`, `src/t2s/{data,schema,sql,rewards,training,evaluation,registry,agent,api}`, `scripts/colab/`, `notebooks/`, `tests/{unit,integration}`, `reports/`, `data/` gitignored).
   - Arah dependensi dijaga oleh automated architecture test:
     - `api -> agent -> schema, sql`
     - `sql` **tidak boleh** mengimpor `training` (maupun `torch`, `unsloth`, `trl`, `peft`, `vllm`).
     - `rewards.execution_reward` dan `evaluation.metrics` **wajib** memakai fungsi pembanding hasil yang sama (`t2s.sql.compare.compare_execution_results`).
2. **Pemisahan Dependensi Lokal (CPU) vs Colab (GPU)**:
   - `pyproject.toml` dikelola `uv` dengan `uv.lock` terkunci (versi paket aktual di-resolve saat Fase 0, tidak dikarang di dokumen ini).
   - Dependensi inti + `dev` (`pydantic`, `pydantic-settings`, `pyyaml`, `pyarrow`, `sqlglot`, `fastapi`, `uvicorn`, `typer`, `matplotlib`, `mlflow`, `numpy`, `scipy`, `ruff`, `mypy`, `pytest`, dll.) berjalan ringan di CPU/CI lokal.
   - Dependensi GPU (`[project.optional-dependencies] train`: `unsloth`, `unsloth_zoo`, `trl`, `transformers`, `peft`, `accelerate`, `datasets`, `bitsandbytes`, `vllm`) dipasang dan dicatat versinya di runtime Colab GPU saat `scripts/colab/bootstrap.py` dijalankan (memastikan kecocokan CUDA/PyTorch runtime Colab).
3. **Konfigurasi & Reproducibility (PRD §10)**:
   - Semua konfigurasi disimpan di `configs/{data,sft,grpo,eval}.yaml` dan divalidasi oleh model Pydantic (`src/t2s/config.py`). Tidak ada magic number atau path hardcode.
   - Setiap run mencatat `run_id`, `seed`, `dataset_version`, `git_commit`, dan resolved config YAML + tracking eksperimen (usulan default: **MLflow** dengan file store lokal/Drive agar tidak perlu akun pihak ketiga, dengan opsi hook W&B di config — mohon konfirmasi preferensi Anda).
4. **Aturan Akuntansi 100% Data (PRD §2)**:
   - Setiap baris mentah memperoleh tepat satu status final yang saling lepas (`mutually exclusive`):
     - `sft+grpo`: baris train valid yang gold SQL-nya sukses dieksekusi dan menghasilkan **>= 1 baris**.
     - `sft_only`: baris train valid yang gold SQL-nya sukses dieksekusi tetapi menghasilkan **0 baris** (kosong).
     - `repaired`: baris train yang gold SQL mentahnya gagal/rusak (mis. literal terjemahan rusak atau syntax defect) dan berhasil diperbaiki secara deterministik & terdokumentasi. Kolom pendamping `training_eligibility` menandai apakah hasil eksekusi setelah perbaikan non-kosong (`sft+grpo`) atau kosong (`sft_only`) — tanpa menghitung ganda baris di tabel status.
     - `quarantined`: baris train yang tetap gagal dieksekusi setelah percobaan perbaikan, wajib memiliki `quarantine_reason`.
     - `eval`: seluruh baris dari split `dev` resmi Spider/IDSpider (tidak pernah masuk training; dipakai sebagai `test` set final).
   - Invarian wajib: `count(sft+grpo) + count(sft_only) + count(repaired) + count(quarantined) + count(eval) == raw_row_count`.
5. **Resolusi Split `val` vs Final `train + val` (PRD §2, §5, §11)**:
   - Untuk menjaga agar `val` tetap bersih di Fase 6 (`EX val > zero-shot`) **dan** Fase 7 (`reward naik tanpa EX val turun`) **sekaligus** memenuhi PRD §2 (*"Setelah konfigurasi dibekukan, run final memakai train + val"*):
     1. **Fase 6 (SFT Validation + Gate)**: latih SFT di `train` (90% `db_id`), pantau `EX val`, pilih jumlah epoch/step optimal, dan pastikan `EX val (SFT) > EX val (zero-shot)`.
     2. **Fase 7 (GRPO Validation + Gate)**: lanjutkan GRPO dari adapter SFT terbaik di `train` (baris GRPO-eligible), pantau reward & `EX val` (early stop jika `EX val` turun 3 evaluasi berturut-turut), dan kunci hyperparameter + jumlah step optimal.
     3. **Final Frozen Refit (100% `train + val`) sebelum Evaluasi `test` di Fase 8**: setelah seluruh konfigurasi & step budget SFT + GRPO dibekukan, jalankan refit SFT -> GRPO pada **100% data `train + val` valid** (dengan estimasi compute unit & persetujuan manusia), lalu evaluasi `base`, `SFT final`, dan `SFT+GRPO final` **tepat satu kali** pada official `test` (`dev`).
   - *(Jika Anda ingin opsi hemat compute unit tanpa refit ulang terpisah, mohon beri tahu sebelum menyetujui rencana ini; default rencana mengikuti PRD §2 secara penuh.)*
6. **Keamanan Rahasia & Protokol Colab CLI (PRD §6)**:
   - `HF_TOKEN` (dan kredensial lain) tidak pernah disimpan di kode, commit, log, maupun `dist/project.tar.gz` (`.env*` di-gitignore dan dikecualikan dari `make package`).
   - Semua flag `colab <subcommand> --help` diverifikasi langsung di Fase 0 sebelum pembungkus `Makefile` ditulis.
   - Setiap target pelatihan di `Makefile` dilengkapi `trap` / error handling: pastikan checkpoint sudah ter-flush ke Drive lalu jalankan `colab stop` otomatis jika job gagal agar compute unit tidak terbuang.

---

## 3. Rencana Implementasi Per Fase

Setiap fase dikerjakan **satu fase per siklus**. Di akhir tiap fase, agent menjalankan suite test terkait, menyajikan bukti output aktual, dan **berhenti di quality gate** menunggu persetujuan manusia.

---

### Fase 0 — Setup (Repo, Lint, CI, Koneksi Colab)

**Tujuan**: Menyiapkan fondasi proyek reproducible, tooling WSL2 + `uv`, kerangka package `t2s`, CI, dan verifikasi koneksi Colab GPU.

**Langkah & Deliverables**:
1. **Tooling WSL2 Debian**:
   - Instal dependensi sistem minimal (`git`, `make`, `curl`, `ca-certificates`, `rclone`, `tar`), pasang `uv`, instal Python stabil via `uv python install`, dan pasang `google-colab-cli` via `uv tool install google-colab-cli`.
   - Verifikasi seluruh perintah dan flag resmi dengan menjalankan `colab --help` serta `colab <new|auth|drivemount|upload|download|exec|log|stop> --help`; dokumentasikan flag & perilaku `--timeout` aktual (bukan asumsi) di `docs/colab_cli_notes.md` atau `README.md`.
2. **Inisialisasi Repo & Struktur**:
   - `git init`, `.gitignore` (mengecualikan `data/`, `dist/`, `.venv/`, `.env*`, `*.sqlite`, `mlruns/`, `__pycache__/`, dll.).
   - Buat kerangka `pyproject.toml`, `uv.lock`, struktur package `src/t2s/` (stub/config loader Pydantic), `configs/{data,sft,grpo,eval}.yaml`, `tests/unit/` (termasuk test kontrak konfigurasi & arah dependensi modul), dan `Makefile` (target: `setup`, `lint`, `typecheck`, `test`, `package`, `colab-*`).
   - Konfigurasi `ruff` (lint + format), `mypy` (strict typing), dan `pytest`.
3. **CI**:
   - Tambahkan `.github/workflows/ci.yml` yang menjalankan `ruff check`, `ruff format --check`, `mypy`, dan `pytest` pada push/PR.
4. **Koneksi & Smoke Check Colab**:
   - *[Aksi Manusia]*: Autentikasi Google (`colab auth` / OAuth login sesuai output `--help`) dan persetujuan `colab drivemount` saat sesi uji dibuat.
   - Uji `colab new -s t2s-check --gpu <GPU_TERSEDIA>`, `make package` -> `dist/project.tar.gz` (verifikasi tidak ada secret/data ikut terkemas), `colab upload`, `colab exec` singkat yang mencetak `nvidia-smi` + versi Python/CUDA + status mount Drive, `colab log`, lalu `colab stop`.
5. **Commit**: Conventional Commits untuk setup awal.

**Verifikasi & Quality Gate Fase 0**:
- `make lint`, `make typecheck`, dan `make test` hijau 100%.
- Bukti output `colab <cmd> --help` dan bukti output `nvidia-smi` dari Colab GPU tersimpan/ditampilkan.
- `colab stop` terkonfirmasi menutup sesi uji.

---

### Fase 1 — Data (Ingest, Validasi, EDA & Audit Terjemahan)

**Tujuan**: Mengunduh dataset secara otomatis & terverifikasi, memvalidasi integritas schema + SQLite DB, melakukan audit eksekusi & terjemahan, serta menghasilkan laporan EDA lengkap.

**Langkah & Deliverables**:
1. **Automated Ingestion (`src/t2s/data/ingest.py`)**:
   - Unduh **IDSpider** secara otomatis dari Harvard Dataverse API (`doi:10.7910/DVN/C5AO0A`: query metadata JSON -> ambil file list, lisensi aktual, versi dataset -> download seluruh file).
   - Unduh **Spider asli** (file SQLite `database/<db_id>/<db_id>.sqlite` + `tables.json` + `train_spider.json`/`train_others.json`/`dev.json` untuk pembanding audit terjemahan) dari sumber resmi/mirror terverifikasi; catat URL sumber, lisensi aktual, timestamp, ukuran file, dan **SHA-256 checksum** semua file mentah di `data/manifest.json`.
   - Tidak mengarang nama file/jumlah baris — baca langsung dari hasil unduhan.
2. **Validasi Schema & DB (`src/t2s/data/validate.py`)**:
   - Validasi setiap baris dengan Pydantic (`question: str`, `query: str`, `db_id: str`, plus `source_split`, `raw_index`).
   - Pastikan 100% `db_id` di IDSpider memiliki file `.sqlite` valid yang bisa dibuka read-only.
   - Jalankan audit eksekusi gold SQL (memakai helper SQLite read-only sementara atau langsung modul `sql.executor` dasar yang aman, dengan timeout 5 detik) untuk mengklasifikasikan: sukses non-kosong, sukses hasil kosong, error, atau timeout.
3. **Audit Terjemahan & Perbaikan/Karantina**:
   - Pasangkan baris IDSpider dengan baris Spider asli pada `db_id` dan indeks/struktur yang sesuai; jalankan gold IDSpider vs gold Spider asli di SQLite DB yang sama.
   - Identifikasi semua kasus di mana hasil eksekusi berbeda — periksa khusus apakah literal string (mis. `'French'`, nama negara/kota/status) ikut diterjemahkan sehingga merusak query.
   - Rancang pipeline perbaikan deterministik & auditable (mis. pemulihan literal dari Spider asli jika struktur query identik kecuali literal yang salah diterjemahkan, atau perbaikan minor yang terdokumentasi di `repair_log.jsonl`). Baris yang tetap error setelah upaya perbaikan -> `quarantined` dengan alasan eksplisit.
   - Hasilkan tabel rekonsiliasi status (`sft+grpo`, `sft_only`, `repaired`, `quarantined`, `eval`) dan assert bahwa totalnya == 100% baris mentah.
4. **EDA & Audit Manual 100 Sampel (`notebooks/01_eda.ipynb`, `src/t2s/data/eda.py`, `reports/eda.md`, `reports/figures/`)**:
   - Statistik & grafik: jumlah baris per split & per `db_id`, distribusi tingkat kesulitan Spider (`easy`, `medium`, `hard`, `extra`), distribusi panjang token (pertanyaan, schema DDL estimasi, SQL).
   - Cek duplikat (eksak & near-duplicate) serta potensi kebocoran antar split (`train` vs `dev`/`test`).
   - Rincian gold SQL error, timeout, hasil kosong, dan temuan audit terjemahan.
   - Sampel acak **100 baris** dengan seed tetap (`reports/id_quality_sample_100.csv` / `.md`), diperiksa manual untuk mutu Bahasa Indonesia (kealamian, kejelasan istilah domain, salah terjemah, typo) dan dirangkum temuannya di `reports/eda.md`.
5. **Unit & Integration Tests**:
   - Test validasi Pydantic, deteksi `db_id` hilang, rekonsiliasi akuntansi 100% baris, dan checksum manifest.

**Verifikasi & Quality Gate Fase 1**:
- `data/manifest.json` lengkap dengan SHA-256 dan lisensi aktual dari file terunduh.
- Assertion akuntansi 100% baris lulus (`sum(statuses) == raw_rows`), tidak ada baris hilang diam-diam.
- Audit terjemahan (IDSpider vs Spider asli) & pemeriksaan manual 100 sampel Bahasa Indonesia selesai terdokumentasi di `reports/eda.md` beserta grafik.
- `make lint && make typecheck && make test` hijau.

---

### Fase 2 — Preprocess (Schema DDL, Prompt Template, Split, Parquet Berversi)

**Tujuan**: Membangun serialisasi schema DDL + 3 contoh nilai, satu prompt template tunggal untuk seluruh lifecycle, split berbasis `db_id` tanpa kebocoran, dan dataset Parquet berversi.

**Langkah & Deliverables**:
1. **Normalisasi Teks Aman (`src/t2s/data/preprocess.py`)**:
   - Normalisasi Unicode/spasi/tanda baca pada pertanyaan Bahasa Indonesia **tanpa menyentuh literal SQL** sedikit pun.
2. **Schema Serializer & Retriever (`src/t2s/schema/serializer.py`, `src/t2s/schema/retriever.py`)**:
   - Serialisasi schema SQLite ke format DDL (`CREATE TABLE ...`), mencakup tipe kolom, `PRIMARY KEY`, `FOREIGN KEY`, serta hingga **3 contoh nilai unik non-null per kolom** (dibaca read-only dari SQLite).
   - Mekanisme fallback saat panjang prompt + target melampaui `max_seq_length`:
     1. Tahap 1: pangkas contoh nilai per kolom (3 -> 1 -> 0).
     2. Tahap 2: pangkas kolom/tabel yang tidak relevan (melalui `schema.retriever` berbasis lexical/BM25/FK closure dengan selalu mempertahankan kolom/tabel yang dipakai gold SQL saat preprocessing training agar target tetap groundable, atau ranking relevansi murni saat inference).
     3. **Invarian keras**: **jangan pernah** memotong SQL target. Catat metadata pemangkasan di kolom Parquet.
3. **Unified Prompt Template (`src/t2s/agent/prompts.py`)**:
   - Satu definisi template tunggal (system + user prompt + parser output) yang dipakai identik untuk SFT, GRPO, evaluasi, dan inference.
   - Format output model terkunci:
     ```text
     <think>
     ...
     </think>
     ```sql
     SELECT ...
     ```
     ```
   - Target SFT menggunakan blok think kosong (`<think>\n</think>\n```sql\n<gold_sql>\n````) tanpa reasoning sintetis (sesuai PRD §3.3).
   - Fungsi ekstraksi SQL yang ketat (`extract_think_and_sql`): memvalidasi kehadiran tepat satu pasangan tag `<think>...</think>` diikuti tepat satu blok SQL (jika format rusak -> ditandai invalid format agar mendapat reward `0.0` di GRPO).
4. **Split Berbasis `db_id` (`src/t2s/data/split.py`)**:
   - Split ~10% data train ke `val` menggunakan grouped splitting berdasarkan `db_id` (stratified/balanced pada ukuran DB & distribusi kesulitan jika memungkinkan) dengan seed dari `configs/data.yaml`.
   - `test` tetap 100% dari split `dev` resmi.
   - Verifikasi tegas: `set(train.db_id) ∩ set(val.db_id) == ∅`, `set(train.db_id) ∩ set(test.db_id) == ∅`, `set(val.db_id) ∩ set(test.db_id) == ∅`.
5. **Parquet Berversi**:
   - Simpan `data/processed/<dataset_version>/{train,val,train_val_full,test}.parquet` (serta subset/filter flag `is_grpo_eligible`, `status`, `was_repaired`) dan perbarui `data/processed/<dataset_version>/metadata.json` dengan checksum, jumlah baris per status, seed, dan git commit.
6. **Tests (Wajib PRD §10)**:
   - Unit test untuk `split` (nol kebocoran `db_id`, rasio ~10%, determinisme seed), `serializer` (PK, FK, 3 sample values, truncation hierarchy tidak pernah memotong SQL target), `prompts` (format SFT think-kosong, round-trip parsing, penolakan format cacat).

**Verifikasi & Quality Gate Fase 2**:
- Nol kebocoran `db_id` antara `train`, `val`, dan `test` terverifikasi oleh test otomatis.
- 100% baris valid tercakup, nol SQL target terpotong, Parquet berversi + metadata checksum terbentuk.
- `make lint && make typecheck && make test` hijau.

---

### Fase 3 — SQL Engine (Guard, Sandbox Executor, Result Comparator, Execution Reward)

**Tujuan**: Membangun mesin eksekusi SQL yang aman, terisolasi, deterministik, serta fungsi pembanding hasil & reward eksekusi yang dipakai bersama oleh GRPO dan evaluasi.

**Langkah & Deliverables**:
1. **SQL Guard (`src/t2s/sql/guard.py`)**:
   - Parsing AST (mis. dengan `sqlglot`, dialect `sqlite`) + pemeriksaan token/statement:
     - Wajib tepat **satu** statement.
     - Root statement hanya boleh `SELECT` atau `WITH` (CTE yang berakhir pada `SELECT`).
     - Tolak mutlak: `PRAGMA`, `ATTACH`, `DETACH`, `VACUUM`, `REINDEX`, `LOAD_EXTENSION`, serta semua DDL/DML/TCL (`INSERT`, `UPDATE`, `DELETE`, `REPLACE`, `CREATE`, `ALTER`, `DROP`, `BEGIN`, `COMMIT`, `ROLLBACK`, `SAVEPOINT`).
   - Kembalikan hasil terstruktur (`GuardResult(allowed: bool, reason: str | None, normalized_sql: str | None)`).
2. **Sandboxed SQLite Executor (`src/t2s/sql/executor.py`)**:
   - Buka koneksi SQLite read-only (`file:<abs_path>?mode=ro`, `uri=True`, `check_same_thread=False` jika relevan dalam worker), plus verifikasi file DB tidak bisa dimodifikasi.
   - Terapkan timeout **5 detik** menggunakan SQLite `conn.set_progress_handler(...)` (berbasis wall-clock deadline) dan batas jumlah baris (`max_rows` dari `configs/eval.yaml`).
   - Eksekusi paralel terisolasi melalui process pool (`multiprocessing` / worker pool dengan hard timeout cadangan dan isolasi memory/state) agar query berat atau crash C-level tidak merusak proses training GRPO.
3. **Result Comparator (`src/t2s/sql/compare.py`)**:
   - Satu fungsi kanonik `compare_execution_results(pred_result, gold_result, gold_sql, float_tol=1e-6)`:
     - Cek apakah `gold_sql` memakai top-level `ORDER BY` (menggunakan AST `sqlglot`, bukan regex naif agar `ORDER BY` di dalam subquery/window function tidak salah tafsir).
     - Jika ada top-level `ORDER BY`: bandingkan sebagai urutan (sequence) baris. Jika tidak: bandingkan sebagai multiset (bag) baris.
     - Normalisasi nilai: toleransi float `1e-6` (kuantisasi / matching toleran untuk multiset & sequence), penanganan `NULL` (`None`) secara eksplisit dan dibedakan dari string kosong `""` atau `0`, penanganan tipe numerik `int`/`float` (mis. `1` vs `1.0`).
   - Cache hasil eksekusi gold (`GoldExecutionCache`) ke disk/memori (keyed by `(db_id, gold_sql)`) agar GRPO tidak mengeksekusi ulang gold SQL ribuan kali.
4. **Execution Reward (`src/t2s/rewards/execution_reward.py`)**:
   - Menerima completion model -> ekstrak `<think>...</think>` + blok SQL via `t2s.agent.prompts` -> cek `guard` -> eksekusi via `executor` -> bandingkan via `compare` (dengan cache gold):
     - Eksekusi cocok dengan gold -> `1.0`
     - SQL lolos guard & sukses dieksekusi, hasil salah -> `0.1`
     - Format salah, ditolak guard, error eksekusi, atau timeout -> `0.0`
   - Tidak ada reward tambahan (panjang, n-gram, LLM judge) di v1.
   - Adapter interface langsung untuk `TRL GRPOTrainer` (`reward_funcs`).
5. **Tests (Wajib PRD §10 & Quality Gate Fase 3)**:
   - Unit test menyeluruh untuk `guard` (multi-statement, injection, CTE legal vs CTE-DELETE, PRAGMA, ATTACH, komentar SQL, DDL/DML), `executor` (read-only enforcement, timeout 5 detik dengan recursive CTE berat, batas baris, paralelisme), `compare` (multiset vs ORDER BY, subquery ORDER BY, float `1e-6`, `NULL` eksplisit, duplikat baris), dan `reward` (1.0 / 0.1 / 0.0).
   - **Integration verification test**: jalankan `reward(gold_sql, gold_sql)` pada **100% baris berstatus GRPO-eligible** -> wajib menghasilkan `1.0` untuk setiap baris (nol kegagalan!).
   - Architecture test: pastikan `t2s.sql` tidak mengimpor modul training/ML berat.

**Verifikasi & Quality Gate Fase 3**:
- **Gold vs gold bernilai `1.0` untuk 100% baris GRPO** (dengan bukti log angka total baris diuji & persentase `1.0` = 100.0%).
- Seluruh test `guard`, `executor`, `compare`, `reward` hijau.
- `make lint && make typecheck && make test` hijau.

---

### Fase 4 — Smoke Test End-to-End (SFT, GRPO, Resume, Upload Drive & Reload Mini)

**Tujuan**: Membuktikan seluruh alur Colab CLI -> SFT -> GRPO -> checkpoint/resume -> auto-upload atomic ke Google Drive -> verifikasi reload berjalan mulus dengan model ringan `Qwen3.5-2B` pada subset mini sebelum menghabiskan compute unit untuk bake-off dan training penuh.

**Langkah & Deliverables**:
1. **Modul Training & Callbacks (`src/t2s/training/{sft,grpo,callbacks}.py`)**:
   - `sft.py`: Unsloth (`FastLanguageModel`) + TRL `SFTTrainer`, LoRA/QLoRA dari `configs/sft.yaml`, simpan checkpoint berkala ke Drive tiap `N` step, dukungan `--resume` otomatis dari checkpoint terakhir di Drive, pencatatan MLflow (seed, dataset version, git commit, config, VRAM puncak, throughput, EX val).
   - `grpo.py`: muat adapter SFT, jalankan TRL `GRPOTrainer` (mode online) dengan `execution_reward`, pantau & log setiap step/eval: distribusi reward (`0.0`/`0.1`/`1.0`), persentase prompt dengan variansi reward nol (all-same completions -> zero gradient), panjang output rata-rata & p95, dan `EX val`.
   - `callbacks.py`: callback evaluasi `EX val` berkala + early stopping (henti otomatis jika `EX val` turun 3 evaluasi berturut-turut), serta sinkronisasi checkpoint & flush Drive.
2. **Modul Export & Drive Sync (`src/t2s/registry/{export,drive_sync}.py`)**:
   - Struktur Drive target tepat sesuai PRD §7:
     `MyDrive/text2sql-id/{datasets/<versi>, checkpoints/<run_id>, models/<run_id>/{adapter, merged, tokenizer, config.yaml, metrics.json, model_card.md, checksums.sha256}, reports}/`.
   - **Atomic publish**: tulis ke direktori sementara -> hitung & verifikasi `checksums.sha256` -> rename atomic ke direktori final -> flush Drive.
   - **Verifikasi reload**: fungsi yang memuat ulang model/adapter dari path Drive final dan menjalankan inferensi + eksekusi pada 20 sampel (untuk smoke test: minimal 20 sampel val).
   - **Fallback rclone**: skrip/target `Makefile` untuk `colab download` -> `rclone copy` bila mount Drive gagal.
3. **Skrip Colab & Pembungkus `Makefile` (`scripts/colab/{bootstrap,run_sft,run_grpo,run_export}.py`)**:
   - `bootstrap.py`: unpack `/content/project.tar.gz`, instal paket project + `[train]` sesuai CUDA Colab, verifikasi mount Drive & dataset, cetak info GPU & versi library aktual (simpan ke log).
   - `run_sft.py`, `run_grpo.py`, `run_export.py`: baca konfigurasi YAML/env, jalankan training/export, pastikan checkpoint ter-flush saat sukses maupun error.
   - `Makefile`: bungkus alur `make package`, `make colab-smoke`, termasuk pengamanan `colab stop` saat gagal setelah checkpoint tersimpan.
4. **Eksekusi Smoke Test (`Qwen3.5-2B`)**:
   - *[Aksi Manusia]*: Pastikan compute unit cukup, jalankan `colab drivemount -s t2s` jika sesi baru.
   - Upload dataset Parquet + SQLite ke `MyDrive/text2sql-id/datasets/<versi>/`.
   - Jalankan mini SFT (mis. beberapa step), **simulasikan interupsi lalu jalankan `--resume`** dan buktikan step berlanjut dari checkpoint terakhir (bukan dari step 0).
   - Jalankan mini GRPO (beberapa step) dari adapter SFT mini, pastikan reward & metrik tercatat.
   - Jalankan mini export -> atomic publish ke Drive -> verifikasi reload 20 sampel -> simpan log (`colab log -o reports/colab_session_smoke.md`) -> `colab stop`.
   - Ukur throughput (step/menit, sampel/menit) dan VRAM puncak untuk bahan estimasi Fase 5, 6, dan 7.

**Verifikasi & Quality Gate Fase 4**:
- Alur penuh (`package -> upload -> bootstrap -> SFT -> resume -> GRPO -> export -> Drive atomic publish -> reload 20 sampel -> stop`) berjalan sukses tanpa edit manual di Colab.
- Bukti `--resume` melanjutkan dari checkpoint tersimpan (log step & loss/checkpoint path).
- Bukti `checksums.sha256` & reload dari Drive lolos.
- `make lint && make typecheck && make test` hijau.

---

### Fase 5 — Model Bake-off & Pemilihan Model

**Tujuan**: Memilih model terbaik secara objektif & terukur pada split `val`, lalu meminta persetujuan manusia.

**Langkah & Deliverables**:
1. **Audit Hugging Face Live (Pra-Bake-off)**:
   - Cek langsung Hugging Face untuk rilis terbaru dan lisensi aktual kandidat:
     - `Qwen3.5-4B` (cek repo resmi `Qwen/Qwen3.5-4B` / `unsloth/Qwen3.5-4B` & rilis lebih baru jika ada)
     - `Qwen2.5-Coder-7B-Instruct` (`Qwen/Qwen2.5-Coder-7B-Instruct`)
     - `Snowflake/Arctic-Text2SQL-R1-7B`
     - `Qwen3.5-9B` (opsional, hanya jika GPU A100 tersedia & compute unit mencukupi)
   - Catat commit/revision HF, lisensi aktual, ukuran parameter, dan dukungan Unsloth/TRL.
2. **Evaluasi Zero-Shot pada `val`**:
   - Jalankan semua kandidat pada split `val` memakai **satu prompt template identik** (dari Fase 2).
   - Catat: `EX` (utama), `valid-SQL rate`, `exact set match`, `VRAM puncak`, `throughput` (tok/s & query/s), dan `lisensi`.
3. **Short SFT Bake-off**:
   - Latih SFT singkat setiap kandidat pada data `train` yang **identik** dengan **budget token yang identik** (parameter terkunci di `configs/bakeoff.yaml` atau varian `sft.yaml`).
   - Evaluasi ulang setiap adapter pada `val` dan bandingkan kenaikan `EX` serta efisiensi VRAM (krusial untuk memperkirakan kelayakan GRPO `num_generations=8` tanpa OOM).
4. **Laporan Pemilihan Model (`reports/model_selection.md`)**:
   - Tabel perbandingan lengkap (zero-shot vs short-SFT): EX, valid-SQL rate, peak VRAM, throughput, lisensi, proyeksi kebutuhan VRAM untuk GRPO, dan rekomendasi pemenang beserta alasannya.
   - Lampirkan **estimasi durasi & compute unit untuk Fase 6 (SFT penuh) dan Fase 7 (GRPO penuh)** yang dihitung dari pengukuran throughput aktual smoke test + bake-off.

**Verifikasi & Quality Gate Fase 5**:
- `reports/model_selection.md` lengkap dengan seluruh angka terukur (nol angka karangan) dan log Colab tersimpan.
- **Persetujuan eksplisit manusia** terhadap: (a) model pemenang, dan (b) estimasi durasi & compute unit untuk Fase 6 sebelum masuk ke Fase 6.

---

### Fase 6 — SFT Penuh (Tahap A)

**Pra-syarat (PRD §11)**: Agent menampilkan estimasi durasi & compute unit SFT penuh dari hasil smoke test/bake-off dan menerima persetujuan manusia sebelum menyalakan sesi GPU.

**Tujuan**: Melatih adapter SFT terbaik pada data latih penuh dengan early stopping berdasarkan `EX val`.

**Langkah & Deliverables**:
1. **Konfigurasi (`configs/sft.yaml`)**:
   - Gunakan model pemenang Fase 5, Unsloth + TRL, LoRA/QLoRA.
   - Mulai dari baseline PRD §5.1: `r=32`, `lr=2e-4`, `3 epoch`, early stopping berdasarkan `EX val`.
   - Data latih: 100% baris train valid (`sft+grpo`, `sft_only`, dan `repaired` valid).
2. **Eksekusi via `make` & Colab CLI**:
   - Jalankan via `make colab-sft` dengan checkpoint berkala ke `MyDrive/text2sql-id/checkpoints/<run_id>/` dan dukungan `--resume`.
   - Log seluruh metrik ke MLflow & simpan log sesi Colab (`reports/colab_session_sft.md`).
   - Pastikan Drive flush + `colab stop` otomatis selesai / saat gagal.
3. **Evaluasi & Seleksi Checkpoint SFT**:
   - Evaluasi checkpoint SFT terbaik pada `val`; bandingkan langsung dengan skor zero-shot model yang sama dari Fase 5.
   - Catat jumlah step/epoch optimal untuk pembekuan konfigurasi.
   - Siapkan **estimasi durasi & compute unit Fase 7 (GRPO penuh)** berbasis kecepatan aktual model pemenang.

**Verifikasi & Quality Gate Fase 6**:
- **EX `val` adapter SFT terbukti lebih tinggi dari zero-shot** (tampilkan tabel perbandingan + confidence interval bootstrap di `val`).
- Checkpoint adapter SFT terbaik tersimpan aman & terverifikasi checksum di Google Drive.
- **Persetujuan manusia** terhadap hasil Fase 6 + estimasi durasi & compute unit Fase 7 sebelum lanjut ke Fase 7.

---

### Fase 7 — GRPO Penuh (Tahap B)

**Pra-syarat (PRD §11)**: Estimasi durasi & compute unit GRPO penuh sudah disetujui manusia.

**Tujuan**: Melanjutkan pelatihan RL online (GRPO) dari adapter SFT terbaik menggunakan execution-based reward, menaikkan reward tanpa menurunkan `EX val`.

**Langkah & Deliverables**:
1. **Konfigurasi (`configs/grpo.yaml`)**:
   - Mulai dari adapter SFT terbaik Fase 6 menggunakan `GRPOTrainer` (TRL) mode online.
   - Mulai dari baseline PRD §5.2: `num_generations=8`, `lr` dalam rentang `1e-6` sampai `5e-6`, `temperature=1.0`, gradient checkpointing aktif. Jika terjadi OOM -> turunkan `num_generations` atau batch size (dan catat perubahan secara eksplisit di config & log).
   - Data latih: 100% baris train berstatus GRPO-eligible (gold SQL valid & hasil non-kosong; baris `sft_only` dan `quarantined` dikecualikan).
   - Reward: murni `execution_reward` (`1.0` / `0.1` / `0.0`) dengan gold cache.
2. **Pemantauan & Guardrail Selama Run**:
   - Pantau terus: distribusi reward (`0.0`, `0.1`, `1.0`), rasio prompt dengan zero-variance completions (tanpa gradien), panjang output (`<think>` + SQL), dan `EX val`.
   - Early stopping otomatis jika `EX val` turun **3 evaluasi berturut-turut**.
   - Jika GRPO tidak menaikkan skor: lakukan diagnosis (cek variasi reward, kualitas SFT awal, learning rate) dan laporkan temuan apa adanya sesuai PRD §12.
3. **Final Frozen Refit pada 100% `train + val` (PRD §2)**:
   - Setelah konfigurasi & jumlah step optimal SFT + GRPO dibekukan dari validasi Fase 6 & 7, jalankan refit final SFT -> GRPO menggunakan **100% data `train + val` yang valid** (dengan persetujuan estimasi compute unit dari manusia) sehingga model final dilatih pada seluruh data train valid sesuai aturan "gunakan 100% data".
   - *(Setiap checkpoint tetap tersimpan otomatis ke Drive dan dapat di-resume.)*

**Verifikasi & Quality Gate Fase 7**:
- Kurva reward & evaluasi menunjukkan **reward naik tanpa penurunan `EX val`** (dan `EX val (SFT+GRPO) >= EX val (SFT)` / peningkatan terverifikasi; jika terjadi anomali, laporkan jujur beserta diagnosis).
- Log metrik (distribusi reward, % zero-gradient prompts, panjang output, `EX val`) dan adapter GRPO tersimpan aman di Drive.
- `colab stop` terkonfirmasi.

---

### Fase 8 — Evaluasi Final, Error Analysis, Export & Verifikasi Reload Drive

**Tujuan**: Mengevaluasi `base`, `SFT`, dan `SFT+GRPO` secara adil (sekali evaluasi) pada official `test` (`dev`), melakukan error analysis mendalam + uji OOD 50 pertanyaan, mengekspor artefak lengkap ke Google Drive secara atomic, dan membuktikan model bisa di-load ulang.

**Langkah & Deliverables**:
1. **Evaluasi Komparatif pada Test Set (`src/t2s/evaluation/{metrics,report}.py`)**:
   - Evaluasi **sekali** untuk masing-masing: `base` (zero-shot), `SFT`, dan `SFT+GRPO` pada prompt template & official `test` (`dev`) set yang **identik** (tanpa repair loop terlebih dahulu, lalu akan dibandingkan dengan/tanpa repair loop di Fase 9 atau langsung di sini).
   - Metrik lengkap:
     - **EX (Execution Accuracy)** — metrik utama
     - **Exact Set Match**
     - **Valid-SQL Rate**
     - **Latency** (mean, p50, p95)
     - **Tokens per answer** (`<think>` + SQL)
   - Rincian (breakdown):
     - Per tingkat kesulitan (`easy`, `medium`, `hard`, `extra`)
     - Per database (`db_id`)
     - Per jenis operasi SQL (`JOIN`, agregasi `COUNT/SUM/AVG/MIN/MAX`, nested/subquery, `GROUP BY`/`ORDER BY`)
   - **Signifikansi Statistik**: 95% confidence interval via bootstrap (mis. 1.000–10.000 resamples) + paired bootstrap test untuk selisih `SFT - base` dan `GRPO - SFT`; laporkan secara eksplisit jika ada selisih yang tidak signifikan secara statistik.
   - Catat disclaimer tegas bahwa skor **tidak dibandingkan langsung** dengan angka paper Arctic-Text2SQL-R1 (bahasa & dataset berbeda).
2. **Error Analysis (>= 100 Kegagalan)**:
   - Analisis minimal **100 sampel kegagalan** model final (atau seluruh kegagalan jika total kegagalan < 100, sambil mencatat angkanya) dan klasifikasikan ke 6 kategori PRD §8: `schema_linking`, `join`, `literal`, `aggregation`, `syntax`, `defective_translation`.
   - Simpan breakdown & contoh kasus di `reports/evaluation.md` dan `reports/error_analysis.csv`.
3. **Uji Generalisasi OOD (Mitigasi Overfit Spider — PRD §12)**:
   - Buat **1 database SQLite baru** (domain non-Spider, mis. e-commerce/akademik/logistik Bahasa Indonesia) + **50 pertanyaan Bahasa Indonesia buatan sendiri** beserta gold SQL yang terverifikasi (`data/ood_eval/` atau `tests/fixtures/` terdokumentasi).
   - Evaluasi `base`, `SFT`, dan `SFT+GRPO` pada 50 pertanyaan OOD tersebut dan laporkan hasilnya di `reports/evaluation.md`.
4. **Export Model, Model Card & Atomic Upload ke Drive (`scripts/colab/run_export.py`, `src/t2s/registry/`)**:
   - Ekspor ke `MyDrive/text2sql-id/models/<run_id>/` (via temp dir -> verify SHA-256 -> atomic rename):
     - `adapter/` (LoRA adapter)
     - `merged/` (merged weights 16-bit / sesuai kapasitas)
     - `tokenizer/`
     - `config.yaml` (resolved config + seed + dataset version + git commit)
     - `metrics.json`
     - `model_card.md` (ringkasan model, data, lisensi, metrik, batasan, cara pakai)
     - `checksums.sha256`
   - Salin laporan ke `MyDrive/text2sql-id/reports/`.
   - Flush Drive.
5. **Verifikasi Reload Final (Wajib PRD §7)**:
   - Di sesi/proses terpisah (clean state), load ulang model langsung dari path Drive `MyDrive/text2sql-id/models/<run_id>/` dan jalankan inferensi + eksekusi pada **20 sampel** -> verifikasi hasil, validitas SQL, dan konsistensi metrik. Run baru dianggap selesai jika tahap ini lulus.

**Verifikasi & Quality Gate Fase 8**:
- Kriteria sukses PRD §1 terverifikasi atau dilaporkan apa adanya: `EX(GRPO) > EX(SFT) > EX(base)` dengan 95% bootstrap CI.
- Error analysis >= 100 kegagalan + evaluasi 50 pertanyaan OOD selesai di `reports/evaluation.md`.
- Seluruh artefak tersimpan di Google Drive dengan `checksums.sha256` valid dan **bukti reload 20 sampel dari Drive lolos**.
- `make lint && make typecheck && make test` hijau.

---

### Fase 9 — Agent Inference, CLI, FastAPI & Dokumentasi Final

**Tujuan**: Membangun Text-to-SQL Agent end-to-end dengan loop perbaikan aman (maks 2x), antarmuka CLI & FastAPI `POST /query`, evaluasi EX dengan vs tanpa repair loop, serta `README.md` siap pakai.

**Langkah & Deliverables**:
1. **Inference Agent Pipeline (`src/t2s/agent/pipeline.py`)**:
   - Alur sesuai PRD §9.1:
     `pertanyaan -> schema retriever -> prompt builder -> model -> SQL guard -> executor -> (error? perbaiki, maks 2x) -> jawaban`
   - Loop perbaikan: jika `guard` menolak atau `executor` mengembalikan error/timeout, umpankan pesan error + SQL sebelumnya kembali ke model hingga **maksimal 2 kali percobaan perbaikan** (`max_retries=2` di config).
   - Generator ringkasan singkat Bahasa Indonesia atas tabel hasil (deterministik/template berbasis hasil eksekusi atau oleh model, dengan guard agar tidak mengarang angka di luar tabel hasil).
   - Abstraksi model backend agar bisa memakai model lokal/Drive (Transformers/Unsloth/vLLM) maupun mock backend untuk unit/integration test CI tanpa GPU.
2. **Evaluasi EX Dengan vs Tanpa Repair Loop (PRD §9.1)**:
   - Jalankan evaluasi agent pada test set (atau laporkan hasil eksekusi model final) dengan **`max_retries=0`** vs **`max_retries=2`** secara terpisah di `reports/evaluation.md`.
3. **CLI & FastAPI (`src/t2s/api/cli.py`, `src/t2s/api/app.py`)**:
   - **CLI** (`t2s query --db <path.sqlite> --question "..."`): menampilkan SQL, tabel hasil terformat, ringkasan Bahasa Indonesia, jumlah retry, dan latency.
   - **FastAPI**:
     - `POST /query`: menerima `question` + `db_id` (divalidasi terhadap whitelist/direktori DB aman agar bebas path traversal), mengembalikan JSON `{sql, columns, rows, row_count, summary_id, attempts, latency_ms, status}`.
     - `GET /health`: status kesiapan server & model.
4. **Tests & Dokumentasi Final (`README.md`)**:
   - Integration tests end-to-end untuk pipeline agent (sukses langsung, trigger repair 1x/2x, gagal setelah 2x, penolakan query terlarang), CLI, dan FastAPI `POST /query` (`TestClient`).
   - `README.md` lengkap: arsitektur, prasyarat WSL2 + `uv`, langkah reproduksi penuh lewat `make`, ringkasan hasil akhir (merujuk `reports/`), cara menjalankan CLI & FastAPI, dan cara load model dari Drive.

**Verifikasi & Quality Gate Fase 9**:
- Demo end-to-end berjalan di CLI dan FastAPI `POST /query` (bukti input pertanyaan Bahasa Indonesia -> SQL -> tabel hasil -> ringkasan Bahasa Indonesia).
- EX dengan dan tanpa repair loop dilaporkan terpisah.
- Seluruh test unit, integration, lint (`ruff`), dan typecheck (`mypy`) hijau 100% via `make test`.

---

## 4. Ringkasan Quality Gate & Intervensi Manusia

| Titik Henti | Apa yang Harus Disetujui / Dilakukan Manusia |
| --- | --- |
| **Sebelum Fase 0 (Saat Ini)** | Menyetujui `IMPLEMENTATION_PLAN.md` + keputusan terbuka di Bagian 5. |
| **Dalam Fase 0** | Login Google (`colab auth` / OAuth) dan persetujuan interaktif `colab drivemount`, memastikan compute unit tersedia. |
| **Akhir Fase 0–4** | Review hasil test & bukti output tiap quality gate sebelum lanjut ke fase berikutnya. |
| **Akhir Fase 5 (Bake-off)** | Menyetujui **model pemenang** dari `reports/model_selection.md` serta **estimasi durasi & compute unit Fase 6**. |
| **Akhir Fase 6 (SFT)** | Menyetujui hasil SFT (`EX val > zero-shot`) serta **estimasi durasi & compute unit Fase 7**. |
| **Akhir Fase 7 (GRPO)** | Menyetujui hasil GRPO & estimasi compute unit untuk final refit `train + val` (jika dipisah). |
| **Akhir Fase 8 & 9** | Review laporan final, verifikasi reload model dari Drive, dan demo end-to-end CLI/API. |

---

## 5. Keputusan Terbuka yang Perlu Dikonfirmasi Sebelum Mulai Fase 0

Mohon konfirmasi 3 hal singkat berikut bersamaan dengan persetujuan rencana:

1. **Experiment Tracking (PRD §10)**: Default yang saya usulkan adalah **MLflow** (file store lokal + sinkronisasi ke Google Drive, tidak perlu API key/akun tambahan). Apakah Anda setuju dengan **MLflow**, atau lebih memilih **Weights & Biases (W&B)**?
2. **Strategi `train + val` Final Refit**: Rencana di atas memakai alur 2-tahap (validasi SFT -> GRPO pada `train` dengan monitoring `val` agar Gate Fase 6 & 7 valid secara metodologis, lalu **final frozen refit** SFT -> GRPO pada 100% `train + val` sebelum evaluasi 1x di `test`). Apakah Anda menyetujui alur penuh ini (sedikit lebih banyak compute unit karena ada refit final), atau ingin opsi menentukan keputusan refit setelah melihat biaya compute unit di Fase 5?
3. **Target GPU Colab Utama**: GPU apa yang tersedia di paket Colab Anda saat ini (`A100`, `L4`, `H100`, atau `T4`) agar konfigurasi awal Fase 0 & estimasi biaya Fase 5–7 akurat sejak awal?
