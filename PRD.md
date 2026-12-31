# PRD — Text-to-SQL Agent Bahasa Indonesia (GRPO)

Dokumen instruksi untuk agent Antigravity · 31 Desember 2026

## 0. Cara pakai

Unduh dokumen ini sebagai Markdown, simpan di root repo kosong sebagai `PRD.md`, lalu kirim prompt ini ke Antigravity:

> Kamu adalah Senior AI Engineer. Baca `PRD.md` sampai habis. Sebelum menulis kode,
> buat `IMPLEMENTATION_PLAN.md` per fase dan tunggu persetujuanku.
> Setelah disetujui, kerjakan SATU fase per siklus. Di akhir tiap fase: jalankan
> test, tampilkan bukti output, lalu berhenti di quality gate.
> Jangan mengarang angka, nama dataset, versi library, atau flag CLI.
> Cek dengan `--help` atau dokumentasi resmi. Jika gagal, laporkan apa adanya.

Yang harus dikerjakan manusia: login Google, menyetujui `colab drivemount` (interaktif, agent tidak bisa), memastikan compute unit cukup, dan menyetujui tiap quality gate.

## 1. Tujuan

Agent yang menerima pertanyaan Bahasa Indonesia dan sebuah database, menghasilkan SQL, mengeksekusinya secara aman, lalu mengembalikan hasilnya. Model dilatih dengan SFT lalu GRPO, dengan reward dari hasil eksekusi query, mengacu pada Arctic-Text2SQL-R1.

Kriteria sukses:
- Execution accuracy (EX) model GRPO pada test set lebih tinggi daripada model SFT-only, dan SFT lebih tinggi daripada base model zero-shot.
- Seluruh pipeline bisa diulang dari nol lewat perintah `make`, tanpa edit manual di Colab.
- Model final, metrik, dan model card otomatis tersimpan di Google Drive dan terbukti bisa di-load ulang.

Di luar scope v1: fine-tune model di atas 10B, database produksi asli, query yang mengubah data, dan UI web yang rumit.

## 2. Data

| Sumber | Fungsi |
| --- | --- |
| IDSpider (Harvard Dataverse, DOI 10.7910/DVN/C5AO0A) | Pertanyaan Bahasa Indonesia dan SQL, data utama |
| Spider asli (file database SQLite) | Eksekusi query dan pembanding hasil gold |

IDSpider adalah terjemahan dari Spider. Agent wajib mengecek lisensi, jumlah baris, dan struktur split langsung dari file yang diunduh.

### Aturan “gunakan 100% data”
- Semua baris masuk pipeline dan tercatat statusnya: `sft+grpo`, `sft_only`, `repaired`, `quarantined` (dengan alasan), atau `eval`. Jumlah semua status harus sama dengan jumlah baris mentah. Tidak boleh ada sampling diam-diam.
- Run final melatih 100% baris train yang valid.
- Dev resmi Spider/IDSpider dipakai sebagai test set dan tidak pernah dilatih. Melatihnya membuat skor tidak berarti.
- Gold SQL yang hasilnya kosong tetap dipakai di SFT, tetapi dikeluarkan dari GRPO karena sinyal reward-nya tidak bisa dipercaya.
- Gold SQL yang error dicoba diperbaiki dulu. Jika tetap gagal, karantina.

### Split
- `val`: sekitar 10% train, dipisah berdasarkan `db_id` agar tidak ada database yang bocor. Dipakai untuk memilih model dan hyperparameter.
- Setelah konfigurasi dibekukan, run final memakai `train + val`.
- `test`: dievaluasi sekali per model kandidat final.

## 3. Pipeline

```text
ingest -> validate -> explore -> preprocess -> split -> model bake-off
       -> SFT -> GRPO -> evaluate -> export -> upload Drive -> verify reload
```

### 3.1 Preparation
- Unduh data secara otomatis, simpan checksum SHA-256 di `data/manifest.json`.
- Validasi schema tiap baris (`pydantic`): `question`, `query`, `db_id`.
- Pastikan setiap `db_id` punya file SQLite.

### 3.2 Exploration
Hasilkan `reports/eda.md` beserta grafik:
- Jumlah baris per split dan per database, distribusi tingkat kesulitan, panjang token pertanyaan, schema, dan SQL.
- Duplikat dan kebocoran antar split.
- Gold SQL yang error, timeout, atau hasilnya kosong.
- Audit terjemahan: jalankan gold IDSpider dan gold Spider asli di database yang sama. Jika hasilnya berbeda, cek apakah literal seperti `'French'` ikut diterjemahkan sehingga query rusak.
- Periksa manual 100 sampel acak untuk mutu Bahasa Indonesia dan simpan temuannya.

### 3.3 Preprocessing
- Normalisasi teks tanpa mengubah literal SQL.
- Serialisasi schema ke format DDL, lengkap dengan primary key, foreign key, dan 3 contoh nilai per kolom.
- Satu template prompt yang sama persis untuk training, evaluasi, dan inference.
- Output model: `<think>...</think>` lalu satu blok SQL.
- Target SFT berisi SQL saja dengan blok think kosong. Jangan membuat reasoning sintetis pada v1.
- Baris melebihi `max_seq_length`: pangkas contoh nilai dulu, lalu kolom yang tidak relevan. Jangan pernah memotong SQL target.
- Simpan hasil sebagai Parquet berversi.

## 4. Pemilihan model

| Kandidat | Peran | Catatan |
| --- | --- | --- |
| Qwen3.5-4B | Kandidat utama untuk GPU kecil-menengah | Unsloth mencatat LoRA bf16 sekitar 10 GB; GRPO butuh lebih |
| Qwen2.5-Coder-7B-Instruct | Base keluarga yang dipakai Arctic | Kuat untuk kode |
| Snowflake Arctic-Text2SQL-R1-7B | Checkpoint yang sudah dilatih RL untuk SQL | Apache 2.0, dilatih pada data Inggris |
| Qwen3.5-9B | Opsional jika ada A100 | LoRA bf16 sekitar 22 GB |

Sebelum bake-off, agent mengecek Hugging Face untuk rilis yang lebih baru serta lisensi tiap model. Model yang hanya untuk smoke test: `Qwen3.5-2B`.

Bake-off:
1. Evaluasi zero-shot semua kandidat pada `val`.
2. SFT singkat dengan data dan budget token yang identik.
3. Skor: EX (utama), valid-SQL rate, VRAM puncak, throughput, dan lisensi.
4. Tulis `reports/model_selection.md`. Manusia yang menyetujui pemenang.

## 5. Training

### 5.1 Tahap A: SFT
- Unsloth + TRL, LoRA/QLoRA, seluruh data `sft+grpo` dan `sft_only`.
- Mulai dari: `r=32`, `lr 2e-4`, `3 epoch`, early stopping berdasarkan EX `val`.

### 5.2 Tahap B: GRPO
- Lanjut dari adapter SFT terbaik, pakai `GRPOTrainer` dari TRL.
- Mulai dari: `8 completion` per prompt, `lr 1e-6` sampai `5e-6`, `temperature 1.0`. Turunkan completion atau batch jika OOM.
- Mode online: completion dibuat oleh model yang sedang dilatih.

### 5.3 Reward

| Kondisi | Reward |
| --- | --- |
| Hasil eksekusi sama dengan gold | 1.0 |
| SQL bisa dieksekusi tetapi hasil salah | 0.1 |
| Error, timeout, format salah, atau query terlarang | 0.0 |

Jangan menambah reward lain (panjang, n-gram, LLM judge) pada v1. Kalau mau mencoba, jadikan eksperimen ablation terpisah.

Aturan pembanding hasil: bandingkan sebagai multiset baris; urutan hanya dihitung jika gold memakai `ORDER BY`; toleransi float `1e-6`; `NULL` ditangani eksplisit. Cache hasil gold.

Pantau tiap run: distribusi reward, persentase prompt yang semua completion-nya bernilai sama (tidak memberi gradien), panjang output, dan EX `val`. Hentikan jika EX `val` turun 3 evaluasi berturut-turut.

### 5.4 Eksekutor SQL (sandbox)
- Koneksi SQLite read-only.
- Hanya satu statement `SELECT` atau `WITH`; tolak `PRAGMA`, `ATTACH`, dan semua DDL/DML.
- Timeout 5 detik lewat progress handler, batas jumlah baris, eksekusi paralel terisolasi.

## 6. Colab CLI

Fakta yang harus dipatuhi:
- CLI resmi `google-colab-cli` hanya mendukung Linux dan macOS. Di Windows, jalankan lewat WSL.
- GPU yang tersedia di CLI: T4, L4, G4, H100, A100. Ketersediaannya tergantung akun dan compute unit.
- `colab drivemount` dan `colab auth` butuh manusia di terminal.
- `colab exec -f` hanya mengirim isi satu file. Paket proyek harus dikemas dan di-upload dulu.

Alur yang diharapkan:
```bash
uv tool install google-colab-cli
colab new -s t2s --gpu A100
colab drivemount -s t2s          # MANUSIA menjalankan ini, agent berhenti dan menunggu
make package                     # hasil: dist/project.tar.gz
colab upload -s t2s dist/project.tar.gz /content/project.tar.gz
colab exec -s t2s -f scripts/colab/bootstrap.py
colab exec -s t2s -f scripts/colab/run_sft.py
colab exec -s t2s -f scripts/colab/run_grpo.py
colab exec -s t2s -f scripts/colab/run_export.py
colab log -s t2s -o reports/colab_session.md
colab stop -s t2s
```

Ketentuan:
- Cek `colab <command> --help` untuk flag dan batas waktu eksekusi, lalu uji dengan job pendek sebelum training panjang.
- Sesi bisa putus. Simpan checkpoint ke Drive tiap N step dan `--resume` otomatis dari checkpoint terakhir.
- Bungkus perintah dalam `Makefile` atau script, termasuk `colab stop` saat gagal agar compute unit tidak terbuang. Pastikan checkpoint sudah tersimpan sebelum stop.
- Token Hugging Face tidak boleh ada di kode, log, atau arsip.

## 7. Auto-upload ke Google Drive

```text
MyDrive/text2sql-id/
  datasets/<versi>/
  checkpoints/<run_id>/
  models/<run_id>/
    adapter/  merged/  tokenizer/
    config.yaml  metrics.json  model_card.md  checksums.sha256
  reports/
```

- Upload dilakukan oleh kode training/export, bukan manual.
- Tulis ke folder sementara, verifikasi checksum, lalu rename. Folder final tidak boleh setengah jadi.
- Verifikasi akhir: load ulang model dari Drive dan jalankan 20 sampel. Run baru dianggap selesai jika lolos.
- Flush Drive sebelum sesi dihentikan.
- Fallback jika mount gagal: `colab download` ke lokal, lalu upload dengan `rclone`.

## 8. Validasi dan evaluasi

- Metrik: EX (utama), exact set match, valid-SQL rate, latency, token per jawaban.
- Rincian per tingkat kesulitan, per database, dan per jenis operasi (`JOIN`, agregasi, nested).
- Perbandingan wajib: base, SFT, SFT+GRPO, pada prompt dan test set yang sama.
- Confidence interval 95% dengan bootstrap; laporkan jika selisihnya tidak signifikan.
- Error analysis minimal 100 kegagalan: schema linking, JOIN, literal, agregasi, sintaks, atau terjemahan yang cacat.
- Skor tidak boleh dibandingkan langsung dengan angka paper Arctic karena dataset dan bahasanya berbeda.

## 9. Arsitektur

### 9.1 Agent saat inference
```text
pertanyaan -> schema retriever -> prompt builder -> model
           -> SQL guard -> executor -> (error? perbaiki, maks 2x) -> jawaban
```

Jawaban berisi SQL, tabel hasil, dan ringkasan singkat Bahasa Indonesia. Sediakan CLI dan endpoint FastAPI `POST /query`. Laporkan EX dengan dan tanpa loop perbaikan secara terpisah.

### 9.2 Struktur repo
```text
text2sql-id/
  PRD.md  README.md  Makefile  pyproject.toml
  configs/        data.yaml  sft.yaml  grpo.yaml  eval.yaml
  src/t2s/
    data/         ingest, validate, preprocess, split
    schema/       serializer, retriever
    sql/          guard, executor, compare
    rewards/      execution_reward
    training/     sft, grpo, callbacks
    evaluation/   metrics, report
    registry/     export, drive_sync
    agent/        pipeline, prompts
    api/          app, cli
  scripts/colab/  bootstrap, run_sft, run_grpo, run_export
  notebooks/      01_eda.ipynb
  tests/          unit/  integration/
  reports/  data/        (data di-gitignore)
```

Arah dependensi: `api -> agent -> schema, sql`. Modul `sql` tidak bergantung pada modul `training`. Reward dan evaluasi memakai fungsi pembanding yang sama.

## 10. Standar kode

- Python dengan type hints, `uv`, versi dependensi dikunci.
- Konfigurasi di YAML yang divalidasi `pydantic`; tidak ada angka ajaib atau path hardcode.
- `ruff`, `mypy`, `pytest`; test wajib untuk `guard`, `executor`, `compare`, `reward`, `split`, dan prompt template.
- Fungsi kecil dengan satu tanggung jawab, logging terstruktur, error tidak boleh ditelan.
- Seed, versi data, commit hash, dan config tercatat di tiap run. Tracking dengan MLflow atau Weights & Biases.
- Notebook hanya untuk eksplorasi; logika produksi ada di `src/`.
- Commit kecil dengan Conventional Commits.

## 11. Fase dan quality gate

| Fase | Hasil | Lolos jika |
| --- | --- | --- |
| 0. Setup | Repo, lint, CI, koneksi Colab | `make test` hijau, GPU terdeteksi |
| 1. Data | Ingest, validasi, EDA | Semua baris terhitung, audit terjemahan selesai |
| 2. Preprocess | Split, Parquet, template | Tidak ada kebocoran `db_id` train-val-test |
| 3. SQL engine | Guard, executor, reward | Gold vs gold bernilai 1.0 untuk semua baris GRPO |
| 4. Smoke test | SFT, GRPO, upload mini | Alur penuh jalan, resume terbukti |
| 5. Bake-off | Laporan pemilihan model | Disetujui manusia |
| 6. SFT penuh | Adapter SFT | EX val di atas zero-shot |
| 7. GRPO penuh | Adapter GRPO | Reward naik tanpa EX val turun |
| 8. Evaluasi, export | Laporan, model di Drive | Reload dari Drive lolos |
| 9. Agent | CLI, API, README | Demo end-to-end jalan |

Sebelum fase 6 dan 7, agent menampilkan estimasi durasi dan compute unit dari hasil smoke test, lalu menunggu persetujuan.

## 12. Risiko

| Risiko | Mitigasi |
| --- | --- |
| Terjemahan merusak pasangan data | Audit eksekusi, perbaiki atau karantina |
| OOM saat GRPO | Kecilkan completion/batch, gradient checkpointing, pindah ke model 4B |
| Sesi Colab terputus | Checkpoint ke Drive dan resume |
| GRPO tidak menaikkan skor | Cek variasi reward, kualitas SFT awal, learning rate; laporkan apa adanya |
| Overfit ke gaya Spider | Uji tambahan 50 pertanyaan buatan sendiri pada database baru |
