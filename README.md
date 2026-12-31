# Text-to-SQL Agent Bahasa Indonesia (SFT + GRPO)

Agent Text-to-SQL Bahasa Indonesia yang menerima pertanyaan natural language Bahasa Indonesia beserta sebuah database SQLite, menghasilkan tepat satu query read-only (`SELECT` / `WITH`), memvalidasinya dengan SQL guard, mengeksekusinya secara terisolasi (sandbox + timeout 5 detik), melakukan self-repair maksimal 2 kali bila terjadi error, lalu mengembalikan SQL, tabel hasil, dan ringkasan Bahasa Indonesia yang berbasis data hasil eksekusi.

Dilatih melalui **Supervised Fine-Tuning (SFT)** diikuti **online Group Relative Policy Optimization (GRPO)** dengan execution-based reward (`1.0` exact execution match / `0.1` executable wrong / `0.0` error, timeout, format salah, atau query terlarang), mengacu pada [PRD.md](./PRD.md) dan [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md).

## Arsitektur

```text
pertanyaan (ID) -> schema retriever (DDL + PK/FK + 3 contoh nilai)
                -> unified prompt builder (<think>...</think> + ```sql...```)
                -> model (SFT + GRPO) -> SQL guard (AST + lexical)
                -> sandboxed SQLite executor (read-only URI + authorizer + 5s timeout)
                -> (error? repair loop, maks 2x) -> SQL + tabel + ringkasan Bahasa Indonesia
```

Arah dependensi yang dijaga oleh unit test (`tests/unit/test_architecture.py`):

- `api -> agent -> schema, sql`
- `sql` tidak bergantung pada `training`, `torch`, `unsloth`, `trl`, atau `api`
- `rewards.execution_reward` dan `evaluation.metrics` memakai fungsi pembanding eksekusi yang sama (`t2s.sql.compare.compare_execution_results`)

## Struktur Proyek

```text
configs/          Konfigurasi YAML tervalidasi Pydantic (data.yaml, sft.yaml, grpo.yaml, eval.yaml)
src/t2s/
  data/           ingest, validate (100% row accounting + audit terjemahan), eda, split, preprocess
  schema/         serializer (DDL + PK/FK + 3 contoh nilai), retriever (budget pruning)
  sql/            guard (AST + lexical), executor (3-lapis sandbox), compare (multiset/ORDER BY/1e-6)
  rewards/        execution_reward (1.0 / 0.1 / 0.0 + wrapper TRL GRPOTrainer)
  training/       sft, grpo, bakeoff, callbacks (zero-gradient % & early stopping 3x EX val drop)
  evaluation/     metrics (95% bootstrap CI, paired significance), report (>=100 failures), ood_benchmark (50 ID)
  registry/       drive_sync (atomic tmp->SHA-256->rename->flush + rclone fallback), export (20-sample reload)
  agent/          prompts (template tunggal SFT/GRPO/eval/inference), pipeline (self-repair maks 2x)
  api/            app (FastAPI GET /health & POST /query), cli (Typer `t2s`)
scripts/colab/    check_gpu, bootstrap, run_bakeoff, run_sft, run_grpo, run_eval_final, run_export
notebooks/        01_eda.ipynb (eksplorasi data)
tests/            unit/ dan integration/ (pytest)
reports/          eda.md, figures/, id_quality_audit_100.json, model_selection.md, evaluation.md
data/             Dataset & SQLite lokal (di-gitignore)
```

## Reproduksi Pipeline dari Nol (`make`)

### 1. Setup Lokal & Validasi Kode

```bash
make setup            # Sinkronisasi dependensi terkunci (uv.lock)
make check            # Jalankan ruff lint/format + mypy --strict + pytest
```

### 2. Data, EDA, Preprocessing, dan Verifikasi Reward Lokal (Fase 1–3)

```bash
make fase1            # ingest -> validate (100% accounting, 9.693 baris) -> eda (reports/eda.md)
make fase2            # preprocess -> grouped db_id split (zero leakage) -> Parquet v1
make fase3            # Verifikasi gold vs gold == 1.0 pada 7.040/7.040 (100%) baris GRPO
make build-ood        # Bangun benchmark OOD 50 pertanyaan Bahasa Indonesia (toko_buku_nusantara)
```

### 3. Training, Bake-off, Evaluasi, dan Auto-Upload Drive di Google Colab (Fase 4–8)

Jalankan perintah Colab dari **WSL2 (Linux)** dengan `google-colab-cli`:

```bash
make colab-usage                             # Cek saldo compute unit
make colab-new SESSION=t2s GPU=A100          # Buat sesi GPU (A100 / G4 / L4 / T4)
make colab-drivemount SESSION=t2s            # [MANUSIA] Mount Google Drive secara interaktif
make colab-smoke SESSION=t2s                 # Fase 4: smoke test SFT -> --resume -> GRPO -> export + reload
make colab-upload SESSION=t2s                # Unggah dist/project.tar.gz bebas secret
make colab-bootstrap SESSION=t2s             # Pasang stack Unsloth + TRL & ekstrak dataset
make colab-bakeoff SESSION=t2s               # Fase 5: zero-shot + short-SFT -> reports/model_selection.md
make colab-sft SESSION=t2s                   # Fase 6: SFT penuh (auto-stop + simpan log jika gagal)
make colab-grpo SESSION=t2s                  # Fase 7: GRPO online + reward eksekusi
make colab-eval SESSION=t2s                  # Fase 8: evaluasi test (dev) + OOD 50 + repair loop
make colab-export SESSION=t2s                # Publikasi atomik ke Drive + verifikasi reload 20 sampel
make colab-stop SESSION=t2s                  # Hentikan sesi agar compute unit tidak terbuang
```

Struktur artefak otomatis di Google Drive (`MyDrive/text2sql-id/`):

```text
MyDrive/text2sql-id/
  datasets/v1/
  checkpoints/<run_id>/
  models/<run_id>/
    adapter/  merged/  tokenizer/
    config.yaml  metrics.json  model_card.md  checksums.sha256
  reports/
```

## Penggunaan Inference Agent (CLI & FastAPI)

### CLI (`t2s query`)

```bash
uv run t2s query \
  --db-id toko_buku_nusantara \
  --sqlite-dir data/ood/database \
  --model-dir /path/to/MyDrive/text2sql-id/models/<run_id>/adapter \
  --question "Tampilkan 3 buku dengan harga paling mahal diurutkan dari yang termahal." \
  --max-repairs 2
```

### FastAPI (`POST /query` & `GET /health`)

```bash
uv run t2s serve \
  --host 127.0.0.1 \
  --port 8000 \
  --model-dir /path/to/MyDrive/text2sql-id/models/<run_id>/adapter \
  --sqlite-dir data/raw/spider/database
```

Contoh request `POST /query`:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"db_id": "concert_singer", "question": "Berapa jumlah total penyanyi?", "max_repair_attempts": 2}'
```

## Status Verifikasi Terkini

| Fase | Status | Bukti Terverifikasi |
| --- | --- | --- |
| 0. Setup & Colab CLI | Selesai | `ruff`, `mypy --strict`, `pytest` hijau; Colab GPU terverifikasi (`reports/colab_session_check.md`) |
| 1. Data & EDA | Selesai | `9.693/9.693` baris terhitung (`7.011` `sft+grpo`, `1.616` `sft_only`, `29` `repaired`, `3` `quarantined`, `1.034` `eval`); `reports/eda.md` + audit 100 sampel manual |
| 2. Preprocess & Split | Selesai | Zero `db_id` leakage (`train=7.790/130 DB`, `val=866/16 DB`, `test=1.034/20 DB`), 0 SQL target terpotong |
| 3. SQL Engine & Reward | Selesai | Gold vs gold = `1.0` pada `7.040/7.040 (100.00%)` baris GRPO |
| 8/9. Eval, OOD 50, Agent, API | Kode & Test Selesai | 50/50 OOD gold-vs-gold = `1.0`, self-repair agent + FastAPI + CLI teruji |
| 4–8. Eksekusi GPU Colab | Menunggu slot sesi GPU Colab | Siap dijalankan begitu sesi Colab aktif saat ini selesai/dibebaskan |
