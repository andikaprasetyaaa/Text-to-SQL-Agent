# Text-to-SQL Agent Bahasa Indonesia (SFT + GRPO)

Agent Text-to-SQL Bahasa Indonesia yang dilatih dengan Supervised Fine-Tuning (SFT) diikuti Group Relative Policy Optimization (GRPO) berbasis reward eksekusi SQLite, mengacu pada [PRD.md](./PRD.md) dan [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md).

## Struktur Proyek

```text
configs/        Konfigurasi YAML tervalidasi Pydantic (data, sft, grpo, eval)
src/t2s/        Kode produksi (data, schema, sql, rewards, training, evaluation, registry, agent, api)
scripts/colab/  Skrip eksekusi remote Google Colab via google-colab-cli
notebooks/      Eksplorasi data (01_eda.ipynb)
tests/          Unit & integration tests (pytest)
reports/        Laporan EDA, model selection, evaluasi, dan log Colab
data/           Dataset & database lokal (di-gitignore)
```

## Perintah Utama (`make`)

- `make setup` — sinkronisasi dependensi lokal terkunci via `uv`
- `make lint` — jalankan `ruff check` dan `ruff format --check`
- `make typecheck` — jalankan `mypy` (strict mode)
- `make test` — jalankan seluruh unit & integration test (`pytest`)
- `make package` — kemas `dist/project.tar.gz` bersih tanpa data/secret untuk upload Colab

> Dokumentasi demo end-to-end, hasil evaluasi final, dan cara pakai CLI/FastAPI akan dilengkapi pada Fase 9.
