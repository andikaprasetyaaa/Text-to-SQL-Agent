.PHONY: help setup lint format typecheck test check package package-dataset \
        ingest validate eda fase1 preprocess fase2 fase3 build-ood serve \
        colab-usage colab-sessions colab-new colab-drivemount colab-upload colab-upload-dataset \
        colab-check colab-bootstrap colab-bakeoff colab-sft colab-grpo colab-eval colab-export colab-smoke \
        colab-log colab-stop

UV ?= uv
COLAB ?= colab
SESSION ?= t2s
GPU ?= A100
EXEC_TIMEOUT ?= 0
LOG_OUT ?= reports/colab_session.md

ifneq ($(wildcard /proc/sys/fs/binfmt_misc/WSLInterop),)
export UV_PROJECT_ENVIRONMENT ?= $(HOME)/.venvs/text2sql-id
ifeq ($(wildcard /etc/ssl/certs/ca-certificates.crt),)
CERTIFI_CA := $(firstword $(wildcard $(HOME)/.local/share/uv/tools/google-colab-cli/lib/python*/site-packages/certifi/cacert.pem))
ifneq ($(CERTIFI_CA),)
export SSL_CERT_FILE ?= $(CERTIFI_CA)
export REQUESTS_CA_BUNDLE ?= $(CERTIFI_CA)
export WEBSOCKET_CLIENT_CA_BUNDLE ?= $(CERTIFI_CA)
endif
endif
endif

help:
	@echo "Targets:"
	@echo "  make setup            - Sync locked dev environment with uv"
	@echo "  make lint             - Run ruff lint and format checks"
	@echo "  make format           - Auto-format with ruff"
	@echo "  make typecheck        - Run mypy strict type checking"
	@echo "  make test             - Run pytest unit and integration suite"
	@echo "  make check            - Run lint + typecheck + test"
	@echo "  make package          - Build secret-free dist/project.tar.gz"
	@echo "  make colab-usage      - Inspect Colab compute-unit balance"
	@echo "  make colab-new        - Start Colab GPU session (SESSION=$(SESSION), GPU=$(GPU))"
	@echo "  make colab-drivemount - Interactive human step to mount Google Drive"
	@echo "  make colab-upload     - Package and upload project.tar.gz to Colab"
	@echo "  make colab-check      - Run GPU + Drive + archive verification on Colab"
	@echo "  make colab-bootstrap  - Unpack project and install GPU deps on Colab"
	@echo "  make colab-sft        - Run SFT training on Colab (auto-stop on failure)"
	@echo "  make colab-grpo       - Run GRPO training on Colab (auto-stop on failure)"
	@echo "  make colab-export     - Run export + Drive reload check (auto-stop on failure)"
	@echo "  make colab-log        - Save Colab session log to $(LOG_OUT)"
	@echo "  make colab-stop       - Stop Colab session $(SESSION)"

setup:
	$(UV) sync --locked --group dev

lint:
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts

format:
	$(UV) run ruff format src tests scripts
	$(UV) run ruff check --fix src tests scripts

typecheck:
	$(UV) run mypy src

test:
	$(UV) run pytest

check: lint typecheck test

package:
	$(UV) run python scripts/package.py

package-dataset:
	$(UV) run python scripts/package_dataset.py

ingest:
	$(UV) run t2s ingest

validate:
	$(UV) run t2s validate

eda:
	$(UV) run t2s eda

fase1: ingest validate eda

preprocess:
	$(UV) run t2s preprocess

fase2: preprocess

fase3:
	$(UV) run t2s verify-gold-reward

build-ood:
	$(UV) run t2s build-ood-benchmark

serve:
	$(UV) run t2s serve --host 127.0.0.1 --port 8000

colab-usage:
	$(COLAB) usage

colab-sessions:
	$(COLAB) sessions

colab-new:
	$(COLAB) new -s "$(SESSION)" --gpu "$(GPU)"

colab-drivemount:
	$(COLAB) drivemount -s "$(SESSION)"

colab-upload: package
	$(COLAB) upload -s "$(SESSION)" dist/project.tar.gz /content/project.tar.gz

colab-upload-dataset: package-dataset
	$(COLAB) upload -s "$(SESSION)" dist/dataset_v1.tar.gz /content/dataset_v1.tar.gz

colab-smoke: colab-upload colab-upload-dataset
	@set -e; \
	trap 'rc=$$?; if [ $$rc -ne 0 ]; then echo "[SAFEGUARD] colab-smoke failed (rc=$$rc); saving log & stopping session $(SESSION)"; $(COLAB) log -s "$(SESSION)" -o "reports/colab_session_smoke_failed.md" || true; $(COLAB) stop -s "$(SESSION)" || true; fi; exit $$rc' EXIT; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/bootstrap.py --timeout "$(EXEC_TIMEOUT)"; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/run_sft.py --timeout "$(EXEC_TIMEOUT)" --env T2S_SMOKE=1 --env T2S_MAX_STEPS=2 --env T2S_SAVE_STEPS=2 --env T2S_RESUME=0; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/run_sft.py --timeout "$(EXEC_TIMEOUT)" --env T2S_SMOKE=1 --env T2S_MAX_STEPS=4 --env T2S_SAVE_STEPS=2 --env T2S_RESUME=1; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/run_grpo.py --timeout "$(EXEC_TIMEOUT)" --env T2S_SMOKE=1 --env T2S_MAX_STEPS=2 --env T2S_SAVE_STEPS=2; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/run_export.py --timeout "$(EXEC_TIMEOUT)" --env T2S_SMOKE=1; \
	$(COLAB) log -s "$(SESSION)" -o "reports/colab_session_smoke.md"; \
	$(COLAB) stop -s "$(SESSION)"

colab-check: colab-upload
	@set -e; \
	trap 'rc=$$?; if [ $$rc -ne 0 ]; then echo "[SAFEGUARD] colab-check failed (rc=$$rc); saving log & stopping session $(SESSION)"; $(COLAB) log -s "$(SESSION)" -o "reports/colab_session_check_failed.md" || true; $(COLAB) stop -s "$(SESSION)" || true; fi; exit $$rc' EXIT; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/check_gpu.py --timeout 120; \
	$(COLAB) log -s "$(SESSION)" -o "reports/colab_session_check.md"

colab-bootstrap: colab-upload
	@set -e; \
	trap 'rc=$$?; if [ $$rc -ne 0 ]; then echo "[SAFEGUARD] colab-bootstrap failed (rc=$$rc); stopping session $(SESSION)"; $(COLAB) log -s "$(SESSION)" -o "reports/colab_session_bootstrap_failed.md" || true; $(COLAB) stop -s "$(SESSION)" || true; fi; exit $$rc' EXIT; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/bootstrap.py --timeout "$(EXEC_TIMEOUT)"

colab-bakeoff:
	@set -e; \
	trap 'rc=$$?; if [ $$rc -ne 0 ]; then echo "[SAFEGUARD] colab-bakeoff failed (rc=$$rc); saving log & stopping session $(SESSION)"; $(COLAB) log -s "$(SESSION)" -o "reports/colab_session_bakeoff_failed.md" || true; $(COLAB) stop -s "$(SESSION)" || true; fi; exit $$rc' EXIT; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/run_bakeoff.py --timeout "$(EXEC_TIMEOUT)"; \
	$(COLAB) log -s "$(SESSION)" -o "reports/colab_session_bakeoff.md"

colab-eval:
	@set -e; \
	trap 'rc=$$?; if [ $$rc -ne 0 ]; then echo "[SAFEGUARD] colab-eval failed (rc=$$rc); saving log & stopping session $(SESSION)"; $(COLAB) log -s "$(SESSION)" -o "reports/colab_session_eval_failed.md" || true; $(COLAB) stop -s "$(SESSION)" || true; fi; exit $$rc' EXIT; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/run_eval_final.py --timeout "$(EXEC_TIMEOUT)"; \
	$(COLAB) log -s "$(SESSION)" -o "reports/colab_session_eval.md"

colab-sft:
	@set -e; \
	trap 'rc=$$?; if [ $$rc -ne 0 ]; then echo "[SAFEGUARD] colab-sft failed (rc=$$rc); saving log & stopping session $(SESSION)"; $(COLAB) log -s "$(SESSION)" -o "reports/colab_session_sft_failed.md" || true; $(COLAB) stop -s "$(SESSION)" || true; fi; exit $$rc' EXIT; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/run_sft.py --timeout "$(EXEC_TIMEOUT)"; \
	$(COLAB) log -s "$(SESSION)" -o "reports/colab_session_sft.md"

colab-grpo:
	@set -e; \
	trap 'rc=$$?; if [ $$rc -ne 0 ]; then echo "[SAFEGUARD] colab-grpo failed (rc=$$rc); saving log & stopping session $(SESSION)"; $(COLAB) log -s "$(SESSION)" -o "reports/colab_session_grpo_failed.md" || true; $(COLAB) stop -s "$(SESSION)" || true; fi; exit $$rc' EXIT; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/run_grpo.py --timeout "$(EXEC_TIMEOUT)"; \
	$(COLAB) log -s "$(SESSION)" -o "reports/colab_session_grpo.md"

colab-export:
	@set -e; \
	trap 'rc=$$?; if [ $$rc -ne 0 ]; then echo "[SAFEGUARD] colab-export failed (rc=$$rc); saving log & stopping session $(SESSION)"; $(COLAB) log -s "$(SESSION)" -o "reports/colab_session_export_failed.md" || true; $(COLAB) stop -s "$(SESSION)" || true; fi; exit $$rc' EXIT; \
	$(COLAB) exec -s "$(SESSION)" -f scripts/colab/run_export.py --timeout "$(EXEC_TIMEOUT)"; \
	$(COLAB) log -s "$(SESSION)" -o "reports/colab_session_export.md"

colab-log:
	$(COLAB) log -s "$(SESSION)" -o "$(LOG_OUT)"

colab-stop:
	$(COLAB) stop -s "$(SESSION)"
