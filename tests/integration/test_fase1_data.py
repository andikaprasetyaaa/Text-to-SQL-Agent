"""Integration tests for Fase 1 ingested & validated IDSpider artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from t2s.config import load_data_config


@pytest.mark.skipif(
    not Path("data/manifest.json").is_file()
    or not Path("data/validated/validation_summary.json").is_file(),
    reason="Local dataset artifacts are gitignored and not present in CI",
)
def test_fase1_manifest_and_100pct_accounting() -> None:
    """Verify real downloaded manifest, SQLite DBs, and 100% row accounting."""
    cfg = load_data_config(Path("configs/data.yaml"))
    manifest = json.loads(cfg.paths.manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(
        (cfg.paths.validated_dir / "validation_summary.json").read_text(encoding="utf-8")
    )

    assert manifest["sqlite_database_count"] > 0
    assert len(manifest["artifacts"]) >= 5
    for artifact in manifest["artifacts"]:
        assert len(artifact["sha256"]) == 64

    assert summary["accounting_100pct_ok"] is True
    assert sum(summary["status_counts"].values()) == summary["total_raw_rows"]
    assert summary["status_counts"]["eval"] == summary["split_counts"]["dev"]
    assert (cfg.paths.reports_dir / "eda.md").is_file()
    assert (cfg.paths.reports_dir / "id_quality_sample_100.json").is_file()
