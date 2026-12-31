"""Unit tests for Colab tarball packaging and secret leak prevention."""

from __future__ import annotations

import tarfile
from pathlib import Path

import pytest
from scripts.colab.bootstrap import extract_archive
from scripts.package import build_package


def test_build_package_excludes_data_and_secrets(tmp_path: Path) -> None:
    """Archive must contain source/configs and exclude .env, data/, and .git/."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "data.yaml").write_text("seed: 42\n", encoding="utf-8")
    (tmp_path / "src" / "t2s" / "data").mkdir(parents=True)
    (tmp_path / "src" / "t2s" / "__init__.py").write_text("__version__ = '0.1'\n", encoding="utf-8")
    (tmp_path / "src" / "t2s" / "data" / "ingest.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "ok.py").write_text("print('ok')\n", encoding="utf-8")

    # Sensitive/excluded items that must never enter archive
    (tmp_path / ".env").write_text("HF_TOKEN=hf_abcdefghijklmnopqrstuvwxyz\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "secret.sqlite").write_bytes(b"sqlite")

    out_tar = tmp_path / "dist" / "project.tar.gz"
    members = build_package(tmp_path, out_tar)

    assert out_tar.is_file()
    assert "pyproject.toml" in members
    assert "configs/data.yaml" in members
    assert "src/t2s/__init__.py" in members
    assert "src/t2s/data/ingest.py" in members
    assert all(not m.startswith("data/") for m in members)
    assert all(".env" not in m for m in members)

    with tarfile.open(out_tar, "r:gz") as tar:
        assert set(tar.getnames()) == set(members)

    extracted_dir = tmp_path / "extracted"
    extract_archive(out_tar, extracted_dir)
    assert (extracted_dir / "pyproject.toml").is_file()
    assert (extracted_dir / "configs" / "data.yaml").is_file()
    assert (extracted_dir / "src" / "t2s" / "__init__.py").is_file()


def test_build_package_blocks_hf_token_in_source(tmp_path: Path) -> None:
    """Packaging must fail fast if a Hugging Face token is leaked in source files."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "leak.py").write_text(
        "TOKEN = 'hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456'\n",
        encoding="utf-8",
    )
    out_tar = tmp_path / "dist" / "project.tar.gz"
    with pytest.raises(ValueError, match="Hugging Face token"):
        build_package(tmp_path, out_tar)
