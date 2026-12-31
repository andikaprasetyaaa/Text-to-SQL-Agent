"""Colab bootstrap script: unpacks /content/project.tar.gz and prepares workspace."""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

ARCHIVE_PATH = Path("/content/project.tar.gz")
WORKSPACE_DIR = Path("/content/text2sql-id")


def extract_archive(archive_path: Path, target_dir: Path) -> None:
    """Safely extract uploaded project tarball to target directory."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Uploaded archive not found: {archive_path}")
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=target_dir, filter="data")


def main() -> None:
    """Unpack project archive and install base (plus optional GPU train) dependencies."""
    print(f"Extracting {ARCHIVE_PATH} -> {WORKSPACE_DIR}")
    extract_archive(ARCHIVE_PATH, WORKSPACE_DIR)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", str(WORKSPACE_DIR)],
        check=True,
    )
    if os.environ.get("T2S_INSTALL_TRAIN_DEPS", "0") == "1":
        req_file = WORKSPACE_DIR / "configs" / "requirements-colab.txt"
        print(f"Installing Colab GPU training dependencies from {req_file}...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)],
            check=True,
        )
    print("Bootstrap complete. Ready for training/evaluation scripts.")


if __name__ == "__main__":
    main()
