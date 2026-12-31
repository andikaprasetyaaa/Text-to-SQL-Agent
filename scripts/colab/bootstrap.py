"""Colab bootstrap script: unpack project & dataset, verify Drive mount, install GPU deps."""

import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ARCHIVE_PATH = Path("/content/project.tar.gz")
DATASET_ARCHIVE_PATH = Path("/content/dataset_v1.tar.gz")
WORKSPACE_DIR = Path("/content/text2sql-id")
LOCAL_DATA_DIR = Path("/content/t2s_data")
DRIVE_ROOT = Path("/content/drive/MyDrive/text2sql-id")


def extract_archive(archive_path: Path, target_dir: Path) -> None:
    """Safely extract uploaded tar.gz archive to target directory."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Uploaded archive not found: {archive_path}")
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=target_dir, filter="data")


def _install_colab_deps(workspace: Path) -> None:
    """Install editable package plus GPU training stack compatible with Colab CUDA runtime."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(workspace)],
        check=True,
    )
    core_deps = [
        "pydantic",
        "pyyaml",
        "sqlglot",
        "pyarrow",
        "structlog",
        "typer",
        "mlflow",
        "httpx",
        "fastapi",
        "uvicorn",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *core_deps], check=True)

    if os.environ.get("T2S_INSTALL_TRAIN_DEPS", "1") == "1":
        already_installed = all(
            importlib.util.find_spec(pkg) is not None
            for pkg in ("unsloth", "trl", "peft", "accelerate", "datasets", "bitsandbytes")
        )
        if already_installed and os.environ.get("T2S_FORCE_REINSTALL", "0") != "1":
            print("Unsloth + TRL GPU training stack already installed; skipping pip reinstall.")
        else:
            print("Installing Unsloth + TRL + PEFT + BitsAndBytes for Colab GPU runtime...")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--no-deps",
                    "unsloth",
                    "unsloth_zoo",
                ],
                check=False,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "unsloth",
                    "trl",
                    "peft",
                    "accelerate",
                    "datasets",
                    "bitsandbytes",
                ],
                check=True,
            )
        if (
            os.environ.get("T2S_INSTALL_VLLM", "0") == "1"
            and importlib.util.find_spec("vllm") is None
        ):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)


def _prepare_dataset(version: str = "v1") -> None:
    """Ensure processed Parquet & SQLite DBs exist on fast local SSD and mirrored on Drive."""
    drive_ds_dir = DRIVE_ROOT / "datasets" / version
    drive_archive = drive_ds_dir / f"dataset_{version}.tar.gz"
    local_processed = LOCAL_DATA_DIR / "processed" / version
    local_db_dir = LOCAL_DATA_DIR / "database"

    drive_mounted = os.path.ismount("/content/drive") or Path("/content/drive/MyDrive").is_dir()
    if drive_mounted:
        drive_ds_dir.mkdir(parents=True, exist_ok=True)
        if DATASET_ARCHIVE_PATH.is_file() and not drive_archive.is_file():
            print(f"Mirroring dataset archive to Google Drive: {drive_archive}")
            shutil.copy2(DATASET_ARCHIVE_PATH, drive_archive)
            if hasattr(os, "sync"):
                os.sync()

    source_archive = (
        DATASET_ARCHIVE_PATH
        if DATASET_ARCHIVE_PATH.is_file()
        else (drive_archive if (drive_mounted and drive_archive.is_file()) else None)
    )
    if source_archive is not None and (not local_processed.is_dir() or not local_db_dir.is_dir()):
        print(f"Extracting dataset {source_archive} -> {LOCAL_DATA_DIR}")
        extract_archive(source_archive, LOCAL_DATA_DIR)

    print(
        f"Dataset ready: processed={local_processed.is_dir()}, "
        f"sqlite_dbs={len(list(local_db_dir.rglob('*.sqlite'))) if local_db_dir.is_dir() else 0}"
    )


def main() -> None:
    """Bootstrap Colab VM workspace, GPU stack, Drive layout, and local SSD dataset."""
    print(f"Extracting {ARCHIVE_PATH} -> {WORKSPACE_DIR}")
    extract_archive(ARCHIVE_PATH, WORKSPACE_DIR)
    _install_colab_deps(WORKSPACE_DIR)
    _prepare_dataset(os.environ.get("T2S_DATASET_VERSION", "v1"))

    # Print exact installed library versions for reproducibility (PRD §0, §10)
    for mod in ("torch", "transformers", "trl", "peft", "unsloth", "sqlglot", "pyarrow", "mlflow"):
        try:
            imported = __import__(mod)
            print(f"  {mod}=={getattr(imported, '__version__', 'unknown')}")
        except ImportError:
            print(f"  {mod}==NOT_INSTALLED")

    print(f"Drive mounted ({DRIVE_ROOT.parent}): {DRIVE_ROOT.parent.is_dir()}")
    print("Bootstrap complete.")


if __name__ == "__main__":
    main()
