"""Colab GPU, Drive mount, and archive smoke verification script (Fase 0)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def main() -> None:
    """Print runtime hardware, CUDA, Drive mount, and package status."""
    print("=== COLAB RUNTIME CHECK (FASE 0) ===")
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    print(f"CWD: {Path.cwd()}")

    # Check GPU via nvidia-smi
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        print(f"nvidia-smi rc={proc.returncode}: {proc.stdout.strip() or proc.stderr.strip()}")
    else:
        print("nvidia-smi: NOT FOUND")

    # Check PyTorch CUDA if installed in runtime
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if cuda_ok else "none"
        print(f"torch: {torch.__version__}, cuda_available={cuda_ok}, device={device_name}")
    except ImportError:
        print("torch: not installed in default kernel")

    # Check Drive mount status
    drive_root = Path("/content/drive/MyDrive")
    print(f"Drive mounted ({drive_root}): {drive_root.is_dir()}")

    # Check uploaded project archive if present
    archive = Path("/content/project.tar.gz")
    if archive.is_file():
        with tarfile.open(archive, "r:gz") as tar:
            names = tar.getnames()
        print(f"Uploaded archive OK: {archive} ({len(names)} members)")
    else:
        print(f"Uploaded archive not found at {archive}")

    # Disk space summary
    usage = shutil.disk_usage("/content" if Path("/content").exists() else os.getcwd())
    print(f"Disk free: {usage.free / (1024**3):.1f} GiB / total: {usage.total / (1024**3):.1f} GiB")


if __name__ == "__main__":
    main()
