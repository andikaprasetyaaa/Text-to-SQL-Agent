# Colab Session: t2s-check

## Session Created: 2026-12-31 12:18:01
- Endpoint: `gpu-t4-s-usc1a0-1g5ehbnqp6u0`

*File Operation*: `upload` on `/content/project.tar.gz`

## Session Created: 2026-12-31 12:19:05
- Endpoint: `gpu-t4-s-usw1b1-3o5dmy42yxol4`

*File Operation*: `upload` on `/content/project.tar.gz`

## Session Created: 2026-12-31 12:19:57
- Endpoint: `gpu-t4-s-usc1b1-86n4hbpd6i2t`

*File Operation*: `upload` on `/content/project.tar.gz`

### Execution (2026-12-31 12:20:06)
```python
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

```

**Output**:
```
=== COLAB RUNTIME CHECK (FASE 0) ===
Python: 3.13.18 (Linux-6.6.159+-x86_64-with-glibc2.39)
CWD: /content
nvidia-smi rc=0: Tesla T4, 15360 MiB, 580.82.07
```

**Output**:
```
torch: 2.14.1+cu130, cuda_available=True, device=Tesla T4
Drive mounted (/content/drive/MyDrive): False
Uploaded archive OK: /content/project.tar.gz (30 members)
Disk free: 235.6 GiB / total: 235.7 GiB
```

