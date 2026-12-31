"""Package versioned Parquet splits + SQLite DBs into dist/dataset_<v>.tar.gz for Colab/Drive."""

from __future__ import annotations

import tarfile
from pathlib import Path

from t2s.config import load_data_config


def build_dataset_bundle(repo_root: Path, version: str, output_path: Path) -> int:
    """Bundle processed Parquet files and Spider SQLite DBs into a single tar.gz archive."""
    processed_dir = repo_root / "data" / "processed" / version
    sqlite_dir = repo_root / "data" / "raw" / "spider" / "database"
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"Processed dataset directory missing: {processed_dir}")
    if not sqlite_dir.is_dir():
        raise FileNotFoundError(f"SQLite databases directory missing: {sqlite_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(output_path, mode="w:gz") as tar:
        for file_path in sorted(processed_dir.rglob("*")):
            if file_path.is_file():
                arcname = f"processed/{version}/{file_path.relative_to(processed_dir).as_posix()}"
                tar.add(file_path, arcname=arcname, recursive=False)
                count += 1
        for db_file in sorted(sqlite_dir.rglob("*.sqlite")):
            if db_file.is_file():
                arcname = f"database/{db_file.relative_to(sqlite_dir).as_posix()}"
                tar.add(db_file, arcname=arcname, recursive=False)
                count += 1
    return count


def main() -> None:
    """CLI entrypoint for `make package-dataset`."""
    cfg = load_data_config(Path("configs/data.yaml"))
    repo_root = Path.cwd()
    out = repo_root / "dist" / f"dataset_{cfg.dataset_version}.tar.gz"
    meta_file = repo_root / "data" / "processed" / cfg.dataset_version / "metadata.json"
    if out.is_file() and meta_file.is_file() and out.stat().st_mtime >= meta_file.stat().st_mtime:
        size_mb = out.stat().st_size / (1024**2)
        print(f"Up to date: {out} ({size_mb:.1f} MiB)")
        return
    meta_file = repo_root / "data" / "processed" / cfg.dataset_version / "metadata.json"
    if out.is_file() and meta_file.is_file() and out.stat().st_mtime >= meta_file.stat().st_mtime:
        size_mb = out.stat().st_size / (1024**2)
        print(f"Up to date: {out} ({size_mb:.1f} MiB)")
        return
    n_files = build_dataset_bundle(repo_root, cfg.dataset_version, out)
    size_mb = out.stat().st_size / (1024**2)
    print(f"Created {out} ({n_files} files, {size_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
