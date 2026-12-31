"""Create a clean, secret-free project tarball for Colab upload (PRD §6)."""

from __future__ import annotations

import re
import tarfile
from pathlib import Path

INCLUDED_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "PRD.md",
    "Makefile",
    ".python-version",
)

INCLUDED_DIRS: tuple[str, ...] = (
    "configs",
    "src",
    "scripts",
)

EXCLUDED_ROOT_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "data",
        "dist",
        "mlruns",
        "mlartifacts",
        "wandb",
    }
)

EXCLUDED_ANYWHERE_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".ipynb_checkpoints",
    }
)

EXCLUDED_SUFFIXES: tuple[str, ...] = (
    ".pyc",
    ".pyo",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".parquet",
    ".tar.gz",
    ".log",
)

SECRET_PATTERN = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")


def _is_excluded(path: Path) -> bool:
    """Return True if path must never enter dist/project.tar.gz."""
    if path.parts and path.parts[0] in EXCLUDED_ROOT_DIRS:
        return True
    for part in path.parts:
        if part in EXCLUDED_ANYWHERE_NAMES or part.startswith(".env"):
            return True
    name = path.name
    return any(name.endswith(suffix) for suffix in EXCLUDED_SUFFIXES)


def _check_no_secrets(path: Path) -> None:
    """Fail fast if a text file accidentally contains a Hugging Face token."""
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return
    if SECRET_PATTERN.search(text):
        raise ValueError(f"Potential Hugging Face token detected in {path}; aborting package.")


def build_package(repo_root: Path, output_path: Path) -> list[str]:
    """Package project source and configs into a reproducible .tar.gz archive."""
    repo_root = repo_root.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    files_to_pack: list[Path] = []

    for filename in INCLUDED_FILES:
        candidate = repo_root / filename
        if candidate.is_file() and not _is_excluded(candidate.relative_to(repo_root)):
            files_to_pack.append(candidate)

    for dirname in INCLUDED_DIRS:
        base = repo_root / dirname
        if not base.is_dir():
            continue
        for candidate in sorted(base.rglob("*")):
            if not candidate.is_file():
                continue
            rel = candidate.relative_to(repo_root)
            if not _is_excluded(rel):
                files_to_pack.append(candidate)

    archived_members: list[str] = []
    with tarfile.open(output_path, mode="w:gz") as tar:
        for file_path in sorted(files_to_pack):
            _check_no_secrets(file_path)
            rel_posix = file_path.relative_to(repo_root).as_posix()
            tar.add(file_path, arcname=rel_posix, recursive=False)
            archived_members.append(rel_posix)

    return archived_members


def main() -> None:
    """CLI entrypoint for `make package`."""
    repo_root = Path.cwd()
    output_path = repo_root / "dist" / "project.tar.gz"
    members = build_package(repo_root, output_path)
    size_kb = output_path.stat().st_size / 1024.0
    print(f"Created {output_path} ({len(members)} files, {size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
