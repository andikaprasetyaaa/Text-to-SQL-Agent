"""Atomic Google Drive publishing, SHA-256 checksums, checkpoint discovery, and rclone fallback."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from t2s.logging import get_logger

logger = get_logger(__name__)

_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")


@dataclass(frozen=True)
class DriveLayout:
    """Canonical Google Drive layout defined by PRD §7."""

    root: Path

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    def dataset_version_dir(self, version: str) -> Path:
        return self.datasets_dir / version

    def run_checkpoint_dir(self, run_id: str) -> Path:
        return self.checkpoints_dir / run_id

    def run_model_dir(self, run_id: str) -> Path:
        return self.models_dir / run_id

    def ensure_dirs(self) -> None:
        """Create standard directory hierarchy."""
        for directory in (
            self.datasets_dir,
            self.checkpoints_dir,
            self.models_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_checksums(directory: Path, manifest_name: str = "checksums.sha256") -> dict[str, str]:
    """Compute SHA-256 checksums for all files inside `directory` and write manifest."""
    directory = directory.resolve()
    checksums: dict[str, str] = {}
    lines: list[str] = []
    for file_path in sorted(directory.rglob("*")):
        if not file_path.is_file() or file_path.name == manifest_name:
            continue
        rel = file_path.relative_to(directory).as_posix()
        digest = sha256_file(file_path)
        checksums[rel] = digest
        lines.append(f"{digest}  {rel}")

    manifest_path = directory / manifest_name
    manifest_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return checksums


def verify_checksums(
    directory: Path, manifest_name: str = "checksums.sha256"
) -> tuple[bool, list[str]]:
    """Verify every file listed in `checksums.sha256` exists and matches its SHA-256 digest."""
    directory = directory.resolve()
    manifest_path = directory / manifest_name
    if not manifest_path.is_file():
        return False, [f"Missing checksum manifest: {manifest_path}"]

    errors: list[str] = []
    lines = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        return False, ["Checksum manifest is empty"]

    for line in lines:
        parts = line.split("  ", maxsplit=1)
        if len(parts) != 2:
            errors.append(f"Malformed checksum line: {line}")
            continue
        expected_hash, rel_posix = parts
        target = directory / rel_posix
        if not target.is_file():
            errors.append(f"Missing file: {rel_posix}")
            continue
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            errors.append(
                f"Checksum mismatch for {rel_posix}: expected={expected_hash}, actual={actual_hash}"
            )
    return len(errors) == 0, errors


def flush_filesystem() -> None:
    """Flush OS filesystem buffers (important before stopping Colab Drive mount)."""
    sync_fn = getattr(os, "sync", None)
    if callable(sync_fn):
        sync_fn()


def is_google_drive_mounted(drive_root: Path) -> bool:
    """Return True if `drive_root` sits on an actually mounted Google Drive volume."""
    posix = drive_root.as_posix()
    if not posix.startswith("/content/drive"):
        return False
    return os.path.ismount("/content/drive") or Path("/content/drive/MyDrive").is_dir()


def resolve_storage_root(
    configured_root: Path,
    fallback_root: Path = Path("/content/t2s_artifacts/text2sql-id"),
) -> tuple[Path, bool]:
    """Resolve persistent storage root without creating a fake `/content/drive` directory.

    Returns `(resolved_root, is_mounted_google_drive)`. When `configured_root` targets
    `/content/drive/...` but Drive was not mounted interactively, falls back cleanly to
    `fallback_root` so artifacts can be downloaded via `colab download` + `rclone` (PRD §7).
    """
    posix = configured_root.as_posix()
    if posix.startswith("/content/drive"):
        if is_google_drive_mounted(configured_root):
            return configured_root, True
        logger.warning(
            "drive_not_mounted_using_local_fallback",
            configured=str(configured_root),
            fallback=str(fallback_root),
        )
        return fallback_root, False
    return configured_root, False


def atomic_publish_directory(
    staging_source_dir: Path,
    final_dest_dir: Path,
    overwrite: bool = False,
) -> dict[str, str]:
    """Publish a directory atomically: copy to tmp -> write & verify checksums -> rename -> flush.

    Guarantees PRD §7 invariant: `final_dest_dir` is never left half-written.
    """
    staging_source_dir = staging_source_dir.resolve()
    final_dest_dir = final_dest_dir.resolve()
    if not staging_source_dir.is_dir():
        raise FileNotFoundError(f"Staging directory does not exist: {staging_source_dir}")

    final_dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_dest_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Final destination already exists (set overwrite=True to replace): {final_dest_dir}"
        )

    tmp_dir = final_dest_dir.parent / f".{final_dest_dir.name}.tmp-{uuid.uuid4().hex[:8]}"
    backup_dir: Path | None = None
    try:
        shutil.copytree(staging_source_dir, tmp_dir)
        checksums = write_checksums(tmp_dir)
        ok, errors = verify_checksums(tmp_dir)
        if not ok:
            raise RuntimeError(f"Staging checksum verification failed: {errors}")

        flush_filesystem()

        if final_dest_dir.exists() and overwrite:
            backup_dir = (
                final_dest_dir.parent / f".{final_dest_dir.name}.bak-{uuid.uuid4().hex[:8]}"
            )
            os.replace(final_dest_dir, backup_dir)

        os.replace(tmp_dir, final_dest_dir)
        flush_filesystem()

        # Re-verify after atomic rename on destination filesystem
        ok_final, errors_final = verify_checksums(final_dest_dir)
        if not ok_final:
            raise RuntimeError(f"Post-rename checksum verification failed: {errors_final}")

        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        logger.info(
            "atomic_publish_succeeded",
            dest=str(final_dest_dir),
            file_count=len(checksums),
        )
        return checksums
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists() and not final_dest_dir.exists():
            os.replace(backup_dir, final_dest_dir)
        raise


def find_latest_checkpoint(checkpoint_root: Path) -> Path | None:
    """Return the highest-step `checkpoint-<N>` directory inside `checkpoint_root` for --resume."""
    if not checkpoint_root.is_dir():
        return None
    best_step = -1
    best_path: Path | None = None
    for child in checkpoint_root.iterdir():
        if not child.is_dir():
            continue
        match = _CHECKPOINT_RE.match(child.name)
        if match:
            step = int(match.group(1))
            if step > best_step:
                best_step = step
                best_path = child
    return best_path


def sync_via_rclone(local_dir: Path, remote_spec: str) -> None:
    """Fallback Drive upload via rclone when Colab Drive mount is unavailable (PRD §7)."""
    rclone_bin = shutil.which("rclone")
    if not rclone_bin:
        raise FileNotFoundError("rclone binary not found on PATH for Drive fallback upload")
    subprocess.run(
        [rclone_bin, "copy", str(local_dir), remote_spec, "--checksum", "--progress"],
        check=True,
    )
