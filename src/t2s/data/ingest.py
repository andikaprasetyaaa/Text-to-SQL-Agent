"""Automated data ingestion with SHA-256 manifest tracking (PRD §2, §3.1)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from t2s.config import DataConfig
from t2s.logging import get_git_commit, get_logger

logger = get_logger(__name__)

HTTP_HEADERS = {"User-Agent": "text2sql-id/0.1.0 (Indonesian Text-to-SQL benchmark pipeline)"}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(url: str, dest: Path, timeout_seconds: float = 120.0) -> int:
    """Stream-download a URL to destination atomically via a temporary file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    bytes_written = 0
    with (
        httpx.stream(
            "GET",
            url,
            headers=HTTP_HEADERS,
            follow_redirects=True,
            timeout=timeout_seconds,
        ) as response,
        tmp_path.open("wb") as out_file,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes(chunk_size=1024 * 1024):
            out_file.write(chunk)
            bytes_written += len(chunk)
    tmp_path.replace(dest)
    return bytes_written


def _try_fetch_dataverse_metadata(
    base_url: str, doi: str, timeout_seconds: float = 20.0
) -> dict[str, Any]:
    """Probe Harvard Dataverse API for DOI metadata without silent failure."""
    url = f"{base_url.rstrip('/')}/api/datasets/:persistentId/"
    try:
        resp = httpx.get(
            url,
            params={"persistentId": doi},
            headers=HTTP_HEADERS,
            follow_redirects=True,
            timeout=timeout_seconds,
        )
        if resp.status_code == 200:
            payload = resp.json()
            if isinstance(payload, dict) and "data" in payload:
                return {"status": "ok", "http_status": 200, "data": payload["data"]}
        return {
            "status": "unavailable",
            "http_status": resp.status_code,
            "reason": f"HTTP {resp.status_code} from {url}",
        }
    except httpx.HTTPError as exc:
        return {"status": "unavailable", "http_status": None, "reason": str(exc)}


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> list[str]:
    """Extract a zip archive while blocking path traversal attacks."""
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest_path = (resolved_target / member.filename).resolve()
            if not str(dest_path).startswith(str(resolved_target)):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
            zf.extract(member, resolved_target)
            extracted.append(member.filename)
    return extracted


def _normalize_spider_extract_layout(spider_dir: Path) -> Path:
    """Locate the directory containing SQLite databases after extracting Spider zip."""
    candidates = [
        spider_dir / "database",
        spider_dir / "spider" / "database",
        spider_dir / "spider_data" / "database",
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.rglob("*.sqlite")):
            return candidate
    found = list(spider_dir.rglob("*.sqlite"))
    if not found:
        raise FileNotFoundError(f"No .sqlite files found under {spider_dir}")
    return found[0].parent.parent


def _record_artifact(
    path: Path,
    source_url: str,
    role: str,
    license_note: str,
) -> dict[str, Any]:
    """Build manifest entry for a single downloaded/extracted file."""
    return {
        "path": path.as_posix(),
        "role": role,
        "source_url": source_url,
        "license": license_note,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }


def _download_with_mirrors(urls: list[str], dest: Path) -> str:
    """Try mirror URLs in order and return the URL that succeeded."""
    errors: list[str] = []
    for url in urls:
        try:
            logger.info("downloading_file", url=url, dest=str(dest))
            _download_file(url, dest)
            return url
        except httpx.HTTPError as exc:
            logger.warning("mirror_download_failed", url=url, error=str(exc))
            errors.append(f"{url}: {exc}")
    raise RuntimeError(f"All mirrors failed for {dest}: {'; '.join(errors)}")


def ingest_datasets(cfg: DataConfig, force: bool = False) -> dict[str, Any]:
    """Download IDSpider and Spider SQLite datasets and write data/manifest.json."""
    raw_dir = cfg.paths.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    archives_dir = raw_dir / "archives"
    idspider_dir = raw_dir / "idspider"
    spider_en_dir = raw_dir / "spider_en"
    spider_dir = raw_dir / "spider"

    # 1. Probe primary Harvard Dataverse DOI and record status transparently
    dataverse_probe = _try_fetch_dataverse_metadata(
        cfg.idspider.dataverse_base_url, cfg.idspider.doi
    )
    logger.info("dataverse_probe", status=dataverse_probe["status"], doi=cfg.idspider.doi)

    artifacts: list[dict[str, Any]] = []

    # 2. Download IDSpider questions+SQL zip (author official release fallback when Dataverse 429)
    idspider_zip = archives_dir / "train-validation-question-idspider.zip"
    if force or not idspider_zip.is_file():
        _download_file(cfg.idspider.fallback_idspider_zip_url, idspider_zip)
    if force or not (idspider_dir / "train.json").is_file():
        _safe_extract_zip(idspider_zip, idspider_dir)

    idspider_license = (
        "Inherits original Spider CC BY-SA 4.0 license; "
        "conversion repository airlab-unsri/Spider-Dataset-Conversion-Indonesian is MIT; "
        "Harvard Dataverse doi:10.7910/DVN/C5AO0A lists CC0/Spider derivative terms"
    )
    artifacts.append(
        _record_artifact(
            idspider_zip,
            cfg.idspider.fallback_idspider_zip_url,
            "idspider_archive",
            idspider_license,
        )
    )
    for split_file in sorted(idspider_dir.glob("*.json")):
        artifacts.append(
            _record_artifact(
                split_file,
                cfg.idspider.fallback_idspider_zip_url,
                f"idspider_{split_file.stem}",
                idspider_license,
            )
        )

    # 3. Download aligned original Spider English questions+SQL for translation audit (PRD §3.2)
    spider_q_zip = archives_dir / "train-validation-question-spider.zip"
    if force or not spider_q_zip.is_file():
        _download_file(cfg.idspider.fallback_spider_questions_zip_url, spider_q_zip)
    if force or not (spider_en_dir / "train.json").is_file():
        _safe_extract_zip(spider_q_zip, spider_en_dir)

    spider_license = "CC BY-SA 4.0 (Yale Spider benchmark)"
    artifacts.append(
        _record_artifact(
            spider_q_zip,
            cfg.idspider.fallback_spider_questions_zip_url,
            "spider_en_reference_archive",
            spider_license,
        )
    )
    for split_file in sorted(spider_en_dir.glob("*.json")):
        artifacts.append(
            _record_artifact(
                split_file,
                cfg.idspider.fallback_spider_questions_zip_url,
                f"spider_en_{split_file.stem}",
                spider_license,
            )
        )

    # 4. Download Spider SQLite databases archive
    spider_zip = archives_dir / "spider.zip"
    spider_source_url = cfg.spider.spider_zip_urls[0]
    if force or not spider_zip.is_file():
        spider_source_url = _download_with_mirrors(cfg.spider.spider_zip_urls, spider_zip)

    sqlite_dir = cfg.paths.sqlite_dir
    if force or not (sqlite_dir.is_dir() and any(sqlite_dir.rglob("*.sqlite"))):
        _safe_extract_zip(spider_zip, spider_dir)
        detected_db_dir = _normalize_spider_extract_layout(spider_dir)
        if detected_db_dir.resolve() != sqlite_dir.resolve():
            # Create normalized copy/move if archive nested under spider/spider/database
            sqlite_dir.parent.mkdir(parents=True, exist_ok=True)
            if not sqlite_dir.exists():
                detected_db_dir.rename(sqlite_dir)

    sqlite_files = sorted(sqlite_dir.rglob("*.sqlite"))
    artifacts.append(
        _record_artifact(
            spider_zip,
            spider_source_url,
            "spider_sqlite_archive",
            spider_license,
        )
    )

    # Also record tables.json if present anywhere under spider_dir
    tables_candidates = sorted(spider_dir.rglob("tables.json"))
    for tables_file in tables_candidates[:1]:
        artifacts.append(
            _record_artifact(
                tables_file,
                spider_source_url,
                "spider_tables_schema",
                spider_license,
            )
        )

    manifest: dict[str, Any] = {
        "dataset_version": cfg.dataset_version,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": get_git_commit(),
        "idspider_doi": cfg.idspider.doi,
        "dataverse_probe": {
            "status": dataverse_probe["status"],
            "http_status": dataverse_probe.get("http_status"),
            "reason": dataverse_probe.get("reason"),
            "fallback_used": dataverse_probe["status"] != "ok",
            "fallback_provenance": (
                "Official author GitHub release (mfazrinizar/mfazrinizar v1.0.0), "
                "linked from airlab-unsri/Spider-Dataset-Conversion-Indonesian README.md"
            ),
        },
        "sqlite_database_count": len(sqlite_files),
        "sqlite_dir": sqlite_dir.as_posix(),
        "artifacts": artifacts,
    }

    cfg.paths.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "ingest_completed",
        manifest=str(cfg.paths.manifest_path),
        artifact_count=len(artifacts),
        sqlite_db_count=len(sqlite_files),
    )
    return manifest
