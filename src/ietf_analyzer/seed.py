"""Seed snapshots: export a publishable copy of the database, verify it, pull one.

A seed is the SQLite database without anything that is private to one
installation (LLM response cache, generated drafts, proposals, notes, run
logs). It is what a fresh install starts from and what the scheduled update
publishes.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import httpx

# Tables whose rows never leave the installation that produced them.
PRIVATE_TABLES = (
    "llm_cache",
    "generated_drafts",
    "generation_runs",
    "proposal_gaps",
    "proposals",
    "blog_drafts",
    "annotations",
    "monitor_runs",
)

# Sources whose full text may be redistributed with the seed.
DEFAULT_TEXT_SOURCES = ("ietf", "w3c")


class SeedError(Exception):
    """A seed could not be exported, verified or installed."""


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def stats(db_path: str | Path) -> dict:
    """Counts that describe a database, for meta.json and for verification."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = _tables(conn)

        def count(sql: str) -> int:
            return conn.execute(sql).fetchone()[0] or 0

        by_source = dict(conn.execute("SELECT source, COUNT(*) FROM drafts GROUP BY source"))
        return {
            "drafts": count("SELECT COUNT(*) FROM drafts"),
            "drafts_by_source": by_source,
            "drafts_with_text": count("SELECT COUNT(*) FROM drafts WHERE full_text IS NOT NULL"),
            "authors": count("SELECT COUNT(*) FROM authors") if "authors" in tables else 0,
            "embeddings": count("SELECT COUNT(*) FROM embeddings") if "embeddings" in tables else 0,
            # IETF only: the other sources store dates in other formats, which do not compare.
            "latest_draft_time": conn.execute(
                "SELECT MAX(time) FROM drafts WHERE source = 'ietf' AND time != ''"
            ).fetchone()[0],
        }
    finally:
        conn.close()


def verify(db_path: str | Path, min_drafts: int = 0) -> dict:
    """Check that a database is intact and holds at least ``min_drafts`` drafts."""
    path = Path(db_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise SeedError(f"{path} does not exist or is empty")
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            result = conn.execute("PRAGMA integrity_check").fetchone()[0]
            has_drafts = "drafts" in _tables(conn)
        finally:
            conn.close()
    except sqlite3.DatabaseError as e:
        raise SeedError(f"{path} is not a readable SQLite database: {e}") from e
    if result != "ok":
        raise SeedError(f"{path} failed the integrity check: {result}")
    if not has_drafts:
        raise SeedError(f"{path} has no drafts table")
    found = stats(path)
    if found["drafts"] < min_drafts:
        raise SeedError(
            f"{path} holds {found['drafts']} drafts, fewer than the required {min_drafts}"
        )
    return found


def export_seed(
    src_db: str | Path,
    out_db: str | Path,
    text_sources: tuple[str, ...] = DEFAULT_TEXT_SOURCES,
) -> dict:
    """Write a publishable copy of ``src_db`` to ``out_db`` and return its stats."""
    out = Path(out_db)
    if out.resolve() == Path(src_db).resolve():
        raise SeedError("the seed must be written to a different file than the database")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    # The backup API copies a consistent snapshot even while the source is in WAL mode.
    src = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    dst = sqlite3.connect(out)
    try:
        src.backup(dst)
    finally:
        src.close()

    try:
        present = _tables(dst)
        for table in PRIVATE_TABLES:
            if table in present:
                dst.execute(f'DELETE FROM "{table}"')
        if text_sources:
            marks = ",".join("?" for _ in text_sources)
            dst.execute(
                f"UPDATE drafts SET full_text = NULL WHERE source NOT IN ({marks})",
                text_sources,
            )
        else:
            dst.execute("UPDATE drafts SET full_text = NULL")
        dst.commit()
        dst.execute("PRAGMA journal_mode=DELETE")
        dst.execute("VACUUM")
        dst.commit()
    finally:
        dst.close()
    return verify(out)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_meta(db_path: str | Path, meta_path: str | Path) -> dict:
    """Write the stats of ``db_path`` plus a timestamp to ``meta_path``."""
    meta = stats(db_path)
    meta["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    Path(meta_path).parent.mkdir(parents=True, exist_ok=True)
    Path(meta_path).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta


def install_seed(seed_db: str | Path, dest_db: str | Path, backup: bool = True) -> Path | None:
    """Put a verified seed in place of ``dest_db``. Returns the backup path, if one was made."""
    dest = Path(dest_db)
    dest.parent.mkdir(parents=True, exist_ok=True)
    backup_path = None
    if dest.exists() and backup:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        backup_path = dest.with_name(f"{dest.name}.bak-{stamp}")
        # Copy through SQLite so pages still in the WAL end up in the backup.
        old = sqlite3.connect(f"file:{dest}?mode=ro", uri=True)
        bak = sqlite3.connect(backup_path)
        try:
            old.backup(bak)
        finally:
            old.close()
            bak.close()
    # A WAL or SHM file left from the old database would be applied to the new one.
    for suffix in ("-wal", "-shm"):
        stale = dest.with_name(dest.name + suffix)
        if stale.exists():
            stale.unlink()
    staged = dest.with_name(dest.name + ".incoming")
    shutil.copyfile(seed_db, staged)
    os.replace(staged, dest)
    return backup_path


def pull_seed(url: str, dest_db: str | Path, backup: bool = True, min_drafts: int = 1) -> dict:
    """Download a seed (``.db`` or ``.db.gz``), check it and install it at ``dest_db``.

    ``<url>.sha256`` must exist and match. Nothing is replaced unless the
    download passes the checksum and the integrity check.
    """
    dest = Path(dest_db)
    dest.parent.mkdir(parents=True, exist_ok=True)
    download = dest.with_name(dest.name + ".download")
    unpacked = dest.with_name(dest.name + ".unpacked")
    try:
        with httpx.Client(follow_redirects=True, timeout=120) as client:
            resp = client.get(url + ".sha256")
            if resp.status_code != 200:
                raise SeedError(f"no checksum at {url}.sha256 (HTTP {resp.status_code})")
            expected = resp.text.split()[0].lower() if resp.text.split() else ""
            with client.stream("GET", url) as stream:
                if stream.status_code != 200:
                    raise SeedError(f"download of {url} failed (HTTP {stream.status_code})")
                with open(download, "wb") as f:
                    for chunk in stream.iter_bytes(1 << 20):
                        f.write(chunk)
        actual = sha256_file(download)
        if actual != expected:
            raise SeedError(f"checksum mismatch for {url}: expected {expected}, got {actual}")

        if url.endswith(".gz"):
            with gzip.open(download, "rb") as src, open(unpacked, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            candidate = unpacked
        else:
            candidate = download
        found = verify(candidate, min_drafts=min_drafts)
        found["backup"] = str(install_seed(candidate, dest, backup=backup) or "")
        return found
    except httpx.HTTPError as e:
        raise SeedError(f"download of {url} failed: {e}") from e
    finally:
        for tmp in (download, unpacked):
            if tmp.exists():
                tmp.unlink()
