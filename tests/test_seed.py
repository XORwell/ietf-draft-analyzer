"""Tests for seed export, verification, install and pull, and the free update command."""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from dataclasses import replace
from unittest.mock import patch

import httpx
import pytest
from click.testing import CliRunner

from ietf_analyzer import seed
from ietf_analyzer.cli import main


def _add_private_rows(db):
    db.conn.execute(
        "INSERT INTO annotations (draft_name, note, tags, updated_at) VALUES (?, ?, ?, ?)",
        ("draft-alpha-agent-comm", "private note", "[]", "2026-01-01"),
    )
    db.conn.commit()


def _rows(path, sql):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


# ── export / verify ───────────────────────────────────────────────────


def test_export_drops_private_rows_and_keeps_drafts(seeded_db, tmp_path):
    _add_private_rows(seeded_db)
    out = tmp_path / "seed.db"

    found = seed.export_seed(seeded_db.db_path, out)

    assert found["drafts"] == 5
    assert _rows(out, "SELECT COUNT(*) FROM annotations") == [(0,)]
    assert _rows(out, "SELECT COUNT(*) FROM ratings")[0][0] > 0
    # The source database is untouched.
    assert seeded_db.conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1


def test_export_removes_text_of_sources_not_allowed(seeded_db, tmp_path):
    seeded_db.conn.execute("UPDATE drafts SET full_text = 'body', source = 'ietf'")
    seeded_db.conn.execute(
        "UPDATE drafts SET source = 'iso' WHERE name = 'draft-alpha-agent-comm'"
    )
    seeded_db.conn.commit()
    out = tmp_path / "seed.db"

    seed.export_seed(seeded_db.db_path, out, text_sources=("ietf",))

    texts = dict(_rows(out, "SELECT source, COUNT(full_text) FROM drafts GROUP BY source"))
    assert texts == {"ietf": 4, "iso": 0}


def test_export_refuses_to_overwrite_the_database(seeded_db):
    with pytest.raises(seed.SeedError):
        seed.export_seed(seeded_db.db_path, seeded_db.db_path)


def test_verify_rejects_too_few_drafts_and_garbage(seeded_db, tmp_path):
    seeded_db.conn.commit()
    assert seed.verify(seeded_db.db_path, min_drafts=5)["drafts"] == 5
    with pytest.raises(seed.SeedError, match="fewer than"):
        seed.verify(seeded_db.db_path, min_drafts=6)

    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"not a database" * 100)
    with pytest.raises(seed.SeedError):
        seed.verify(garbage)
    with pytest.raises(seed.SeedError):
        seed.verify(tmp_path / "missing.db")


# ── install / pull ────────────────────────────────────────────────────


def _serve(monkeypatch, files: dict[str, bytes]):
    """Make seed.pull_seed see ``files`` (url -> body) instead of the network."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = files.get(str(request.url))
        return httpx.Response(200, content=body) if body is not None else httpx.Response(404)

    real_client = httpx.Client
    monkeypatch.setattr(
        seed.httpx, "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )


def test_pull_installs_gzipped_seed_and_keeps_backup(seeded_db, tmp_path, monkeypatch):
    seed_file = tmp_path / "seed.db"
    seed.export_seed(seeded_db.db_path, seed_file)
    packed = gzip.compress(seed_file.read_bytes())
    url = "https://example.org/seed.db.gz"
    _serve(monkeypatch, {
        url: packed,
        url + ".sha256": (hashlib.sha256(packed).hexdigest() + "  seed.db.gz\n").encode(),
    })
    dest = tmp_path / "live" / "drafts.db"
    dest.parent.mkdir()
    conn = sqlite3.connect(dest)
    conn.execute("CREATE TABLE old (x)")
    conn.commit()
    conn.close()

    found = seed.pull_seed(url, dest)

    assert found["drafts"] == 5
    assert seed.verify(dest)["drafts"] == 5
    assert _rows(found["backup"], "SELECT name FROM sqlite_master") == [("old",)]
    assert sorted(p.name for p in dest.parent.iterdir() if "bak" not in p.name) == ["drafts.db"]


def test_pull_leaves_database_alone_on_checksum_mismatch(seeded_db, tmp_path, monkeypatch):
    seed_file = tmp_path / "seed.db"
    seed.export_seed(seeded_db.db_path, seed_file)
    url = "https://example.org/seed.db"
    _serve(monkeypatch, {url: seed_file.read_bytes(), url + ".sha256": b"0" * 64})
    dest = tmp_path / "drafts.db"
    dest.write_bytes(b"current")

    with pytest.raises(seed.SeedError, match="checksum mismatch"):
        seed.pull_seed(url, dest)

    assert dest.read_bytes() == b"current"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith("drafts.db")] == ["drafts.db"]


def test_pull_requires_a_checksum_file(tmp_path, monkeypatch):
    url = "https://example.org/seed.db"
    _serve(monkeypatch, {url: b"anything"})
    with pytest.raises(seed.SeedError, match="no checksum"):
        seed.pull_seed(url, tmp_path / "drafts.db")


# ── re-fetch must not erase analysis results ──────────────────────────


def test_refetch_without_categories_keeps_stored_ones(tmp_db, sample_draft):
    tmp_db.upsert_draft(sample_draft)
    tmp_db.upsert_draft(replace(sample_draft, rev="03", categories=[], tags=[]))

    stored = tmp_db.get_draft(sample_draft.name)
    assert stored.rev == "03"
    assert stored.categories == sample_draft.categories
    assert stored.tags == sample_draft.tags


def test_drafts_without_text_can_be_limited_to_one_source(tmp_db, sample_draft):
    tmp_db.upsert_draft(replace(sample_draft, name="draft-a", full_text=None))
    tmp_db.upsert_draft(replace(sample_draft, name="iso-b", full_text=None, source="iso"))

    assert [d.name for d in tmp_db.drafts_without_text(source="ietf")] == ["draft-a"]
    assert len(tmp_db.drafts_without_text()) == 2


# ── CLI ───────────────────────────────────────────────────────────────


@pytest.fixture
def cli(seeded_db):
    seeded_db.conn.commit()
    with patch("ietf_analyzer.cli.Config.load", return_value=seeded_db.config):
        yield CliRunner(), seeded_db


def test_update_dry_run_without_ollama_fetches_nothing(cli):
    runner, db = cli
    with patch("ietf_analyzer.commands.data._ollama_models", return_value=None), \
            patch("ietf_analyzer.fetcher.Fetcher") as fetcher:
        result = runner.invoke(main, ["update", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "DRY RUN" in result.output
    assert "Ollama not reachable" in result.output
    fetcher.assert_not_called()


def test_update_require_ollama_fails_when_unreachable(cli):
    runner, _ = cli
    with patch("ietf_analyzer.commands.data._ollama_models", return_value=None):
        result = runner.invoke(main, ["update", "--require-ollama", "--dry-run"])
    assert result.exit_code == 1


def test_update_without_ollama_runs_free_steps_and_writes_meta(cli, tmp_path):
    runner, db = cli
    meta = tmp_path / "meta.json"
    with patch("ietf_analyzer.commands.data._ollama_models", return_value=None), \
            patch("ietf_analyzer.fetcher.Fetcher") as fetcher, \
            patch("ietf_analyzer.authors.AuthorNetwork.fetch_all_authors", return_value=0) as authors, \
            patch("ietf_analyzer.classifier.Classifier") as classifier, \
            patch("ietf_analyzer.embeddings.Embedder") as embedder:
        fetcher.return_value.search_drafts.return_value = []
        fetcher.return_value.download_texts.return_value = {}
        result = runner.invoke(main, ["update", "--meta", str(meta)])

    assert result.exit_code == 0, result.output
    fetcher.return_value.search_drafts.assert_called_once()
    authors.assert_called_once_with(source="ietf")
    # the newest seeded draft is from 2025-05-30; the delta starts 30 days earlier
    assert fetcher.return_value.search_drafts.call_args.kwargs["since"] == "2025-04-30"
    classifier.assert_not_called()
    embedder.assert_not_called()
    assert json.loads(meta.read_text())["drafts"] == 5


def test_data_export_and_verify_commands(cli, tmp_path):
    runner, _ = cli
    out = tmp_path / "seed.db"

    exported = runner.invoke(main, ["data", "export-seed", str(out)])
    assert exported.exit_code == 0, exported.output

    ok = runner.invoke(main, ["data", "verify", str(out), "--min-drafts", "5"])
    assert ok.exit_code == 0, ok.output
    too_few = runner.invoke(main, ["data", "verify", str(out), "--min-drafts", "6"])
    assert too_few.exit_code == 1
