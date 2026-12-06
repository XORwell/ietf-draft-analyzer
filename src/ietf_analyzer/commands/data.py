"""Update and seed commands: the part of the pipeline that costs nothing."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import click
import httpx

from .common import console, pass_cfg_db
from .. import seed as seed_mod


def register(main):
    """Register the update and data commands with the main CLI group."""
    main.add_command(update)
    main.add_command(data)
    main.add_command(site)
    main.add_command(categorize)


def _ollama_models(url: str) -> set[str] | None:
    """Names of the models an Ollama server offers, or None if it does not answer."""
    try:
        resp = httpx.get(url.rstrip("/") + "/api/tags", timeout=5)
        resp.raise_for_status()
        return {m["name"].split(":")[0] for m in resp.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def _delta_start(db, overlap_days: int = 30) -> str | None:
    """Date to fetch from: a month before the newest stored IETF draft, or None if there is none.

    The overlap catches drafts that were revised or indexed late.
    """
    latest = db.conn.execute(
        "SELECT MAX(time) FROM drafts WHERE source = 'ietf' AND time != ''"
    ).fetchone()[0]
    if not latest:
        return None
    try:
        newest = datetime.fromisoformat(latest.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (newest - timedelta(days=overlap_days)).date().isoformat()


# ── update ───────────────────────────────────────────────────────────────────


@click.command()
@click.option("--since", "-s", default=None, help="Only fetch drafts changed since this date (YYYY-MM-DD)")
@click.option("--full", is_flag=True, help="Fetch everything since the configured start date, not just the delta")
@click.option("--embed/--no-embed", "do_embed", default=True, help="Embed new drafts when Ollama is reachable")
@click.option("--require-ollama", is_flag=True, help="Fail instead of skipping the Ollama steps (for CI)")
@click.option("--meta", "meta_path", default=None, type=click.Path(dir_okay=False),
              help="Where to write the stats file (default: <data_dir>/meta.json)")
@click.option("--dry-run", is_flag=True, help="Show what would be done without fetching anything")
@click.pass_context
def update(ctx, since: str | None, full: bool, do_embed: bool, require_ollama: bool,
           meta_path: str | None, dry_run: bool):
    """Bring the database up to date using only free steps.

    Fetches new drafts and their text from the IETF Datatracker, fetches author
    data, and embeds new drafts with a local Ollama model. No paid API is
    called: new drafts get their categories from their nearest already analysed
    neighbours (see `ietf categorize --evaluate`); ratings and extracted ideas
    stay empty until `ietf analyze` is run with an API key.

    By default only drafts changed since shortly before the newest stored one
    are fetched; --full goes back to the configured start date.

    Without Ollama the relevance pre-filter and the embeddings are skipped, so
    every keyword match is stored.
    """
    from .fetch import fetch as fetch_cmd
    from ..authors import AuthorNetwork

    cfg, db = ctx.obj["cfg"], ctx.obj["db"]
    meta_file = Path(meta_path) if meta_path else Path(cfg.data_dir) / "meta.json"
    if since is None and not full:
        since = _delta_start(db)

    models = _ollama_models(cfg.ollama_url)
    can_embed = models is not None and cfg.ollama_embed_model.split(":")[0] in models
    can_classify = can_embed and cfg.ollama_classify_model.split(":")[0] in models
    if models is None:
        console.print(f"[yellow]Ollama not reachable at {cfg.ollama_url}[/]")
    else:
        for needed, ok in ((cfg.ollama_embed_model, can_embed), (cfg.ollama_classify_model, can_classify)):
            if not ok:
                console.print(f"[yellow]Ollama model missing: {needed}[/]")
    if require_ollama and not can_classify:
        console.print("[red]--require-ollama: Ollama with both models is needed[/]")
        sys.exit(1)

    if dry_run:
        console.print("[bold yellow]DRY RUN[/] — nothing is fetched or written")
        console.print(f"  fetch:    Datatracker since {since or cfg.fetch_since}, "
                      f"pre-filter {'on' if can_classify else 'off (stores every keyword match)'}")
        console.print(f"  text:     {len(db.drafts_without_text(limit=100000, source='ietf'))} IETF drafts without text")
        console.print(f"  groups:   {len(db.unresolved_group_uris())} working groups to look up")
        console.print(f"  authors:  {len(db.drafts_without_authors(limit=100000, source='ietf'))} "
                      "IETF drafts without author data")
        missing = len(db.drafts_without_embeddings(limit=100000))
        console.print(f"  embed:    {missing} drafts without embedding"
                      f"{'' if can_embed and do_embed else ' (skipped)'}")
        console.print(f"  meta:     {meta_file}")
        return

    console.print("[bold]1/6 Fetch drafts[/]")
    ctx.invoke(fetch_cmd, since=since, classify=can_classify)

    console.print("\n[bold]2/6 Resolve working groups[/]")
    from ..fetcher import Fetcher
    fetcher = Fetcher(cfg)
    try:
        console.print(f"  {fetcher.resolve_groups(db)} drafts updated")
    finally:
        fetcher.close()

    console.print("\n[bold]3/6 Fetch authors[/]")
    AuthorNetwork(cfg, db).fetch_all_authors(source="ietf")

    console.print("\n[bold]4/6 Embed[/]")
    if do_embed and can_embed:
        from ..embeddings import Embedder
        with Embedder(cfg, db) as embedder:
            embedder.embed_all_missing()
    else:
        console.print("[dim]skipped[/]")

    console.print("\n[bold]5/6 Categorize from embedding neighbours[/]")
    from .. import knn_categories
    console.print(f"  {knn_categories.categorize_missing(db.conn)} drafts categorized")

    console.print("\n[bold]6/6 Stats[/]")
    db.conn.commit()
    meta = seed_mod.write_meta(cfg.db_path, meta_file)
    console.print(f"  {meta['drafts']} drafts ({meta['drafts_with_text']} with text), "
                  f"{meta['authors']} authors, {meta['embeddings']} embeddings")
    console.print(f"  written to {meta_file}")


# ── categorize ───────────────────────────────────────────────────────────────


@click.command()
@click.option("--evaluate", is_flag=True,
              help="Only report leave-one-out agreement with the analysed drafts")
@pass_cfg_db
def categorize(cfg, db, evaluate: bool):
    """Give drafts without categories those of their nearest analysed neighbours (free).

    Uses the stored embeddings; no model is called. Categories from
    `ietf analyze` always take precedence over these.
    """
    from .. import knn_categories

    if evaluate:
        result = knn_categories.evaluate(db.conn)
        console.print("Leave-one-out agreement with analysed drafts "
                      "(optimistic: revisions and sibling drafts are neighbours):")
        for key, value in result.items():
            console.print(f"  {key}: {value}")
        return
    console.print(f"{knn_categories.categorize_missing(db.conn)} drafts categorized")


# ── data ─────────────────────────────────────────────────────────────────────


@click.group()
def data():
    """Seed snapshots: export, verify and pull the database."""


@data.command("export-seed")
@click.argument("output", type=click.Path(dir_okay=False))
@click.option("--text-source", "text_sources", multiple=True, default=seed_mod.DEFAULT_TEXT_SOURCES,
              show_default=True, help="Sources whose full text stays in the seed")
@pass_cfg_db
def export_seed(cfg, db, output: str, text_sources: tuple[str, ...]):
    """Write a publishable copy of the database to OUTPUT.

    Drops the LLM cache, generated drafts, proposals, blog drafts, notes and
    run logs, and removes full text of sources that may not be redistributed.
    """
    try:
        found = seed_mod.export_seed(cfg.db_path, output, tuple(text_sources))
    except seed_mod.SeedError as e:
        console.print(f"[red]{e}[/]")
        sys.exit(1)
    size_mb = Path(output).stat().st_size / 1e6
    console.print(f"Seed written to [bold]{output}[/] ({size_mb:.1f} MB, {found['drafts']} drafts)")
    console.print(f"  sha256 {seed_mod.sha256_file(output)}")


@data.command("verify")
@click.argument("path", required=False, type=click.Path(dir_okay=False))
@click.option("--min-drafts", default=0, help="Fail if the database holds fewer drafts")
@pass_cfg_db
def verify(cfg, db, path: str | None, min_drafts: int):
    """Check that a database (default: the configured one) is intact."""
    target = path or cfg.db_path
    try:
        found = seed_mod.verify(target, min_drafts=min_drafts)
    except seed_mod.SeedError as e:
        console.print(f"[red]{e}[/]")
        sys.exit(1)
    console.print(f"[green]ok[/] {target}: {found['drafts']} drafts, "
                  f"{found['authors']} authors, {found['embeddings']} embeddings")


@data.command("pull")
@click.option("--url", envvar="IETF_ANALYZER_SEED_URL", required=True,
              help="URL of a seed (.db or .db.gz); <url>.sha256 must exist. "
                   "Env: IETF_ANALYZER_SEED_URL")
@click.option("--backup/--no-backup", default=True, help="Keep the current database as .bak-<timestamp>")
@pass_cfg_db
def pull(cfg, db, url: str, backup: bool):
    """Replace the database with the latest published seed.

    Everything local that is not in the seed (notes, generated drafts, cache)
    is gone afterwards unless --backup is on.
    """
    console.print(f"Pulling seed from {url}")
    try:
        found = seed_mod.pull_seed(url, cfg.db_path, backup=backup)
    except seed_mod.SeedError as e:
        console.print(f"[red]{e}[/]")
        sys.exit(1)
    console.print(f"[green]Installed[/] {found['drafts']} drafts, {found['authors']} authors, "
                  f"{found['embeddings']} embeddings")
    if found["backup"]:
        console.print(f"  previous database kept at {found['backup']}")


# ── site ─────────────────────────────────────────────────────────────────────


@click.group()
def site():
    """Static public site (for GitHub Pages)."""


@site.command("build")
@click.argument("output", type=click.Path(file_okay=False))
@click.option("--imprint-url", default="", envvar="IETF_ANALYZER_IMPRINT_URL",
              help="Link shown in the footer as 'Imprint'. Env: IETF_ANALYZER_IMPRINT_URL")
@click.option("--repo-url", default="", help="Link shown in the footer as 'Source'")
@click.option("--contact-email", default="", envvar="IETF_ANALYZER_CONTACT_EMAIL",
              help="Contact address shown in the footer. Env: IETF_ANALYZER_CONTACT_EMAIL")
@click.option("--imprint-name", default="", envvar="IETF_ANALYZER_IMPRINT_NAME",
              help="Operator name; the site then gets its own imprint and privacy page")
@click.option("--imprint-address", default="", envvar="IETF_ANALYZER_IMPRINT_ADDRESS",
              help="Postal address, lines separated by '|'; leave out for a private, "
                   "non-commercial site. Env: IETF_ANALYZER_IMPRINT_ADDRESS")
@pass_cfg_db
def site_build(cfg, db, output: str, imprint_url: str, repo_url: str, contact_email: str,
               imprint_name: str, imprint_address: str):
    """Write the static site to OUTPUT: overview, draft list and graph views.

    Shows public Datatracker data and the assigned topics only; no ratings,
    gaps or ideas. The pages load nothing from other hosts.
    """
    from .. import site as site_mod

    db.conn.commit()
    meta = site_mod.build_site(cfg.db_path, output, imprint_url=imprint_url, repo_url=repo_url,
                               contact_email=contact_email, imprint_name=imprint_name,
                               imprint_address=imprint_address)
    console.print(f"Site written to [bold]{output}[/] ({meta['drafts']} drafts)")
    for name, (n_nodes, n_edges) in meta["graph_sizes"].items():
        console.print(f"  {name}: {n_nodes} nodes, {n_edges} links")
