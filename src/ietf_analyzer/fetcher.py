"""Datatracker API client — search, fetch metadata, download full text."""

from __future__ import annotations

import time as time_mod
from datetime import datetime, timezone

import httpx
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn

from .config import Config
from .models import Draft

API_BASE = "https://datatracker.ietf.org/api/v1"
TEXT_BASE = "https://www.ietf.org/archive/id"
SEARCH_FIELDS = ("name__contains", "abstract__contains")

console = Console()


class Fetcher:
    def __init__(self, config: Config | None = None):
        self.config = config or Config.load()
        self.client = httpx.Client(timeout=30, follow_redirects=True)
        self._group_cache: dict[str, str] = {}

    def close(self) -> None:
        self.client.close()

    # --- Search & fetch metadata ---

    def search_drafts(
        self,
        keywords: list[str] | None = None,
        since: str | None = None,
        limit_per_keyword: int | None = None,
    ) -> list[Draft]:
        """Search for drafts matching keywords. Deduplicates by name.

        Every match is fetched unless ``limit_per_keyword`` is given; a search
        that is cut short is reported, because it silently loses drafts.
        """
        keywords = keywords or self.config.search_keywords
        since = since or self.config.fetch_since
        seen: dict[str, Draft] = {}

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            console=console,
        ) as progress:
            # Search both name and abstract for each keyword
            searches = []
            for kw in keywords:
                for field in SEARCH_FIELDS:
                    searches.append((kw, field))

            task = progress.add_task("Searching Datatracker...", total=len(searches))

            for kw, search_field in searches:
                progress.update(task, description=f"Searching {search_field.split('__')[0]}: {kw}")
                drafts = self._paginated_search(search_field, kw, since, limit_per_keyword)
                for d in drafts:
                    if d.name not in seen:
                        seen[d.name] = d
                progress.advance(task)

        console.print(f"Found [bold green]{len(seen)}[/] unique drafts")
        return list(seen.values())

    def _paginated_search(
        self,
        search_field: str,
        keyword: str,
        since: str,
        max_results: int | None,
    ) -> list[Draft]:
        results: list[Draft] = []
        offset = 0
        page_size = 100
        total = None

        while max_results is None or offset < max_results:
            params = {
                "format": "json",
                search_field: keyword,
                "time__gte": since,
                "type__slug": "draft",
                "limit": page_size if max_results is None else min(page_size, max_results - offset),
                "offset": offset,
            }
            try:
                resp = self.client.get(f"{API_BASE}/doc/document/", params=params)
                resp.raise_for_status()
            except httpx.HTTPError as e:
                console.print(f"[red]API error: {e}[/]")
                break

            data = resp.json()
            meta = data.get("meta", {})
            total = meta.get("total_count", total)
            objects = data.get("objects", [])
            if not objects:
                break

            for obj in objects:
                results.append(self._api_obj_to_draft(obj))

            offset += len(objects)
            if not meta.get("next"):
                break

            time_mod.sleep(self.config.fetch_delay)

        if total is not None and len(results) < total:
            console.print(f"[yellow]{search_field.split('__')[0]} '{keyword}': "
                          f"only {len(results)} of {total} matches fetched[/]")
        return results

    def fetch_draft(self, name: str) -> Draft | None:
        """Fetch a single draft by name."""
        try:
            resp = self.client.get(
                f"{API_BASE}/doc/document/{name}/", params={"format": "json"}
            )
            resp.raise_for_status()
            return self._api_obj_to_draft(resp.json())
        except httpx.HTTPError as e:
            console.print(f"[red]Error fetching {name}: {e}[/]")
            return None

    # --- Full text ---

    def download_full_text(self, draft: Draft) -> str | None:
        """Download the plain text of a draft."""
        url = draft.text_url
        try:
            resp = self.client.get(url)
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError:
            # Try without revision if it fails
            try:
                alt_url = f"{TEXT_BASE}/{draft.name}.txt"
                resp = self.client.get(alt_url)
                resp.raise_for_status()
                return resp.text
            except httpx.HTTPError as e:
                console.print(f"[dim]Could not download text for {draft.name}: {e}[/]")
                return None

    def download_texts(self, drafts: list[Draft]) -> dict[str, str]:
        """Download full text for multiple drafts. Returns {name: text}."""
        results: dict[str, str] = {}
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Downloading draft texts...", total=len(drafts))
            for draft in drafts:
                text = self.download_full_text(draft)
                if text:
                    results[draft.name] = text
                progress.advance(task)
                time_mod.sleep(self.config.fetch_delay)
        console.print(f"Downloaded [bold green]{len(results)}[/] / {len(drafts)} texts")
        return results

    # --- Group resolution ---

    def resolve_group(self, group_uri: str) -> str:
        """Resolve a group API URI to a group acronym/name ("" if the lookup fails)."""
        if not group_uri:
            return ""
        if group_uri in self._group_cache:
            return self._group_cache[group_uri]
        try:
            resp = self.client.get(
                f"https://datatracker.ietf.org{group_uri}", params={"format": "json"}
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError):
            return ""
        name = data.get("acronym") or data.get("name") or ""
        self._group_cache[group_uri] = name
        time_mod.sleep(self.config.fetch_delay)
        return name

    def resolve_groups(self, db) -> int:
        """Fill in the group acronym of stored drafts; one request per distinct group.

        Returns the number of drafts updated. Failed lookups are retried on the next run.
        """
        updated = 0
        for uri in db.unresolved_group_uris():
            name = self.resolve_group(uri)
            if name:
                updated += db.set_group(uri, name)
        return updated

    # --- Helpers ---

    def _api_obj_to_draft(self, obj: dict) -> Draft:
        return Draft(
            name=obj.get("name", ""),
            rev=obj.get("rev", "00"),
            title=obj.get("title", ""),
            abstract=obj.get("abstract", "").strip(),
            time=obj.get("time", ""),
            dt_id=obj.get("id"),
            pages=obj.get("pages"),
            words=obj.get("words"),
            group=None,  # Resolved lazily
            group_uri=obj.get("group", ""),
            expires=obj.get("expires"),
            ad=obj.get("ad"),
            shepherd=obj.get("shepherd"),
            states=[s for s in (obj.get("states") or []) if isinstance(s, str)],
            fetched_at=datetime.now(timezone.utc).isoformat(),
        )
