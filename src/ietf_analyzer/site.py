"""Static public site (for GitHub Pages): overview, drafts, topics, timeline, map, graphs.

Everything shown comes from public Datatracker data plus the machine-assigned
categories. Ratings, gaps, ideas and similarity scores are deliberately left
out. The output is plain files with no external requests: graph layouts are
computed here, the browser only draws them.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import escape
from itertools import combinations
from pathlib import Path

import networkx as nx

from . import site_extra as extra
from .orgs import normalize_org

NOT_AN_ORG = {"", "independent", "individual", "none", "n/a", "unaffiliated"}
MAX_GROUPS = 7  # colored groups per graph; the rest is drawn neutral

PAGES = (
    ("index.html", "Overview"),
    ("drafts.html", "Drafts"),
    ("topics.html", "Topics"),
    ("timeline.html", "Timeline"),
    ("map.html", "Map"),
    ("people.html", "Authors"),
    ("authors.html", "Co-authorship"),
    ("orgs.html", "Organizations"),
    ("citations.html", "Citations"),
)
# Reached through links, not listed in the navigation.
DETAIL_PAGES = ("draft.html", "author.html")


# ── data ─────────────────────────────────────────────────────────────────────


def _corpus(conn: sqlite3.Connection) -> list[dict]:
    """IETF drafts that are not flagged as false positives, newest first."""
    rows = conn.execute(
        """SELECT d.name, d.title, d.time, d."group", d.pages, d.categories, r.categories
        FROM drafts d LEFT JOIN ratings r ON r.draft_name = d.name
        WHERE d.source = 'ietf' AND COALESCE(r.false_positive, 0) = 0
        ORDER BY d.time DESC"""
    ).fetchall()

    def parse(raw: str | None) -> list[str]:
        try:
            return json.loads(raw) if raw else []
        except ValueError:
            return []

    drafts = []
    for name, title, time, group, pages, own, analysed in rows:
        # Categories from the analysis step win; the draft's own column holds
        # the ones derived from embedding neighbours.
        cats = parse(analysed)
        derived = not cats
        if derived:
            cats = parse(own)
        drafts.append({
            "name": name,
            "title": title or name,
            "date": (time or "")[:10],
            # Datatracker files individual submissions under the pseudo group "none".
            "group": "" if group in (None, "none") else group,
            "pages": pages or 0,
            "categories": cats,
            "derived": derived and bool(cats),
        })
    return drafts


def _authorship(conn: sqlite3.Connection, names: set[str]) -> list[tuple[str, int, str, str]]:
    """(draft, person_id, author name, normalized org) for the corpus."""
    rows = conn.execute(
        """SELECT da.draft_name, da.person_id, a.name, da.affiliation
        FROM draft_authors da JOIN authors a ON a.person_id = da.person_id"""
    ).fetchall()
    return [(d, pid, name, normalize_org(aff or "")) for d, pid, name, aff in rows if d in names]


def _layout(graph: nx.Graph, aspect: float = 1.5) -> dict:
    """Deterministic layout scaled to [-1, 1] on both axes.

    Each connected component is laid out on its own and the components are
    packed in rows, largest first, so small groups do not drift far away from
    a crowded centre.
    """
    if graph.number_of_nodes() == 0:
        return {}
    components = sorted(nx.connected_components(graph), key=lambda c: (-len(c), min(map(str, c))))
    boxes = []
    for comp in components:
        ordered = sorted(comp, key=str)
        sub = nx.Graph()
        sub.add_nodes_from(ordered)
        sub.add_edges_from(sorted(graph.subgraph(comp).edges, key=lambda e: sorted(map(str, e))))
        if len(ordered) == 1:
            pos = {ordered[0]: (0.0, 0.0)}
        elif len(ordered) == 2:
            pos = {ordered[0]: (-0.6, 0.0), ordered[1]: (0.6, 0.0)}
        else:
            raw = nx.kamada_kawai_layout(sub, weight=None)
            span = max(max(abs(x), abs(y)) for x, y in raw.values()) or 1.0
            pos = {n: (float(x) / span, float(y) / span) for n, (x, y) in raw.items()}
        boxes.append((pos, len(ordered) ** 0.5 + 1.2))

    total_area = sum(side * side for _pos, side in boxes)
    row_width = max(boxes[0][1], (aspect * total_area) ** 0.5)
    placed: dict = {}
    x = y = row_height = 0.0
    for pos, side in boxes:
        if x > 0 and x + side > row_width:
            x, y, row_height = 0.0, y + row_height, 0.0
        half = (side - 1.2) / 2 + 0.2
        for node, (px, py) in pos.items():
            placed[node] = (x + side / 2 + px * half, y + side / 2 + py * half)
        x += side
        row_height = max(row_height, side)

    xs = [p[0] for p in placed.values()]
    ys = [p[1] for p in placed.values()]

    def scale(value: float, low: float, high: float) -> float:
        return 0.0 if high == low else round(2 * (value - low) / (high - low) - 1, 4)

    return {n: (scale(px, min(xs), max(xs)), scale(py, min(ys), max(ys)))
            for n, (px, py) in placed.items()}


def _graph_json(graph: nx.Graph, groups: list[str]) -> dict:
    """Serialize nodes (with layout) and edges; drops nodes without any edge."""
    graph = graph.subgraph([n for n, deg in graph.degree() if deg > 0]).copy()
    pos = _layout(graph)
    order = sorted(graph.nodes, key=lambda n: (-graph.nodes[n]["size"], str(n)))
    index = {n: i for i, n in enumerate(order)}
    nodes = []
    for n in order:
        attrs = graph.nodes[n]
        group = attrs.get("group", "")
        nodes.append({
            "label": attrs["label"],
            "sub": attrs.get("sub", ""),
            "g": groups.index(group) if group in groups else -1,
            "size": attrs["size"],
            "x": pos[n][0],
            "y": pos[n][1],
            "url": attrs.get("url", ""),
        })
    edges = sorted(
        [min(index[a], index[b]), max(index[a], index[b]), d.get("weight", 1)]
        for a, b, d in graph.edges(data=True)
    )
    return {"groups": groups, "nodes": nodes, "edges": edges}


def author_graph(authorship: list[tuple[str, int, str, str]], min_drafts: int = 2) -> dict:
    """Co-authorship among authors with at least ``min_drafts`` drafts."""
    drafts_of: dict[int, set[str]] = defaultdict(set)
    name_of: dict[int, str] = {}
    orgs_of: dict[int, Counter] = defaultdict(Counter)
    by_draft: dict[str, set[int]] = defaultdict(set)
    for draft, pid, name, org in authorship:
        drafts_of[pid].add(draft)
        name_of[pid] = name
        if org.lower() not in NOT_AN_ORG:
            orgs_of[pid][org] += 1
        by_draft[draft].add(pid)

    keep = {pid for pid, ds in drafts_of.items() if len(ds) >= min_drafts}
    main_org = {pid: (orgs_of[pid].most_common(1)[0][0] if orgs_of[pid] else "") for pid in keep}
    graph = nx.Graph()
    for pid in sorted(keep):
        graph.add_node(
            pid, label=name_of[pid], sub=main_org[pid], group=main_org[pid],
            size=len(drafts_of[pid]), url=f"author.html?id={pid}",
        )
    for pids in by_draft.values():
        for a, b in combinations(sorted(pids & keep), 2):
            weight = graph.get_edge_data(a, b, {}).get("weight", 0) + 1
            graph.add_edge(a, b, weight=weight)

    connected = [n for n, deg in graph.degree() if deg > 0]
    top = Counter(main_org[p] for p in connected if main_org[p])
    return _graph_json(graph, [org for org, _ in top.most_common(MAX_GROUPS)])


def org_graph(authorship: list[tuple[str, int, str, str]], min_drafts: int = 2) -> dict:
    """Organizations linked by drafts their people wrote together."""
    drafts_of: dict[str, set[str]] = defaultdict(set)
    by_draft: dict[str, set[str]] = defaultdict(set)
    for draft, _pid, _name, org in authorship:
        if org.lower() in NOT_AN_ORG:
            continue
        drafts_of[org].add(draft)
        by_draft[draft].add(org)

    keep = {org for org, ds in drafts_of.items() if len(ds) >= min_drafts}
    graph = nx.Graph()
    for org in sorted(keep):
        count = len(drafts_of[org])
        graph.add_node(org, label=org, sub=f"{count} drafts", group=org, size=count)
    for orgs in by_draft.values():
        for a, b in combinations(sorted(orgs & keep), 2):
            weight = graph.get_edge_data(a, b, {}).get("weight", 0) + 1
            graph.add_edge(a, b, weight=weight)

    connected = sorted((n for n, deg in graph.degree() if deg > 0),
                       key=lambda o: (-len(drafts_of[o]), o))
    return _graph_json(graph, connected[:MAX_GROUPS])


def citation_graph(conn: sqlite3.Connection, drafts: list[dict]) -> dict:
    """Drafts of the corpus that cite each other."""
    by_name = {d["name"]: d for d in drafts}
    rows = conn.execute(
        "SELECT draft_name, ref_id FROM draft_refs WHERE ref_type = 'draft'"
    ).fetchall()
    pairs = {(a, b) for a, b in rows if a in by_name and b in by_name and a != b}
    cited = Counter(b for _, b in pairs)

    graph = nx.Graph()
    for name in sorted({n for pair in pairs for n in pair}):
        d = by_name[name]
        primary = d["categories"][0] if d["categories"] else ""
        graph.add_node(
            name, label=name, sub=d["title"], group=primary,
            size=1 + cited[name], url=f"draft.html?name={name}",
        )
    for a, b in sorted(pairs):
        graph.add_edge(a, b, weight=1)

    top = Counter(graph.nodes[n]["group"] for n in graph.nodes if graph.nodes[n]["group"])
    return _graph_json(graph, [cat for cat, _ in top.most_common(MAX_GROUPS)])


def summary(drafts: list[dict], authorship: list[tuple[str, int, str, str]]) -> dict:
    months = Counter(d["date"][:7] for d in drafts if len(d["date"]) >= 7)
    categories = Counter(c for d in drafts for c in d["categories"])
    groups = Counter(d["group"] for d in drafts if d["group"] and d["group"] != "none")
    orgs = {org for *_rest, org in authorship if org.lower() not in NOT_AN_ORG}
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "drafts": len(drafts),
        "categorized": sum(1 for d in drafts if d["categories"]),
        "derived": sum(1 for d in drafts if d["derived"]),
        "authors": len({pid for _d, pid, _n, _o in authorship}),
        "organizations": len(orgs),
        "newest": drafts[0]["date"] if drafts else "",
        "months": sorted(months.items()),
        "categories": categories.most_common(),
        "groups": groups.most_common(12),
    }


# ── pages ────────────────────────────────────────────────────────────────────


def _page(active: str, title: str, body: str, meta: dict, footer_links: str, script: str = "") -> str:
    nav = "".join(
        f'<a href="{href}"{" aria-current=page" if href == active else ""}>{label}</a>'
        for href, label in PAGES
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · IETF AI/agent drafts</title>
<link rel="stylesheet" href="assets/style.css">
</head>
<body>
<header>
  <a class="brand" href="index.html">IETF AI/agent drafts</a>
  <nav>{nav}</nav>
</header>
<main>
{body}
</main>
<footer>
  <p>Data: IETF Datatracker, snapshot of {escape(meta["generated_at"])}.
  Topics are assigned by machine and can be wrong.{footer_links}</p>
</footer>
{script}
</body>
</html>
"""


def _bars(rows: list[tuple[str, int]], label_class: str = "") -> str:
    peak = max((n for _, n in rows), default=1) or 1
    items = "".join(
        f'<li><span class="bar-label {label_class}">{escape(str(label))}</span>'
        f'<span class="bar-track"><span class="bar" style="width:{100 * n / peak:.1f}%"></span></span>'
        f'<span class="bar-value">{n}</span></li>'
        for label, n in rows
    )
    return f'<ul class="bars">{items}</ul>'


def _index_body(meta: dict) -> str:
    tiles = "".join(
        f'<div class="tile"><span class="tile-value">{value}</span>'
        f'<span class="tile-label">{label}</span></div>'
        for value, label in (
            (meta["drafts"], "drafts"),
            (meta["authors"], "authors"),
            (meta["organizations"], "organizations"),
            (escape(meta["newest"]) or "–", "newest draft"),
        )
    )
    uncategorized = meta["drafts"] - meta["categorized"]
    note = ""
    if meta["derived"]:
        note += (f'<p class="note">{meta["derived"]} recent drafts carry topics derived from '
                 "their most similar already analysed drafts; these are less reliable and "
                 "marked “by similarity” in the draft list.</p>")
    if uncategorized:
        note += f'<p class="note">{uncategorized} drafts have no topic yet.</p>'
    groups = (f'<section>\n  <h2>Working groups</h2>\n  {_bars(meta["groups"], "mono")}\n</section>'
              if meta["groups"] else "")
    explore = "".join(
        f'<a class="tile link" href="{href}"><span class="tile-label">{label}</span>'
        f'<span>{text}</span></a>'
        for href, label, text in (
            ("map.html", "Map", "Drafts placed by how similar their text is"),
            ("timeline.html", "Timeline", "Drafts per month, by topic"),
            ("topics.html", "Topics", "Who works on what, and which topics meet"),
            ("authors.html", "Co-authorship", "Who writes with whom"),
        )
    )
    return f"""<h1>AI and agent work at the IETF</h1>
<p class="lead">Internet-Drafts on AI agents and related topics, collected from the
IETF Datatracker by keyword search and a relevance filter.</p>
<div class="tiles">{tiles}</div>
<div class="tiles">{explore}</div>
<section>
  <h2>Drafts by month of latest revision</h2>
  {_bars(meta["months"][-24:], "mono")}
</section>
<section>
  <h2>Topics</h2>
  {_bars(meta["categories"])}
  {note}
</section>
{groups}"""


_DRAFTS_BODY = """<h1>Drafts</h1>
<div class="controls">
  <input id="q" type="search" placeholder="Search title, name, author or group" aria-label="Search drafts">
  <select id="cat" aria-label="Topic"><option value="">All topics</option></select>
  <span id="count" class="note"></span>
</div>
<table>
  <thead><tr><th>Draft</th><th>Topics</th><th>Group</th><th>Revised</th></tr></thead>
  <tbody id="rows"></tbody>
</table>
<button id="more" hidden>Show more</button>"""

_DRAFTS_SCRIPT = """<script>
(async () => {
  const drafts = await (await fetch('data/drafts.json')).json();
  const q = document.getElementById('q'), cat = document.getElementById('cat');
  const rows = document.getElementById('rows'), more = document.getElementById('more');
  const count = document.getElementById('count');
  const cats = [...new Set(drafts.flatMap(d => d.categories))].sort();
  for (const c of cats) cat.add(new Option(c, c));
  const params = new URLSearchParams(location.search);
  q.value = params.get('q') || '';
  if (cats.includes(params.get('cat'))) cat.value = params.get('cat');
  for (const d of drafts) d.hay = [d.name, d.title, d.group, ...d.authors].join(' ').toLowerCase();
  let limit = 100;
  const cell = (tr, text, cls) => {
    const td = tr.insertCell(); td.textContent = text; if (cls) td.className = cls; return td;
  };
  function render() {
    const needle = q.value.trim().toLowerCase();
    const hits = drafts.filter(d =>
      (!cat.value || d.categories.includes(cat.value)) &&
      (!needle || d.hay.includes(needle)));
    rows.replaceChildren();
    for (const d of hits.slice(0, limit)) {
      const tr = rows.insertRow();
      const td = tr.insertCell();
      const a = document.createElement('a');
      a.href = 'draft.html?name=' + encodeURIComponent(d.name);
      a.textContent = d.title;
      const name = document.createElement('div');
      name.className = 'mono note'; name.textContent = d.name;
      const by = document.createElement('div');
      by.className = 'note';
      by.textContent = d.authors.slice(0, 4).join(', ') + (d.authors.length > 4 ? ' and others' : '');
      td.append(a, name, by);
      const topics = cell(tr, d.categories.join(', '));
      if (d.derived) {
        const mark = document.createElement('div');
        mark.className = 'note'; mark.textContent = 'by similarity';
        topics.append(mark);
      }
      cell(tr, d.group, 'mono');
      cell(tr, d.date, 'mono');
    }
    count.textContent = hits.length + ' of ' + drafts.length;
    more.hidden = hits.length <= limit;
  }
  q.addEventListener('input', () => { limit = 100; render(); });
  cat.addEventListener('change', () => { limit = 100; render(); });
  more.addEventListener('click', () => { limit += 200; render(); });
  render();
})();
</script>"""


def _graph_body(title: str, lead: str, list_title: str) -> str:
    return f"""<h1>{escape(title)}</h1>
<p class="lead">{escape(lead)}</p>
<div class="controls">
  <input id="find" type="search" placeholder="Find a node" aria-label="Find a node">
  <button id="reset">Reset view</button>
  <span id="stats" class="note"></span>
</div>
<div class="graph-wrap">
  <canvas id="graph" role="img" aria-label="{escape(title)} network graph; the list below names its largest nodes"></canvas>
  <div id="tip" class="tip" hidden></div>
</div>
<ul id="legend" class="legend"></ul>
<p class="note">Drag to move, scroll to zoom, hover for details, click to open the page.</p>
<section>
  <h2>{escape(list_title)}</h2>
  <ol id="top" class="top"></ol>
</section>"""


def _graph_script(data_file: str) -> str:
    return f'<script src="assets/graph.js"></script>\n<script>drawGraph("data/{data_file}");</script>'


STYLE = """\
:root {
  --bg: #fbfbfa; --panel: #ffffff; --text: #1d2228; --muted: #5d6670; --line: #dfe3e7;
  --accent: #1f5fa8; --bar: #3b78bd; --edge: rgba(60, 72, 88, 0.22); --node-other: #9aa3ad;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14171a; --panel: #1b1f23; --text: #e6e9ec; --muted: #9aa3ad; --line: #2c3238;
    --accent: #7db4ee; --bar: #5b9bdf; --edge: rgba(190, 200, 212, 0.20); --node-other: #6d7680;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { display: flex; flex-wrap: wrap; gap: .5rem 2rem; align-items: baseline;
  padding: .9rem clamp(1rem, 4vw, 3rem); border-bottom: 1px solid var(--line); background: var(--panel); }
.brand { font-weight: 650; color: var(--text); text-decoration: none; }
.prose { max-width: 46rem; }
.prose h2 { font-size: 1rem; margin: 1.4rem 0 .3rem; }
.prose h1 { margin-top: 2.2rem; }
nav { display: flex; flex-wrap: wrap; gap: 1.1rem; }
nav a { color: var(--muted); text-decoration: none; padding-bottom: 2px; }
nav a:hover { color: var(--text); }
nav a[aria-current] { color: var(--text); border-bottom: 2px solid var(--accent); }
main { max-width: 68rem; margin: 0 auto; padding: 1.5rem clamp(1rem, 4vw, 3rem) 3rem; }
h1 { font-size: 1.7rem; line-height: 1.2; margin: .5rem 0; }
h2 { font-size: 1.05rem; margin: 2.2rem 0 .8rem; }
a { color: var(--accent); }
.lead { color: var(--muted); max-width: 44rem; margin-top: 0; }
.note { color: var(--muted); font-size: .875rem; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .85em; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(9.5rem, 1fr)); gap: .75rem; margin: 1.5rem 0; }
.tile { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: .9rem 1rem; }
.tile-value { display: block; font-size: 1.6rem; font-weight: 650; font-variant-numeric: tabular-nums; }
.tile-label { color: var(--muted); font-size: .875rem; }
.tile.link { display: grid; gap: .2rem; color: var(--text); text-decoration: none; }
.tile.link:hover { border-color: var(--accent); }
.tile.link .tile-label { color: var(--accent); font-weight: 600; }
.bars { list-style: none; margin: 0; padding: 0; display: grid; gap: .3rem; }
.bars li { display: grid; grid-template-columns: minmax(6rem, 15rem) 1fr 3rem; gap: .75rem; align-items: center; }
.bar-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: .9rem; }
.bar-track { height: .85rem; }
.bar { display: block; height: 100%; min-width: 2px; background: var(--bar); border-radius: 2px; }
.bar-value { text-align: right; font-variant-numeric: tabular-nums; font-size: .875rem; color: var(--muted); }
.controls { display: flex; flex-wrap: wrap; gap: .6rem; align-items: center; margin: 1rem 0; }
input, select, button { font: inherit; color: var(--text); background: var(--panel);
  border: 1px solid var(--line); border-radius: 6px; padding: .4rem .65rem; }
input[type=search] { min-width: min(20rem, 100%); }
button { cursor: pointer; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
table { width: 100%; border-collapse: collapse; font-size: .92rem; }
th, td { text-align: left; padding: .55rem .6rem; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: .8rem; }
td:first-child { min-width: 16rem; }
.graph-wrap { position: relative; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); overflow: hidden; }
canvas { display: block; width: 100%; height: min(70vh, 40rem); cursor: grab; touch-action: none; }
canvas.dragging { cursor: grabbing; }
.tip { position: absolute; pointer-events: none; max-width: 22rem; padding: .45rem .6rem; font-size: .85rem;
  background: var(--bg); border: 1px solid var(--line); border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,.15); }
.tip b { display: block; overflow-wrap: anywhere; }
.legend { list-style: none; display: flex; flex-wrap: wrap; gap: .4rem 1.1rem; padding: 0; margin: .8rem 0 .3rem; font-size: .875rem; }
.legend i { display: inline-block; width: .7rem; height: .7rem; border-radius: 50%; margin-right: .4rem; }
.top { columns: 2 18rem; padding-left: 1.4rem; font-size: .92rem; }
.top li { break-inside: avoid; margin-bottom: .25rem; overflow-wrap: anywhere; }
footer { border-top: 1px solid var(--line); padding: 1rem clamp(1rem, 4vw, 3rem); color: var(--muted); font-size: .85rem; }
footer p { max-width: 68rem; margin: 0 auto; }
"""

GRAPH_JS = """\
// Draws a precomputed network layout on a canvas: pan, zoom, hover, search, click.
const PALETTE = ['#2f6fb5', '#d98a1f', '#2a9d78', '#c2609b', '#7a5cc0', '#c8553d', '#4aa3c7'];

async function drawGraph(url, options) {
  const points = !!(options && options.points);  // scatter plot: small equal dots, no default labels
  const data = await (await fetch(url)).json();
  const canvas = document.getElementById('graph');
  const ctx = canvas.getContext('2d');
  const tip = document.getElementById('tip');
  const nodes = data.nodes, edges = data.edges;
  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const color = n => n.g >= 0 ? PALETTE[n.g % PALETTE.length] : css('--node-other');
  const maxSize = Math.max(1, ...nodes.map(n => n.size));
  const radius = n => points ? 3.5 : 3 + 9 * Math.sqrt(n.size / maxSize);

  const neighbors = nodes.map(() => new Set());
  for (const [a, b] of edges) { neighbors[a].add(b); neighbors[b].add(a); }

  let view = { x: 0, y: 0, k: 1 }, hover = -1, matches = null, w = 0, h = 0;
  const sx = n => w / 2 + view.x + n.x * (w / 2 - 32) * view.k;
  const sy = n => h / 2 + view.y + n.y * (h / 2 - 28) * view.k;

  function draw() {
    ctx.clearRect(0, 0, w, h);
    const lit = hover >= 0 ? neighbors[hover] : null;
    const active = i => (hover < 0 || i === hover || lit.has(i)) && (!matches || matches.has(i));
    ctx.lineCap = 'round';
    for (const [a, b, weight] of edges) {
      const on = hover >= 0 ? (a === hover || b === hover) : (!matches || (matches.has(a) && matches.has(b)));
      ctx.globalAlpha = on ? 1 : 0.25;
      ctx.strokeStyle = on && hover >= 0 ? css('--muted') : css('--edge');
      ctx.lineWidth = Math.min(4, 0.6 + 0.5 * weight);
      ctx.beginPath(); ctx.moveTo(sx(nodes[a]), sy(nodes[a])); ctx.lineTo(sx(nodes[b]), sy(nodes[b])); ctx.stroke();
    }
    nodes.forEach((n, i) => {
      ctx.globalAlpha = active(i) ? 1 : 0.18;
      ctx.fillStyle = color(n);
      ctx.beginPath(); ctx.arc(sx(n), sy(n), radius(n), 0, 6.2832); ctx.fill();
      ctx.lineWidth = points ? 0.75 : 1.5; ctx.strokeStyle = css('--panel'); ctx.stroke();
    });
    // Labels: the largest nodes, plus whatever is hovered or matched.
    ctx.font = '12px system-ui, sans-serif'; ctx.textBaseline = 'middle';
    // Nodes are sorted by size, so the largest claim their label space first.
    const labelled = points ? 0 : Math.round(18 * view.k * view.k);
    const taken = [];
    const order = hover >= 0 ? [hover, ...nodes.keys()] : [...nodes.keys()];
    for (const i of order) {
      const n = nodes[i];
      const wanted = i === hover || (lit && lit.has(i)) || (matches && matches.size <= (points ? 8 : 25) && matches.has(i));
      if (!wanted && (i >= labelled || hover >= 0 || matches)) continue;
      const x = sx(n) + radius(n) + 4, y = sy(n);
      const box = [x, y - 8, x + ctx.measureText(n.label).width, y + 8];
      if (taken.some(t => box[0] < t[2] && box[2] > t[0] && box[1] < t[3] && box[3] > t[1])) continue;
      taken.push(box);
      ctx.globalAlpha = 1;
      ctx.lineWidth = 3; ctx.strokeStyle = css('--panel'); ctx.strokeText(n.label, x, y);
      ctx.fillStyle = css('--text'); ctx.fillText(n.label, x, y);
    }
    ctx.globalAlpha = 1;
  }

  function resize() {
    const dpr = window.devicePixelRatio || 1, box = canvas.getBoundingClientRect();
    w = box.width; h = box.height;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }

  function nodeAt(px, py) {
    let best = -1, bestDist = Infinity;
    nodes.forEach((n, i) => {
      const d = Math.hypot(sx(n) - px, sy(n) - py);
      if (d < radius(n) + 5 && d < bestDist) { best = i; bestDist = d; }
    });
    return best;
  }

  let drag = null, moved = false;
  canvas.addEventListener('pointerdown', e => {
    drag = { x: e.clientX - view.x, y: e.clientY - view.y }; moved = false;
    canvas.setPointerCapture(e.pointerId); canvas.classList.add('dragging');
  });
  canvas.addEventListener('pointermove', e => {
    const box = canvas.getBoundingClientRect(), px = e.clientX - box.left, py = e.clientY - box.top;
    if (drag) {
      view.x = e.clientX - drag.x; view.y = e.clientY - drag.y; moved = true; tip.hidden = true; draw(); return;
    }
    const hit = nodeAt(px, py);
    if (hit !== hover) { hover = hit; draw(); }
    if (hit < 0) { tip.hidden = true; canvas.style.cursor = ''; return; }
    const n = nodes[hit];
    const title = document.createElement('b'); title.textContent = n.label;
    const sub = document.createElement('span');
    sub.textContent = [n.sub, points ? '' : neighbors[hit].size + ' links'].filter(Boolean).join(' · ');
    tip.replaceChildren(title, sub);
    tip.hidden = false;
    tip.style.left = Math.min(px + 14, w - tip.offsetWidth - 6) + 'px';
    tip.style.top = Math.min(py + 14, h - tip.offsetHeight - 6) + 'px';
    canvas.style.cursor = n.url ? 'pointer' : '';
  });
  canvas.addEventListener('pointerup', e => {
    canvas.classList.remove('dragging');
    const box = canvas.getBoundingClientRect();
    const hit = moved ? -1 : nodeAt(e.clientX - box.left, e.clientY - box.top);
    drag = null;
    if (hit >= 0 && nodes[hit].url) {
      // Pages of this site open in place, other sites in a new tab.
      if (/^https?:/.test(nodes[hit].url)) window.open(nodes[hit].url, '_blank', 'noopener');
      else location.href = nodes[hit].url;
    }
  });
  canvas.addEventListener('pointerleave', () => { if (hover >= 0) { hover = -1; draw(); } tip.hidden = true; });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const box = canvas.getBoundingClientRect();
    const px = e.clientX - box.left - w / 2, py = e.clientY - box.top - h / 2;
    const k = Math.min(12, Math.max(0.5, view.k * Math.exp(-e.deltaY * 0.0015)));
    view.x = px - (px - view.x) * k / view.k; view.y = py - (py - view.y) * k / view.k; view.k = k;
    draw();
  }, { passive: false });

  document.getElementById('reset').addEventListener('click', () => { view = { x: 0, y: 0, k: 1 }; draw(); });
  document.getElementById('find').addEventListener('input', e => {
    const needle = e.target.value.trim().toLowerCase();
    matches = needle ? new Set(nodes.flatMap((n, i) =>
      (n.label + ' ' + n.sub).toLowerCase().includes(needle) ? [i] : [])) : null;
    draw();
  });

  const legend = document.getElementById('legend');
  const entry = (name, fill) => {
    const li = document.createElement('li'), dot = document.createElement('i');
    dot.style.background = fill; li.append(dot, name); legend.append(li);
  };
  data.groups.forEach((g, i) => entry(g, PALETTE[i % PALETTE.length]));
  if (nodes.some(n => n.g < 0)) entry('other', css('--node-other'));

  const top = document.getElementById('top');
  for (const n of nodes.slice(0, 20)) {
    const li = document.createElement('li');
    const name = n.url ? Object.assign(document.createElement('a'), { href: n.url }) : document.createElement('span');
    name.textContent = n.label;
    const sub = document.createElement('span');
    sub.className = 'note'; sub.textContent = n.sub ? ' · ' + n.sub : '';
    li.append(name, sub); top.append(li);
  }
  document.getElementById('stats').textContent = points
    ? nodes.length + ' drafts' : nodes.length + ' nodes, ' + edges.length + ' links';

  window.addEventListener('resize', resize);
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
  resize();
}
"""


# ── build ────────────────────────────────────────────────────────────────────


def _imprint_body(name: str, address: list[str], email: str) -> str:
    """Operator and privacy page, in German because it answers to German law.

    Without a postal address the page states that the site is a private,
    non-commercial project and gives the contact details voluntarily.
    """
    contact = (f'<br>E-Mail: <a href="mailto:{escape(email, quote=True)}">{escape(email)}</a>'
               if email else "")
    who = "<br>".join(escape(line) for line in [name, *address]) + contact
    if address:
        kind = "<h2>Angaben gemäß § 5 DDG</h2>"
    else:
        kind = """<h2>Art des Angebots</h2>
<p>Diese Website ist ein privates, nicht-kommerzielles Forschungs- und Open-Source-Projekt.
Es werden keine Waren oder Dienstleistungen angeboten, es wird keine Werbung geschaltet und
es besteht keine Gewinnerzielungsabsicht. Eine Impressumspflicht nach § 5 DDG für
geschäftsmäßige digitale Dienste besteht daher nicht; die folgenden Kontaktangaben werden
freiwillig bereitgestellt.</p>
<h2>Verantwortlich / Kontakt</h2>"""
    return f"""
<section class="prose" lang="de">
<h1>Impressum</h1>
{kind}
<p>{who}</p>
<h2>Inhalt und Haftung</h2>
<p>Die Seiten zeigen Metadaten öffentlich verfügbarer Standardisierungsdokumente und daraus
automatisch abgeleitete Themenzuordnungen. Die Zuordnungen können falsch sein; eine Gewähr
für Richtigkeit und Vollständigkeit wird nicht übernommen. Für Inhalte verlinkter Seiten
sind deren Betreiber verantwortlich.</p>

<h1 id="datenschutz">Datenschutzerklärung</h1>
<h2>Verantwortlicher (Art. 4 Nr. 7 DSGVO)</h2>
<p>{who}</p>
<h2>Hosting</h2>
<p>Diese Website wird über GitHub Pages bereitgestellt, einen Dienst der GitHub, Inc.,
88 Colin P. Kelly Jr. Street, San Francisco, CA 94107, USA. Beim Aufruf der Seiten
verarbeitet GitHub technisch notwendige Zugriffsdaten, insbesondere die IP-Adresse des
anfragenden Geräts, und speichert Zugriffsprotokolle zu Sicherheitszwecken. Auf diese
Protokollierung habe ich keinen Zugriff. Rechtsgrundlage ist Art. 6 Abs. 1 lit. f DSGVO;
das berechtigte Interesse liegt in der sicheren und kostengünstigen Bereitstellung der
Website. Eine Übermittlung in die USA ist möglich; GitHub stützt sie auf die
EU-Standardvertragsklauseln bzw. das EU-US Data Privacy Framework. Weitere Informationen:
<a href="https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement">GitHub
Privacy Statement</a>.</p>
<h2>Cookies, Tracking und externe Dienste</h2>
<p>Diese Website setzt keine Cookies und legt nichts im Speicher Ihres Browsers ab. Es findet
kein Tracking statt, es werden keine Analyse-Tools eingesetzt und beim Laden der Seiten
werden keine externen Dienste eingebunden. Alle Skripte, Stile und Daten kommen von
derselben Domain wie die Website.</p>
<h2>Angaben zu Autorinnen und Autoren</h2>
<p>Die Seiten nennen Namen und Organisationen von Autorinnen und Autoren der erfassten
Dokumente. Diese Angaben stammen aus öffentlichen Quellen, vor allem dem IETF Datatracker,
in dem die Dokumente unter diesen Namen veröffentlicht sind. Rechtsgrundlage ist
Art. 6 Abs. 1 lit. f DSGVO; das berechtigte Interesse liegt in der Auswertung der
öffentlichen Standardisierungsarbeit zu Forschungszwecken. Wenn ein Eintrag zu Ihrer Person
falsch ist oder Sie ihm widersprechen möchten, genügt eine Nachricht an die oben genannte
Adresse.</p>
<h2>Ihre Rechte</h2>
<p>Sie haben das Recht auf Auskunft, Berichtigung, Löschung, Einschränkung der Verarbeitung
und Widerspruch (Art. 15 bis 21 DSGVO) sowie das Recht auf Beschwerde bei einer
Datenschutz-Aufsichtsbehörde (Art. 77 DSGVO).</p>
</section>
"""


def build_site(db_path: str | Path, out_dir: str | Path, imprint_url: str = "",
               repo_url: str = "", contact_email: str = "", imprint_name: str = "",
               imprint_address: str = "") -> dict:
    """Write the static site for ``db_path`` to ``out_dir``. Returns the summary."""
    out = Path(out_dir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        drafts = _corpus(conn)
        authorship = _authorship(conn, {d["name"] for d in drafts})
        graphs = {
            "graph-authors.json": author_graph(authorship),
            "graph-orgs.json": org_graph(authorship),
            "graph-citations.json": citation_graph(conn, drafts),
        }
        details = extra.draft_details(conn, drafts, authorship)
        area = extra.landscape(conn, drafts)
    finally:
        conn.close()
    meta = summary(drafts, authorship)

    def dump(name: str, payload) -> None:
        (out / "data" / name).write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

    writers: dict[str, list[str]] = defaultdict(list)
    for draft, _pid, person, _org in authorship:
        writers[draft].append(person)
    for d in drafts:
        d["authors"] = writers.get(d["name"], [])
    (out / "data" / "draft").mkdir(exist_ok=True)
    for name, detail in details.items():
        extra.write_json(out / "data" / "draft" / f"{name}.json", detail)

    dump("summary.json", meta)
    dump("drafts.json", drafts)
    dump("authors.json", extra.author_index(authorship))
    dump("map.json", area)
    for name, graph in graphs.items():
        dump(name, graph)

    links = ""
    if repo_url:
        links += f' <a href="{escape(repo_url, quote=True)}">Source</a>'
    address = [part.strip() for part in imprint_address.split("|") if part.strip()]
    own_imprint = bool(imprint_name.strip())
    if own_imprint:
        links += (' <a href="imprint.html">Impressum</a>'
                  ' <a href="imprint.html#datenschutz">Datenschutz</a>')
    elif imprint_url:
        links += f' <a href="{escape(imprint_url, quote=True)}">Imprint</a>'
    if contact_email:
        links += (f' Contact: <a href="mailto:{escape(contact_email, quote=True)}">'
                  f"{escape(contact_email)}</a>")

    pages = {
        "index.html": ("Overview", _index_body(meta), ""),
        "drafts.html": ("Drafts", _DRAFTS_BODY, _DRAFTS_SCRIPT),
        "topics.html": ("Topics", extra.topics_body(extra.topic_stats(drafts, authorship)), ""),
        "timeline.html": ("Timeline", extra.timeline_body(extra.timeline(drafts)), ""),
        "map.html": ("Map", extra.MAP_BODY, extra.MAP_SCRIPT),
        "people.html": ("Authors", extra.PEOPLE_BODY, extra.PEOPLE_SCRIPT),
        "draft.html": ("Draft", extra.DRAFT_BODY, extra.DRAFT_SCRIPT),
        "author.html": ("Author", extra.AUTHOR_BODY, extra.AUTHOR_SCRIPT),
        "authors.html": (
            "Co-authorship",
            _graph_body(
                "Co-authorship",
                "Authors with at least two drafts in this collection, linked when they wrote a "
                "draft together. Color shows the organization, size the number of drafts.",
                "Most drafts",
            ),
            _graph_script("graph-authors.json"),
        ),
        "orgs.html": (
            "Organizations",
            _graph_body(
                "Organizations",
                "Organizations linked by drafts their people wrote together. Size shows the "
                "number of drafts, line width the number of shared drafts.",
                "Most drafts",
            ),
            _graph_script("graph-orgs.json"),
        ),
        "citations.html": (
            "Citations",
            _graph_body(
                "Citations between drafts",
                "Drafts in this collection that reference each other. Color shows the first "
                "topic, size how often a draft is referenced by the others.",
                "Most referenced",
            ),
            _graph_script("graph-citations.json"),
        ),
    }
    for filename, (title, body, script) in pages.items():
        (out / filename).write_text(_page(filename, title, body, meta, links, script))
    if own_imprint:
        body = _imprint_body(imprint_name.strip(), address, contact_email)
        (out / "imprint.html").write_text(_page("imprint.html", "Impressum", body, meta, links))
    (out / "assets" / "style.css").write_text(STYLE + extra.EXTRA_STYLE)
    (out / "assets" / "graph.js").write_text(GRAPH_JS)
    (out / ".nojekyll").write_text("")
    meta["graph_sizes"] = {k: (len(g["nodes"]), len(g["edges"])) for k, g in graphs.items()}
    meta["map_points"] = len(area["nodes"])
    return meta
