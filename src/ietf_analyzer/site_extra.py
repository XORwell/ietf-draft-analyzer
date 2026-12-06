"""Further views of the static site: draft and author pages, topics, timeline, map.

Like ``site.py`` this uses public Datatracker data and the machine-assigned
topics only. Everything is computed at build time; the browser draws it.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from html import escape
from itertools import combinations

import numpy as np

NOT_AN_ORG = {"", "independent", "individual", "none", "n/a", "unaffiliated"}
PALETTE = ["#2f6fb5", "#d98a1f", "#2a9d78", "#c2609b", "#7a5cc0", "#c8553d", "#4aa3c7"]
OTHER_COLOR = "#9aa3ad"
MAX_GROUPS = len(PALETTE)


# ── data ─────────────────────────────────────────────────────────────────────


def draft_details(conn: sqlite3.Connection, drafts: list[dict],
                  authorship: list[tuple[str, int, str, str]]) -> dict[str, dict]:
    """One record per draft for the detail page: abstract, authors, references."""
    by_name = {d["name"]: d for d in drafts}
    authors: dict[str, list[dict]] = defaultdict(list)
    for draft, pid, name, org in authorship:
        authors[draft].append({"id": pid, "name": name, "org": org})

    cites: dict[str, set[str]] = defaultdict(set)
    cited_by: dict[str, set[str]] = defaultdict(set)
    rfcs: dict[str, set[str]] = defaultdict(set)
    for name, ref_type, ref_id in conn.execute("SELECT draft_name, ref_type, ref_id FROM draft_refs"):
        if name not in by_name:
            continue
        if ref_type == "draft" and ref_id in by_name and ref_id != name:
            cites[name].add(ref_id)
            cited_by[ref_id].add(name)
        elif ref_type == "rfc":
            rfcs[name].add(str(ref_id))

    def rfc_number(ref: str) -> int:
        digits = "".join(ch for ch in ref if ch.isdigit())
        return int(digits) if digits else 0

    details = {}
    rows = conn.execute("SELECT name, rev, abstract, words FROM drafts WHERE source = 'ietf'")
    for name, rev, abstract, words in rows:
        if name not in by_name:
            continue
        details[name] = {
            **by_name[name],
            "rev": rev or "",
            "abstract": " ".join((abstract or "").split()),
            "words": words or 0,
            "authors": authors.get(name, []),
            "cites": sorted(cites[name]),
            "cited_by": sorted(cited_by[name]),
            "rfcs": sorted({rfc_number(r) for r in rfcs[name]} - {0}),
        }
    return details


def author_index(authorship: list[tuple[str, int, str, str]]) -> list[dict]:
    """Every author with their drafts and co-authors, most drafts first."""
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

    together: dict[int, Counter] = defaultdict(Counter)
    for pids in by_draft.values():
        for a, b in combinations(sorted(pids), 2):
            together[a][b] += 1
            together[b][a] += 1

    index = [
        {
            "id": pid,
            "name": name_of[pid],
            "org": orgs_of[pid].most_common(1)[0][0] if orgs_of[pid] else "",
            "drafts": sorted(drafts_of[pid]),
            "with": [[other, n] for other, n in
                     sorted(together[pid].items(), key=lambda kv: (-kv[1], name_of[kv[0]]))[:12]],
        }
        for pid in drafts_of
    ]
    index.sort(key=lambda a: (-len(a["drafts"]), a["name"]))
    return index


def landscape(conn: sqlite3.Connection, drafts: list[dict]) -> dict:
    """Drafts placed by text similarity (t-SNE of the stored embeddings).

    Returns the same structure as the network graphs, without edges, so the
    same renderer draws it. Empty when there are too few embeddings.
    """
    by_name = {d["name"]: d for d in drafts}
    names, vectors = [], []
    for name, blob in conn.execute("SELECT draft_name, vector FROM embeddings ORDER BY draft_name"):
        if name in by_name:
            vec = np.frombuffer(blob, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                names.append(name)
                vectors.append(vec / norm)
    empty = {"groups": [], "nodes": [], "edges": []}
    if len(names) < 10 or len({v.shape for v in vectors}) != 1:
        return empty

    from sklearn.manifold import TSNE

    matrix = np.vstack(vectors)
    perplexity = min(30.0, (len(names) - 1) / 3)
    points = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=0).fit_transform(matrix)
    low, high = points.min(axis=0), points.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    points = 2 * (points - low) / span - 1

    primary = [by_name[n]["categories"][0] if by_name[n]["categories"] else "" for n in names]
    groups = [cat for cat, _ in Counter(p for p in primary if p).most_common(MAX_GROUPS)]
    nodes = [
        {
            "label": by_name[name]["title"],
            "sub": " · ".join(filter(None, [name, ", ".join(by_name[name]["categories"])])),
            "g": groups.index(cat) if cat in groups else -1,
            "size": 1,
            "x": round(float(x), 4),
            "y": round(float(y), 4),
            "url": f"draft.html?name={name}",
        }
        for name, cat, (x, y) in zip(names, primary, points)
    ]
    return {"groups": groups, "nodes": nodes, "edges": []}


def topic_stats(drafts: list[dict], authorship: list[tuple[str, int, str, str]]) -> dict:
    """Per-topic counts, leading organizations and groups, and topic co-occurrence."""
    orgs_of: dict[str, set[str]] = defaultdict(set)
    for draft, _pid, _name, org in authorship:
        if org.lower() not in NOT_AN_ORG:
            orgs_of[draft].add(org)

    count: Counter = Counter()
    derived: Counter = Counter()
    orgs: dict[str, Counter] = defaultdict(Counter)
    groups: dict[str, Counter] = defaultdict(Counter)
    newest: dict[str, str] = {}
    pairs: Counter = Counter()
    for d in drafts:
        cats = list(dict.fromkeys(d["categories"]))
        for cat in cats:
            count[cat] += 1
            derived[cat] += 1 if d["derived"] else 0
            orgs[cat].update(orgs_of[d["name"]])
            if d["group"] and d["group"] != "none":
                groups[cat][d["group"]] += 1
            newest[cat] = max(newest.get(cat, ""), d["date"])
        for a, b in combinations(sorted(cats), 2):
            pairs[(a, b)] += 1

    order = [cat for cat, _ in count.most_common()]
    return {
        "topics": [
            {
                "name": cat,
                "drafts": count[cat],
                "derived": derived[cat],
                "orgs": orgs[cat].most_common(5),
                "groups": groups[cat].most_common(3),
                "newest": newest[cat],
            }
            for cat in order
        ],
        "order": order,
        "pairs": {f"{a}|{b}": n for (a, b), n in pairs.items()},
    }


def timeline(drafts: list[dict], months_shown: int = 36) -> dict:
    """Drafts per month of latest revision, split by first topic."""
    primary = Counter(d["categories"][0] for d in drafts if d["categories"])
    series = [cat for cat, _ in primary.most_common(MAX_GROUPS)]
    per_month: dict[str, Counter] = defaultdict(Counter)
    for d in drafts:
        if len(d["date"]) < 7:
            continue
        cat = d["categories"][0] if d["categories"] else ""
        per_month[d["date"][:7]][cat if cat in series else "other"] += 1
    months = sorted(per_month)[-months_shown:]
    return {
        "series": series + ["other"],
        "months": months,
        "counts": [[per_month[m][s] for s in series + ["other"]] for m in months],
    }


# ── pages ────────────────────────────────────────────────────────────────────


def topics_body(stats: dict) -> str:
    def cell_list(items: list[tuple[str, int]], mono: bool = False) -> str:
        cls = ' class="mono"' if mono else ""
        return ", ".join(f"<span{cls}>{escape(str(k))}</span> ({n})" for k, n in items) or "–"

    with_groups = any(t["groups"] for t in stats["topics"])
    rows = "".join(
        f'<tr><td><a href="drafts.html?cat={escape(t["name"], quote=True)}">{escape(t["name"])}</a>'
        + (f'<div class="note">{t["derived"]} by similarity</div>' if t["derived"] else "")
        + f'</td><td class="num">{t["drafts"]}</td><td>{cell_list(t["orgs"])}</td>'
        + (f'<td>{cell_list(t["groups"], mono=True)}</td>' if with_groups else "")
        + f'<td class="mono nowrap">{escape(t["newest"])}</td></tr>'
        for t in stats["topics"]
    )

    order = stats["order"]
    peak = max(stats["pairs"].values(), default=1)
    head = "".join(f'<th scope="col" title="{escape(c, quote=True)}">{i + 1}</th>' for i, c in enumerate(order))
    matrix = ""
    for i, a in enumerate(order):
        cells = ""
        for j, b in enumerate(order):
            if i == j:
                cells += '<td class="heat self"></td>'
                continue
            n = stats["pairs"].get("|".join(sorted((a, b))), 0)
            alpha = 0.08 + 0.82 * n / peak if n else 0
            label = f"{a} + {b}: {n} drafts"
            cells += (f'<td class="heat" style="--a:{alpha:.2f}" title="{escape(label, quote=True)}">'
                      f'{n or ""}</td>')
        matrix += f'<tr><th scope="row">{i + 1}. {escape(a)}</th>{cells}</tr>'

    return f"""<h1>Topics</h1>
<p class="lead">How the drafts spread over topics, who works on each topic and which topics
appear together. A draft can carry several topics. Topics are assigned by machine and can be wrong.</p>
<div class="scroll"><table>
  <thead><tr><th>Topic</th><th class="num">Drafts</th><th>Most active organizations</th>
  {"<th>Working groups</th>" if with_groups else ""}<th>Newest</th></tr></thead>
  <tbody>{rows}</tbody>
</table></div>
<section>
  <h2>Topics that appear together</h2>
  <p class="note">Number of drafts that carry both topics. Darker means more.</p>
  <div class="scroll"><table class="matrix">
    <thead><tr><th></th>{head}</tr></thead>
    <tbody>{matrix}</tbody>
  </table></div>
</section>"""


def timeline_body(data: dict) -> str:
    months, series, counts = data["months"], data["series"], data["counts"]
    if not months:
        return "<h1>Timeline</h1><p class=\"lead\">No dated drafts in this snapshot.</p>"
    colors = PALETTE[: len(series) - 1] + [OTHER_COLOR]
    totals = [sum(row) for row in counts]
    peak = max(totals) or 1
    step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000) if peak / s <= 6)
    top = step * -(-peak // step)

    left, right, upper, lower = 44, 8, 10, 44
    slot = 26
    width = left + right + slot * len(months)
    height = 320
    plot_h = height - upper - lower

    def y(value: float) -> float:
        return upper + plot_h * (1 - value / top)

    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             'aria-label="Drafts per month by topic; the table below holds the numbers">']
    for tick in range(0, top + 1, step):
        parts.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>'
                     f'<text class="axis" x="{left - 6}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick}</text>')
    for i, (month, row) in enumerate(zip(months, counts)):
        x = left + i * slot + 3
        base = 0
        for value, name, color in zip(row, series, colors):
            if value:
                parts.append(
                    f'<rect x="{x}" y="{y(base + value):.1f}" width="{slot - 6}" '
                    f'height="{max(0.0, y(base) - y(base + value) - 1):.1f}" fill="{color}">'
                    f"<title>{escape(month)} · {escape(name)}: {value}</title></rect>")
            base += value
        if month.endswith("-01") or i == 0:
            parts.append(f'<text class="axis" x="{x}" y="{height - lower + 16}">{escape(month[:4])}</text>')
        if int(month[5:7]) % 3 == 1:
            parts.append(f'<text class="axis" x="{x}" y="{height - lower + 30}">{escape(month[5:7])}</text>')
    parts.append("</svg>")

    legend = "".join(f'<li><i style="background:{c}"></i>{escape(s)}</li>' for s, c in zip(series, colors))
    head = "".join(f"<th class=\"num\">{escape(s)}</th>" for s in series)
    body = "".join(
        f'<tr><td class="mono nowrap">{escape(m)}</td>'
        + "".join(f'<td class="num">{v or ""}</td>' for v in row)
        + f'<td class="num"><b>{sum(row)}</b></td></tr>'
        for m, row in reversed(list(zip(months, counts)))
    )
    busiest = max(zip(totals, months))
    return f"""<h1>Timeline</h1>
<p class="lead">Drafts per month, split by their first topic. The month is that of the latest
revision, so a draft that keeps being revised moves forward in time. Busiest month in this
window: {escape(busiest[1])} with {busiest[0]} drafts.</p>
<div class="scroll chart">{"".join(parts)}</div>
<ul class="legend">{legend}</ul>
<section>
  <h2>Numbers</h2>
  <div class="scroll"><table class="compact">
    <thead><tr><th>Month</th>{head}<th class="num">All</th></tr></thead>
    <tbody>{body}</tbody>
  </table></div>
</section>"""


MAP_BODY = """<h1>Map of the drafts</h1>
<p class="lead">Each dot is a draft. Drafts with similar text lie close together; color shows
the first topic. Hover for the title, click to open the draft.</p>
<div class="controls">
  <input id="find" type="search" placeholder="Find a draft" aria-label="Find a draft">
  <button id="reset">Reset view</button>
  <span id="stats" class="note"></span>
</div>
<div class="graph-wrap">
  <canvas id="graph" role="img" aria-label="Scatter plot of drafts by text similarity; the draft list holds the same drafts as text"></canvas>
  <div id="tip" class="tip" hidden></div>
</div>
<ul id="legend" class="legend"></ul>
<section class="prose">
  <h2>How to read this</h2>
  <p>The positions come from t-SNE, a projection of the drafts' text embeddings
  (title, abstract and text, embedded with a local model) onto two dimensions. Only
  neighbourhoods are meaningful: drafts that sit together use similar language. The axes
  have no meaning, the distance between far-apart groups says little, and the picture
  changes when drafts are added. A draft's position says nothing about its quality.</p>
</section>
<ol id="top" hidden></ol>"""

MAP_SCRIPT = ('<script src="assets/graph.js"></script>\n'
              '<script>drawGraph("data/map.json", {points: true});</script>')

DRAFT_BODY = """<p class="note"><a href="drafts.html">← All drafts</a></p>
<h1 id="title">Draft</h1>
<p id="name" class="mono note"></p>
<p id="missing" class="lead" hidden>This draft is not part of the current snapshot.</p>
<div id="detail" hidden>
  <dl class="facts" id="facts"></dl>
  <p><a id="dt" rel="noopener">Open on the IETF Datatracker</a></p>
  <section><h2>Abstract</h2><p id="abstract" class="abstract"></p></section>
  <section><h2>Authors</h2><ul id="authors" class="plain"></ul></section>
  <section id="cites-box" hidden><h2>Refers to these drafts</h2><ul id="cites" class="plain"></ul></section>
  <section id="cited-box" hidden><h2>Referenced by these drafts</h2><ul id="cited" class="plain"></ul></section>
  <section id="rfcs-box" hidden><h2>RFCs referenced</h2><p id="rfcs" class="rfcs"></p></section>
</div>"""

DRAFT_SCRIPT = """<script>
(async () => {
  const name = new URLSearchParams(location.search).get('name') || '';
  const $ = id => document.getElementById(id);
  const el = (tag, text, attrs) => Object.assign(document.createElement(tag), { textContent: text }, attrs || {});
  let d = null;
  if (/^[A-Za-z0-9._-]+$/.test(name)) {
    const res = await fetch('data/draft/' + name + '.json');
    if (res.ok) d = await res.json();
  }
  if (!d) { $('title').textContent = 'Draft not found'; $('missing').hidden = false; return; }
  const titles = Object.fromEntries((await (await fetch('data/drafts.json')).json()).map(x => [x.name, x.title]));
  document.title = d.title + ' · IETF AI/agent drafts';
  $('title').textContent = d.title;
  $('name').textContent = d.name + (d.rev ? '-' + d.rev : '');
  const fact = (label, value) => { if (value) $('facts').append(el('dt', label), el('dd', value)); };
  fact('Latest revision', d.date);
  fact('Working group', d.group && d.group !== 'none' ? d.group : '');
  fact('Pages', d.pages ? String(d.pages) : '');
  fact('Topics', d.categories.join(', ') + (d.derived ? ' (assigned by similarity to analysed drafts)' : ''));
  $('dt').href = 'https://datatracker.ietf.org/doc/' + encodeURIComponent(d.name) + '/';
  $('abstract').textContent = d.abstract || 'No abstract in this snapshot.';
  if (!d.authors.length) $('authors').append(el('li', 'No author data in this snapshot.'));
  for (const a of d.authors) {
    const li = el('li', '');
    li.append(el('a', a.name, { href: 'author.html?id=' + a.id }));
    if (a.org) li.append(el('span', ' · ' + a.org, { className: 'note' }));
    $('authors').append(li);
  }
  const links = (box, list, names) => {
    if (!names.length) return;
    $(box).hidden = false;
    for (const n of names) {
      const li = el('li', '');
      li.append(el('a', titles[n] || n, { href: 'draft.html?name=' + encodeURIComponent(n) }),
                el('div', n, { className: 'mono note' }));
      $(list).append(li);
    }
  };
  links('cites-box', 'cites', d.cites);
  links('cited-box', 'cited', d.cited_by);
  if (d.rfcs.length) {
    $('rfcs-box').hidden = false;
    for (const n of d.rfcs) {
      $('rfcs').append(el('a', 'RFC ' + n, { href: 'https://www.rfc-editor.org/rfc/rfc' + n, rel: 'noopener' }), ' ');
    }
  }
  $('detail').hidden = false;
})();
</script>"""

AUTHOR_BODY = """<p class="note"><a href="people.html">← All authors</a></p>
<h1 id="title">Author</h1>
<p id="org" class="lead"></p>
<p id="missing" class="lead" hidden>This author is not part of the current snapshot.</p>
<div id="detail" hidden>
  <p><a id="dt" rel="noopener">Open on the IETF Datatracker</a></p>
  <section><h2 id="drafts-title">Drafts</h2><ul id="drafts" class="plain"></ul></section>
  <section id="with-box" hidden><h2>Wrote with</h2><ul id="with" class="plain cols"></ul></section>
</div>"""

AUTHOR_SCRIPT = """<script>
(async () => {
  const id = Number(new URLSearchParams(location.search).get('id'));
  const $ = x => document.getElementById(x);
  const el = (tag, text, attrs) => Object.assign(document.createElement(tag), { textContent: text }, attrs || {});
  const [authors, drafts] = await Promise.all(
    ['data/authors.json', 'data/drafts.json'].map(async u => (await fetch(u)).json()));
  const a = authors.find(x => x.id === id);
  if (!a) { $('title').textContent = 'Author not found'; $('missing').hidden = false; return; }
  const byName = Object.fromEntries(drafts.map(d => [d.name, d]));
  const people = Object.fromEntries(authors.map(x => [x.id, x.name]));
  document.title = a.name + ' · IETF AI/agent drafts';
  $('title').textContent = a.name;
  $('org').textContent = a.org;
  // The Datatracker addresses people by name; its numeric id is not a page.
  $('dt').href = 'https://datatracker.ietf.org/person/' + encodeURIComponent(a.name);
  $('drafts-title').textContent = a.drafts.length + (a.drafts.length === 1 ? ' draft' : ' drafts') + ' in this collection';
  const mine = a.drafts.map(n => byName[n]).filter(Boolean).sort((x, y) => y.date.localeCompare(x.date));
  for (const d of mine) {
    const li = el('li', '');
    li.append(el('a', d.title, { href: 'draft.html?name=' + encodeURIComponent(d.name) }),
              el('div', [d.name, d.date, d.categories.join(', ')].filter(Boolean).join(' · '), { className: 'note' }));
    $('drafts').append(li);
  }
  if (a.with.length) {
    $('with-box').hidden = false;
    for (const [other, n] of a.with) {
      const li = el('li', '');
      li.append(el('a', people[other] || String(other), { href: 'author.html?id=' + other }),
                el('span', ' · ' + n + (n === 1 ? ' draft' : ' drafts'), { className: 'note' }));
      $('with').append(li);
    }
  }
  $('detail').hidden = false;
})();
</script>"""

PEOPLE_BODY = """<h1>Authors</h1>
<p class="lead">Everyone who wrote a draft in this collection, with the organization named
most often on their drafts. See also the <a href="authors.html">co-authorship graph</a>.</p>
<div class="controls">
  <input id="q" type="search" placeholder="Search name or organization" aria-label="Search authors">
  <span id="count" class="note"></span>
</div>
<table>
  <thead><tr><th>Author</th><th>Organization</th><th class="num">Drafts</th></tr></thead>
  <tbody id="rows"></tbody>
</table>
<button id="more" hidden>Show more</button>"""

PEOPLE_SCRIPT = """<script>
(async () => {
  const authors = await (await fetch('data/authors.json')).json();
  const q = document.getElementById('q'), rows = document.getElementById('rows');
  const more = document.getElementById('more'), count = document.getElementById('count');
  q.value = new URLSearchParams(location.search).get('q') || '';
  let limit = 100;
  function render() {
    const needle = q.value.trim().toLowerCase();
    const hits = authors.filter(a => !needle || (a.name + ' ' + a.org).toLowerCase().includes(needle));
    rows.replaceChildren();
    for (const a of hits.slice(0, limit)) {
      const tr = rows.insertRow();
      const link = document.createElement('a');
      link.href = 'author.html?id=' + a.id; link.textContent = a.name;
      tr.insertCell().append(link);
      tr.insertCell().textContent = a.org;
      const n = tr.insertCell(); n.textContent = a.drafts.length; n.className = 'num';
    }
    count.textContent = hits.length + ' of ' + authors.length;
    more.hidden = hits.length <= limit;
  }
  q.addEventListener('input', () => { limit = 100; render(); });
  more.addEventListener('click', () => { limit += 200; render(); });
  render();
})();
</script>"""

EXTRA_STYLE = """\
.num { text-align: right; font-variant-numeric: tabular-nums; }
.nowrap { white-space: nowrap; }
.scroll { overflow-x: auto; }
.chart { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: .6rem; }
.chart svg { display: block; }
.chart .grid { stroke: var(--line); stroke-width: 1; }
.chart .axis { fill: var(--muted); font-size: 11px; }
table.compact td, table.compact th { padding: .25rem .5rem; }
table.compact td:first-child, table.matrix td:first-child { min-width: 0; }
table.matrix { width: auto; font-size: .8rem; }
table.matrix th[scope=row] { font-weight: 400; color: var(--text); white-space: nowrap; }
table.matrix th[scope=col] { text-align: center; }
td.heat { text-align: center; min-width: 2.1rem; padding: .3rem; font-variant-numeric: tabular-nums;
  background: color-mix(in srgb, var(--bar) calc(var(--a, 0) * 100%), transparent); }
td.heat.self { background: var(--line); }
.facts { display: grid; grid-template-columns: max-content 1fr; gap: .25rem 1.2rem; margin: 1rem 0; }
.facts dt { color: var(--muted); font-size: .9rem; }
.facts dd { margin: 0; }
.abstract { max-width: 46rem; white-space: pre-line; }
.plain { list-style: none; padding: 0; margin: 0; display: grid; gap: .5rem; }
.plain.cols { display: block; columns: 2 16rem; }
.plain.cols li { break-inside: avoid; margin-bottom: .35rem; }
.rfcs { display: flex; flex-wrap: wrap; gap: .3rem .9rem; font-size: .9rem; }
"""


def write_json(path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
