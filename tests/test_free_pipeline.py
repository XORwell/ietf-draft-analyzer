"""Tests for the free pipeline parts: neighbour categories, static site, two-pass classifier."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from ietf_analyzer import knn_categories, site
from ietf_analyzer.classifier import Classifier, SIMILARITY_ACCEPT, SIMILARITY_REJECT


def _vec(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def _embed_seeded(db):
    """Two clusters: the agent drafts point one way, the ML traffic draft another."""
    db.store_embedding("draft-alpha-agent-comm", "test", _vec(1, 0.05, 0))
    db.store_embedding("draft-gamma-agent-id", "test", _vec(0.9, 0.3, 0))
    db.store_embedding("draft-epsilon-discovery", "test", _vec(0.8, 0.1, 0.3))
    db.store_embedding("draft-delta-safety", "test", _vec(0.1, 0.2, 1))
    db.store_embedding("draft-beta-ml-traffic", "test", _vec(0, 1, 0))


# ── neighbour categories ──────────────────────────────────────────────


def test_unrated_draft_gets_category_of_nearest_analysed_draft(seeded_db, sample_draft):
    _embed_seeded(seeded_db)
    new = replace(sample_draft, name="draft-new-traffic", categories=[], full_text=None)
    seeded_db.upsert_draft(new)
    seeded_db.store_embedding(new.name, "test", _vec(0.02, 1, 0.01))

    assert knn_categories.categorize_missing(seeded_db.conn) == 1

    row = seeded_db.conn.execute(
        "SELECT categories, categories_source FROM drafts WHERE name = ?", (new.name,)
    ).fetchone()
    assert json.loads(row["categories"])[0] == "ML traffic mgmt"
    assert row["categories_source"] == "knn"


def test_analysed_drafts_and_drafts_without_embedding_are_left_alone(seeded_db, sample_draft):
    _embed_seeded(seeded_db)
    seeded_db.upsert_draft(replace(sample_draft, name="draft-no-embedding", categories=[]))
    before = seeded_db.conn.execute("SELECT name, categories FROM drafts ORDER BY name").fetchall()

    assert knn_categories.categorize_missing(seeded_db.conn) == 0

    after = seeded_db.conn.execute("SELECT name, categories FROM drafts ORDER BY name").fetchall()
    assert [tuple(r) for r in after] == [tuple(r) for r in before]


def test_derived_categories_never_serve_as_reference(seeded_db, sample_draft):
    _embed_seeded(seeded_db)
    for i in range(3):
        d = replace(sample_draft, name=f"draft-new-{i}", categories=[])
        seeded_db.upsert_draft(d)
        seeded_db.store_embedding(d.name, "test", _vec(0, 1, 0.01 * i))
    knn_categories.categorize_missing(seeded_db.conn)

    names, _labels, _vectors = knn_categories.reference_set(seeded_db.conn)
    assert not any(n.startswith("draft-new-") for n in names)


def test_predict_keeps_only_categories_with_enough_votes():
    labels = [["A", "B"], ["A"], ["A", "C"], ["D"]]
    sims = np.array([0.95, 0.94, 0.93, 0.2], dtype=np.float32)
    assert knn_categories.predict(sims, labels) == ["A"]


# ── static site ───────────────────────────────────────────────────────


def test_site_contains_public_data_but_no_ratings(seeded_db, tmp_path):
    seeded_db.conn.commit()
    out = tmp_path / "site"

    meta = site.build_site(seeded_db.db_path, out, imprint_url="https://example.org/imprint",
                           contact_email="contact@example.org")

    assert meta["drafts"] == 5
    for page, _label in site.PAGES:
        assert (out / page).is_file()
    drafts = json.loads((out / "data" / "drafts.json").read_text())
    assert set(drafts[0]) == {"name", "title", "date", "group", "pages", "categories", "derived",
                              "authors"}
    everything = "".join(p.read_text() for p in out.rglob("*") if p.is_file())
    for private in ("novelty", "maturity", "momentum", "Summary for draft"):
        assert private not in everything
    assert "https://example.org/imprint" in (out / "index.html").read_text()
    assert 'href="mailto:contact@example.org"' in (out / "citations.html").read_text()
    # Nothing is loaded from another host.
    assert 'src="http' not in everything and "@import" not in everything


def test_site_skips_false_positives_and_marks_derived_topics(seeded_db, sample_draft, tmp_path):
    seeded_db.conn.execute(
        "UPDATE ratings SET false_positive = 1 WHERE draft_name = 'draft-beta-ml-traffic'"
    )
    seeded_db.upsert_draft(replace(sample_draft, name="draft-new", categories=["A2A protocols"]))
    seeded_db.conn.commit()

    site.build_site(seeded_db.db_path, tmp_path)

    drafts = {d["name"]: d for d in json.loads((tmp_path / "data" / "drafts.json").read_text())}
    assert "draft-beta-ml-traffic" not in drafts
    assert drafts["draft-new"]["derived"] is True
    assert drafts["draft-alpha-agent-comm"]["derived"] is False


def test_author_graph_links_coauthors_and_drops_loners():
    authorship = [
        ("d1", 1, "Ann", "Acme"), ("d1", 2, "Ben", "Bolt"),
        ("d2", 1, "Ann", "Acme"), ("d2", 2, "Ben", "Bolt"),
        ("d3", 3, "Cyd", "Acme"), ("d4", 3, "Cyd", "Acme"),
    ]
    graph = site.author_graph(authorship)
    assert sorted(n["label"] for n in graph["nodes"]) == ["Ann", "Ben"]
    assert graph["edges"] == [[0, 1, 2]]
    assert all(-1 <= n["x"] <= 1 and -1 <= n["y"] <= 1 for n in graph["nodes"])


def test_org_graph_ignores_independents():
    authorship = [
        ("d1", 1, "Ann", "Acme"), ("d1", 2, "Ben", "Bolt"), ("d1", 4, "Dee", "Independent"),
        ("d2", 1, "Ann", "Acme"), ("d2", 2, "Ben", "Bolt"), ("d2", 4, "Dee", "Independent"),
    ]
    graph = site.org_graph(authorship)
    assert sorted(n["label"] for n in graph["nodes"]) == ["Acme", "Bolt"]


# ── classifier ────────────────────────────────────────────────────────


class _FakeOllama:
    """Returns a preset similarity per title and records the order of calls."""

    def __init__(self, sims: dict[str, float]):
        self.sims = sims
        self.calls: list[str] = []

    def embed(self, model, input):
        self.calls.append("embed")
        sim = self.sims.get(input.split("\n")[0])
        if sim is None:  # the reference description
            return {"embeddings": [[1.0, 0.0]]}
        return {"embeddings": [[sim, (1 - sim * sim) ** 0.5]]}

    def chat(self, model, messages, options):
        self.calls.append("chat")
        return {"message": {"content": "yes" if "keep" in messages[0]["content"] else "no"}}


def test_classify_batch_embeds_everything_before_asking_the_chat_model(tmp_db):
    middle = (SIMILARITY_ACCEPT + SIMILARITY_REJECT) / 2
    clf = Classifier(tmp_db.config)
    clf.client = _FakeOllama({
        "clear": SIMILARITY_ACCEPT + 0.05, "off": SIMILARITY_REJECT - 0.05,
        "keep me": middle, "drop me": middle,
    })
    drafts = [{"name": t, "title": t, "abstract": ""} for t in ("keep me", "clear", "drop me", "off")]

    seen = []
    relevant, irrelevant = clf.classify_batch(
        drafts, verbose=False, on_verdict=lambda d, ok, how: seen.append((d["name"], ok, how)))

    assert seen == [("clear", True, "embedding_accept"), ("off", False, "embedding_reject"),
                    ("keep me", True, "chat_yes"), ("drop me", False, "chat_no")]
    assert [d["name"] for d in relevant] == ["keep me", "clear"]
    assert [d["name"] for d in irrelevant] == ["drop me", "off"]
    assert clf.client.calls == ["embed"] * 5 + ["chat"] * 2


# ── embeddings ────────────────────────────────────────────────────────


def test_embed_text_shortens_input_that_exceeds_the_model_context(tmp_db):
    import ollama

    from ietf_analyzer.embeddings import Embedder

    class Client:
        lengths: list[int] = []

        def embed(self, model, input):
            self.lengths.append(len(input))
            if len(input) > 10000:
                raise ollama.ResponseError("the input length exceeds the context length", 400)
            return {"embeddings": [[1.0, 2.0]]}

    embedder = Embedder(tmp_db.config, tmp_db)
    embedder.client = Client()

    assert embedder.embed_text("x" * 50000).tolist() == [1.0, 2.0]
    assert Client.lengths == [32000, 16000, 8000]


def test_site_gets_its_own_imprint_page_when_operator_is_given(seeded_db, tmp_path):
    seeded_db.conn.commit()
    out = tmp_path / "site"

    site.build_site(seeded_db.db_path, out, imprint_url="https://example.org/imprint",
                    contact_email="contact@example.org", imprint_name="Jane Example",
                    imprint_address="Example Street 1 | 12345 Example City")

    imprint = (out / "imprint.html").read_text()
    assert "Jane Example<br>Example Street 1<br>12345 Example City" in imprint
    assert "§ 5 DDG</h2>" in imprint and "nicht-kommerzielles" not in imprint
    assert "mailto:contact@example.org" in imprint and "GitHub Pages" in imprint
    index = (out / "index.html").read_text()
    assert 'href="imprint.html"' in index and "https://example.org/imprint" not in index


def test_imprint_without_address_declares_a_private_project(seeded_db, tmp_path):
    seeded_db.conn.commit()
    out = tmp_path / "site"

    site.build_site(seeded_db.db_path, out, imprint_name="Jane Example",
                    contact_email="contact@example.org")

    imprint = (out / "imprint.html").read_text()
    assert "privates, nicht-kommerzielles" in imprint and "freiwillig" in imprint
    assert "Jane Example<br>E-Mail" in imprint


def test_site_has_no_imprint_page_without_an_operator(seeded_db, tmp_path):
    seeded_db.conn.commit()
    out = tmp_path / "site"

    site.build_site(seeded_db.db_path, out, contact_email="contact@example.org")

    assert not (out / "imprint.html").exists()
    assert "imprint.html" not in (out / "index.html").read_text()


def test_classifier_rejections_are_remembered_and_expire(tmp_db):
    tmp_db.remember_classifier_reject("draft-off-topic", "chat_no")
    tmp_db.conn.execute(
        "INSERT INTO classifier_rejects VALUES ('draft-old', 'chat_no', datetime('now', '-400 days'))")
    tmp_db.conn.commit()

    assert tmp_db.classifier_rejects() == {"draft-off-topic"}


def test_site_has_detail_pages_and_further_views(seeded_db, tmp_path):
    seeded_db.conn.commit()
    out = tmp_path / "site"

    site.build_site(seeded_db.db_path, out)

    for page in ("topics.html", "timeline.html", "map.html", "people.html", *site.DETAIL_PAGES):
        assert (out / page).exists(), page
    drafts = json.loads((out / "data" / "drafts.json").read_text())
    detail = json.loads((out / "data" / "draft" / f"{drafts[0]['name']}.json").read_text())
    assert {"abstract", "authors", "cites", "cited_by", "rfcs", "rev"} <= set(detail)
    assert not {"full_text", "novelty", "summary"} & set(detail)
    authors = json.loads((out / "data" / "authors.json").read_text())
    assert authors and {"id", "name", "org", "drafts", "with"} == set(authors[0])
    assert all(set(a["drafts"]) <= {d["name"] for d in drafts} for a in authors)
    # Graph nodes lead to pages of this site, which link on to the Datatracker.
    for graph in ("graph-authors.json", "graph-citations.json"):
        nodes = json.loads((out / "data" / graph).read_text())["nodes"]
        assert all(not n["url"].startswith("http") for n in nodes)
    # The Datatracker has no page under a person's numeric id, only under the name.
    assert "ietf.org/person/' + encodeURIComponent(a.name)" in (out / "author.html").read_text()
    assert "<svg" in (out / "timeline.html").read_text()
    assert 'class="matrix"' in (out / "topics.html").read_text()


def test_map_needs_enough_embeddings_and_is_reproducible(seeded_db):
    import numpy as np

    from ietf_analyzer import site_extra

    conn = seeded_db.conn
    drafts = site._corpus(conn)
    assert site_extra.landscape(conn, drafts)["nodes"] == []  # five drafts are too few

    rng = np.random.default_rng(0)
    many = []
    for i in range(24):
        name = f"draft-map-{i:02d}"
        conn.execute("INSERT INTO drafts (name, rev, title, abstract, time, source) VALUES (?, '00', ?, '', "
                     "'2025-01-01T00:00:00Z', 'ietf')", (name, f"Map {i}"))
        conn.execute("INSERT OR REPLACE INTO embeddings (draft_name, model, vector) VALUES (?, 'test', ?)",
                     (name, rng.normal(size=16).astype(np.float32).tobytes()))
        many.append(name)
    conn.commit()
    drafts = site._corpus(conn)

    first = site_extra.landscape(conn, drafts)
    again = site_extra.landscape(conn, drafts)

    assert first == again
    placed = {n["url"].split("=")[1] for n in first["nodes"]}
    assert set(many) <= placed
    assert all(-1 <= n["x"] <= 1 and -1 <= n["y"] <= 1 for n in first["nodes"])


def test_timeline_and_topic_statistics():
    from ietf_analyzer import site_extra

    drafts = [
        {"name": "a", "date": "2025-01-10", "categories": ["X", "Y"], "derived": False, "group": ""},
        {"name": "b", "date": "2025-01-20", "categories": ["X"], "derived": True, "group": "wimse"},
        {"name": "c", "date": "2025-03-01", "categories": [], "derived": False, "group": ""},
    ]
    authorship = [("a", 1, "Ann", "Acme"), ("b", 1, "Ann", "Acme"), ("b", 2, "Bo", "")]

    line = site_extra.timeline(drafts)
    assert line["months"] == ["2025-01", "2025-03"]
    assert line["series"] == ["X", "other"] and line["counts"] == [[2, 0], [0, 1]]

    stats = site_extra.topic_stats(drafts, authorship)
    assert stats["order"] == ["X", "Y"] and stats["pairs"] == {"X|Y": 1}
    top = stats["topics"][0]
    assert (top["drafts"], top["derived"], top["orgs"], top["groups"]) == (2, 1, [("Acme", 2)], [("wimse", 1)])

    people = site_extra.author_index(authorship)
    assert [(p["name"], p["drafts"], p["with"]) for p in people] == [
        ("Ann", ["a", "b"], [[2, 1]]), ("Bo", ["b"], [[1, 1]])]


# ── working groups, stats ─────────────────────────────────────────────


def test_groups_are_resolved_once_per_group_and_survive_a_refetch(tmp_db, sample_draft):
    import httpx

    from ietf_analyzer.config import Config
    from ietf_analyzer.fetcher import Fetcher

    wimse, none, broken = "/api/v1/group/group/1/", "/api/v1/group/group/1027/", "/api/v1/group/group/9/"
    for name, uri in (("draft-a", wimse), ("draft-b", wimse), ("draft-c", none), ("draft-d", broken)):
        tmp_db.upsert_draft(replace(sample_draft, name=name, group=None, group_uri=uri))
    tmp_db.conn.commit()

    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path == broken:
            return httpx.Response(500)
        return httpx.Response(200, json={"acronym": "wimse" if request.url.path == wimse else "none"})

    fetcher = Fetcher(Config(fetch_delay=0))
    fetcher.client = httpx.Client(transport=httpx.MockTransport(handler))

    assert fetcher.resolve_groups(tmp_db) == 3
    assert sorted(calls) == sorted([wimse, none, broken])
    assert tmp_db.unresolved_group_uris() == [broken]  # retried on the next run

    # A metadata re-fetch has no resolved group: keep it, unless the draft moved to another group.
    tmp_db.upsert_draft(replace(sample_draft, name="draft-a", group=None, group_uri=wimse))
    tmp_db.upsert_draft(replace(sample_draft, name="draft-b", group=None, group_uri=broken))
    groups = dict(tmp_db.conn.execute('SELECT name, "group" FROM drafts'))
    assert (groups["draft-a"], groups["draft-b"]) == ("wimse", None)


def test_site_shows_individual_submissions_without_a_group(seeded_db, sample_draft, tmp_path):
    seeded_db.upsert_draft(replace(sample_draft, name="draft-individual", group="none"))
    seeded_db.conn.commit()
    site.build_site(seeded_db.config.db_path, tmp_path / "site")
    drafts = json.loads((tmp_path / "site" / "data" / "drafts.json").read_text())
    assert {d["name"]: d["group"] for d in drafts}["draft-individual"] == ""


def test_latest_draft_time_ignores_other_sources(tmp_db, sample_draft):
    from ietf_analyzer import seed

    tmp_db.upsert_draft(sample_draft)
    tmp_db.upsert_draft(replace(sample_draft, name="w3c-thing", source="w3c", time="20260120"))
    tmp_db.conn.commit()
    assert seed.stats(tmp_db.config.db_path)["latest_draft_time"] == sample_draft.time


def test_search_fetches_every_page_of_a_keyword():
    import httpx

    from ietf_analyzer.config import Config
    from ietf_analyzer.fetcher import Fetcher

    total = 250

    def handler(request):
        offset, limit = int(request.url.params["offset"]), int(request.url.params["limit"])
        objects = [{"name": f"draft-{i}", "time": "2026-01-01T00:00:00Z"}
                   for i in range(offset, min(offset + limit, total))]
        more = offset + limit < total
        return httpx.Response(200, json={
            "meta": {"total_count": total, "next": "more" if more else None}, "objects": objects})

    fetcher = Fetcher(Config(fetch_delay=0))
    fetcher.client = httpx.Client(transport=httpx.MockTransport(handler))

    assert len(fetcher.search_drafts(keywords=["agent"], since="2026-01-01")) == total
    assert len(fetcher.search_drafts(keywords=["agent"], since="2026-01-01", limit_per_keyword=120)) == 120
