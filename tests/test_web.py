"""Tests for Flask web routes using the test client.

Uses the real data/drafts.db so templates can render with actual data.
"""

from __future__ import annotations

import os
import re
import sys

import pytest

# Ensure src is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from webui.app import create_app


@pytest.fixture
def client():
    """Create a Flask test client in dev mode (admin enabled)."""
    # Reset auth module state so create_app can re-initialize
    import webui.auth as auth_mod
    auth_mod._initialized = False
    auth_mod._dev_mode = False

    app = create_app(dev=True)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.fixture
def prod_client():
    """Create a Flask test client in production mode (admin disabled)."""
    import webui.auth as auth_mod
    auth_mod._initialized = False
    auth_mod._dev_mode = False

    app = create_app(dev=False)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


# ── Public pages ──────────────────────────────────────────────────────


def test_overview_page(client):
    resp = client.get("/")
    assert resp.status_code == 200


def test_drafts_page(client):
    resp = client.get("/drafts")
    assert resp.status_code == 200


def test_authors_page(client):
    resp = client.get("/authors")
    assert resp.status_code == 200


def test_search_page_empty(client):
    resp = client.get("/search")
    assert resp.status_code == 200


def test_search_page_with_query(client):
    resp = client.get("/search?q=agent")
    assert resp.status_code == 200


def test_about_page(client):
    resp = client.get("/about")
    assert resp.status_code == 200


def test_ratings_page(client):
    resp = client.get("/ratings")
    assert resp.status_code == 200


def test_citations_page(client):
    resp = client.get("/citations")
    assert resp.status_code == 200


def test_ideas_page(client):
    resp = client.get("/ideas")
    assert resp.status_code == 200


def test_idea_clusters_page(client):
    resp = client.get("/idea-clusters")
    assert resp.status_code == 200


def test_architecture_page(client):
    resp = client.get("/architecture")
    assert resp.status_code == 200


# ── 404 handling ──────────────────────────────────────────────────────


def test_404_for_nonexistent_page(client):
    resp = client.get("/this-page-does-not-exist")
    assert resp.status_code == 404


def test_404_for_nonexistent_draft(client):
    resp = client.get("/drafts/draft-nonexistent-foobar-xyz")
    assert resp.status_code == 404


# ── Admin pages (dev mode) ───────────────────────────────────────────


def test_gaps_page_dev(client):
    resp = client.get("/gaps")
    assert resp.status_code == 200


def test_monitor_page_dev(client):
    resp = client.get("/monitor")
    assert resp.status_code == 200


def test_proposals_page_dev(client):
    resp = client.get("/proposals")
    assert resp.status_code == 200


# ── Admin pages (production = 404) ───────────────────────────────────


def test_gaps_page_prod_hidden(prod_client):
    resp = prod_client.get("/gaps")
    assert resp.status_code == 404


def test_monitor_page_prod_hidden(prod_client):
    resp = prod_client.get("/monitor")
    assert resp.status_code == 404


def test_proposals_page_prod_hidden(prod_client):
    resp = prod_client.get("/proposals")
    assert resp.status_code == 404


# ── API endpoints ─────────────────────────────────────────────────────


def test_api_stats(client):
    resp = client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)
    assert "total_drafts" in data or "drafts" in data or len(data) > 0


def test_api_drafts(client):
    resp = client.get("/api/drafts")
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)


def test_api_ratings(client):
    resp = client.get("/api/ratings")
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)


def test_api_timeline(client):
    resp = client.get("/api/timeline")
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, (dict, list))


def test_api_categories(client):
    resp = client.get("/api/categories")
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)


def test_api_ideas(client):
    resp = client.get("/api/ideas")
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)


def test_api_search_empty(client):
    resp = client.get("/api/search")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "drafts" in data


def test_api_search_with_query(client):
    resp = client.get("/api/search?q=agent")
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)


def test_api_draft_detail_not_found(client):
    resp = client.get("/api/drafts/nonexistent-draft-xyz")
    assert resp.status_code == 404
    data = resp.get_json()
    assert "error" in data


def test_api_architecture(client):
    resp = client.get("/api/architecture")
    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)


def test_api_idea_clusters(client):
    resp = client.get("/api/idea-clusters")
    assert resp.status_code == 200


def test_api_citations(client):
    resp = client.get("/api/citations")
    assert resp.status_code == 200


def test_api_author_network(client):
    resp = client.get("/api/authors/network")
    assert resp.status_code == 200


# ── CSV export format ─────────────────────────────────────────────────


def test_api_drafts_csv(client):
    resp = client.get("/api/drafts?format=csv")
    assert resp.status_code == 200
    assert "text/csv" in resp.content_type


def test_api_categories_csv(client):
    resp = client.get("/api/categories?format=csv")
    assert resp.status_code == 200
    assert "text/csv" in resp.content_type


# ── Fixture-backed app (seeded DB with known scores) ─────────────────

_SETTINGS_ENV = (
    "IETF_ANALYZER_SHOW_SCORES",
    "IETF_ANALYZER_IMPRINT_NAME",
    "IETF_ANALYZER_IMPRINT_ADDRESS",
    "IETF_ANALYZER_IMPRINT_EMAIL",
    "IETF_ANALYZER_IMPRINT_HOSTING",
)

ALPHA = "draft-alpha-agent-comm"
# Rating seeded below: novelty 4, maturity 3, overlap 2, momentum 3, relevance 5
# -> composite 4*0.30 + 5*0.25 + 3*0.20 + 3*0.15 + (6-2)*0.10 = 3.9
ALPHA_SCORE = 3.9
SCORE_KEYS = {"score", "novelty", "maturity", "overlap", "momentum", "relevance", "readiness"}
NOTE_MARKERS = [
    "NOVELTY-NOTE-ZETA", "MATURITY-NOTE-ZETA", "OVERLAP-NOTE-ZETA",
    "MOMENTUM-NOTE-ZETA", "RELEVANCE-NOTE-ZETA",
]


@pytest.fixture
def make_client(seeded_db, monkeypatch):
    """Factory for test clients running against the seeded fixture DB.

    Usage: ``make_client(dev=False, IETF_ANALYZER_SHOW_SCORES="1")``.
    Settings env vars not passed explicitly are unset, so the defaults apply.
    """
    from ietf_analyzer.models import Rating
    import webui.auth as auth_mod
    import webui.data._shared as shared_mod

    seeded_db.upsert_rating(Rating(
        draft_name=ALPHA,
        novelty=4, maturity=3, overlap=2, momentum=3, relevance=5,
        summary="SUMMARY-VISIBLE-ZETA",
        novelty_note=NOTE_MARKERS[0],
        maturity_note=NOTE_MARKERS[1],
        overlap_note=NOTE_MARKERS[2],
        momentum_note=NOTE_MARKERS[3],
        relevance_note=NOTE_MARKERS[4],
        categories=["A2A protocols"],
        rated_at="2025-06-20T10:00:00+00:00",
    ))
    seeded_db.conn.execute(
        "UPDATE ideas SET novelty_score = 4 WHERE title = 'Agent Handshake'"
    )
    # Give one author 3+ drafts so the author network has a node with avg_score
    seeded_db.upsert_draft_author("draft-beta-ml-traffic", 1001, 2, "ExampleCorp")
    seeded_db.conn.commit()

    for var in _SETTINGS_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("IETF_ANALYZER_DB_PATH", seeded_db.config.db_path)
    # The data layer caches expensive results process-wide; keep the fixture DB
    # and the real DB used by other tests from seeing each other's entries.
    shared_mod._cache.clear()

    def _make(dev: bool = False, **env):
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        auth_mod._dev_mode = False
        app = create_app(dev=dev)
        app.config["TESTING"] = True
        return app.test_client()

    yield _make
    shared_mod._cache.clear()


def _text(resp) -> str:
    return resp.get_data(as_text=True)


# ── LLM scores hidden by default ─────────────────────────────────────


def test_scores_off_overview(make_client):
    body = _text(make_client().get("/"))
    assert "Drafts by Category" in body
    assert "scoreHist" not in body
    assert "Composite Score" not in body
    assert "Category Rating Profiles" not in body
    assert "const scores" not in body and "const radar" not in body
    assert 'href="/ratings"' not in body
    assert "novelty" not in body.lower()


def test_scores_on_overview(make_client):
    body = _text(make_client(IETF_ANALYZER_SHOW_SCORES="1").get("/"))
    assert "Composite Score Distribution" in body
    assert "Category Rating Profiles" in body
    assert f"const scores = [{ALPHA_SCORE}" in body or f", {ALPHA_SCORE}" in body
    assert 'href="/ratings"' in body


def test_scores_off_draft_list(make_client):
    c = make_client()
    resp = c.get("/drafts")
    assert resp.status_code == 200
    body = _text(resp)
    # Catalog content stays
    assert "Alpha Agent Communication" in body
    assert "SUMMARY-VISIBLE-ZETA" in body
    assert "A2A protocols" in body
    # No score column, badge, filter or sort options
    assert 'class="score-badge' not in body
    assert 'class="dim-bar-fill' not in body
    assert 'name="min_score"' not in body
    assert "min_score" not in body
    for key in ("score", "novelty", "maturity", "relevance", "momentum", "overlap", "readiness"):
        assert f'value="{key}"' not in body
        assert f"sort={key}" not in body
    # Default order is newest first (Epsilon 2025-05-30 ... Alpha 2025-01-10)
    assert body.index("Epsilon Agent Discovery") < body.index("Alpha Agent Communication")
    assert '<option value="date" selected>' in body


def test_scores_off_draft_list_ignores_score_params(make_client):
    c = make_client()
    body = _text(c.get("/drafts?sort=novelty&min_score=4.9"))
    # min_score would filter out every fixture draft if it were honoured
    for title in ("Alpha Agent Communication", "Beta ML Traffic Optimization",
                  "Gamma Agent Identity", "Delta AI Safety Framework", "Epsilon Agent Discovery"):
        assert title in body
    assert body.index("Epsilon Agent Discovery") < body.index("Gamma Agent Identity")
    assert "min_score" not in body


def test_scores_off_category_summary(make_client):
    body = _text(make_client().get("/drafts?cat=A2A+protocols"))
    assert "Latest Drafts" in body
    assert "Avg Score" not in body
    assert "Rating Profile" not in body
    assert "Top Drafts" not in body
    assert "composite score" not in body


def test_scores_on_draft_list(make_client):
    c = make_client(IETF_ANALYZER_SHOW_SCORES="true")
    body = _text(c.get("/drafts"))
    assert re.search(r'class="score-badge[^>]*>\s*3\.9\s*<', body)
    assert 'name="min_score"' in body
    assert '<option value="novelty"' in body
    assert "sort=score" in body
    assert '<option value="score" selected>' in body
    # Default order is by composite score: Epsilon (4.15) before Beta (3.05)
    assert body.index("Epsilon Agent Discovery") < body.index("Beta ML Traffic Optimization")
    summary = _text(c.get("/drafts?cat=A2A+protocols"))
    assert "Avg Score" in summary and "Top Drafts" in summary


def test_scores_off_draft_detail(make_client):
    resp = make_client().get(f"/drafts/{ALPHA}")
    assert resp.status_code == 200
    body = _text(resp)
    assert "Alpha Agent Communication" in body
    assert "SUMMARY-VISIBLE-ZETA" in body
    assert "A2A protocols" in body
    assert "Agent Handshake" in body
    for marker in NOTE_MARKERS:
        assert marker not in body
    assert "AI Rating Analysis" not in body
    assert 'class="score-badge' not in body
    assert 'class="score-ring ' not in body
    assert "Standards Readiness" not in body
    assert "N:4" not in body
    assert str(ALPHA_SCORE) not in body
    assert "/5</span>" not in body


def test_scores_on_draft_detail(make_client):
    body = _text(make_client(IETF_ANALYZER_SHOW_SCORES="yes").get(f"/drafts/{ALPHA}"))
    for marker in NOTE_MARKERS:
        assert marker in body
    assert "AI Rating Analysis" in body
    assert re.search(r'class="score-badge[^>]*>\s*3\.9\s*<', body)
    assert "Standards Readiness" in body
    assert "N:4" in body


def test_scores_off_ratings_hidden(make_client):
    c = make_client()
    assert c.get("/ratings").status_code == 404
    assert c.get("/api/ratings").status_code == 404
    assert c.get("/api/ratings?format=csv").status_code == 404
    assert 'href="/ratings"' not in _text(c.get("/drafts"))


def test_scores_on_ratings_visible(make_client):
    c = make_client(IETF_ANALYZER_SHOW_SCORES="1")
    assert c.get("/ratings").status_code == 200
    data = c.get("/api/ratings").get_json()
    assert ALPHA_SCORE in data["scores"]
    assert 'href="/ratings"' in _text(c.get("/drafts"))


def test_scores_off_api(make_client):
    c = make_client()

    listing = c.get("/api/drafts?sort=score&min_score=4.9").get_json()
    assert listing["total"] == 5  # min_score ignored
    assert [d["name"] for d in listing["drafts"]][0] == "draft-epsilon-discovery"  # newest first
    for item in listing["drafts"]:
        assert not SCORE_KEYS & set(item)
        assert {"name", "title", "date", "categories", "summary"} <= set(item)

    csv_header = _text(c.get("/api/drafts?format=csv")).splitlines()[0].split(",")
    assert not SCORE_KEYS & set(csv_header)

    detail = c.get(f"/api/drafts/{ALPHA}").get_json()
    assert detail["rating"] == {"summary": "SUMMARY-VISIBLE-ZETA", "categories": ["A2A protocols"]}
    assert "readiness" not in detail
    assert detail["ideas"] and all("novelty_score" not in i for i in detail["ideas"])
    raw = _text(c.get(f"/api/drafts/{ALPHA}"))
    for marker in NOTE_MARKERS:
        assert marker not in raw
    assert "_note" not in raw

    ideas = c.get("/api/ideas").get_json()
    assert ideas["ideas"] and all("novelty_score" not in i for i in ideas["ideas"])

    network = c.get("/api/authors/network").get_json()
    assert network["nodes"] and all("avg_score" not in n for n in network["nodes"])


def test_scores_on_api(make_client):
    c = make_client(IETF_ANALYZER_SHOW_SCORES="1")

    listing = c.get("/api/drafts").get_json()
    alpha = next(d for d in listing["drafts"] if d["name"] == ALPHA)
    assert SCORE_KEYS <= set(alpha)
    assert alpha["score"] == ALPHA_SCORE and alpha["novelty"] == 4 and alpha["relevance"] == 5
    assert c.get("/api/drafts?min_score=4.9").get_json()["total"] == 0

    detail = c.get(f"/api/drafts/{ALPHA}").get_json()
    assert detail["rating"]["score"] == ALPHA_SCORE
    assert detail["rating"]["novelty_note"] == "NOVELTY-NOTE-ZETA"
    assert "readiness" in detail
    assert any(i.get("novelty_score") == 4 for i in detail["ideas"])

    assert any(i.get("novelty_score") == 4 for i in c.get("/api/ideas").get_json()["ideas"])
    network = c.get("/api/authors/network").get_json()
    assert network["nodes"] and all("avg_score" in n for n in network["nodes"])


def test_scores_off_author_pages(make_client):
    c = make_client()
    body = _text(c.get("/authors/1001"))
    assert "Alpha Agent Communication" in body
    assert str(ALPHA_SCORE) not in body
    assert "avg_score" not in _text(c.get("/authors"))
    on = make_client(IETF_ANALYZER_SHOW_SCORES="1")
    assert str(ALPHA_SCORE) in _text(on.get("/authors/1001"))
    assert "avg_score" in _text(on.get("/authors"))


@pytest.mark.parametrize("value,expected", [
    ("1", True), ("true", True), ("YES", True),
    ("0", False), ("false", False), ("", False), ("on", False),
])
def test_show_scores_env_values(make_client, value, expected):
    c = make_client(IETF_ANALYZER_SHOW_SCORES=value)
    assert c.application.config["SHOW_SCORES"] is expected
    assert c.get("/ratings").status_code == (200 if expected else 404)


def test_dev_mode_implies_scores(make_client):
    c = make_client(dev=True)
    assert c.application.config["SHOW_SCORES"] is True
    assert c.get("/ratings").status_code == 200
    assert "NOVELTY-NOTE-ZETA" in _text(c.get(f"/drafts/{ALPHA}"))


# ── Imprint / privacy pages ──────────────────────────────────────────


def test_imprint_pages_hidden_without_operator(make_client):
    c = make_client()
    assert c.get("/impressum").status_code == 404
    assert c.get("/datenschutz").status_code == 404
    for url in ("/", "/drafts", "/about"):
        body = _text(c.get(url))
        assert "/impressum" not in body
        assert "/datenschutz" not in body


def test_imprint_pages_hidden_in_dev_without_operator(make_client):
    c = make_client(dev=True)
    assert c.get("/impressum").status_code == 404
    assert c.get("/datenschutz").status_code == 404


def test_imprint_pages_render_operator(make_client):
    c = make_client(
        IETF_ANALYZER_IMPRINT_NAME="Erika Mustermann",
        IETF_ANALYZER_IMPRINT_ADDRESS="Beispielweg 7|12345 Beispielstadt\\nDeutschland",
        IETF_ANALYZER_IMPRINT_EMAIL="operator@example.org",
    )
    for url in ("/impressum", "/datenschutz"):
        resp = c.get(url)
        assert resp.status_code == 200
        body = _text(resp)
        assert "Erika Mustermann" in body
        assert "Beispielweg 7" in body
        assert "12345 Beispielstadt" in body
        assert "Deutschland" in body
        assert "operator@example.org" in body
        # separators are turned into line breaks, not rendered literally
        assert "Beispielweg 7|" not in body and "\\n" not in body
    home = _text(c.get("/"))
    assert 'href="/impressum"' in home and 'href="/datenschutz"' in home


def test_imprint_hosting_sentence_is_optional(make_client):
    without = _text(make_client(IETF_ANALYZER_IMPRINT_NAME="Erika Mustermann").get("/datenschutz"))
    assert "gehostet bei" not in without
    with_host = _text(make_client(
        IETF_ANALYZER_IMPRINT_NAME="Erika Mustermann",
        IETF_ANALYZER_IMPRINT_HOSTING="Example Hosting GmbH, Musterstadt",
    ).get("/datenschutz"))
    assert "gehostet bei Example Hosting GmbH, Musterstadt." in with_host


def test_api_search_csv_mixed_result_types(make_client):
    """Search hits of different types have different keys; CSV export must cope."""
    resp = make_client().get("/api/search?q=agent&format=csv")
    assert resp.status_code == 200
    lines = _text(resp).splitlines()
    assert lines[0].startswith("_category,")
    assert any(line.startswith("drafts,") for line in lines)
    assert any(line.startswith("ideas,") for line in lines)


# ── Operator notes and the gap analysis stay out of public responses ──


@pytest.fixture
def notes_and_gaps(seeded_db):
    seeded_db.upsert_annotation(ALPHA, note="NOTE-PRIVATE-OMEGA", tags=["internal"])
    seeded_db.conn.execute(
        "INSERT INTO gaps (topic, description, category, evidence, severity, analyzed_at) "
        "VALUES ('Handshake gap GAPMARKER', 'agent handshake is missing', 'A2A protocols', '', 'high', '2025-06-20')"
    )
    seeded_db.conn.commit()


def test_public_draft_api_has_no_annotation(make_client, notes_and_gaps):
    public = make_client().get(f"/api/drafts/{ALPHA}")
    assert public.status_code == 200
    assert "annotation" not in public.get_json()
    assert "NOTE-PRIVATE-OMEGA" not in _text(public)
    assert "NOTE-PRIVATE-OMEGA" not in _text(make_client().get(f"/drafts/{ALPHA}"))

    admin = make_client(dev=True).get(f"/api/drafts/{ALPHA}")
    assert admin.get_json()["annotation"]["note"] == "NOTE-PRIVATE-OMEGA"


def test_public_search_returns_no_gaps(make_client, notes_and_gaps):
    public = make_client()
    assert public.get("/api/search?q=handshake").get_json()["gaps"] == []
    assert "GAPMARKER" not in _text(public.get("/search?q=handshake"))

    admin = make_client(dev=True)
    assert [g["topic"] for g in admin.get("/api/search?q=handshake").get_json()["gaps"]] == [
        "Handshake gap GAPMARKER"
    ]


def test_overview_links_to_gaps_only_for_admin(make_client):
    assert 'href="/gaps"' not in _text(make_client().get("/"))
    assert 'href="/gaps"' in _text(make_client(dev=True).get("/"))


def test_about_links_to_the_source_repository(make_client):
    assert 'href="https://github.com/XORwell/ietf-draft-analyzer"' in _text(make_client().get("/about"))


def test_architecture_shows_maturity_only_with_scores(make_client):
    assert "maturity-fill" not in _text(make_client().get("/architecture")).split("</style>")[-1]
