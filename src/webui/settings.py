"""Deployment settings read once at app creation.

Two operator-controlled switches live here:

``IETF_ANALYZER_SHOW_SCORES`` (truthy: ``1``/``true``/``yes``; default off)
    Whether per-draft LLM quality scores (novelty, maturity, overlap, momentum,
    relevance, the composite score, per-dimension notes, idea novelty scores and
    the readiness score that is partly derived from them) are exposed on public
    pages and in the public JSON API.  The project's own reliability study found
    these ordinal scores unreliable, so a public deployment hides them unless
    the operator opts in.  ``--dev`` mode always shows them.

``IETF_ANALYZER_IMPRINT_NAME`` / ``IETF_ANALYZER_IMPRINT_ADDRESS`` /
``IETF_ANALYZER_IMPRINT_EMAIL``
    Operator details for the legal pages (``/impressum``, ``/datenschutz``).
    If the name is unset, both pages return 404 and all links to them are
    hidden.  The address may span several lines: separate them with ``|``, a
    literal ``\\n`` (backslash + n, convenient in .env files) or real newlines,
    e.g. ``IETF_ANALYZER_IMPRINT_ADDRESS="Example Street 1|12345 Example City"``.

``IETF_ANALYZER_IMPRINT_HOSTING`` (optional)
    Name and address of the hosting provider, shown as one sentence in the
    privacy page.  If unset, the page does not name a provider.

The values are stored in ``app.config`` (``SHOW_SCORES``, ``IMPRINT``) and
exposed to templates as ``show_scores`` and ``imprint``.
"""

from __future__ import annotations

import os
import re
from functools import wraps

from flask import abort, current_app

_TRUTHY = {"1", "true", "yes"}


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _load_imprint() -> dict | None:
    """Return operator details from the environment, or None if not configured."""
    name = os.environ.get("IETF_ANALYZER_IMPRINT_NAME", "").strip()
    if not name:
        return None
    raw_address = os.environ.get("IETF_ANALYZER_IMPRINT_ADDRESS", "")
    address_lines = [
        line.strip() for line in re.split(r"\\n|\n|\|", raw_address) if line.strip()
    ]
    return {
        "name": name,
        "address_lines": address_lines,
        "email": os.environ.get("IETF_ANALYZER_IMPRINT_EMAIL", "").strip(),
        "hosting": os.environ.get("IETF_ANALYZER_IMPRINT_HOSTING", "").strip(),
    }


def init_settings(app, dev: bool = False) -> None:
    """Read the deployment switches once and expose them to templates."""
    app.config["SHOW_SCORES"] = bool(dev) or _env_flag("IETF_ANALYZER_SHOW_SCORES")
    app.config["IMPRINT"] = _load_imprint()

    @app.context_processor
    def inject_settings():
        return {
            "show_scores": app.config["SHOW_SCORES"],
            "imprint": app.config["IMPRINT"],
        }


def show_scores() -> bool:
    """Whether per-draft LLM scores may be exposed by the current app."""
    return bool(current_app.config.get("SHOW_SCORES", False))


def get_imprint() -> dict | None:
    """Operator details for the legal pages, or None if not configured."""
    return current_app.config.get("IMPRINT")


def scores_required(f):
    """Decorator: returns 404 when LLM scores are hidden (like ``admin_required``)."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not show_scores():
            abort(404)
        return f(*args, **kwargs)
    return decorated


def imprint_required(f):
    """Decorator: returns 404 when no operator details are configured."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not get_imprint():
            abort(404)
        return f(*args, **kwargs)
    return decorated
