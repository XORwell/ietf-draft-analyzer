"""Free category assignment for unrated drafts, from embedding neighbours.

Categories normally come from the paid analysis step. A draft without them
gets the categories that dominate among its nearest already-analysed drafts
(cosine similarity of the stored embeddings). Only analysed drafts serve as
reference, never earlier output of this module, so errors cannot compound.

The result is stored in ``drafts.categories`` with ``categories_source='knn'``.
Categories in the ratings table always take precedence when both exist.
"""

from __future__ import annotations

import json
import sqlite3

import numpy as np

K = 10            # neighbours that vote
THRESHOLD = 0.4   # share of the weighted vote a category needs
MAX_CATEGORIES = 4
SOURCE = "knn"


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def reference_set(conn: sqlite3.Connection) -> tuple[list[str], list[list[str]], np.ndarray]:
    """Names, ordered categories and unit vectors of analysed, non-false-positive drafts."""
    rows = conn.execute(
        """SELECT r.draft_name, r.categories, e.vector
        FROM ratings r JOIN embeddings e ON e.draft_name = r.draft_name
        WHERE r.false_positive = 0 AND r.categories NOT IN ('', '[]')"""
    ).fetchall()
    names, labels, vectors = [], [], []
    for name, categories, blob in rows:
        cats = json.loads(categories)
        if cats:
            names.append(name)
            labels.append(cats)
            vectors.append(np.frombuffer(blob, dtype=np.float32))
    if not vectors:
        return [], [], np.zeros((0, 0), dtype=np.float32)
    return names, labels, _unit(np.stack(vectors))


def predict(similarities: np.ndarray, labels: list[list[str]]) -> list[str]:
    """Categories for one draft, given its similarity to every reference draft."""
    if len(labels) == 0:
        return []
    nearest = np.argsort(-similarities)[:K]
    weights = np.maximum(similarities[nearest], 0.0) ** 4  # close neighbours count far more
    total = float(weights.sum())
    if total <= 0:
        return []
    votes: dict[str, float] = {}
    for weight, idx in zip(weights, nearest):
        for cat in labels[idx]:
            votes[cat] = votes.get(cat, 0.0) + float(weight) / total
    ranked = sorted(votes, key=lambda c: (-votes[c], c))
    chosen = [c for c in ranked[:MAX_CATEGORIES] if votes[c] >= THRESHOLD]
    return chosen or ranked[:1]


def categorize_missing(conn: sqlite3.Connection) -> int:
    """Assign categories to embedded drafts that have none. Returns how many were set."""
    _names, labels, ref = reference_set(conn)
    if not labels:
        return 0
    rows = conn.execute(
        """SELECT d.name, e.vector
        FROM drafts d JOIN embeddings e ON e.draft_name = d.name
        LEFT JOIN ratings r ON r.draft_name = d.name
        WHERE COALESCE(r.categories, '') IN ('', '[]')
          AND (d.categories IN ('', '[]') OR d.categories IS NULL OR d.categories_source = ?)""",
        (SOURCE,),
    ).fetchall()
    done = 0
    for name, blob in rows:
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.shape[0] != ref.shape[1]:
            continue  # embedded with a different model than the reference set
        norm = float(np.linalg.norm(vec))
        if norm == 0:
            continue
        cats = predict(ref @ (vec / norm), labels)
        if cats:
            conn.execute(
                "UPDATE drafts SET categories = ?, categories_source = ? WHERE name = ?",
                (json.dumps(cats), SOURCE, name),
            )
            done += 1
    conn.commit()
    return done


def evaluate(conn: sqlite3.Connection) -> dict:
    """Leave-one-out agreement with the stored categories of analysed drafts.

    Optimistic for truly new work: revisions and sibling drafts of the same
    authors sit close together in the reference set.
    """
    _names, labels, ref = reference_set(conn)
    n = len(labels)
    if n < K + 1:
        return {"drafts": n}
    sims = ref @ ref.T
    np.fill_diagonal(sims, -1.0)
    tp = fp = fn = top_in_set = primary = 0
    for i in range(n):
        truth = set(labels[i])
        pred = predict(sims[i], labels)
        tp += len(truth & set(pred))
        fp += len(set(pred) - truth)
        fn += len(truth - set(pred))
        top_in_set += pred[0] in truth
        primary += pred[0] == labels[i][0]
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    return {
        "drafts": n,
        "top_category_in_reference_set": round(top_in_set / n, 3),
        "top_category_equals_first": round(primary / n, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(2 * precision * recall / (precision + recall), 3),
    }
