# Methodology and limits

This describes how the collection is built, what each step can and cannot
support, and how reliable the model-generated parts are.

## Collection

Drafts come from the IETF Datatracker API. A draft is a candidate if its name
or abstract contains one of the configured keywords (default: `agent`,
`ai-agent`, `agentic`, `autonomous`, `mcp`, `inference`, `generative`,
`intelligent`, `large language model`, `multi-agent`, `trustworth`) and it
was submitted on or after the configured start date (default 2024-01-01).

Keyword search has two known errors:

- **False positives.** "agent" matches HTTP user agents, "autonomous" matches
  autonomous systems in routing, "inference" matches statistical inference.
  A local two-stage filter removes most of them: an embedding similarity
  against a reference description accepts or rejects clear cases, a small
  local chat model decides the rest. Drafts flagged as false
  positives are excluded from the static site.
- **False negatives.** Relevant drafts that use none of the keywords are
  missed. The collection is not a census.

Without Ollama the filter is skipped and every keyword match is stored.

The stored date of a draft is the date of its latest revision. Monthly counts
therefore show revision activity, not first submissions, and shift as drafts
are revised.

## Authors and organizations

Author names and affiliations are taken from the Datatracker as submitted.
Affiliations are normalized with a hand-maintained alias table plus suffix
stripping ("Inc.", "Ltd.", ...). The table is incomplete, and it encodes
judgement calls about where one organization ends. "Independent" and empty
affiliations are not treated as organizations.

The co-authorship graph links authors who share at least one draft and shows
authors with at least two drafts in the collection. The organization graph
links organizations whose people share a draft. Both describe this
collection, not the IETF as a whole.

## Topics

Topic labels come from one of two sources:

1. **Analysis by a Claude model** (paid step). A re-rating of the collection
   with a second model reached Cohen's kappa of about 0.65 on the primary
   topic: substantial, not perfect, agreement.
2. **Embedding neighbours** (free step, used by the scheduled update). A draft
   without labels receives the topics that dominate among its ten nearest
   already analysed drafts. Leave-one-out on 1006 analysed drafts: the top
   derived topic is among the analysed topics for 83.5% of drafts and equals
   the first analysed topic for 54.8%; multi-label F1 is 0.685. These numbers
   are optimistic for new work, because revisions and sibling drafts by the
   same authors are close neighbours. Reproduce with
   `ietf categorize --evaluate`.

Derived topics are stored with `categories_source = 'knn'`, marked "by
similarity" on the static site, never used as reference for other drafts,
and superseded as soon as a draft is analysed.

## Ratings

The paid analysis also produces five 1-5 ratings per draft. The same
re-rating study found weighted kappa between 0.13 and 0.21 for them: two
models largely disagree on the numbers. The ratings are generated from the
abstract and part of the text, without human calibration. They are hidden on
public pages by default (`IETF_ANALYZER_SHOW_SCORES`), absent from the static
site, and should not be used to rank drafts or authors.

Extracted ideas and the gap analysis are model output of the same kind and
have not been validated against human judgement.

## Citations

References are extracted from draft text with pattern matching. The citation
graph shows only references between drafts of this collection; references to
RFCs are stored but not drawn.

## Updates

The scheduled update fetches drafts changed since 30 days before the newest
stored draft, so late revisions are picked up. It never deletes drafts, and a
run that would publish fewer drafts than before stops without publishing.
