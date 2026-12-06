#!/usr/bin/env bash
# Publish the local database as the seed of the rolling GitHub release "data-latest".
#
# Needed once to bootstrap the release that .github/workflows/data-update.yml
# refreshes every week, and whenever a locally improved database (new ratings,
# false-positive review) should replace the published one.
#
# This UPLOADS data. On a public repository the seed is public immediately.
#
# Usage: bash scripts/publish-seed.sh [owner/repo]     (default: the repo of `origin`)
#        DRY_RUN=1 bash scripts/publish-seed.sh        (build and check, upload nothing)

set -euo pipefail
cd "$(dirname "$0")/.."

TAG=data-latest
OUT=seed
REPO=${1:-$(gh repo view --json nameWithOwner -q .nameWithOwner)}
ietf() { PYTHONPATH=src "${PY:-python3}" -c "from ietf_analyzer.cli import main; main()" "$@"; }

rm -f "$OUT/drafts.db" "$OUT/drafts.db.gz" "$OUT/drafts.db.gz.sha256"
ietf data export-seed "$OUT/drafts.db"
gzip -9 "$OUT/drafts.db"
(cd "$OUT" && sha256sum drafts.db.gz > drafts.db.gz.sha256)
ls -lh "$OUT/drafts.db.gz"

if [ -n "${DRY_RUN:-}" ]; then
  echo "DRY_RUN: nothing uploaded. Would publish to $REPO, release $TAG."
  exit 0
fi

read -r -p "Upload this seed to $REPO, release $TAG? [y/N] " answer
[ "$answer" = "y" ] || { echo "aborted"; exit 1; }

if ! gh release view "$TAG" --repo "$REPO" > /dev/null 2>&1; then
  gh release create "$TAG" --repo "$REPO" --title "Data snapshot (rolling)" \
    --notes "Latest database seed. Refreshed weekly by the data-update workflow. Install with \`ietf data pull\`."
fi
gh release upload "$TAG" "$OUT/drafts.db.gz" "$OUT/drafts.db.gz.sha256" --repo "$REPO" --clobber
echo "Published: https://github.com/$REPO/releases/tag/$TAG"
