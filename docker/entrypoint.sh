#!/bin/sh
# Container entrypoint: make sure a database exists, then run the given command.
#
# On first start (empty data volume) the database comes from, in this order:
#   1. the seed baked into the image (/app/seed/drafts.db.gz)
#   2. the published seed at $IETF_ANALYZER_SEED_URL
# If neither is available the app starts with an empty database.
# An existing database is never touched; refresh it with `ietf data pull`.
set -eu

DB="${IETF_ANALYZER_DB_PATH:-/app/data/drafts.db}"
BAKED=/app/seed/drafts.db.gz

if [ ! -s "$DB" ]; then
    mkdir -p "$(dirname "$DB")"
    if [ -f "$BAKED" ]; then
        echo "entrypoint: no database yet, installing the seed shipped with this image"
        gunzip -c "$BAKED" > "$DB.incoming"
        ietf data verify "$DB.incoming" --min-drafts 1
        mv "$DB.incoming" "$DB"
    elif [ -n "${IETF_ANALYZER_SEED_URL:-}" ]; then
        echo "entrypoint: no database yet, pulling the seed from $IETF_ANALYZER_SEED_URL"
        ietf data pull --no-backup || echo "entrypoint: seed pull failed, starting with an empty database" >&2
    else
        echo "entrypoint: no seed available, starting with an empty database (run: ietf update --full)" >&2
    fi
fi

exec "$@"
