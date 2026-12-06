# seed/

Build context for the database snapshot that is baked into the Docker image.

The scheduled workflow (`.github/workflows/data-update.yml`) writes
`drafts.db.gz` here before it builds the image. The file is not tracked in
git. To bake a seed into a local build:

```bash
ietf data export-seed seed/drafts.db && gzip -9 -f seed/drafts.db
docker compose build
```

Without a file here the container pulls the published seed on first start if
`IETF_ANALYZER_SEED_URL` is set, and starts empty otherwise.
