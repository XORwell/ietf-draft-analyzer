# Security

Please report vulnerabilities through GitHub's private vulnerability
reporting ("Report a vulnerability" on the Security tab of this repository)
rather than in a public issue.

Scope worth knowing:

- The dashboard is meant to run in production mode behind a reverse proxy.
  `--dev` mode enables admin pages without authentication; never expose it.
- `ietf data pull` installs a database from `IETF_ANALYZER_SEED_URL` after
  checking its SHA-256 checksum and SQLite integrity. The checksum comes from
  the same host, so it protects against corruption, not against a
  compromised source. Point the variable only at a source you trust.
- Draft texts are untrusted input. They are passed to local and, optionally,
  remote language models for classification; the models have no tools and
  their output is stored as data.
