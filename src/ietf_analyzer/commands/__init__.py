"""CLI command modules — registers all commands with the main Click group."""

from . import fetch, analysis, reports, admin, proposals, data


def register_commands(main):
    """Register all command modules with the main CLI group."""
    fetch.register(main)
    analysis.register(main)
    reports.register(main)
    admin.register(main)
    proposals.register(main)
    data.register(main)
