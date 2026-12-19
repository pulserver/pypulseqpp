"""Redirect superseded documentation paths within the version being built."""

import os
from pathlib import Path

REDIRECTS = {
    "developer-guide/internals/cpp-core": "technical-reference/cpp-core",
    "developer-guide/internals/index": "technical-reference/index",
    "developer-guide/internals/pulseq-file": "technical-reference/pulseq-file",
    "developer-guide/internals/rf-and-gradient-design": "technical-reference/rf-and-gradient-design",
    "developer-guide/internals/safety-checks": "technical-reference/safety-checks",
    "developer-guide/internals/sampling-and-ordering": "technical-reference/sampling-and-ordering",
    "developer-guide/internals/sequence-analysis": "technical-reference/sequence-analysis",
    "developer-guide/internals/sequence-modules": "technical-reference/sequence-modules",
}


def write_redirects(app, exception):
    """Keep old latest URLs valid without adding obsolete pages to the sidebar."""
    if exception is not None or app.builder.name != "html":
        return
    root = Path(app.outdir)
    for old, new in REDIRECTS.items():
        path = root / (old + ".html")
        target = os.path.relpath(root / (new + ".html"), path.parent)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<title>Page moved</title><link rel="canonical" href="{target}">'
            f'<meta http-equiv="refresh" content="0; url={target}">'
            f'<script>location.replace("{target}" + location.hash);</script>'
            f'</head><body><p><a href="{target}">Continue to the new page.</a></p></body></html>',
            encoding="utf-8",
        )
