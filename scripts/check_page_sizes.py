#!/usr/bin/env python3
"""Check that no page of the built docs passes the page budget (VISUALIZATION_PLAN.md, W9).

A page carries its plots' outputs inline (SVG, images, and the viewer's data and code), so a page
of large or many plots can grow past what a reader should have to download. This lists the
largest pages of the site and exits 1 if any HTML file passes the limit, in bytes gzipped, as a
server sends it (and as §8 states the budget of a docs figure); their raw bytes are listed too.
The docs workflow runs it after the build.

Usage:
    python scripts/check_page_sizes.py                    # great-docs/_site, 2 MB
    python scripts/check_page_sizes.py SITE --max-mb 1.5 --top 20
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent / "great-docs" / "_site"
MAX_MB = 2.0


def page_sizes(site: Path) -> list[tuple[int, int, str]]:
    """Each HTML file's bytes gzipped and raw, and its path in the site, largest first."""
    sizes = []
    for path in site.rglob("*.html"):
        raw = path.read_bytes()
        sizes.append((len(gzip.compress(raw, compresslevel=6)), len(raw), path))
    return sorted(
        ((gz, raw, path.relative_to(site).as_posix()) for gz, raw, path in sizes),
        key=lambda size: (-size[0], size[2]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("site", nargs="?", type=Path, default=SITE, help="the built site")
    parser.add_argument("--max-mb", type=float, default=MAX_MB, help="the limit, in MB gzipped")
    parser.add_argument("--top", type=int, default=10, help="how many of the largest to list")
    args = parser.parse_args()

    if not args.site.is_dir():
        print(f"no site at {args.site}; build the docs first", file=sys.stderr)
        return 2
    sizes = page_sizes(args.site)
    if not sizes:
        print(f"no HTML files in {args.site}", file=sys.stderr)
        return 2

    limit = args.max_mb * 1e6
    print(f"The largest of {len(sizes):,} pages (limit {args.max_mb:g} MB gzipped):")
    print(f"{'gzipped':>11} {'raw':>11}")
    for gz, raw, page in sizes[: args.top]:
        flag = "  (over)" if gz > limit else ""
        print(f"{gz / 1e6:8.2f} MB {raw / 1e6:8.2f} MB  {page}{flag}")

    over = [page for gz, _, page in sizes if gz > limit]
    if over:
        print(f"{len(over)} past {args.max_mb:g} MB gzipped: {', '.join(over)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
