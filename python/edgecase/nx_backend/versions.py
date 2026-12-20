"""The installed NetworkX's version, for what the backend does differently between releases.

The backend reproduces the results of NetworkX 3.7 and later. On an older NetworkX, whose
results differ from those in places, `BackendInterface.can_run` declines every call, so
NetworkX runs its own code. The version is read from the package's metadata, without
importing NetworkX.
"""

from __future__ import annotations

import re
from importlib import metadata

__all__ = ["NETWORKX", "OLDEST", "UNSUPPORTED"]


def _parse(version: str) -> tuple[int, int, int]:
    """`"3.7.1rc0.dev0"` -> `(3, 7, 1)`: a pre-release counts as its release."""
    match = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", version)
    if match is None:
        return (0, 0, 0)
    major, minor, micro = match.groups()
    return (int(major), int(minor), int(micro or 0))


try:
    NETWORKX = _parse(metadata.version("networkx"))
    """The installed NetworkX's (major, minor, micro)."""
except metadata.PackageNotFoundError:
    NETWORKX = (0, 0, 0)

OLDEST = (3, 7, 0)
"""The oldest NetworkX that the backend runs for."""

UNSUPPORTED = (
    None
    if NETWORKX >= OLDEST
    else "edgecase's NetworkX backend needs NetworkX {}.{} or later".format(*OLDEST[:2])
)
"""Why the backend declines every call (None when it doesn't)."""
