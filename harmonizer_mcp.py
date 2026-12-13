"""Compatibility entrypoint shim for Asset Harmonizer FastMCP server."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from asset_harmonizer.server import health_check, main, mcp  # noqa: E402, F401

if __name__ == "__main__":
    main()
