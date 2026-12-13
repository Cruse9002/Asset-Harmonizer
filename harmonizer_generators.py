"""Backward-compatible re-export shim for generator implementations."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from asset_harmonizer.generators.foley import generate_foley_sfx_impl  # noqa: E402, F401
from asset_harmonizer.generators.procedural import generate_procedural_sprite_impl  # noqa: E402, F401
from asset_harmonizer.generators.retro_sfx import generate_retro_sfx_impl  # noqa: E402, F401
from asset_harmonizer.generators.svg import render_svg_sprite_impl  # noqa: E402, F401
