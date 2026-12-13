"""Backward-compatible re-export shim for legacy imports (e.g. smoke_test.py)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from asset_harmonizer.audit import audit_asset_compliance_impl  # noqa: E402, F401
from asset_harmonizer.audio import (  # noqa: E402, F401
    build_dsp_chain as _build_dsp_chain,
    harmonize_audio_impl,
    measure_lufs_in_memory,
    measure_true_peak_db,
)
from asset_harmonizer.batch import (  # noqa: E402, F401
    AUDIO_EXTS,
    IMAGE_EXTS,
    batch_harmonize_audio_impl,
    batch_harmonize_sprites_impl,
)
from asset_harmonizer.color import (  # noqa: E402, F401
    anchor_offset as _anchor_offset,
    parse_hex as _parse_hex,
    parse_target_size as _parse_target_size,
    to_hex as _to_hex,
)
from asset_harmonizer.errors import HarmonizerError  # noqa: E402, F401
from asset_harmonizer.expansion.atlas import pack_sprite_atlas_impl  # noqa: E402, F401
from asset_harmonizer.expansion.normal_map import generate_normal_map_impl  # noqa: E402, F401
from asset_harmonizer.expansion.preview import create_preview_sheet_impl  # noqa: E402, F401
from asset_harmonizer.expansion.spritesheet import harmonize_spritesheet_impl  # noqa: E402, F401
from asset_harmonizer.manifest import load_manifest as _load_manifest  # noqa: E402, F401
from asset_harmonizer.palette import create_master_palette_impl  # noqa: E402, F401
from asset_harmonizer.paths import (  # noqa: E402, F401
    _ensure_ffmpeg_env,
    find_binary,
    translate_path,
)
from asset_harmonizer.runtime import (  # noqa: E402, F401
    detect_runtime_devices,
    get_rembg_session as _get_rembg_session,
)
from asset_harmonizer.sprite import (  # noqa: E402, F401
    harmonize_sprite_impl,
    isolate_foreground as _isolate_foreground,
)
