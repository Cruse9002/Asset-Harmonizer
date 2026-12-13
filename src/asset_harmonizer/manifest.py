from __future__ import annotations

import fnmatch
import json
from pathlib import Path, PurePosixPath
from typing import Any

from asset_harmonizer.errors import FILE_NOT_FOUND, INVALID_MANIFEST, HarmonizerError
from asset_harmonizer.paths import translate_path


def load_manifest(manifest_path: str) -> tuple[dict[str, Any], Path]:
    """Load and validate style_manifest.json (v1 or v2)."""
    mp = Path(translate_path(manifest_path))
    if not mp.is_file():
        raise HarmonizerError(
            FILE_NOT_FOUND,
            f"style_manifest.json not found: {manifest_path}",
            details={"manifest_path": manifest_path},
        )
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HarmonizerError(
            INVALID_MANIFEST,
            f"Malformed JSON in style_manifest.json: {exc}",
            details={"manifest_path": str(mp)},
        ) from exc
    if not isinstance(data, dict):
        raise HarmonizerError(
            INVALID_MANIFEST,
            "style_manifest.json root must be a JSON object.",
            details={"manifest_path": str(mp)},
        )
    return data, mp.parent


def resolve_manifest(output_path: str, manifest_path: str | None) -> tuple[Path, dict[str, Any]]:
    """Resolve manifest_path explicitly or by walking ancestor directories up to mounted root."""
    if manifest_path:
        data, base_dir = load_manifest(manifest_path)
        return Path(translate_path(manifest_path)), data

    out_p = Path(translate_path(output_path)).resolve()
    for parent in [out_p.parent, *out_p.parent.parents]:
        cand = parent / "style_manifest.json"
        if cand.is_file():
            data, _ = load_manifest(str(cand))
            return cand, data
        if str(parent) in {"/workspace", "/projects", "/"}:
            break
    raise HarmonizerError(
        FILE_NOT_FOUND,
        "auto_harmonize=True requires manifest_path or a style_manifest.json in an ancestor directory.",
        details={"output_path": output_path},
    )


def _glob_matches(rel_posix: str, pattern: str) -> bool:
    pat = pattern.replace("\\", "/").lstrip("./")
    if fnmatch.fnmatch(rel_posix, pat):
        return True
    try:
        if PurePosixPath(rel_posix).match(pat):
            return True
    except ValueError:
        pass
    if pat.startswith("**/") and fnmatch.fnmatch(rel_posix, pat[3:]):
        return True
    return False


def _merge_section(
    manifest: dict[str, Any],
    section: str,
    rel_path: str | None = None,
) -> dict[str, Any]:
    base = dict(manifest.get(section, manifest))
    if not rel_path:
        return base
    rel_posix = rel_path.replace("\\", "/").lstrip("./")
    overrides = manifest.get("overrides") or []
    if not isinstance(overrides, list):
        return base
    for rule in overrides:
        if not isinstance(rule, dict):
            continue
        pattern = str(rule.get("glob", "")).strip()
        if not pattern:
            continue
        if _glob_matches(rel_posix, pattern):
            sec_override = rule.get(section)
            if isinstance(sec_override, dict):
                base.update(sec_override)
    return base


def resolve_palette_path(vis: dict[str, Any], base_dir: Path) -> Path:
    if "palette_path" not in vis or not vis["palette_path"]:
        raise HarmonizerError(
            INVALID_MANIFEST,
            "Manifest 'visual.palette_path' is required.",
            details={"visual": vis},
        )
    pal_raw = translate_path(str(vis["palette_path"]))
    p = Path(pal_raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def resolve_effective_visual(
    manifest: dict[str, Any],
    base_dir: Path,
    rel_path: str | None = None,
) -> dict[str, Any]:
    vis = _merge_section(manifest, "visual", rel_path=rel_path)
    pal_path = resolve_palette_path(vis, base_dir)
    vis = dict(vis)
    vis["_resolved_palette_path"] = str(pal_path)
    return vis


def resolve_effective_audio(
    manifest: dict[str, Any],
    rel_path: str | None = None,
) -> dict[str, Any]:
    return _merge_section(manifest, "audio", rel_path=rel_path)


def get_manifest_json_schema() -> dict[str, Any]:
    """Return JSON Schema for style_manifest.json v2."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "AssetHarmonizerStyleManifest",
        "type": "object",
        "properties": {
            "visual": {
                "type": "object",
                "required": ["palette_path"],
                "properties": {
                    "palette_path": {"type": "string"},
                    "mode": {"type": "string", "enum": ["pixel", "hd"], "default": "pixel"},
                    "target_size": {
                        "oneOf": [
                            {"type": "integer", "minimum": 1},
                            {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                            {"type": "string"},
                        ],
                        "default": 64,
                    },
                    "grid_size": {
                        "oneOf": [
                            {"type": "integer", "minimum": 1},
                            {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                            {"type": "string"},
                        ]
                    },
                    "outline_hex": {"type": ["string", "null"], "default": "#141013"},
                    "outline_px": {"type": "integer", "minimum": 0, "default": 1},
                    "outline_style": {"type": "string", "enum": ["outer", "inner", "sel_out"], "default": "outer"},
                    "outline_connectivity": {"type": "integer", "enum": [4, 8], "default": 4},
                    "anchor": {"type": "string", "default": "bottom-center"},
                    "padding_px": {"type": "integer", "minimum": 0, "default": 0},
                    "dither": {
                        "type": "string",
                        "enum": ["none", "bayer2", "bayer4", "bayer8", "floyd_steinberg"],
                        "default": "none",
                    },
                    "dither_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.08},
                    "lightness_weight": {"type": "number", "minimum": 0.1, "maximum": 5.0, "default": 1.2},
                    "bg_removal": {
                        "type": "string",
                        "enum": [
                            "auto",
                            "none",
                            "floodfill",
                            "chroma",
                            "isnet-anime",
                            "birefnet-general-lite",
                            "u2net",
                            "silueta",
                        ],
                        "default": "auto",
                    },
                    "bg_tolerance": {"type": "integer", "minimum": 0, "default": 18},
                    "decontaminate": {"type": "boolean", "default": True},
                    "post_process_mask": {"type": "boolean", "default": True},
                    "pixeloe_mode": {
                        "type": "string",
                        "enum": ["contrast", "k-centroid", "center", "bicubic", "nearest"],
                        "default": "contrast",
                    },
                    "pixel_size": {"type": ["integer", "null"], "minimum": 1},
                    "thickness": {"type": ["integer", "null"], "minimum": 0},
                    "sharpen_mode": {"type": ["string", "null"]},
                    "despeckle": {"type": "boolean", "default": False},
                    "max_colors": {"type": ["integer", "null"], "minimum": 1},
                    "check_edge_clipping": {"type": "boolean", "default": False},
                    "check_orphans": {"type": "boolean", "default": False},
                },
            },
            "audio": {
                "type": "object",
                "properties": {
                    "target_lufs": {"type": "number", "default": -16.0},
                    "lufs_tolerance": {"type": "number", "minimum": 0.0, "default": 2.0},
                    "max_true_peak_db": {"type": "number", "default": -1.0},
                    "max_dc_offset": {"type": "number", "minimum": 0.0, "default": 0.02},
                    "max_leading_silence_ms": {"type": ["number", "null"], "minimum": 0.0},
                    "sample_rate": {"type": "integer", "minimum": 8000, "default": 44100},
                    "channels": {"type": "string", "enum": ["preserve", "mono", "stereo"], "default": "preserve"},
                    "dsp_preset": {"type": "string", "default": "clean_game"},
                    "dsp_chain": {"type": ["array", "null"]},
                    "vst3_paths": {"type": ["array", "null"], "items": {"type": "string"}},
                    "format": {
                        "type": "string",
                        "enum": ["wav", "ogg", "opus", "mp3", "flac"],
                        "default": "wav",
                    },
                    "bit_depth": {"type": "integer", "enum": [16, 24], "default": 16},
                    "remove_dc": {"type": "boolean", "default": True},
                    "trim_silence": {"type": "boolean", "default": False},
                    "silence_threshold_db": {"type": "number", "default": -50.0},
                    "fade_ms": {"type": "number", "minimum": 0.0, "default": 3.0},
                    "loopable": {"type": "boolean", "default": False},
                    "loop_crossfade_ms": {"type": "number", "minimum": 5.0, "default": 80.0},
                },
            },
            "overrides": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["glob"],
                    "properties": {
                        "glob": {"type": "string"},
                        "visual": {"type": "object"},
                        "audio": {"type": "object"},
                    },
                },
            },
        },
    }
