from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

import cairosvg

try:
    import resvg_py  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback tested cleanly
    resvg_py = None

from asset_harmonizer.color import load_palette_cached, to_hex
from asset_harmonizer.errors import FILE_NOT_FOUND, INVALID_PARAMETER, HarmonizerError
from asset_harmonizer.io_utils import atomic_write_bytes
from asset_harmonizer.manifest import resolve_manifest, resolve_palette_path
from asset_harmonizer.paths import translate_path
from asset_harmonizer.sprite import harmonize_sprite_impl

_PAL_TOKEN_RE = re.compile(r"\{\{\s*palette\[(\d+)\]\s*\}\}")


def _inject_palette_tokens(svg_text: str, manifest: dict[str, Any], base_dir: Path) -> str:
    vis = manifest.get("visual", manifest)
    pal_path = resolve_palette_path(vis, base_dir)
    pal_rgb, _, _ = load_palette_cached(pal_path)
    hexes = [to_hex((int(r), int(g), int(b))) for r, g, b in pal_rgb]
    outline_hex = str(vis.get("outline_hex") or (hexes[0] if hexes else "#141013"))

    def _repl(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        return hexes[idx % len(hexes)] if hexes else "#ffffff"

    svg_text = _PAL_TOKEN_RE.sub(_repl, svg_text)
    svg_text = re.sub(r"\{\{\s*outline\s*\}\}", outline_hex, svg_text)
    return svg_text


def _rasterize_svg(svg_bytes: bytes, width: int, height: int) -> tuple[bytes, str]:
    if resvg_py is not None:
        try:
            png_bytes = resvg_py.svg_to_bytes(
                svg_string=svg_bytes.decode("utf-8"),
                width=int(width),
                height=int(height),
            )
            return bytes(png_bytes), "resvg"
        except Exception:
            pass
    png_bytes = cairosvg.svg2png(
        bytestring=svg_bytes,
        output_width=int(width),
        output_height=int(height),
    )
    return bytes(png_bytes), "cairosvg"


def render_svg_sprite_impl(
    svg_code_or_path: str,
    output_path: str,
    width: int = 64,
    height: int = 64,
    auto_harmonize: bool = True,
    manifest_path: str | None = None,
    skip_rembg: bool = True,
    preserve_viewbox: bool = True,
    supersample: int = 4,
) -> dict[str, Any]:
    if int(width) <= 0 or int(height) <= 0:
        raise HarmonizerError(INVALID_PARAMETER, "width and height must be positive integers.")
    ss = max(1, min(8, int(supersample)))

    raw_str = svg_code_or_path.strip()
    if "<svg" in raw_str.lower():
        svg_text = raw_str
    else:
        svg_p = Path(translate_path(raw_str))
        if not svg_p.is_file():
            raise HarmonizerError(
                FILE_NOT_FOUND,
                f"SVG file not found: {svg_code_or_path}",
                details={"svg_path": svg_code_or_path},
            )
        svg_text = svg_p.read_text(encoding="utf-8")

    out_p = Path(translate_path(output_path))
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if auto_harmonize:
        mp, manifest = resolve_manifest(output_path, manifest_path)
        if "{{" in svg_text:
            svg_text = _inject_palette_tokens(svg_text, manifest, mp.parent)

        render_w = int(width) * ss
        render_h = int(height) * ss
        png_bytes, renderer = _rasterize_svg(svg_text.encode("utf-8"), render_w, render_h)

        vis = manifest.get("visual", manifest)
        pal_path = str(resolve_palette_path(vis, mp.parent))
        with tempfile.TemporaryDirectory() as tmp:
            raw_png = Path(tmp) / "svg_raw.png"
            raw_png.write_bytes(png_bytes)
            res = harmonize_sprite_impl(
                input_path=str(raw_png),
                output_path=output_path,
                palette_path=pal_path,
                mode=vis.get("mode", "pixel"),
                target_size=vis.get("target_size", [int(width), int(height)]),
                outline_hex=vis.get("outline_hex", "#141013"),
                outline_px=int(vis.get("outline_px", 1)),
                anchor=vis.get("anchor", "bottom-center"),
                skip_rembg=bool(skip_rembg),
                bg_removal="none" if skip_rembg else vis.get("bg_removal", "auto"),
                dither=vis.get("dither", "none"),
                dither_strength=float(vis.get("dither_strength", 0.08)),
                lightness_weight=float(vis.get("lightness_weight", 1.2)),
                outline_style=vis.get("outline_style", "outer"),
                outline_connectivity=int(vis.get("outline_connectivity", 4)),
                despeckle=bool(vis.get("despeckle", False)),
                padding_px=int(vis.get("padding_px", 0)),
                preserve_canvas=bool(preserve_viewbox),
            )
            res["generator"] = renderer
            res["supersample"] = ss
            res["auto_harmonized"] = True
            return res

    if "{{" in svg_text and manifest_path:
        mp, manifest = resolve_manifest(output_path, manifest_path)
        svg_text = _inject_palette_tokens(svg_text, manifest, mp.parent)

    png_bytes, renderer = _rasterize_svg(svg_text.encode("utf-8"), int(width), int(height))
    atomic_write_bytes(out_p, png_bytes)
    return {
        "output_path": str(out_p),
        "generator": renderer,
        "size": [int(width), int(height)],
        "auto_harmonized": False,
    }
