from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from asset_harmonizer.batch import IMAGE_EXTS
from asset_harmonizer.color import load_palette_cached
from asset_harmonizer.errors import FILE_NOT_FOUND, HarmonizerError
from asset_harmonizer.io_utils import atomic_save_image
from asset_harmonizer.manifest import load_manifest, resolve_palette_path
from asset_harmonizer.paths import translate_path


def _make_checkerboard(w: int, h: int, sq: int = 8) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    pat = ((xx // sq) + (yy // sq)) % 2 == 0
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[pat] = (46, 50, 62, 255)
    arr[~pat] = (34, 37, 46, 255)
    return Image.fromarray(arr, "RGBA")


def create_preview_sheet_impl(
    output_path: str,
    asset_dir: str | None = None,
    image_paths: list[str] | None = None,
    manifest_path: str | None = None,
    columns: int = 6,
    tile_scale: int = 2,
    bg_checkerboard: bool = True,
    include_palette_strip: bool = True,
) -> dict[str, Any]:
    out_p = Path(translate_path(output_path))
    files: list[Path] = []
    if image_paths:
        for ip in image_paths:
            p = Path(translate_path(ip))
            if not p.is_file():
                raise HarmonizerError(FILE_NOT_FOUND, f"Preview image not found: {ip}")
            files.append(p)
    elif asset_dir:
        d = Path(translate_path(asset_dir))
        if not d.is_dir():
            raise HarmonizerError(FILE_NOT_FOUND, f"Asset directory not found: {asset_dir}")
        for f in sorted(d.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS and not f.name.startswith(".") and f.resolve() != out_p.resolve():
                files.append(f)
    else:
        raise HarmonizerError(FILE_NOT_FOUND, "Provide either asset_dir or image_paths.")

    if not files:
        raise HarmonizerError(FILE_NOT_FOUND, "No images found to build preview sheet.")

    pal_colors: np.ndarray | None = None
    if include_palette_strip and manifest_path:
        manifest, base_dir = load_manifest(manifest_path)
        vis = manifest.get("visual", manifest)
        pal_p = resolve_palette_path(vis, base_dir)
        files = [f for f in files if f.resolve() != pal_p.resolve()]
        pal_colors, _, _ = load_palette_cached(pal_p)

    scale = max(1, int(tile_scale))
    loaded: list[tuple[str, Image.Image, tuple[int, int]]] = []
    max_w, max_h = 32, 32
    for f in files:
        with Image.open(f) as im:
            rgba = im.convert("RGBA")
        orig_sz = rgba.size
        up = rgba.resize((max(1, rgba.width * scale), max(1, rgba.height * scale)), Image.Resampling.NEAREST)
        max_w = max(max_w, up.width)
        max_h = max(max_h, up.height)
        loaded.append((f.name, up, orig_sz))

    cols = max(1, min(int(columns), len(loaded)))
    rows = (len(loaded) + cols - 1) // cols
    pad = 12
    label_h = 22
    cell_w = max(96, min(256, max_w) + pad * 2)
    cell_h = min(256, max_h) + pad * 2 + label_h

    header_h = 36 if pal_colors is not None else 0
    sheet_w = cols * cell_w
    sheet_h = header_h + rows * cell_h
    sheet = Image.new("RGBA", (sheet_w, sheet_h), (22, 24, 30, 255))
    draw = ImageDraw.Draw(sheet)

    if pal_colors is not None and len(pal_colors) > 0:
        sw_w = max(8, min(28, (sheet_w - 16) // len(pal_colors)))
        for ci, (r, g, b) in enumerate(pal_colors):
            x0 = 8 + ci * sw_w
            draw.rectangle([x0, 6, x0 + sw_w - 2, 28], fill=(int(r), int(g), int(b), 255), outline=(12, 12, 16, 255))

    for idx, (name, thumb, orig_sz) in enumerate(loaded):
        gx, gy = idx % cols, idx // cols
        x0 = gx * cell_w
        y0 = header_h + gy * cell_h
        box_w = cell_w - pad
        box_h = cell_h - pad - label_h
        if thumb.width > box_w or thumb.height > box_h:
            fit = min(box_w / thumb.width, box_h / thumb.height)
            thumb = thumb.resize((max(1, int(thumb.width * fit)), max(1, int(thumb.height * fit))), Image.Resampling.NEAREST)
        if bg_checkerboard:
            chk = _make_checkerboard(box_w, box_h)
            sheet.paste(chk, (x0 + pad // 2, y0 + pad // 2))
        px = x0 + pad // 2 + (box_w - thumb.width) // 2
        py = y0 + pad // 2 + (box_h - thumb.height) // 2
        sheet.paste(thumb, (px, py), thumb)
        draw.rectangle([x0 + pad // 2, y0 + pad // 2, x0 + pad // 2 + box_w - 1, y0 + pad // 2 + box_h - 1], outline=(70, 76, 94, 255))
        lbl = f"{name[:14]} {orig_sz[0]}x{orig_sz[1]}"
        draw.text((x0 + pad // 2, y0 + box_h + pad // 2 + 2), lbl, fill=(210, 218, 232, 255))

    atomic_save_image(out_p, sheet, fmt="PNG")
    return {
        "output_path": str(out_p),
        "size": [sheet.width, sheet.height],
        "tile_count": len(loaded),
        "columns": cols,
        "rows": rows,
    }
