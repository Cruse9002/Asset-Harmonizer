from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from asset_harmonizer.color import oklab_to_rgb, parse_hex, rgb_to_oklab, to_hex
from asset_harmonizer.errors import FILE_NOT_FOUND, INVALID_PARAMETER, PALETTE_EMPTY, HarmonizerError
from asset_harmonizer.io_utils import atomic_save_image, atomic_write_text
from asset_harmonizer.paths import translate_path

BUILT_IN_PALETTES: dict[str, list[str]] = {
    "pico8": [
        "#000000", "#1d2b53", "#7e2553", "#008751",
        "#ab5236", "#5f574f", "#c2c3c7", "#fff1e8",
        "#ff004d", "#ffa300", "#ffec27", "#00e436",
        "#29adff", "#83769c", "#ff77a8", "#ffccaa",
    ],
    "sweetie16": [
        "#1a1c2c", "#5d275d", "#b13e53", "#ef7d57",
        "#ffcd75", "#a7f070", "#38b764", "#257179",
        "#29366f", "#3b5dc9", "#41a6f6", "#73eff7",
        "#f4f4f4", "#94b0c2", "#566c86", "#333c57",
    ],
    "gameboy": [
        "#0f380f", "#306230", "#8bac0f", "#9bbc0f",
    ],
    "endesga32": [
        "#be4a2f", "#d77643", "#ead4aa", "#e4a672",
        "#b86f50", "#733e39", "#3e2731", "#a22633",
        "#e43b44", "#f77622", "#feae34", "#fee761",
        "#63c74d", "#3e8948", "#265c42", "#193c3e",
        "#124e89", "#0099db", "#2ce8f5", "#ffffff",
        "#c0cbdc", "#8b9bb4", "#5a6988", "#3a4466",
        "#262b44", "#181425", "#ff0044", "#68386c",
        "#b55088", "#f6757a", "#e8b796", "#c28569",
    ],
    "db32": [
        "#000000", "#222034", "#45283c", "#663931",
        "#8f563b", "#df7126", "#d9a066", "#eec39a",
        "#fbf236", "#99e550", "#6abe30", "#37946e",
        "#4b692f", "#524b24", "#323c39", "#3f3f74",
        "#306082", "#5b6ee1", "#639bff", "#5fcde4",
        "#cbdbfc", "#ffffff", "#9badb7", "#847e87",
        "#696a6a", "#595652", "#76428a", "#ac3232",
        "#d95763", "#d77bba", "#8f974a", "#8a6f30",
    ],
    "apollo": [
        "#172038", "#253a5e", "#3c5e8b", "#4f8fba",
        "#73bed3", "#a4dddb", "#19332d", "#25562e",
        "#468232", "#75a743", "#a8ca58", "#d0da91",
        "#4d2b32", "#7a4841", "#ad7757", "#c09473",
        "#d7b594", "#e7d5b3", "#341c27", "#602c2c",
        "#884b2b", "#be772b", "#de9e41", "#e8c170",
        "#241527", "#411d31", "#752438", "#a53030",
        "#cf573c", "#da863e", "#1e1d39", "#402751",
    ],
    "nes": [
        "#000000", "#fcfcfc", "#f8f8f8", "#bcbcbc",
        "#7c7c7c", "#a4e4fc", "#3cbcfc", "#0078f8",
        "#0000fc", "#b8b8f8", "#6888fc", "#0058f8",
        "#0000bc", "#d8b8f8", "#9878f8", "#6844fc",
        "#4428bc", "#f8b8f8", "#f878f8", "#d800cc",
        "#940084", "#f8a4c0", "#f85898", "#e40058",
        "#a80020", "#f0d0b0", "#f87858", "#f83800",
        "#a81000", "#fce0a8", "#fca044", "#e45c10",
        "#881400", "#f8d878", "#f8b800", "#ac7c00",
        "#503000", "#d8f878", "#b8f818", "#00b800",
        "#007800", "#b8f8b8", "#58d854", "#00a800",
        "#006800", "#b8f8d8", "#58f898", "#00a844",
    ],
    "lospec500_mini": [
        "#10121c", "#2c1e31", "#6b2643", "#ac2847",
        "#ec273f", "#94493a", "#de5d3a", "#e98537",
        "#f3a833", "#4d3533", "#6e4c30", "#a26d3f",
        "#ce9248", "#dab163", "#e8d282", "#f7f3b7",
    ],
}


def _oklab_kmeans(pixels_rgb: np.ndarray, k: int, seed: int = 42, max_iters: int = 20) -> list[tuple[int, int, int]]:
    """Deterministic Oklab k-means++ palette extraction with zero artificial padding bias."""
    if len(pixels_rgb) > 65536:
        step = max(1, len(pixels_rgb) // 65536)
        pixels_rgb = pixels_rgb[::step][:65536]

    lab = rgb_to_oklab(pixels_rgb)
    # Deduplicate first to handle images with fewer unique colors than k
    unique_rgb, inv = np.unique(pixels_rgb, axis=0, return_inverse=True)
    if len(unique_rgb) <= k:
        return [(int(r), int(g), int(b)) for r, g, b in unique_rgb]

    rng = np.random.default_rng(seed)
    n = len(lab)
    centers = np.empty((k, 3), dtype=np.float32)

    # k-means++ initialization
    first = int(rng.integers(0, n))
    centers[0] = lab[first]
    min_d2 = np.sum((lab - centers[0]) ** 2, axis=1)
    for c_idx in range(1, k):
        total = float(min_d2.sum())
        if total <= 1e-12:
            centers[c_idx] = lab[int(rng.integers(0, n))]
        else:
            probs = min_d2 / total
            choice = int(rng.choice(n, p=probs))
            centers[c_idx] = lab[choice]
        d2 = np.sum((lab - centers[c_idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iters):
        # Compute distances in chunks to keep RAM tiny
        new_labels = np.empty(n, dtype=np.int32)
        for start in range(0, n, 16384):
            end = min(n, start + 16384)
            diff = lab[start:end, None, :] - centers[None, :, :]
            new_labels[start:end] = np.argmin(np.einsum("nmk,nmk->nm", diff, diff), axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                centers[ci] = lab[mask].mean(axis=0)

    # Snap each centroid to the closest actual opaque RGB color in the image for crisp authentic colors
    final_colors: list[tuple[int, int, int]] = []
    for ci in range(k):
        mask = labels == ci
        if not np.any(mask):
            rgb_guess = oklab_to_rgb(centers[ci : ci + 1])[0]
            cand = (int(rgb_guess[0]), int(rgb_guess[1]), int(rgb_guess[2]))
        else:
            cluster_lab = lab[mask]
            cluster_rgb = pixels_rgb[mask]
            nearest = int(np.argmin(np.sum((cluster_lab - centers[ci]) ** 2, axis=1)))
            px = cluster_rgb[nearest]
            cand = (int(px[0]), int(px[1]), int(px[2]))
        if cand not in final_colors:
            final_colors.append(cand)
    return final_colors


def _sort_palette(colors: list[tuple[int, int, int]], sort_by: str) -> list[tuple[int, int, int]]:
    mode = (sort_by or "none").lower().strip()
    if mode == "none":
        return colors
    arr = np.array(colors, dtype=np.uint8)
    lab = rgb_to_oklab(arr)
    if mode == "luminance":
        order = np.argsort(lab[:, 0])
        return [colors[int(i)] for i in order]
    if mode == "hue":
        hue = np.arctan2(lab[:, 2], lab[:, 1])
        chroma = np.hypot(lab[:, 1], lab[:, 2])
        # Group near-neutrals first by luminance, then chromatic colors by hue + luminance
        keys = [(0 if chroma[i] < 0.03 else 1, float(hue[i]) if chroma[i] >= 0.03 else 0.0, float(lab[i, 0])) for i in range(len(colors))]
        order = sorted(range(len(colors)), key=lambda i: keys[i])
        return [colors[i] for i in order]
    raise HarmonizerError(
        INVALID_PARAMETER,
        f"Unsupported sort_by {sort_by!r}; expected 'luminance', 'hue', or 'none'.",
        details={"sort_by": sort_by},
    )


def _write_gpl(path: Path, name: str, colors: list[tuple[int, int, int]]) -> None:
    lines = ["GIMP Palette", f"Name: {name}", "Columns: 8", "#"]
    for idx, (r, g, b) in enumerate(colors):
        lines.append(f"{r:3d} {g:3d} {b:3d}\tColor_{idx:02d}")
    atomic_write_text(path, "\n".join(lines) + "\n")


def _write_preview_swatch(path: Path, colors: list[tuple[int, int, int]], tile_px: int = 24) -> None:
    cols = min(16, max(1, len(colors)))
    rows = (len(colors) + cols - 1) // cols
    img = Image.new("RGB", (cols * tile_px, rows * tile_px), (20, 16, 19))
    for i, rgb in enumerate(colors):
        cx = (i % cols) * tile_px
        cy = (i // cols) * tile_px
        tile = Image.new("RGB", (tile_px, tile_px), rgb)
        img.paste(tile, (cx, cy))
    atomic_save_image(path, img, fmt="PNG")


def create_master_palette_impl(
    reference_images: list[str] | None = None,
    num_colors: int = 16,
    output_path: str = "palette.png",
    preset: str | None = None,
    method: str = "oklab_kmeans",
    sort_by: str = "luminance",
    export_formats: list[str] | None = None,
) -> dict[str, Any]:
    refs = list(reference_images or [])
    if not refs and not preset:
        raise HarmonizerError(
            INVALID_PARAMETER,
            "Provide at least one reference image/hex color or a built-in palette preset.",
        )

    out = Path(translate_path(output_path))
    if out.suffix.lower() != ".png":
        out = out.with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)

    explicit_colors: list[tuple[int, int, int]] = []
    if preset:
        pkey = preset.lower().strip()
        if pkey not in BUILT_IN_PALETTES:
            raise HarmonizerError(
                INVALID_PARAMETER,
                f"Unknown preset {preset!r}. Available: {sorted(BUILT_IN_PALETTES.keys())}",
                details={"preset": preset, "available": sorted(BUILT_IN_PALETTES.keys())},
            )
        explicit_colors.extend(parse_hex(hx) for hx in BUILT_IN_PALETTES[pkey])

    sampled_pixels: list[np.ndarray] = []
    import re

    for item in refs:
        if re.fullmatch(r"#?[0-9a-fA-F]{3}|#?[0-9a-fA-F]{6}", item.strip()):
            explicit_colors.append(parse_hex(item))
            continue
        p = Path(translate_path(item))
        if not p.is_file():
            raise HarmonizerError(
                FILE_NOT_FOUND,
                f"Reference image not found: {item}",
                details={"reference_image": item},
            )
        with Image.open(p) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        opaque = rgba[rgba[:, :, 3] >= 128][:, :3]
        if len(opaque) > 0:
            sampled_pixels.append(opaque)

    palette_colors: list[tuple[int, int, int]] = list(dict.fromkeys(explicit_colors))
    remaining = max(0, int(num_colors) - len(palette_colors))

    if sampled_pixels and remaining > 0:
        all_px = np.concatenate(sampled_pixels, axis=0)
        meth = method.lower().strip()
        if meth == "oklab_kmeans":
            extracted = _oklab_kmeans(all_px, remaining)
        elif meth == "mediancut":
            side = max(1, int(np.ceil(np.sqrt(len(all_px)))))
            padded = np.zeros((side * side, 3), dtype=np.uint8)
            padded[: len(all_px)] = all_px
            if len(all_px) < side * side:
                padded[len(all_px) :] = all_px[0]
            strip = Image.fromarray(padded.reshape((side, side, 3)), "RGB")
            quant = strip.quantize(colors=remaining, method=Image.Quantize.MEDIANCUT)
            raw_pal = quant.getpalette() or []
            used = sorted({idx for idx in quant.getdata()})
            extracted = [(raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2]) for idx in used]
        else:
            raise HarmonizerError(
                INVALID_PARAMETER,
                f"Unknown palette extraction method {method!r}; expected 'oklab_kmeans' or 'mediancut'.",
            )
        for rgb in extracted:
            if rgb not in palette_colors:
                palette_colors.append(rgb)
            if len(palette_colors) >= int(num_colors):
                break

    if not palette_colors:
        raise HarmonizerError(
            PALETTE_EMPTY,
            "No opaque pixels, preset colors, or explicit hex colors found to build palette.",
        )

    palette_colors = _sort_palette(palette_colors, sort_by=sort_by)

    swatch = Image.new("RGB", (len(palette_colors), 1))
    swatch.putdata(palette_colors)
    atomic_save_image(out, swatch, fmt="PNG")

    exported: dict[str, str] = {"png": str(out)}
    for fmt_name in export_formats or []:
        fnorm = fmt_name.lower().strip().lstrip(".")
        if fnorm == "gpl":
            gpl_p = out.with_suffix(".gpl")
            _write_gpl(gpl_p, out.stem, palette_colors)
            exported["gpl"] = str(gpl_p)
        elif fnorm == "hex":
            hex_p = out.with_suffix(".hex")
            atomic_write_text(hex_p, "\n".join(to_hex(c).lstrip("#") for c in palette_colors) + "\n")
            exported["hex"] = str(hex_p)
        elif fnorm == "preview":
            prev_p = out.with_name(f"{out.stem}_preview.png")
            _write_preview_swatch(prev_p, palette_colors)
            exported["preview"] = str(prev_p)
        elif fnorm != "png":
            raise HarmonizerError(
                INVALID_PARAMETER,
                f"Unsupported palette export format: {fmt_name!r}",
                details={"export_format": fmt_name},
            )

    return {
        "palette_path": str(out),
        "num_colors": len(palette_colors),
        "colors_hex": [to_hex(c) for c in palette_colors],
        "method": method,
        "sort_by": sort_by,
        "exported_files": exported,
    }
