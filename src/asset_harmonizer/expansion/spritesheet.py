from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from asset_harmonizer.color import (
    anchor_offset,
    bleed_alpha_rgb,
    load_palette_cached,
    parse_target_size,
    quantize_to_palette_oklab,
    resize_rgba_linear_premult,
)
from asset_harmonizer.errors import EMPTY_ALPHA_MASK, FILE_NOT_FOUND, INVALID_PARAMETER, HarmonizerError
from asset_harmonizer.io_utils import atomic_save_image, atomic_write_json
from asset_harmonizer.manifest import load_manifest, resolve_palette_path
from asset_harmonizer.paths import translate_path
from asset_harmonizer.runtime import _NEURAL_SEMAPHORE, detect_runtime_devices
from asset_harmonizer.sprite import _apply_outline, _despeckle_binary_mask, harmonize_sprite_impl, isolate_foreground

import torch
from pixeloe.torch.pixelize import pixelize


def _format_spritesheet_metadata(
    sheet_path: Path,
    frames_meta: list[dict[str, Any]],
    sheet_size: tuple[int, int],
    frame_size: tuple[int, int],
    fps: int,
    atlas_format: str,
) -> dict[str, Any]:
    fmt = (atlas_format or "json").lower().strip()
    if fmt == "phaser":
        return {
            "textures": [
                {
                    "image": sheet_path.name,
                    "format": "RGBA8888",
                    "size": {"w": sheet_size[0], "h": sheet_size[1]},
                    "scale": 1,
                    "frames": [
                        {
                            "filename": f"frame_{m['index']:03d}",
                            "frame": {"x": m["x"], "y": m["y"], "w": m["w"], "h": m["h"]},
                            "rotated": False,
                            "trimmed": False,
                            "spriteSourceSize": {"x": 0, "y": 0, "w": m["w"], "h": m["h"]},
                            "sourceSize": {"w": m["w"], "h": m["h"]},
                        }
                        for m in frames_meta
                    ],
                }
            ]
        }
    if fmt == "godot":
        return {
            "resource_type": "SpriteFrames",
            "texture": sheet_path.name,
            "fps": int(fps),
            "frame_size": {"w": frame_size[0], "h": frame_size[1]},
            "frames": [
                {"index": m["index"], "region": [m["x"], m["y"], m["w"], m["h"]]}
                for m in frames_meta
            ],
        }
    if fmt == "flame":
        return {
            "image": sheet_path.name,
            "amount": len(frames_meta),
            "stepTime": round(1.0 / max(1, int(fps)), 4),
            "textureSize": [frame_size[0], frame_size[1]],
            "frames": frames_meta,
        }
    return {
        "image": sheet_path.name,
        "sheet_size": [sheet_size[0], sheet_size[1]],
        "frame_size": [frame_size[0], frame_size[1]],
        "fps": int(fps),
        "frame_count": len(frames_meta),
        "frames": frames_meta,
    }


def harmonize_spritesheet_impl(
    input_path: str,
    output_path: str,
    palette_path: str | None = None,
    manifest_path: str | None = None,
    cols: int | None = None,
    rows: int | None = None,
    frame_width: int | None = None,
    frame_height: int | None = None,
    target_frame_size: int | list[int] | str | None = None,
    align_mode: str = "shared_bbox",
    atlas_format: str = "json",
    fps: int = 12,
    mode: str | None = None,
    dither: str | None = None,
    dither_strength: float = 0.08,
    lightness_weight: float = 1.2,
    outline_hex: str | None = None,
    outline_px: int | None = None,
    outline_style: str | None = None,
    outline_connectivity: int = 4,
    anchor: str | None = None,
    bg_removal: str = "auto",
    padding_px: int = 0,
    despeckle: bool = False,
) -> dict[str, Any]:
    in_p = Path(translate_path(input_path))
    out_p = Path(translate_path(output_path))
    if not in_p.is_file():
        raise HarmonizerError(FILE_NOT_FOUND, f"Input spritesheet not found: {input_path}")

    vis: dict[str, Any] = {}
    if manifest_path:
        manifest, base_dir = load_manifest(manifest_path)
        vis = dict(manifest.get("visual", manifest))
        pal_p = Path(translate_path(palette_path)) if palette_path else resolve_palette_path(vis, base_dir)
    elif palette_path:
        pal_p = Path(translate_path(palette_path))
    else:
        raise HarmonizerError(INVALID_PARAMETER, "Either palette_path or manifest_path must be provided.")

    mode_norm = (mode or vis.get("mode", "pixel")).lower().strip()
    dither_norm = (dither if dither is not None else vis.get("dither", "none")).lower().strip()
    out_hex = outline_hex if outline_hex is not None else vis.get("outline_hex", "#141013")
    out_px = int(outline_px if outline_px is not None else vis.get("outline_px", 1))
    out_style = (outline_style or vis.get("outline_style", "outer")).lower().strip()
    anc = anchor or vis.get("anchor", "bottom-center")
    t_spec = target_frame_size if target_frame_size is not None else vis.get("target_size", 64)
    tw, th = parse_target_size(t_spec)

    with Image.open(in_p) as sheet_im:
        sheet = sheet_im.convert("RGBA")

    sw, sh = sheet.size
    if cols and rows:
        n_cols, n_rows = max(1, int(cols)), max(1, int(rows))
        fw, fh = sw // n_cols, sh // n_rows
    elif frame_width and frame_height:
        fw, fh = max(1, int(frame_width)), max(1, int(frame_height))
        n_cols, n_rows = max(1, sw // fw), max(1, sh // fh)
    else:
        raise HarmonizerError(
            INVALID_PARAMETER,
            "Provide either (cols, rows) or (frame_width, frame_height) to slice the spritesheet.",
        )

    raw_frames: list[Image.Image] = []
    for r in range(n_rows):
        for c in range(n_cols):
            box = (c * fw, r * fh, (c + 1) * fw, (r + 1) * fh)
            raw_frames.append(sheet.crop(box))

    warnings: list[str] = []
    if len(raw_frames) > 1 and dither_norm == "floyd_steinberg":
        warnings.append(
            "floyd_steinberg dithering on multi-frame spritesheets can cause pixel crawl between frames; "
            "ordered 'bayer4' or 'none' is recommended."
        )

    align = (align_mode or "shared_bbox").lower().strip()
    if align not in {"shared_bbox", "per_frame"}:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"align_mode must be 'shared_bbox' or 'per_frame', got {align_mode!r}.",
        )

    out_sheet = Image.new("RGBA", (tw * n_cols, th * n_rows), (0, 0, 0, 0))
    pal_rgb, pal_oklab, _ = load_palette_cached(pal_p)
    eff_out_px = max(0, out_px) if (out_hex or out_style == "sel_out") else 0
    edge_reserve = (eff_out_px if out_style in {"outer", "sel_out"} else 0) + max(0, int(padding_px))
    inner_w = max(1, tw - 2 * edge_reserve)
    inner_h = max(1, th - 2 * edge_reserve)

    if align == "per_frame":
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for idx, fr in enumerate(raw_frames):
                if fr.getbbox() is None:
                    continue
                f_in = tmp_dir / f"in_{idx}.png"
                f_out = tmp_dir / f"out_{idx}.png"
                fr.save(f_in, format="PNG")
                harmonize_sprite_impl(
                    input_path=str(f_in),
                    output_path=str(f_out),
                    palette_path=str(pal_p),
                    mode=mode_norm,
                    target_size=[tw, th],
                    outline_hex=out_hex,
                    outline_px=out_px,
                    anchor=anc,
                    bg_removal=bg_removal,
                    dither=dither_norm,
                    dither_strength=dither_strength,
                    lightness_weight=lightness_weight,
                    outline_style=out_style,
                    outline_connectivity=outline_connectivity,
                    despeckle=despeckle,
                    padding_px=padding_px,
                )
                with Image.open(f_out) as h_im:
                    c, r = idx % n_cols, idx // n_cols
                    out_sheet.paste(h_im.convert("RGBA"), (c * tw, r * th))
    else:
        # Step 1: Isolate foreground per frame (preserving frame coordinates) and compute union bbox
        isolated_frames: list[Image.Image] = []
        bboxes: list[tuple[int, int, int, int]] = []
        for fr in raw_frames:
            if fr.getbbox() is None:
                isolated_frames.append(fr)
                continue
            iso = isolate_foreground(fr, bg_removal=bg_removal, preserve_canvas=True)
            bb = iso.getbbox()
            if bb is not None:
                bboxes.append(bb)
            isolated_frames.append(iso)

        if not bboxes:
            raise HarmonizerError(EMPTY_ALPHA_MASK, "All frames in spritesheet are empty after isolation.")

        ux0 = min(b[0] for b in bboxes)
        uy0 = min(b[1] for b in bboxes)
        ux1 = max(b[2] for b in bboxes)
        uy1 = max(b[3] for b in bboxes)
        union_w = max(1, ux1 - ux0)
        union_h = max(1, uy1 - uy0)

        # Uniform scale factor & placement shared across every frame
        scale = min(inner_w / union_w, inner_h / union_h)
        fit_w = max(1, int(round(union_w * scale)))
        fit_h = max(1, int(round(union_h * scale)))
        ox, oy = anchor_offset(tw, th, fit_w, fit_h, edge_reserve, anc)
        devices = detect_runtime_devices()

        for idx, iso in enumerate(isolated_frames):
            if iso.getbbox() is None:
                continue
            cropped = iso.crop((ux0, uy0, ux1, uy1))
            if mode_norm == "pixel":
                px_sz = 4 if max(fit_w, fit_h) >= 24 else 2
                px_thick = max(1, px_sz // 2)
                bled = Image.fromarray(bleed_alpha_rgb(np.asarray(cropped, dtype=np.uint8)), "RGBA")
                pre_rgba = resize_rgba_linear_premult(bled, fit_w * px_sz, fit_h * px_sz)
                pre_arr = np.asarray(pre_rgba, dtype=np.uint8)
                rgb_f = pre_arr[:, :, :3].astype(np.float32) / 255.0
                tensor = torch.from_numpy(rgb_f).permute(2, 0, 1).unsqueeze(0).to(devices["torch_device"])
                with _NEURAL_SEMAPHORE:
                    with torch.no_grad():
                        pix_t = pixelize(
                            tensor,
                            pixel_size=px_sz,
                            thickness=px_thick,
                            mode="contrast",
                            do_color_match=True,
                            do_quant=False,
                            no_post_upscale=True,
                            backend="torch",
                        )
                pix_np = (
                    (pix_t.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0)
                    .round()
                    .astype(np.uint8)
                )
                pix_rgb = Image.fromarray(pix_np, "RGB").resize((fit_w, fit_h), Image.Resampling.NEAREST)
                alpha_down = pre_rgba.split()[3].resize((fit_w, fit_h), Image.Resampling.BILINEAR)
                alpha_arr = np.where(np.asarray(alpha_down) >= 128, 255, 0).astype(np.uint8)
                fitted = pix_rgb.convert("RGBA")
                fitted.putalpha(Image.fromarray(alpha_arr, "L"))
            else:
                fitted = resize_rgba_linear_premult(cropped, fit_w, fit_h)

            frame_canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            frame_canvas.paste(fitted, (ox, oy), fitted)
            q_arr = quantize_to_palette_oklab(
                np.asarray(frame_canvas, dtype=np.uint8),
                pal_rgb=pal_rgb,
                pal_oklab=pal_oklab,
                dither=dither_norm,
                dither_strength=dither_strength,
                lightness_weight=lightness_weight,
            )
            if mode_norm == "pixel" and despeckle:
                q_arr = _despeckle_binary_mask(q_arr)
            o_arr = _apply_outline(
                q_arr,
                outline_hex=out_hex,
                outline_px=eff_out_px,
                outline_style=out_style,
                outline_connectivity=outline_connectivity,
                pal_rgb=pal_rgb,
                pal_oklab=pal_oklab,
            )
            if mode_norm == "pixel":
                o_arr[:, :, 3] = np.where(o_arr[:, :, 3] >= 128, 255, 0).astype(np.uint8)
            c, r = idx % n_cols, idx // n_cols
            out_sheet.paste(Image.fromarray(o_arr, "RGBA"), (c * tw, r * th))

    atomic_save_image(out_p, out_sheet, fmt="PNG")

    frames_meta = [
        {"index": i, "col": i % n_cols, "row": i // n_cols, "x": (i % n_cols) * tw, "y": (i // n_cols) * th, "w": tw, "h": th}
        for i in range(n_cols * n_rows)
    ]

    meta_path: Path | None = None
    afmt = (atlas_format or "json").lower().strip()
    if afmt != "none":
        meta_path = out_p.with_suffix(".json")
        meta_payload = _format_spritesheet_metadata(out_p, frames_meta, out_sheet.size, (tw, th), fps, afmt)
        atomic_write_json(meta_path, meta_payload)

    res: dict[str, Any] = {
        "output_path": str(out_p),
        "sheet_size": [out_sheet.width, out_sheet.height],
        "frame_size": [tw, th],
        "cols": n_cols,
        "rows": n_rows,
        "frame_count": len(frames_meta),
        "align_mode": align,
        "dither": dither_norm,
    }
    if meta_path:
        res["metadata_path"] = str(meta_path)
    if warnings:
        res["warnings"] = warnings
    return res
