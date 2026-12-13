from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from pixeloe.torch.pixelize import pixelize
from rembg import remove
from scipy.ndimage import distance_transform_edt

from asset_harmonizer.color import (
    anchor_offset,
    bleed_alpha_rgb,
    load_palette_cached,
    parse_hex,
    parse_target_size,
    quantize_to_palette_oklab,
    resize_rgba_linear_premult,
    rgb_to_oklab,
    to_hex,
)
from asset_harmonizer.errors import EMPTY_ALPHA_MASK, FILE_NOT_FOUND, INVALID_PARAMETER, HarmonizerError
from asset_harmonizer.io_utils import atomic_save_image
from asset_harmonizer.paths import translate_path
from asset_harmonizer.runtime import _NEURAL_SEMAPHORE, detect_runtime_devices, get_rembg_session

_REMBG_MODELS = {"isnet-anime", "birefnet-general-lite", "u2net", "silueta", "isnet-general-use"}


def _floodfill_background(rgba: Image.Image, tolerance: int = 18) -> Image.Image:
    """Deterministic OpenCV border flood-fill background removal from all 4 corners."""
    arr = np.asarray(rgba.convert("RGBA"), dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    rgb = arr[:, :, :3]
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    tol = (int(tolerance), int(tolerance), int(tolerance))
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE

    # Sample corner seeds that share similar uniform color with neighbors
    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    for cx, cy in corners:
        if arr[cy, cx, 3] < 16:
            continue
        if mask[cy + 1, cx + 1] == 0:
            cv2.floodFill(rgb.copy(), mask, (cx, cy), (0, 0, 0), tol, tol, flags)

    bg_mask = mask[1:-1, 1:-1] == 255
    arr[bg_mask, 3] = 0
    return Image.fromarray(arr, "RGBA")


def isolate_foreground(
    img: Image.Image,
    bg_removal: str = "auto",
    bg_tolerance: int = 18,
    decontaminate: bool = True,
    post_process_mask: bool = True,
    preserve_canvas: bool = False,
) -> Image.Image:
    """Isolate foreground sprite using deterministic floodfill, alpha check, or LRU rembg session."""
    rgba = img.convert("RGBA")
    arr_orig = np.asarray(rgba, dtype=np.uint8)
    strategy = (bg_removal or "auto").lower().strip()

    if strategy == "none":
        return rgba if preserve_canvas else (rgba.crop(rgba.getbbox()) if rgba.getbbox() else rgba)

    if strategy in {"floodfill", "chroma"}:
        cut = _floodfill_background(rgba, tolerance=bg_tolerance)
        bbox = cut.getbbox()
        if bbox is None:
            raise HarmonizerError(EMPTY_ALPHA_MASK, "Background floodfill removed all foreground pixels.")
        return cut if preserve_canvas else cut.crop(bbox)

    if strategy == "auto":
        transparent_ratio = float(np.mean(arr_orig[:, :, 3] < 16))
        if transparent_ratio > 0.05 and rgba.getbbox() is not None:
            return rgba if preserve_canvas else rgba.crop(rgba.getbbox())
        model_name = "isnet-anime"
    elif strategy in _REMBG_MODELS:
        model_name = strategy
    else:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"Unsupported bg_removal strategy: {bg_removal!r}",
            details={"bg_removal": bg_removal},
        )

    try:
        with _NEURAL_SEMAPHORE:
            sess = get_rembg_session(model_name)
            cutout = remove(
                rgba,
                session=sess,
                post_process_mask=bool(post_process_mask),
                decontaminate=bool(decontaminate),
            ).convert("RGBA")
        if cutout.getbbox() is not None:
            return cutout if preserve_canvas else cutout.crop(cutout.getbbox())
    except Exception:
        pass

    if np.any(arr_orig[:, :, 3] < 250) and rgba.getbbox() is not None:
        return rgba if preserve_canvas else rgba.crop(rgba.getbbox())

    # Deterministic corner-key fallback if rembg produced an empty mask or errored
    fb = _floodfill_background(rgba, tolerance=bg_tolerance)
    bbox = fb.getbbox()
    if bbox is None:
        raise HarmonizerError(EMPTY_ALPHA_MASK, "Foreground isolation yielded an empty alpha mask.")
    return fb if preserve_canvas else fb.crop(bbox)


def _despeckle_binary_mask(rgba_arr: np.ndarray) -> np.ndarray:
    """Remove isolated 1px opaque noise islands in pixel mode while preserving main sprite components."""
    out = np.array(rgba_arr, dtype=np.uint8, copy=True)
    alpha = (out[:, :, 3] > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(alpha, connectivity=8)
    if num_labels <= 2:
        return out
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max()) if len(areas) > 0 else 0
    if max_area <= 4:
        return out
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) == 1:
            out[labels == lbl] = (0, 0, 0, 0)
    return out


def _apply_outline(
    canvas_arr: np.ndarray,
    outline_hex: str | None,
    outline_px: int,
    outline_style: str,
    outline_connectivity: int,
    pal_rgb: np.ndarray,
    pal_oklab: np.ndarray,
) -> np.ndarray:
    if outline_px <= 0 or (not outline_hex and outline_style != "sel_out"):
        return canvas_arr
    style = (outline_style or "outer").lower().strip()
    if style not in {"outer", "inner", "sel_out"}:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"Unsupported outline_style {outline_style!r}; expected 'outer', 'inner', or 'sel_out'.",
        )
    if int(outline_connectivity) not in {4, 8}:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"outline_connectivity must be 4 or 8, got {outline_connectivity!r}.",
        )

    out = np.array(canvas_arr, dtype=np.uint8, copy=True)
    binary = (out[:, :, 3] > 0).astype(np.uint8)
    if not np.any(binary):
        return out

    kernel = (
        np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        if int(outline_connectivity) == 4
        else np.ones((3, 3), dtype=np.uint8)
    )
    fallback_rgb = np.array(parse_hex(outline_hex or "#141013"), dtype=np.uint8)

    if style == "inner":
        eroded = cv2.erode(binary, kernel, iterations=int(outline_px))
        mask = (binary > 0) & (eroded == 0)
        out[mask, :3] = fallback_rgb
        return out

    dilated = cv2.dilate(binary, kernel, iterations=int(outline_px))
    outline_mask = (dilated > 0) & (binary == 0)
    if not np.any(outline_mask):
        return out

    if style == "outer":
        out[outline_mask, :3] = fallback_rgb
        out[outline_mask, 3] = 255
        return out

    # sel_out: selective tinted outline choosing darkest hue-matched palette color (fallback outline_hex)
    _, indices = distance_transform_edt(binary == 0, return_indices=True)
    oy, ox = np.where(outline_mask)
    ny, nx = indices[0][oy, ox], indices[1][oy, ox]
    interior_rgb = out[ny, nx, :3]
    interior_lab = rgb_to_oklab(interior_rgb)

    for i in range(len(oy)):
        il = interior_lab[i]
        # Prefer palette colors darker than interior pixel and close in chroma/hue
        darker = pal_oklab[:, 0] < (il[0] - 0.06)
        if np.any(darker):
            cand_lab = pal_oklab[darker]
            cand_rgb = pal_rgb[darker]
            chroma_d2 = (cand_lab[:, 1] - il[1]) ** 2 + (cand_lab[:, 2] - il[2]) ** 2
            l_penalty = np.maximum(0.0, cand_lab[:, 0] - max(0.0, il[0] - 0.28)) ** 2
            best = int(np.argmin(chroma_d2 * 2.5 + l_penalty))
            col = cand_rgb[best]
        else:
            col = fallback_rgb
        out[oy[i], ox[i], :3] = col
        out[oy[i], ox[i], 3] = 255
    return out


def harmonize_sprite_impl(
    input_path: str,
    output_path: str,
    palette_path: str,
    mode: str = "pixel",
    target_size: int | list[int] | str = 64,
    outline_hex: str | None = "#141013",
    outline_px: int = 1,
    anchor: str = "bottom-center",
    skip_rembg: bool = False,
    bg_removal: str = "auto",
    bg_tolerance: int = 18,
    decontaminate: bool = True,
    post_process_mask: bool = True,
    dither: str = "none",
    dither_strength: float = 0.08,
    lightness_weight: float = 1.2,
    outline_style: str = "outer",
    outline_connectivity: int = 4,
    pixeloe_mode: str = "contrast",
    pixel_size: int | None = None,
    thickness: int | None = None,
    sharpen_mode: str | None = None,
    sharpen_factor: float = 0.5,
    do_color_match: bool = True,
    despeckle: bool = False,
    padding_px: int = 0,
    preserve_canvas: bool = False,
    crop_box: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    in_p = Path(translate_path(input_path))
    pal_p = Path(translate_path(palette_path))
    out_p = Path(translate_path(output_path))
    if not in_p.is_file():
        raise HarmonizerError(
            FILE_NOT_FOUND,
            f"Input sprite not found: {input_path}",
            details={"input_path": input_path},
        )
    out_p.parent.mkdir(parents=True, exist_ok=True)

    mode_norm = mode.lower().strip()
    if mode_norm not in {"pixel", "hd"}:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"mode must be 'pixel' or 'hd', got {mode!r}",
            details={"mode": mode},
        )

    pal_rgb, pal_oklab, _ = load_palette_cached(pal_p)
    tw, th = parse_target_size(target_size)
    out_px = max(0, int(outline_px)) if (outline_hex or outline_style == "sel_out") else 0
    edge_reserve = (out_px if outline_style in {"outer", "sel_out"} else 0) + max(0, int(padding_px))
    inner_w = max(1, tw - 2 * edge_reserve)
    inner_h = max(1, th - 2 * edge_reserve)

    effective_bg = "none" if skip_rembg else bg_removal

    with Image.open(in_p) as opened_im:
        opened = opened_im.convert("RGBA")

    if crop_box is not None:
        # Uniform pre-cropped bounding box for frame-consistent spritesheet scaling
        fg = opened.crop(crop_box)
        if effective_bg != "none":
            fg = isolate_foreground(
                fg,
                bg_removal=effective_bg,
                bg_tolerance=bg_tolerance,
                decontaminate=decontaminate,
                post_process_mask=post_process_mask,
                preserve_canvas=True,
            )
    else:
        fg = isolate_foreground(
            opened,
            bg_removal=effective_bg,
            bg_tolerance=bg_tolerance,
            decontaminate=decontaminate,
            post_process_mask=post_process_mask,
            preserve_canvas=preserve_canvas,
        )

    if fg.getbbox() is None:
        raise HarmonizerError(EMPTY_ALPHA_MASK, f"Sprite {input_path} has no opaque foreground pixels.")

    scale = min(inner_w / max(1, fg.width), inner_h / max(1, fg.height))
    fit_w = max(1, int(round(fg.width * scale)))
    fit_h = max(1, int(round(fg.height * scale)))

    if mode_norm == "pixel":
        devices = detect_runtime_devices()
        px_sz = int(pixel_size) if pixel_size is not None else (4 if max(fit_w, fit_h) >= 24 else 2)
        px_thick = int(thickness) if thickness is not None else max(1, px_sz // 2)

        # Bleed opaque RGB into alpha==0 pixels & resize in linear-light premultiplied space
        bled = Image.fromarray(bleed_alpha_rgb(np.asarray(fg, dtype=np.uint8)), "RGBA")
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
                    mode=pixeloe_mode,
                    sharpen_mode=sharpen_mode,
                    sharpen_factor=float(sharpen_factor),
                    do_color_match=bool(do_color_match),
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
        fitted = resize_rgba_linear_premult(fg, fit_w, fit_h)

    canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ox, oy = anchor_offset(tw, th, fit_w, fit_h, edge_reserve, anchor)
    canvas.paste(fitted, (ox, oy), fitted)
    canvas_arr = np.asarray(canvas, dtype=np.uint8)

    # In-memory Oklab palette projection + optional Bayer / alpha-masked Floyd-Steinberg dithering
    quant_arr = quantize_to_palette_oklab(
        canvas_arr,
        pal_rgb=pal_rgb,
        pal_oklab=pal_oklab,
        dither=dither,
        dither_strength=float(dither_strength),
        lightness_weight=float(lightness_weight),
    )

    if mode_norm == "pixel" and despeckle:
        quant_arr = _despeckle_binary_mask(quant_arr)

    outlined_arr = _apply_outline(
        quant_arr,
        outline_hex=outline_hex,
        outline_px=out_px,
        outline_style=outline_style,
        outline_connectivity=outline_connectivity,
        pal_rgb=pal_rgb,
        pal_oklab=pal_oklab,
    )

    if mode_norm == "pixel":
        outlined_arr[:, :, 3] = np.where(outlined_arr[:, :, 3] >= 128, 255, 0).astype(np.uint8)

    final_img = Image.fromarray(outlined_arr, "RGBA")
    atomic_save_image(out_p, final_img, fmt="PNG")

    return {
        "output_path": str(out_p),
        "mode": mode_norm,
        "size": [tw, th],
        "anchor": anchor,
        "outline_hex": outline_hex if out_px > 0 else None,
        "outline_px": out_px,
        "outline_style": outline_style if out_px > 0 else "none",
        "dither": dither,
        "bg_removal": effective_bg,
    }
