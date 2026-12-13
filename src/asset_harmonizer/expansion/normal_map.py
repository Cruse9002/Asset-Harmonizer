from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel

from asset_harmonizer.color import rgb_to_oklab
from asset_harmonizer.errors import FILE_NOT_FOUND, INVALID_PARAMETER, HarmonizerError
from asset_harmonizer.io_utils import atomic_save_image
from asset_harmonizer.paths import translate_path


def generate_normal_map_impl(
    input_path: str,
    output_path: str,
    strength: float = 2.0,
    blur_sigma: float = 0.0,
    height_mode: str = "luminance_alpha",
    invert_y: bool = False,
) -> dict[str, Any]:
    in_p = Path(translate_path(input_path))
    out_p = Path(translate_path(output_path))
    if not in_p.is_file():
        raise HarmonizerError(FILE_NOT_FOUND, f"Input image not found: {input_path}")

    hmode = (height_mode or "luminance_alpha").lower().strip()
    if hmode not in {"luminance_alpha", "alpha_bevel", "luminance"}:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"height_mode must be 'luminance_alpha', 'alpha_bevel', or 'luminance', got {height_mode!r}.",
        )

    with Image.open(in_p) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)

    alpha_u8 = rgba[:, :, 3]
    alpha_f = alpha_u8.astype(np.float32) / 255.0
    lum_f = rgb_to_oklab(rgba[:, :, :3])[:, :, 0].astype(np.float32)

    if hmode == "luminance":
        height = lum_f
    elif hmode == "alpha_bevel":
        dist = distance_transform_edt(alpha_u8 > 0).astype(np.float32)
        dmax = max(1.0, float(np.max(dist)))
        height = np.clip(dist / min(dmax, 8.0), 0.0, 1.0)
    else:  # luminance_alpha
        dist = distance_transform_edt(alpha_u8 > 0).astype(np.float32)
        bevel = np.clip(dist / 4.0, 0.0, 1.0)
        height = (lum_f * 0.7 + bevel * 0.3) * np.where(alpha_u8 > 0, 1.0, 0.0)

    # Apply pre-blur to float32 heightfield BEFORE Sobel (never blur output normals)
    if float(blur_sigma) > 0.0:
        height = gaussian_filter(height, sigma=float(blur_sigma), mode="nearest").astype(np.float32)

    dx = sobel(height, axis=1, mode="nearest").astype(np.float32) / 8.0
    dy = sobel(height, axis=0, mode="nearest").astype(np.float32) / 8.0

    s = float(strength)
    nx = -dx * s
    ny = (dy if invert_y else -dy) * s
    nz = np.ones_like(height, dtype=np.float32)

    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    norm = np.maximum(norm, 1e-8)
    nx /= norm
    ny /= norm
    nz /= norm

    out_rgba = np.zeros_like(rgba, dtype=np.uint8)
    out_rgba[:, :, 0] = np.clip(np.round((nx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out_rgba[:, :, 1] = np.clip(np.round((ny * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out_rgba[:, :, 2] = np.clip(np.round((nz * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out_rgba[:, :, 3] = alpha_u8
    # Transparent background gets clean flat tangent normal RGB (128, 128, 255)
    bg = alpha_u8 == 0
    out_rgba[bg, :3] = (128, 128, 255)

    atomic_save_image(out_p, Image.fromarray(out_rgba, "RGBA"), fmt="PNG")
    return {
        "output_path": str(out_p),
        "size": [int(rgba.shape[1]), int(rgba.shape[0])],
        "height_mode": hmode,
        "strength": s,
        "invert_y": bool(invert_y),
    }
