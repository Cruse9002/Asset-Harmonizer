from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from asset_harmonizer.errors import FILE_NOT_FOUND, INVALID_PARAMETER, PALETTE_EMPTY, HarmonizerError

_PALETTE_CACHE_LOCK = threading.Lock()
_PALETTE_CACHE: OrderedDict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, set[int]]] = OrderedDict()
_PALETTE_CACHE_MAX = 64


def parse_hex(color: str) -> tuple[int, int, int]:
    c = color.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", c):
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"Invalid hex color: {color!r}",
            details={"color": color},
        )
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def parse_target_size(target_size: int | list[int] | tuple[int, int] | str) -> tuple[int, int]:
    if isinstance(target_size, int):
        return (int(target_size), int(target_size))
    if isinstance(target_size, (list, tuple)) and len(target_size) == 2:
        return (int(target_size[0]), int(target_size[1]))
    if isinstance(target_size, str):
        parts = re.split(r"[xX,]", target_size.strip())
        if len(parts) == 2:
            return (int(parts[0]), int(parts[1]))
        if len(parts) == 1:
            s = int(parts[0])
            return (s, s)
    raise HarmonizerError(
        INVALID_PARAMETER,
        f"Unsupported target_size: {target_size!r}",
        details={"target_size": target_size},
    )


def anchor_offset(cw: int, ch: int, fw: int, fh: int, pad: int, anchor: str) -> tuple[int, int]:
    a = anchor.lower().strip()
    if "left" in a:
        x = pad
    elif "right" in a:
        x = max(pad, cw - pad - fw)
    else:
        x = (cw - fw) // 2

    if "top" in a:
        y = pad
    elif "bottom" in a:
        y = max(pad, ch - pad - fh)
    else:
        y = (ch - fh) // 2
    return x, y


def srgb_to_linear(srgb_01: np.ndarray) -> np.ndarray:
    x = np.clip(srgb_01, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(linear_01: np.ndarray) -> np.ndarray:
    x = np.clip(linear_01, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def resize_rgba_linear_premult(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Downscale/upscale RGBA image in linear-light premultiplied alpha space (no gamma darkening or dark halos)."""
    rgba = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    h, w = rgba.shape[:2]
    if w == target_w and h == target_h:
        return img.convert("RGBA")

    rgb_lin = srgb_to_linear(rgba[:, :, :3])
    alpha = rgba[:, :, 3:4]
    rgb_pre = rgb_lin * alpha

    shrinking = target_w < w or target_h < h
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_LANCZOS4
    rgb_pre_resized = cv2.resize(rgb_pre, (target_w, target_h), interpolation=interp)
    alpha_resized = cv2.resize(alpha[:, :, 0], (target_w, target_h), interpolation=interp)

    alpha_safe = np.maximum(alpha_resized[..., None], 1e-4)
    rgb_lin_out = np.where(alpha_resized[..., None] > 1e-4, rgb_pre_resized / alpha_safe, 0.0)
    rgb_srgb_out = linear_to_srgb(rgb_lin_out)

    out = np.empty((target_h, target_w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(np.round(rgb_srgb_out * 255.0), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(alpha_resized * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def bleed_alpha_rgb(rgba_arr: np.ndarray) -> np.ndarray:
    """Fill RGB of alpha==0 pixels with nearest opaque pixel RGB to eliminate black edge bleeding."""
    arr = np.array(rgba_arr, dtype=np.uint8, copy=True)
    opaque = arr[:, :, 3] > 0
    if np.all(opaque) or not np.any(opaque):
        return arr
    _, indices = distance_transform_edt(~opaque, return_indices=True)
    arr[~opaque, 0] = arr[indices[0][~opaque], indices[1][~opaque], 0]
    arr[~opaque, 1] = arr[indices[0][~opaque], indices[1][~opaque], 1]
    arr[~opaque, 2] = arr[indices[0][~opaque], indices[1][~opaque], 2]
    return arr


def rgb_to_oklab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 (..., 3) sRGB array to float32 (..., 3) Oklab."""
    lin = srgb_to_linear(np.asarray(rgb_u8, dtype=np.float32) / 255.0)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(np.maximum(l, 0.0))
    m_ = np.cbrt(np.maximum(m, 0.0))
    s_ = np.cbrt(np.maximum(s, 0.0))

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ch = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def oklab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert float32 (..., 3) Oklab array to uint8 (..., 3) sRGB."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    srgb = linear_to_srgb(np.stack([r, g, bl], axis=-1))
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def get_bayer_matrix(order: int) -> np.ndarray:
    """Return 2^order x 2^order normalized Bayer matrix centered in [-0.5, 0.5)."""
    if order == 1:
        mat = np.array([[0, 2], [3, 1]], dtype=np.float32)
    else:
        sub = get_bayer_matrix(order - 1)
        size_prev = sub.shape[0]
        raw = (sub + 0.5) * (size_prev * size_prev)
        top = np.hstack([4.0 * raw, 4.0 * raw + 2.0])
        bot = np.hstack([4.0 * raw + 3.0, 4.0 * raw + 1.0])
        mat = np.vstack([top, bot]).astype(np.float32)
    size = 1 << order
    return (mat / float(size * size)) - 0.5


def rgb_to_u32(rgb_arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb_arr, dtype=np.uint32)
    return (arr[..., 0] << 16) | (arr[..., 1] << 8) | arr[..., 2]


def load_palette_cached(pal_path: Path) -> tuple[np.ndarray, np.ndarray, set[int]]:
    """Load and cache unique palette RGB, Oklab, and uint32 color set keyed by (path, mtime_ns, size)."""
    resolved = pal_path.resolve()
    if not resolved.is_file():
        raise HarmonizerError(
            FILE_NOT_FOUND,
            f"Master palette not found: {pal_path}",
            details={"palette_path": str(pal_path)},
        )
    st = os.stat(resolved)
    key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    with _PALETTE_CACHE_LOCK:
        if key in _PALETTE_CACHE:
            _PALETTE_CACHE.move_to_end(key)
            return _PALETTE_CACHE[key]

    with Image.open(resolved) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).reshape(-1, 3)
    if len(rgb) == 0:
        raise HarmonizerError(PALETTE_EMPTY, f"Palette image has no pixels: {pal_path}")

    # Preserve palette order while deduplicating via uint32 keys
    u32 = rgb_to_u32(rgb)
    _, first_idx = np.unique(u32, return_index=True)
    unique_rgb = rgb[np.sort(first_idx)]
    unique_oklab = rgb_to_oklab(unique_rgb)
    u32_set = {int(v) for v in rgb_to_u32(unique_rgb).tolist()}

    entry = (unique_rgb, unique_oklab, u32_set)
    with _PALETTE_CACHE_LOCK:
        _PALETTE_CACHE[key] = entry
        _PALETTE_CACHE.move_to_end(key)
        while len(_PALETTE_CACHE) > _PALETTE_CACHE_MAX:
            _PALETTE_CACHE.popitem(last=False)
    return entry


def _nearest_palette_indices(
    lab_pixels: np.ndarray,
    pal_oklab: np.ndarray,
    lightness_weight: float,
    chunk_size: int = 32768,
) -> np.ndarray:
    n = len(lab_pixels)
    out = np.empty(n, dtype=np.int32)
    w_pal = pal_oklab.copy()
    w_pal[:, 0] *= float(lightness_weight)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        chunk = lab_pixels[start:end].copy()
        chunk[:, 0] *= float(lightness_weight)
        diff = chunk[:, None, :] - w_pal[None, :, :]
        dist2 = np.einsum("nmk,nmk->nm", diff, diff)
        out[start:end] = np.argmin(dist2, axis=1)
    return out


def quantize_to_palette_oklab(
    rgba_arr: np.ndarray,
    pal_rgb: np.ndarray,
    pal_oklab: np.ndarray,
    dither: str = "none",
    dither_strength: float = 0.08,
    lightness_weight: float = 1.2,
) -> np.ndarray:
    """Map opaque pixels of an RGBA uint8 array to pal_rgb using weighted Oklab distance + optional dithering."""
    out = np.array(rgba_arr, dtype=np.uint8, copy=True)
    h, w = out.shape[:2]
    alpha_mask = out[:, :, 3] > 0
    if not np.any(alpha_mask):
        return out

    dmode = (dither or "none").lower().strip()
    if dmode not in {"none", "bayer2", "bayer4", "bayer8", "floyd_steinberg"}:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"Unsupported dither mode {dither!r}; expected none, bayer2, bayer4, bayer8, or floyd_steinberg.",
            details={"dither": dither},
        )

    if dmode == "floyd_steinberg":
        lab = rgb_to_oklab(out[:, :, :3])
        w_pal = pal_oklab.copy()
        w_pal[:, 0] *= float(lightness_weight)
        lw = float(lightness_weight)
        strength = float(np.clip(dither_strength * 12.5, 0.0, 1.0)) if dither_strength != 0.08 else 1.0
        result_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        neighbors = ((0, 1, 7.0), (1, -1, 3.0), (1, 0, 5.0), (1, 1, 1.0))

        for y in range(h):
            for x in range(w):
                if not alpha_mask[y, x]:
                    continue
                px = lab[y, x]
                dl = (px[0] - pal_oklab[:, 0]) * lw
                da = px[1] - pal_oklab[:, 1]
                db = px[2] - pal_oklab[:, 2]
                idx = int(np.argmin(dl * dl + da * da + db * db))
                result_rgb[y, x] = pal_rgb[idx]
                err = (px - pal_oklab[idx]) * strength

                valid_w = 0.0
                for dy, dx, wt in neighbors:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and alpha_mask[ny, nx]:
                        valid_w += wt
                if valid_w > 0.0:
                    for dy, dx, wt in neighbors:
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and alpha_mask[ny, nx]:
                            lab[ny, nx] += err * (wt / valid_w)
                            lab[ny, nx, 0] = float(np.clip(lab[ny, nx, 0], 0.0, 1.0))

        out[:, :, :3] = result_rgb
        out[~alpha_mask, :3] = 0
        return out

    lab_img = rgb_to_oklab(out[:, :, :3])
    if dmode in {"bayer2", "bayer4", "bayer8"}:
        order = {"bayer2": 1, "bayer4": 2, "bayer8": 3}[dmode]
        bayer = get_bayer_matrix(order)
        bh, bw = bayer.shape
        tiled = np.tile(bayer, ((h + bh - 1) // bh, (w + bw - 1) // bw))[:h, :w]
        lab_img[:, :, 0] = np.clip(lab_img[:, :, 0] + tiled * float(dither_strength) * 2.0, 0.0, 1.0)

    opaque_lab = lab_img[alpha_mask]
    indices = _nearest_palette_indices(opaque_lab, pal_oklab, lightness_weight=lightness_weight)
    mapped = np.zeros((h, w, 3), dtype=np.uint8)
    mapped[alpha_mask] = pal_rgb[indices]
    out[:, :, :3] = mapped
    return out
