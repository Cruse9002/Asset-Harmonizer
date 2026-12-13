from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from asset_harmonizer.color import parse_hex, parse_target_size
from asset_harmonizer.errors import INVALID_PARAMETER, HarmonizerError
from asset_harmonizer.io_utils import atomic_save_image, atomic_write_json
from asset_harmonizer.manifest import resolve_manifest, resolve_palette_path
from asset_harmonizer.paths import translate_path
from asset_harmonizer.sprite import harmonize_sprite_impl


def _periodic_value_noise(h: int, w: int, cell: int, rng: np.random.Generator) -> np.ndarray:
    gh = max(2, h // max(1, cell))
    gw = max(2, w // max(1, cell))
    grid = rng.random((gh, gw), dtype=np.float32)
    ys = np.linspace(0, gh, h, endpoint=False)
    xs = np.linspace(0, gw, w, endpoint=False)
    y0 = np.floor(ys).astype(int) % gh
    x0 = np.floor(xs).astype(int) % gw
    y1 = (y0 + 1) % gh
    x1 = (x0 + 1) % gw
    fy = (ys - np.floor(ys)).astype(np.float32)
    fx = (xs - np.floor(xs)).astype(np.float32)
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)

    v00 = grid[y0[:, None], x0[None, :]]
    v10 = grid[y1[:, None], x0[None, :]]
    v01 = grid[y0[:, None], x1[None, :]]
    v11 = grid[y1[:, None], x1[None, :]]
    top = v00 * (1.0 - fx[None, :]) + v01 * fx[None, :]
    bot = v10 * (1.0 - fx[None, :]) + v11 * fx[None, :]
    return top * (1.0 - fy[:, None]) + bot * fy[:, None]


def _periodic_gradient_noise(h: int, w: int, cell: int, rng: np.random.Generator) -> np.ndarray:
    gh = max(2, h // max(1, cell))
    gw = max(2, w // max(1, cell))
    angles = rng.uniform(0.0, 2.0 * np.pi, size=(gh, gw)).astype(np.float32)
    gx = np.cos(angles)
    gy = np.sin(angles)

    ys = np.linspace(0, gh, h, endpoint=False)
    xs = np.linspace(0, gw, w, endpoint=False)
    y0 = np.floor(ys).astype(int) % gh
    x0 = np.floor(xs).astype(int) % gw
    y1 = (y0 + 1) % gh
    x1 = (x0 + 1) % gw
    dy = (ys - np.floor(ys)).astype(np.float32)[:, None]
    dx = (xs - np.floor(xs)).astype(np.float32)[None, :]

    def _dot(iy: np.ndarray, ix: np.ndarray, oy: np.ndarray, ox: np.ndarray) -> np.ndarray:
        return gx[iy[:, None], ix[None, :]] * ox + gy[iy[:, None], ix[None, :]] * oy

    n00 = _dot(y0, x0, dy, dx)
    n10 = _dot(y1, x0, dy - 1.0, dx)
    n01 = _dot(y0, x1, dy, dx - 1.0)
    n11 = _dot(y1, x1, dy - 1.0, dx - 1.0)

    u = dx * dx * dx * (dx * (dx * 6.0 - 15.0) + 10.0)
    v = dy * dy * dy * (dy * (dy * 6.0 - 15.0) + 10.0)
    top = n00 * (1.0 - u) + n01 * u
    bot = n10 * (1.0 - u) + n11 * u
    return (top * (1.0 - v) + bot * v) * 0.5 + 0.5


def _periodic_worley_noise(h: int, w: int, cell: int, rng: np.random.Generator) -> np.ndarray:
    gh = max(2, h // max(1, cell))
    gw = max(2, w // max(1, cell))
    pts_y = (np.arange(gh)[:, None] + rng.random((gh, gw), dtype=np.float32)) / gh
    pts_x = (np.arange(gw)[None, :] + rng.random((gh, gw), dtype=np.float32)) / gw

    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    py = pts_y.ravel()
    px = pts_x.ravel()

    dy = np.abs(ys[:, None, None] - py[None, None, :])
    dy = np.minimum(dy, 1.0 - dy)
    dx = np.abs(xs[None, :, None] - px[None, None, :])
    dx = np.minimum(dx, 1.0 - dx)
    d2 = dy * dy + dx * dx
    return np.sqrt(np.min(d2, axis=2)).astype(np.float32)


def _compute_tile_field(w: int, h: int, pattern: str, octaves: int, base_scale: int, rng: np.random.Generator) -> np.ndarray:
    pat = (pattern or "value").lower().strip()
    if pat in {"value", "fbm", "warped"}:
        noise_fn = _periodic_value_noise if pat == "value" else _periodic_gradient_noise
        noise = np.zeros((h, w), dtype=np.float32)
        amp = 1.0
        total_amp = 0.0
        for i in range(octaves):
            cell = max(2, base_scale // (2**i))
            noise += amp * noise_fn(h, w, cell, rng)
            total_amp += amp
            amp *= 0.5
        noise /= max(1e-6, total_amp)
        if pat == "warped":
            wx = (_periodic_gradient_noise(h, w, base_scale, rng) - 0.5) * (w * 0.15)
            wy = (_periodic_gradient_noise(h, w, base_scale, rng) - 0.5) * (h * 0.15)
            yy, xx = np.mgrid[0:h, 0:w]
            sy = np.mod(np.round(yy + wy).astype(int), h)
            sx = np.mod(np.round(xx + wx).astype(int), w)
            noise = noise[sy, sx]
    elif pat == "worley":
        noise = _periodic_worley_noise(h, w, base_scale, rng)
    elif pat == "brick":
        rows = max(2, h // max(4, base_scale))
        cols = max(2, w // max(6, base_scale * 2))
        yy, xx = np.mgrid[0:h, 0:w]
        row_idx = (yy * rows) // h
        shift = ((row_idx % 2) * (w // (cols * 2)))
        u = ((xx + shift) * cols) % w
        v = (yy * rows) % h
        mortar = (u < max(1, w // (cols * 8))) | (v < max(1, h // (rows * 8)))
        tex = _periodic_value_noise(h, w, max(2, base_scale // 2), rng) * 0.45 + 0.45
        noise = np.where(mortar, 0.08, tex).astype(np.float32)
    elif pat == "wood":
        yy, xx = np.mgrid[0:h, 0:w]
        warp = _periodic_gradient_noise(h, w, base_scale, rng) * 0.35
        rings = np.sin((yy / max(2.0, base_scale * 0.45) + warp * 4.0) * np.pi) * 0.5 + 0.5
        grain = _periodic_value_noise(h, w, max(2, base_scale // 2), rng) * 0.25
        noise = (rings * 0.75 + grain).astype(np.float32)
    else:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"Unknown tileset_noise pattern {pattern!r}; expected value, fbm, worley, warped, brick, or wood.",
        )

    nmin, nmax = float(noise.min()), float(noise.max())
    return (noise - nmin) / max(1e-6, nmax - nmin)


def _quantize_bands(field: np.ndarray, bands_raw: list[Any]) -> np.ndarray:
    h, w = field.shape
    rgb_out = np.zeros((h, w, 4), dtype=np.uint8)
    rgb_out[:, :, 3] = 255
    if isinstance(bands_raw[0], (list, tuple)):
        parsed = sorted([(float(t), parse_hex(c)) for t, c in bands_raw], key=lambda x: x[0])
    else:
        n = len(bands_raw)
        parsed = [((i + 1) / n, parse_hex(c)) for i, c in enumerate(bands_raw)]

    for thresh, col in reversed(parsed):
        mask = field <= thresh
        rgb_out[mask, 0] = col[0]
        rgb_out[mask, 1] = col[1]
        rgb_out[mask, 2] = col[2]
    top_col = parsed[-1][1]
    above = field > parsed[-1][0]
    rgb_out[above, :3] = top_col
    return rgb_out


def _gen_tileset_noise(w: int, h: int, params: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
    rng = np.random.default_rng(int(params.get("seed", 42)))
    octaves = max(1, int(params.get("octaves", 3)))
    base_scale = max(2, int(params.get("scale", max(4, min(w, h) // 4))))
    pattern = str(params.get("pattern", "value"))
    bands_raw = params.get("color_bands") or ["#2d4c1e", "#467328", "#659b3a", "#8ec455"]
    autotile = bool(params.get("autotile", False))

    base_field = _compute_tile_field(w, h, pattern, octaves, base_scale, rng)
    if not autotile:
        return Image.fromarray(_quantize_bands(base_field, bands_raw), "RGBA"), {"pattern": pattern, "autotile": False}

    # Build 4x4 16-tile Wang/blob bitmask sheet (bits: 1=N, 2=E, 4=S, 8=W)
    edge_bands = params.get("edge_color_bands") or ["#262b44", "#3a4466", "#5a6988", "#8b9bb4"]
    sheet = Image.new("RGBA", (w * 4, h * 4), (0, 0, 0, 255))
    yy, xx = np.mgrid[0:h, 0:w]
    dn = yy / max(1.0, float(h - 1))
    ds = 1.0 - dn
    dw = xx / max(1.0, float(w - 1))
    de = 1.0 - dw
    edge_thresh = float(params.get("edge_width", 0.25))

    tile_map: dict[str, dict[str, int]] = {}
    for mask_bits in range(16):
        has_n = bool(mask_bits & 1)
        has_e = bool(mask_bits & 2)
        has_s = bool(mask_bits & 4)
        has_w = bool(mask_bits & 8)

        border = np.zeros((h, w), dtype=bool)
        if not has_n:
            border |= dn < edge_thresh + (base_field - 0.5) * 0.12
        if not has_s:
            border |= ds < edge_thresh + (base_field - 0.5) * 0.12
        if not has_w:
            border |= dw < edge_thresh + (base_field - 0.5) * 0.12
        if not has_e:
            border |= de < edge_thresh + (base_field - 0.5) * 0.12

        tile_arr = _quantize_bands(base_field, bands_raw)
        edge_arr = _quantize_bands(base_field, edge_bands)
        tile_arr[border] = edge_arr[border]

        gx, gy = mask_bits % 4, mask_bits // 4
        sheet.paste(Image.fromarray(tile_arr, "RGBA"), (gx * w, gy * h))
        tile_map[str(mask_bits)] = {"col": gx, "row": gy, "x": gx * w, "y": gy * h}

    return sheet, {"pattern": pattern, "autotile": True, "tile_size": [w, h], "tile_map": tile_map}


def _gen_cellular_foliage(w: int, h: int, params: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
    rng = np.random.default_rng(int(params.get("seed", 42)))
    style = str(params.get("style", "bush")).lower().strip()
    fill_prob = float(params.get("fill_prob", 0.52))
    iterations = int(params.get("iterations", 4))
    colors = [parse_hex(c) for c in (params.get("colors") or ["#1e3a1e", "#2f6b2f", "#4da142", "#7ad158"])]

    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0

    if style == "tree_canopy":
        cy = h * 0.40
        ry, rx = max(1.0, h * 0.34), max(1.0, w * 0.42)
        dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    elif style == "rock":
        ry, rx = max(1.0, h * 0.38), max(1.0, w * 0.44)
        dist = np.abs((yy - cy) / ry) ** 1.6 + np.abs((xx - cx) / rx) ** 1.6
    elif style == "crystal":
        ry, rx = max(1.0, h * 0.44), max(1.0, w * 0.28)
        dist = np.abs((yy - cy) / ry) + np.abs((xx - cx) / rx)
    elif style == "cloud":
        ry, rx = max(1.0, h * 0.32), max(1.0, w * 0.44)
        dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    else:  # bush
        ry, rx = max(1.0, h * 0.42), max(1.0, w * 0.42)
        dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2

    if style == "crystal":
        grid = (dist <= 0.95).astype(np.uint8)
    else:
        grid = (rng.random((h, w)) < (fill_prob * np.clip(1.25 - dist, 0.0, 1.0))).astype(np.uint8)
        for _ in range(iterations):
            padded = np.pad(grid, 1, mode="constant", constant_values=0)
            neighbors = sum(
                padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if not (dy == 0 and dx == 0)
            )
            grid = np.where((neighbors >= 5) | ((grid == 1) & (neighbors >= 4)), 1, 0).astype(np.uint8)
            grid[dist > 1.05] = 0
        if not np.any(grid):
            grid[dist <= 0.55] = 1

    # Vectorized directional top-left lighting + surface noise
    padded = np.pad(grid, 1, mode="constant", constant_values=0)
    up_empty = padded[:-2, 1:-1] == 0
    down_empty = padded[2:, 1:-1] == 0
    left_empty = padded[1:-1, :-2] == 0
    tex = rng.random((h, w), dtype=np.float32)

    light = 0.65 * (1.0 - yy / max(1, h - 1)) + 0.35 * (1.0 - xx / max(1, w - 1))
    score = light * 0.72 + (1.0 - tex) * 0.28
    idx_map = np.clip((score * len(colors)).astype(int), 0, len(colors) - 1)

    pal_arr = np.array(colors, dtype=np.uint8)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    fg_mask = grid == 1
    rgba[fg_mask, :3] = pal_arr[idx_map[fg_mask]]
    rgba[fg_mask, 3] = 255
    rgba[fg_mask & (up_empty | left_empty), :3] = pal_arr[-1]
    rgba[fg_mask & down_empty, :3] = pal_arr[0]

    if style == "tree_canopy":
        trunk_col = parse_hex(str(params.get("trunk_hex", "#6e4c30")))
        tw_half = max(2, w // 10)
        ty0 = int(h * 0.65)
        tx0 = int(cx) - tw_half
        tx1 = int(cx) + tw_half
        trunk_mask = np.zeros((h, w), dtype=bool)
        trunk_mask[ty0:, max(0, tx0) : min(w, tx1)] = True
        trunk_only = trunk_mask & (~fg_mask)
        rgba[trunk_only] = (*trunk_col, 255)

    return Image.fromarray(rgba, "RGBA"), {"style": style}


def _gen_particle_burst(w: int, h: int, params: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
    rng = np.random.default_rng(int(params.get("seed", 42)))
    frames = max(1, int(params.get("frames", 1)))
    style = str(params.get("style", "explosion")).lower().strip()
    fps = int(params.get("fps", 12))
    colors = [parse_hex(c) for c in (params.get("colors") or ["#fff3a8", "#ff9e2c", "#e03c28", "#4d1a24"])]

    strip = Image.new("RGBA", (w * frames, h), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    max_r = max(2.0, min(w, h) * 0.44)
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    angle = np.arctan2(yy - cy, xx - cx)
    base_fbm = _periodic_gradient_noise(h, w, max(2, min(w, h) // 4), rng)

    for f in range(frames):
        prog = (f + 0.5) / frames if frames > 1 else 0.55
        frame_arr = np.zeros((h, w, 4), dtype=np.uint8)
        if style == "shockwave":
            ring_r = max_r * (0.25 + 0.68 * prog)
            thick = max(1.5, max_r * 0.18 * (1.15 - 0.5 * prog))
            mask = np.abs(dist - ring_r) <= thick
            t = np.clip(np.abs(dist - ring_r) / thick, 0.0, 1.0)
        elif style == "magic_ring":
            ring_r = max_r * (0.55 + 0.30 * np.sin(prog * np.pi))
            mod = 1.0 + 0.15 * np.cos(angle * 6.0 + prog * 2.0 * np.pi)
            thick = max(1.5, max_r * 0.15)
            mask = np.abs(dist - ring_r * mod) <= thick
            t = np.clip(np.abs(dist - ring_r * mod) / thick, 0.0, 1.0)
        elif style == "spark":
            rays = 6 + (f % 3)
            lobe = 0.55 + 0.45 * np.abs(np.cos(angle * rays * 0.5))
            r_lim = max_r * lobe * (0.5 + 0.45 * prog)
            mask = dist <= r_lim
            t = np.clip(dist / np.maximum(1.0, r_lim), 0.0, 1.0)
        elif style == "projectile":
            elong = np.sqrt(((yy - cy) * 1.4) ** 2 + ((xx - cx) * 0.75) ** 2)
            r_lim = max_r * (0.75 - 0.15 * prog)
            mask = elong <= r_lim
            t = np.clip(elong / np.maximum(1.0, r_lim), 0.0, 1.0)
        elif style == "slash":
            ang_center = -0.7 + prog * 1.4
            ang_diff = np.abs(np.arctan2(np.sin(angle - ang_center), np.cos(angle - ang_center)))
            ring_r = max_r * 0.65
            thick = max(2.0, max_r * 0.25 * (1.1 - 0.4 * prog))
            mask = (np.abs(dist - ring_r) <= thick) & (ang_diff <= 1.2)
            t = np.clip(np.abs(dist - ring_r) / thick, 0.0, 1.0)
        elif style in {"smoke", "fire"}:
            rise = yy + prog * h * (0.28 if style == "smoke" else 0.18)
            d_rise = np.sqrt((rise - cy * 1.15) ** 2 + (xx - cx) ** 2)
            r_lim = max_r * (0.45 + 0.45 * prog) * (0.72 + 0.55 * base_fbm)
            mask = d_rise <= r_lim
            t = np.clip(d_rise / np.maximum(1.0, max_r * 0.85) + prog * 0.25, 0.0, 1.0)
        else:  # explosion
            r_lim = max_r * (0.4 + 0.55 * prog) * (0.72 + 0.5 * base_fbm)
            mask = dist <= r_lim
            t = np.clip(dist / max(1.0, max_r * (0.4 + 0.55 * prog)), 0.0, 1.0)

        idx = np.clip((t * (len(colors) - 1)).astype(int), 0, len(colors) - 1)
        for ci, col in enumerate(colors):
            cm = mask & (idx == ci)
            frame_arr[cm] = (col[0], col[1], col[2], 255)
        strip.paste(Image.fromarray(frame_arr, "RGBA"), (f * w, 0))

    meta = {"style": style, "frames": frames, "frame_size": [w, h], "fps": fps}
    return strip, meta


def _render_single_ui_frame(w: int, h: int, params: dict[str, Any], state: str = "normal") -> Image.Image:
    variant = str(params.get("variant", "panel")).lower()
    b = max(1, int(params.get("border_px", 2)))
    radius = max(0, int(params.get("corner_radius", 0)))
    ornament = bool(params.get("ornament_corners", False))
    border = parse_hex(params.get("border_hex", "#181425"))
    bg = parse_hex(params.get("bg_hex", "#262b44"))
    hi = parse_hex(params.get("highlight_hex", "#8b9bb4"))
    sh = parse_hex(params.get("shadow_hex", "#3a4466"))
    fill_col = parse_hex(params.get("fill_hex", "#38b764"))
    fill_ratio = float(params.get("fill_ratio", 0.75))

    if state == "hover":
        bg = tuple(min(255, c + 18) for c in bg)
        hi = tuple(min(255, c + 24) for c in hi)
    elif state == "pressed":
        bg = tuple(max(0, c - 14) for c in bg)
        hi, sh = sh, hi
    elif state == "disabled":
        gray = int(0.3 * bg[0] + 0.59 * bg[1] + 0.11 * bg[2])
        bg = (gray, gray, gray)
        hi = sh

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if radius > 0:
        draw.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=(*border, 255))
        if w > 2 * b and h > 2 * b:
            draw.rounded_rectangle(
                [b, b, w - 1 - b, h - 1 - b],
                radius=max(0, radius - b),
                fill=(*bg, 255),
            )
    else:
        draw.rectangle([0, 0, w - 1, h - 1], fill=(*border, 255))
        if w > 2 * b and h > 2 * b:
            draw.rectangle([b, b, w - 1 - b, h - 1 - b], fill=(*bg, 255))
            draw.line([(b, b), (w - 1 - b, b)], fill=(*hi, 255), width=1)
            draw.line([(b, b), (b, h - 1 - b)], fill=(*hi, 255), width=1)
            draw.line([(b, h - 1 - b), (w - 1 - b, h - 1 - b)], fill=(*sh, 255), width=1)
            draw.line([(w - 1 - b, b), (w - 1 - b, h - 1 - b)], fill=(*sh, 255), width=1)

    if variant == "health_bar" and w > 4 * b and h > 4 * b:
        inner_w = int((w - 4 * b) * max(0.0, min(1.0, fill_ratio)))
        if inner_w > 0:
            draw.rectangle([2 * b, 2 * b, 2 * b + inner_w, h - 1 - 2 * b], fill=(*fill_col, 255))
    elif variant == "button" and w > 4 * b and h > 4 * b:
        draw.line([(2 * b, 2 * b), (w - 1 - 2 * b, 2 * b)], fill=(*hi, 255), width=1)

    if ornament and w >= 8 and h >= 8:
        cs = max(2, b)
        for cx, cy in ((0, 0), (w - cs, 0), (0, h - cs), (w - cs, h - cs)):
            draw.rectangle([cx, cy, cx + cs - 1, cy + cs - 1], fill=(*hi, 255))
    return img


def _gen_ui_frame(w: int, h: int, params: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
    b = max(1, int(params.get("border_px", 2)))
    radius = max(0, int(params.get("corner_radius", 0)))
    margin = b + max(1, radius // 2)
    states = params.get("states") or []
    nine_slice = {"left": margin, "right": margin, "top": margin, "bottom": margin}
    if not states:
        return _render_single_ui_frame(w, h, params, state="normal"), {"nine_slice": nine_slice, "states": ["normal"]}

    sheet = Image.new("RGBA", (w * len(states), h), (0, 0, 0, 0))
    for i, st in enumerate(states):
        frame = _render_single_ui_frame(w, h, params, state=str(st).lower().strip())
        sheet.paste(frame, (i * w, 0))
    return sheet, {"nine_slice": nine_slice, "states": [str(s) for s in states]}


def generate_procedural_sprite_impl(
    generator_type: str,
    params: dict[str, Any] | None = None,
    output_path: str = "procedural_sprite.png",
    auto_harmonize: bool = True,
    manifest_path: str | None = None,
) -> dict[str, Any]:
    cfg = dict(params or {})
    gtype = generator_type.lower().strip()
    w = int(cfg.get("width", 64))
    h = int(cfg.get("height", 64))

    if gtype == "tileset_noise":
        img, extra_meta = _gen_tileset_noise(w, h, cfg)
        frames = 4 if extra_meta.get("autotile") else 1
        rows = 4 if extra_meta.get("autotile") else 1
    elif gtype == "cellular_foliage":
        img, extra_meta = _gen_cellular_foliage(w, h, cfg)
        frames, rows = 1, 1
    elif gtype == "particle_burst":
        img, extra_meta = _gen_particle_burst(w, h, cfg)
        frames, rows = max(1, int(cfg.get("frames", 1))), 1
    elif gtype == "ui_frame":
        img, extra_meta = _gen_ui_frame(w, h, cfg)
        frames, rows = max(1, len(cfg.get("states") or [])), 1
    else:
        raise HarmonizerError(
            INVALID_PARAMETER,
            f"Unknown generator_type {generator_type!r}; expected one of "
            "'tileset_noise', 'cellular_foliage', 'particle_burst', 'ui_frame'.",
        )

    out_p = Path(translate_path(output_path))
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if auto_harmonize:
        with tempfile.TemporaryDirectory() as tmp:
            raw_png = Path(tmp) / "proc_raw.png"
            img.save(raw_png, format="PNG")
            skip_rembg = gtype in {"tileset_noise", "ui_frame"}
            outline_override = 0 if gtype == "tileset_noise" else None
            mp, manifest = resolve_manifest(output_path, manifest_path)
            vis = manifest.get("visual", manifest)
            base_sz = vis.get("target_size", [w, h])
            bw, bh = parse_target_size(base_sz)
            target_sz = [bw * frames, bh * rows] if (frames > 1 or rows > 1) else [bw, bh]
            pal_path = str(resolve_palette_path(vis, mp.parent))
            res = harmonize_sprite_impl(
                input_path=str(raw_png),
                output_path=output_path,
                palette_path=pal_path,
                mode=vis.get("mode", "pixel"),
                target_size=target_sz,
                outline_hex=vis.get("outline_hex", "#141013"),
                outline_px=int(vis.get("outline_px", 1)) if outline_override is None else outline_override,
                anchor=vis.get("anchor", "center" if skip_rembg else "bottom-center"),
                skip_rembg=skip_rembg,
                bg_removal="none" if skip_rembg else vis.get("bg_removal", "auto"),
                dither=vis.get("dither", "none"),
                dither_strength=float(vis.get("dither_strength", 0.08)),
                lightness_weight=float(vis.get("lightness_weight", 1.2)),
                outline_style=vis.get("outline_style", "outer"),
                outline_connectivity=int(vis.get("outline_connectivity", 4)),
                preserve_canvas=(frames > 1 or rows > 1),
            )
            res["generator"] = gtype
            res["auto_harmonized"] = True
            res.update(extra_meta)
    else:
        atomic_save_image(out_p, img, fmt="PNG")
        res = {
            "output_path": str(out_p),
            "generator": gtype,
            "size": [img.width, img.height],
            "auto_harmonized": False,
            **extra_meta,
        }

    if cfg.get("emit_metadata", False):
        meta_path = out_p.with_suffix(".json")
        atomic_write_json(meta_path, res)
        res["metadata_path"] = str(meta_path)
    return res
