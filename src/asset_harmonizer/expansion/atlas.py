from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from asset_harmonizer.batch import IMAGE_EXTS
from asset_harmonizer.errors import ATLAS_OVERFLOW, FILE_NOT_FOUND, INVALID_PARAMETER, HarmonizerError
from asset_harmonizer.io_utils import atomic_save_image, atomic_write_json
from asset_harmonizer.paths import translate_path


@dataclass
class _Rect:
    x: int
    y: int
    w: int
    h: int


@dataclass
class _PackedItem:
    name: str
    img: Image.Image
    slot_x: int
    slot_y: int
    inner_w: int
    inner_h: int
    source_w: int
    source_h: int
    trim_x: int
    trim_y: int


class _MaxRectsBin:
    """Deterministic MaxRects Best-Short-Side-Fit 2D bin packer."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.free_rects: list[_Rect] = [_Rect(0, 0, width, height)]

    def insert(self, w: int, h: int) -> _Rect | None:
        best_node: _Rect | None = None
        best_short = 1 << 30
        best_long = 1 << 30
        for r in self.free_rects:
            if r.w >= w and r.h >= h:
                leftover_h = abs(r.w - w)
                leftover_v = abs(r.h - h)
                short_side = min(leftover_h, leftover_v)
                long_side = max(leftover_h, leftover_v)
                if short_side < best_short or (short_side == best_short and long_side < best_long):
                    best_node = _Rect(r.x, r.y, w, h)
                    best_short = short_side
                    best_long = long_side

        if best_node is None:
            return None

        new_free: list[_Rect] = []
        for fr in self.free_rects:
            if not self._intersects(fr, best_node):
                new_free.append(fr)
                continue
            if best_node.x > fr.x and best_node.x < fr.x + fr.w:
                new_free.append(_Rect(fr.x, fr.y, best_node.x - fr.x, fr.h))
            if best_node.x + best_node.w < fr.x + fr.w:
                new_free.append(_Rect(best_node.x + best_node.w, fr.y, (fr.x + fr.w) - (best_node.x + best_node.w), fr.h))
            if best_node.y > fr.y and best_node.y < fr.y + fr.h:
                new_free.append(_Rect(fr.x, fr.y, fr.w, best_node.y - fr.y))
            if best_node.y + best_node.h < fr.y + fr.h:
                new_free.append(_Rect(fr.x, best_node.y + best_node.h, fr.w, (fr.y + fr.h) - (best_node.y + best_node.h)))

        self.free_rects = self._prune(new_free)
        return best_node

    @staticmethod
    def _intersects(a: _Rect, b: _Rect) -> bool:
        return not (a.x >= b.x + b.w or a.x + a.w <= b.x or a.y >= b.y + b.h or a.y + a.h <= b.y)

    @staticmethod
    def _prune(rects: list[_Rect]) -> list[_Rect]:
        pruned: list[_Rect] = []
        for i, a in enumerate(rects):
            if a.w <= 0 or a.h <= 0:
                continue
            contained = False
            for j, b in enumerate(rects):
                if i != j and a.x >= b.x and a.y >= b.y and a.x + a.w <= b.x + b.w and a.y + a.h <= b.y + b.h:
                    contained = True
                    break
            if not contained:
                pruned.append(a)
        return pruned


def _next_pot(n: int) -> int:
    p = 16
    while p < n:
        p *= 2
    return p


def _paste_with_extrude(canvas: Image.Image, sprite: Image.Image, x: int, y: int, extrude: int) -> None:
    arr = np.asarray(sprite.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    if extrude > 0:
        padded = np.pad(arr, ((extrude, extrude), (extrude, extrude), (0, 0)), mode="edge")
        canvas.paste(Image.fromarray(padded, "RGBA"), (x, y))
    else:
        canvas.paste(Image.fromarray(arr, "RGBA"), (x, y))


def _try_pack_single_bin(
    items: list[tuple[str, Image.Image, int, int, int, int]],
    bin_w: int,
    bin_h: int,
    padding: int,
    extrude: int,
) -> tuple[list[_PackedItem], list[tuple[str, Image.Image, int, int, int, int]]]:
    packer = _MaxRectsBin(bin_w, bin_h)
    packed: list[_PackedItem] = []
    remaining: list[tuple[str, Image.Image, int, int, int, int]] = []
    for name, img, sw, sh, tx, ty in items:
        alloc_w = img.width + 2 * extrude + padding
        alloc_h = img.height + 2 * extrude + padding
        pos = packer.insert(alloc_w, alloc_h)
        if pos is None:
            remaining.append((name, img, sw, sh, tx, ty))
        else:
            packed.append(
                _PackedItem(
                    name=name,
                    img=img,
                    slot_x=pos.x,
                    slot_y=pos.y,
                    inner_w=img.width,
                    inner_h=img.height,
                    source_w=sw,
                    source_h=sh,
                    trim_x=tx,
                    trim_y=ty,
                )
            )
    return packed, remaining


def _format_atlas_metadata(
    pages: list[tuple[Path, tuple[int, int], list[_PackedItem]]],
    extrude: int,
    atlas_format: str,
) -> dict[str, Any]:
    fmt = (atlas_format or "json").lower().strip()
    if fmt == "phaser":
        return {
            "textures": [
                {
                    "image": img_path.name,
                    "format": "RGBA8888",
                    "size": {"w": sz[0], "h": sz[1]},
                    "scale": 1,
                    "frames": [
                        {
                            "filename": it.name,
                            "frame": {"x": it.slot_x + extrude, "y": it.slot_y + extrude, "w": it.inner_w, "h": it.inner_h},
                            "rotated": False,
                            "trimmed": (it.inner_w != it.source_w or it.inner_h != it.source_h),
                            "spriteSourceSize": {"x": it.trim_x, "y": it.trim_y, "w": it.inner_w, "h": it.inner_h},
                            "sourceSize": {"w": it.source_w, "h": it.source_h},
                        }
                        for it in items
                    ],
                }
                for img_path, sz, items in pages
            ]
        }

    if fmt == "godot":
        return {
            "format": "godot_atlas",
            "pages": [
                {
                    "image": img_path.name,
                    "size": [sz[0], sz[1]],
                    "textures": {
                        it.name: {
                            "region": [it.slot_x + extrude, it.slot_y + extrude, it.inner_w, it.inner_h],
                            "margin": [it.trim_x, it.trim_y, it.source_w - it.inner_w, it.source_h - it.inner_h],
                        }
                        for it in items
                    },
                }
                for img_path, sz, items in pages
            ],
        }

    if fmt == "flame":
        return {
            "format": "flame_atlas",
            "pages": [
                {
                    "image": img_path.name,
                    "size": [sz[0], sz[1]],
                    "sprites": {
                        it.name: {
                            "x": it.slot_x + extrude,
                            "y": it.slot_y + extrude,
                            "w": it.inner_w,
                            "h": it.inner_h,
                            "srcSize": [it.source_w, it.source_h],
                            "offset": [it.trim_x, it.trim_y],
                        }
                        for it in items
                    },
                }
                for img_path, sz, items in pages
            ],
        }

    # Default canonical json
    frames: dict[str, Any] = {}
    for page_idx, (img_path, _, items) in enumerate(pages):
        for it in items:
            frames[it.name] = {
                "page": page_idx,
                "image": img_path.name,
                "frame": {"x": it.slot_x + extrude, "y": it.slot_y + extrude, "w": it.inner_w, "h": it.inner_h},
                "sourceSize": {"w": it.source_w, "h": it.source_h},
                "spriteSourceSize": {"x": it.trim_x, "y": it.trim_y, "w": it.inner_w, "h": it.inner_h},
                "extrude": extrude,
            }
    return {
        "pages": [{"image": p.name, "size": [sz[0], sz[1]]} for p, sz, _ in pages],
        "frames": frames,
    }


def pack_sprite_atlas_impl(
    input_dir: str,
    output_image_path: str,
    output_metadata_path: str | None = None,
    padding: int = 2,
    extrude: int = 1,
    power_of_two: bool = True,
    max_size: int = 2048,
    trim_transparent: bool = False,
    atlas_format: str = "json",
    allow_multi_page: bool = False,
) -> dict[str, Any]:
    in_d = Path(translate_path(input_dir))
    out_img_p = Path(translate_path(output_image_path))
    if not in_d.is_dir():
        raise HarmonizerError(FILE_NOT_FOUND, f"Input directory not found: {input_dir}")

    pad = max(0, int(padding))
    ext = max(0, int(extrude))
    msize = max(32, int(max_size))

    items: list[tuple[str, Image.Image, int, int, int, int]] = []
    for f in sorted(in_d.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS or f.name.startswith("."):
            continue
        with Image.open(f) as im:
            rgba = im.convert("RGBA")
        sw, sh = rgba.size
        tx, ty = 0, 0
        if trim_transparent and rgba.getbbox() is not None:
            bb = rgba.getbbox()
            assert bb is not None
            tx, ty = bb[0], bb[1]
            rgba = rgba.crop(bb)
        items.append((f.relative_to(in_d).with_suffix("").as_posix(), rgba, sw, sh, tx, ty))

    if not items:
        raise HarmonizerError(FILE_NOT_FOUND, f"No images found in {input_dir} to pack.")

    # Sort tallest/largest first for tightest MaxRects packing
    items.sort(key=lambda it: (max(it[1].width, it[1].height), it[1].width * it[1].height), reverse=True)

    # Check single sprite doesn't exceed max_size
    for name, img, _, _, _, _ in items:
        need_w = img.width + 2 * ext + pad
        need_h = img.height + 2 * ext + pad
        if need_w > msize or need_h > msize:
            min_req = _next_pot(max(need_w, need_h)) if power_of_two else max(need_w, need_h)
            raise HarmonizerError(
                ATLAS_OVERFLOW,
                f"Sprite '{name}' ({need_w}x{need_h} with extrude/padding) exceeds max_size {msize}.",
                details={"max_size": msize, "min_required_size": min_req, "unpacked_count": len(items)},
            )

    def _fit_smallest_bin(pool_items: list[tuple[str, Image.Image, int, int, int, int]]) -> tuple[int, int, list[_PackedItem]]:
        # Try candidate sizes upward until everything fits
        candidates = [32, 64, 128, 256, 512, 1024, 2048, 4096]
        sizes = [s for s in candidates if s <= msize]
        if msize not in sizes:
            sizes.append(msize)
        for s in sizes:
            packed, rem = _try_pack_single_bin(pool_items, s, s, pad, ext)
            if not rem:
                if not power_of_two:
                    used_w = max((p.slot_x + p.inner_w + 2 * ext + pad for p in packed), default=1)
                    used_h = max((p.slot_y + p.inner_h + 2 * ext + pad for p in packed), default=1)
                    return used_w, used_h, packed
                return s, s, packed
        return msize, msize, []

    pages: list[tuple[Path, tuple[int, int], list[_PackedItem]]] = []
    if not allow_multi_page:
        bw, bh, packed = _fit_smallest_bin(items)
        if not packed:
            # Find minimum required size above msize for actionable error details
            probe_s = _next_pot(msize + 1)
            min_req = probe_s
            while probe_s <= 16384:
                _, rem = _try_pack_single_bin(items, probe_s, probe_s, pad, ext)
                if not rem:
                    min_req = probe_s
                    break
                probe_s *= 2
            _, rem_at_max = _try_pack_single_bin(items, msize, msize, pad, ext)
            raise HarmonizerError(
                ATLAS_OVERFLOW,
                f"Sprites exceed single atlas max_size={msize}x{msize}; min required is {min_req}x{min_req} (or set allow_multi_page=True).",
                details={"max_size": msize, "min_required_size": min_req, "unpacked_count": len(rem_at_max)},
            )
        pages.append((out_img_p, (bw, bh), packed))
    else:
        remaining = list(items)
        page_idx = 0
        while remaining:
            packed, rem = _try_pack_single_bin(remaining, msize, msize, pad, ext)
            if not packed:
                raise HarmonizerError(ATLAS_OVERFLOW, "Failed to pack sprite into empty atlas bin.")
            if not rem and page_idx == 0:
                bw, bh, packed = _fit_smallest_bin(remaining)
                page_path = out_img_p
            elif not rem:
                bw, bh, packed = _fit_smallest_bin(remaining)
                page_path = out_img_p.with_name(f"{out_img_p.stem}_{page_idx}{out_img_p.suffix}")
            else:
                bw, bh = msize, msize
                page_path = out_img_p.with_name(f"{out_img_p.stem}_{page_idx}{out_img_p.suffix}")
            pages.append((page_path, (bw, bh), packed))
            remaining = rem
            page_idx += 1

    output_images: list[str] = []
    for page_path, (bw, bh), packed_list in pages:
        atlas_img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        for it in packed_list:
            _paste_with_extrude(atlas_img, it.img, it.slot_x, it.slot_y, ext)
        atomic_save_image(page_path, atlas_img, fmt="PNG")
        output_images.append(str(page_path))

    meta_p = Path(translate_path(output_metadata_path)) if output_metadata_path else out_img_p.with_suffix(".json")
    meta_payload = _format_atlas_metadata(pages, ext, atlas_format)
    atomic_write_json(meta_p, meta_payload)

    return {
        "output_image_path": output_images[0],
        "output_image_paths": output_images,
        "output_metadata_path": str(meta_p),
        "page_count": len(pages),
        "sprite_count": len(items),
        "extrude": ext,
        "padding": pad,
        "atlas_format": atlas_format,
    }
