from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from asset_harmonizer.errors import ATLAS_OVERFLOW, HarmonizerError
from asset_harmonizer.expansion.atlas import pack_sprite_atlas_impl
from asset_harmonizer.expansion.normal_map import generate_normal_map_impl
from asset_harmonizer.expansion.preview import create_preview_sheet_impl
from asset_harmonizer.expansion.spritesheet import harmonize_spritesheet_impl
from asset_harmonizer.palette import create_master_palette_impl


def test_harmonize_spritesheet_uniform_bbox_and_antiflicker_warning(tmp_path: Path) -> None:
    pal = tmp_path / "pal.png"
    create_master_palette_impl(preset="pico8", output_path=str(pal))

    # Build 2x1 sheet: frame 0 narrow (12x32), frame 1 wide (48x32)
    sheet = Image.new("RGBA", (128, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(sheet)
    d.rectangle([26, 16, 38, 48], fill=(41, 173, 255, 255))
    d.rectangle([64 + 8, 16, 64 + 56, 48], fill=(41, 173, 255, 255))
    src = tmp_path / "sheet.png"
    sheet.save(src, format="PNG")

    out = tmp_path / "sheet_out.png"
    res = harmonize_spritesheet_impl(
        input_path=str(src),
        output_path=str(out),
        palette_path=str(pal),
        cols=2,
        rows=1,
        target_frame_size=32,
        align_mode="shared_bbox",
        dither="floyd_steinberg",
        atlas_format="godot",
        bg_removal="none",
    )
    assert out.is_file()
    assert Path(res["metadata_path"]).is_file()
    assert "warnings" in res and "pixel crawl" in res["warnings"][0]

    # Check both frames have identical vertical height (uniform union-bbox scaling, no pose shrink!)
    with Image.open(out) as im:
        f0 = im.crop((0, 0, 32, 32)).getbbox()
        f1 = im.crop((32, 0, 64, 32)).getbbox()
        assert f0 is not None and f1 is not None
        assert (f0[3] - f0[1]) == (f1[3] - f1[1])


def test_pack_sprite_atlas_extrude_rects_and_overflow(tmp_path: Path) -> None:
    sdir = tmp_path / "sprites"
    sdir.mkdir()
    for name, col in [("red", (255, 0, 77, 255)), ("blue", (41, 173, 255, 255))]:
        im = Image.new("RGBA", (16, 16), col)
        im.save(sdir / f"{name}.png", format="PNG")

    atlas_img = tmp_path / "atlas.png"
    atlas_meta = tmp_path / "atlas.json"
    res = pack_sprite_atlas_impl(
        input_dir=str(sdir),
        output_image_path=str(atlas_img),
        output_metadata_path=str(atlas_meta),
        padding=2,
        extrude=1,
        power_of_two=True,
        max_size=128,
    )
    assert atlas_img.is_file()
    meta = json.loads(atlas_meta.read_text(encoding="utf-8"))
    rf = meta["frames"]["red"]["frame"]
    assert rf["w"] == 16 and rf["h"] == 16
    with Image.open(atlas_img) as aim:
        # Check extruded 1px gutter immediately left/above inner rect matches sprite edge color
        assert aim.getpixel((rf["x"] - 1, rf["y"])) == (255, 0, 77, 255)
        assert aim.getpixel((rf["x"], rf["y"] - 1)) == (255, 0, 77, 255)

    # Overflow error on tiny max_size
    try:
        pack_sprite_atlas_impl(str(sdir), str(tmp_path / "tiny.png"), max_size=32, extrude=2, padding=2)
        # 2 * (16 + 4 + 2) = 44 > 32 -> fits 1 per row -> height 44 > 32 -> overflow!
        raise AssertionError("Expected ATLAS_OVERFLOW")
    except HarmonizerError as exc:
        assert exc.code == ATLAS_OVERFLOW
        assert exc.details["min_required_size"] >= 64

    # Multi-page split succeeds
    res_mp = pack_sprite_atlas_impl(
        str(sdir),
        str(tmp_path / "mp_atlas.png"),
        max_size=32,
        extrude=2,
        padding=2,
        allow_multi_page=True,
    )
    assert res_mp["page_count"] == 2


def test_normal_map_and_preview_sheet(tmp_path: Path) -> None:
    spr = tmp_path / "box.png"
    im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, 27, 27], fill=(180, 180, 180, 255))
    im.save(spr, format="PNG")

    nmap = tmp_path / "box_n.png"
    res_n = generate_normal_map_impl(str(spr), str(nmap), strength=2.0, blur_sigma=1.0)
    assert nmap.is_file()
    with Image.open(nmap) as nim:
        arr = np.asarray(nim, dtype=np.uint8)
        # Transparent corners stay neutral (128, 128, 255, 0)
        assert tuple(arr[0, 0]) == (128, 128, 255, 0)
        # Interior center is nearly flat up-vector (z ~ 255)
        assert arr[16, 16, 2] >= 245

    prev = tmp_path / "preview.png"
    res_p = create_preview_sheet_impl(str(prev), image_paths=[str(spr), str(nmap)], columns=2, tile_scale=2)
    assert prev.is_file()
    assert res_p["tile_count"] == 2
