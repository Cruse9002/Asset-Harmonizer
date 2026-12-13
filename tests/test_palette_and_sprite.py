from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from asset_harmonizer.color import quantize_to_palette_oklab, resize_rgba_linear_premult, rgb_to_oklab
from asset_harmonizer.errors import EMPTY_ALPHA_MASK, HarmonizerError
from asset_harmonizer.palette import create_master_palette_impl
from asset_harmonizer.sprite import harmonize_sprite_impl


def _make_sprite(path: Path, bg=(255, 0, 255, 255)) -> None:
    img = Image.new("RGBA", (64, 64), bg)
    draw = ImageDraw.Draw(img)
    draw.ellipse([14, 12, 50, 48], fill=(64, 156, 224, 255))
    draw.rectangle([24, 34, 40, 56], fill=(224, 176, 64, 255))
    img.save(path, format="PNG")


def test_palette_oklab_presets_and_exports(tmp_path: Path) -> None:
    out_pal = tmp_path / "master.png"
    res = create_master_palette_impl(
        preset="pico8",
        num_colors=16,
        output_path=str(out_pal),
        sort_by="luminance",
        export_formats=["gpl", "hex", "preview"],
    )
    assert out_pal.is_file()
    assert res["num_colors"] == 16
    assert Path(res["exported_files"]["gpl"]).is_file()
    assert Path(res["exported_files"]["hex"]).is_file()
    assert Path(res["exported_files"]["preview"]).is_file()

    # Luminance sort monotonically non-decreasing in Oklab L
    with Image.open(out_pal) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).reshape(-1, 3)
    L = rgb_to_oklab(rgb)[:, 0]
    assert np.all(np.diff(L) >= -1e-4)


def test_linear_premultiplied_resize_prevents_dark_halos() -> None:
    # White circle on transparent black background (0, 0, 0, 0)
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([8, 8, 56, 56], fill=(255, 255, 255, 255))
    down = resize_rgba_linear_premult(img, 16, 16)
    arr = np.asarray(down, dtype=np.uint8)
    semi = arr[(arr[:, :, 3] > 20) & (arr[:, :, 3] < 240)]
    if len(semi) > 0:
        # Unpremultiplied linear RGB at semi-transparent edge should stay white (~255), never darkened to gray
        assert np.min(semi[:, :3]) >= 235


def test_floyd_steinberg_alpha_mask_no_bleed() -> None:
    pal_rgb = np.array([[20, 16, 19], [255, 241, 232], [64, 156, 224]], dtype=np.uint8)
    pal_lab = rgb_to_oklab(pal_rgb)
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    arr[4:12, 4:12] = (140, 180, 220, 255)
    out = quantize_to_palette_oklab(arr, pal_rgb, pal_lab, dither="floyd_steinberg")
    # Transparent pixels remain pure transparent black (0,0,0,0)
    assert np.all(out[out[:, :, 3] == 0] == 0)


def test_harmonize_sprite_floodfill_dither_sel_out_and_empty_error(tmp_path: Path) -> None:
    pal = tmp_path / "pal.png"
    create_master_palette_impl(preset="sweetie16", output_path=str(pal))

    raw = tmp_path / "raw.png"
    _make_sprite(raw, bg=(245, 245, 245, 255))

    out_bayer = tmp_path / "hero_bayer.png"
    res_b = harmonize_sprite_impl(
        input_path=str(raw),
        output_path=str(out_bayer),
        palette_path=str(pal),
        mode="pixel",
        target_size=32,
        bg_removal="floodfill",
        dither="bayer4",
        outline_style="sel_out",
        outline_connectivity=4,
        despeckle=True,
    )
    assert out_bayer.is_file()
    assert res_b["size"] == [32, 32]
    assert res_b["outline_style"] == "sel_out"

    # Empty image raises structured EMPTY_ALPHA_MASK
    empty = tmp_path / "empty.png"
    Image.new("RGBA", (32, 32), (0, 0, 0, 0)).save(empty, format="PNG")
    try:
        harmonize_sprite_impl(str(empty), str(tmp_path / "e_out.png"), str(pal), bg_removal="none")
        raise AssertionError("Expected EMPTY_ALPHA_MASK")
    except HarmonizerError as exc:
        assert exc.code == EMPTY_ALPHA_MASK
