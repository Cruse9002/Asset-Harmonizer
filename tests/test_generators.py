from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

from asset_harmonizer.generators.foley import generate_foley_sfx_impl
from asset_harmonizer.generators.procedural import generate_procedural_sprite_impl
from asset_harmonizer.generators.retro_sfx import generate_retro_sfx_impl
from asset_harmonizer.generators.svg import render_svg_sprite_impl
from asset_harmonizer.palette import create_master_palette_impl


def _setup_manifest(root: Path) -> Path:
    pal = root / "pal.png"
    create_master_palette_impl(preset="pico8", output_path=str(pal))
    mp = root / "style_manifest.json"
    mp.write_text(
        json.dumps(
            {
                "visual": {
                    "palette_path": str(pal),
                    "mode": "pixel",
                    "target_size": [32, 32],
                    "outline_hex": "#000000",
                    "outline_px": 1,
                    "anchor": "center",
                },
                "audio": {
                    "target_lufs": -16.0,
                    "sample_rate": 44100,
                    "dsp_preset": "clean_game",
                },
            }
        ),
        encoding="utf-8",
    )
    return mp


def test_svg_tokens_and_preserve_viewbox(tmp_path: Path) -> None:
    mp = _setup_manifest(tmp_path)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<circle cx="32" cy="32" r="12" fill="{{palette[8]}}" stroke="{{outline}}" stroke-width="2"/>'
        "</svg>"
    )
    out = tmp_path / "gem.png"
    res = render_svg_sprite_impl(svg, str(out), width=64, height=64, auto_harmonize=True, manifest_path=str(mp))
    assert out.is_file()
    assert res["generator"] in {"resvg", "cairosvg"}
    with Image.open(out) as im:
        assert im.size == (32, 32)
        # Because preserve_viewbox=True kept padding around r=12 circle, outer corners remain transparent
        assert im.getpixel((0, 0))[3] == 0


def test_procedural_generators_and_multiframe_list_target(tmp_path: Path) -> None:
    mp = _setup_manifest(tmp_path)

    # Multi-frame particle_burst with [32, 32] target_size in manifest (was previously a bug)
    boom = tmp_path / "boom.png"
    res_boom = generate_procedural_sprite_impl(
        "particle_burst",
        {"width": 64, "height": 64, "frames": 4, "style": "slash", "emit_metadata": True},
        output_path=str(boom),
        auto_harmonize=True,
        manifest_path=str(mp),
    )
    assert boom.is_file()
    assert res_boom["size"] == [128, 32]
    assert Path(res_boom["metadata_path"]).is_file()

    # Autotile 4x4 worley sheet
    auto = tmp_path / "autotile.png"
    res_auto = generate_procedural_sprite_impl(
        "tileset_noise",
        {"width": 32, "height": 32, "pattern": "worley", "autotile": True},
        output_path=str(auto),
        auto_harmonize=False,
    )
    assert res_auto["size"] == [128, 128]
    assert len(res_auto["tile_map"]) == 16

    # Vectorized tree canopy foliage
    tree = tmp_path / "tree.png"
    generate_procedural_sprite_impl(
        "cellular_foliage",
        {"width": 32, "height": 32, "style": "tree_canopy"},
        output_path=str(tree),
        auto_harmonize=True,
        manifest_path=str(mp),
    )
    assert tree.is_file()

    # Multi-state UI button with 9-slice metadata
    btn = tmp_path / "btn.png"
    res_btn = generate_procedural_sprite_impl(
        "ui_frame",
        {"width": 32, "height": 32, "variant": "button", "corner_radius": 4, "states": ["normal", "hover", "pressed"]},
        output_path=str(btn),
        auto_harmonize=False,
    )
    assert res_btn["size"] == [96, 32]
    assert "nine_slice" in res_btn


def test_retro_and_physical_foley_sfx(tmp_path: Path) -> None:
    mp = _setup_manifest(tmp_path)

    arp = tmp_path / "arp.wav"
    res_r = generate_retro_sfx_impl(
        preset="arpeggio",
        seed=10,
        output_path=str(arp),
        auto_harmonize=True,
        manifest_path=str(mp),
        variations=2,
    )
    assert len(res_r["variation_paths"]) == 2
    for vp in res_r["variation_paths"]:
        assert Path(vp).is_file()

    step = tmp_path / "metal_step.wav"
    res_f = generate_foley_sfx_impl(
        foley_type="footstep",
        material="metal",
        duration=0.35,
        seed=7,
        output_path=str(step),
        auto_harmonize=True,
        manifest_path=str(mp),
        variations=2,
    )
    assert len(res_f["variation_paths"]) == 2
    assert step.is_file()

    rain = tmp_path / "rain_loop.wav"
    generate_foley_sfx_impl(
        foley_type="ambient",
        biome="rain",
        duration=1.2,
        loopable=True,
        output_path=str(rain),
        auto_harmonize=True,
        manifest_path=str(mp),
    )
    data, _ = sf.read(str(rain), dtype="float32", always_2d=True)
    # Loop seam discontinuity check between end sample and start sample
    seam_diff = float(np.max(np.abs(data[-1] - data[0])))
    assert seam_diff < 0.25
