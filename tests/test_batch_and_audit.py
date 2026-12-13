from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

from asset_harmonizer.audit import audit_asset_compliance_impl
from asset_harmonizer.batch import batch_harmonize_audio_impl, batch_harmonize_sprites_impl
from asset_harmonizer.palette import create_master_palette_impl
from asset_harmonizer.runtime import clear_rembg_cache, get_loaded_rembg_models


def _make_png(path: Path, col=(64, 156, 224, 255)) -> None:
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([12, 12, 52, 52], fill=col)
    img.save(path, format="PNG")


def _make_wav(path: Path) -> None:
    sr = 44100
    t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    w = 0.08 * np.sin(2.0 * np.pi * 440.0 * t)
    sf.write(str(path), np.stack([w, w], axis=1), sr, subtype="PCM_16")


def test_batch_parallel_incremental_cache_and_palette_invalidation(tmp_path: Path) -> None:
    raw_sprites = tmp_path / "raw_sprites"
    out_sprites = tmp_path / "out" / "sprites"
    raw_sprites.mkdir(parents=True)
    out_sprites.mkdir(parents=True)

    _make_png(raw_sprites / "hero.png")
    _make_png(raw_sprites / "tiles" / "grass.png" if False else raw_sprites / "gem.png", col=(224, 176, 64, 255))
    (raw_sprites / "corrupt.png").write_bytes(b"not-a-png")

    pal = tmp_path / "out" / "pal.png"
    create_master_palette_impl(preset="pico8", output_path=str(pal))
    mp = tmp_path / "out" / "style_manifest.json"
    mp.write_text(
        json.dumps(
            {
                "visual": {
                    "palette_path": "pal.png",
                    "mode": "pixel",
                    "target_size": 32,
                    "outline_hex": "#000000",
                    "outline_px": 1,
                },
                "audio": {
                    "target_lufs": -16.0,
                    "lufs_tolerance": 2.0,
                    "sample_rate": 44100,
                    "dsp_preset": "clean_game",
                    "format": "wav",
                },
            }
        ),
        encoding="utf-8",
    )

    res1 = batch_harmonize_sprites_impl(str(raw_sprites), str(out_sprites), str(mp), continue_on_error=True)
    assert res1["processed_count"] == 2
    assert res1["skipped_count"] == 0
    assert res1["failed_count"] == 1

    # Second run skips unchanged valid files
    res2 = batch_harmonize_sprites_impl(str(raw_sprites), str(out_sprites), str(mp), continue_on_error=True)
    assert res2["processed_count"] == 0
    assert res2["skipped_count"] == 2

    # Editing palette invalidates cache automatically!
    create_master_palette_impl(preset="sweetie16", output_path=str(pal))
    res3 = batch_harmonize_sprites_impl(str(raw_sprites), str(out_sprites), str(mp), continue_on_error=True)
    assert res3["processed_count"] == 2


def test_batch_audio_and_deep_audit_with_suggested_fix(tmp_path: Path) -> None:
    raw_aud = tmp_path / "raw_aud"
    out_dir = tmp_path / "assets"
    out_aud = out_dir / "audio"
    out_spr = out_dir / "sprites"
    raw_aud.mkdir(parents=True)
    out_aud.mkdir(parents=True)
    out_spr.mkdir(parents=True)

    _make_wav(raw_aud / "hit.wav")
    pal = out_dir / "pal.png"
    create_master_palette_impl(preset="pico8", output_path=str(pal))
    mp = out_dir / "style_manifest.json"
    mp.write_text(
        json.dumps(
            {
                "visual": {"palette_path": "pal.png", "mode": "pixel", "target_size": 32, "outline_hex": "#000000", "outline_px": 1},
                "audio": {"target_lufs": -16.0, "lufs_tolerance": 2.0, "sample_rate": 44100, "dsp_preset": "clean_game", "format": "wav"},
            }
        ),
        encoding="utf-8",
    )

    batch_harmonize_audio_impl(str(raw_aud), str(out_aud), str(mp))

    # Add an off-palette sprite to trigger structured audit failure + suggested_fix
    _make_png(out_spr / "bad.png", col=(12, 34, 56, 255))
    report_img = tmp_path / "audit_sheet.png"
    audit = audit_asset_compliance_impl(str(out_dir), str(mp), report_image_path=str(report_img))
    assert audit["passed"] is False
    assert audit["audio_count"] == 1
    assert audit["audio"][0]["passed"] is True
    assert audit["images"][0]["passed"] is False
    assert audit["images"][0]["suggested_fix"]["tool"] == "harmonize_sprite"
    assert report_img.is_file()


def test_rembg_lru_eviction(monkeypatch) -> None:
    import asset_harmonizer.runtime as rt

    clear_rembg_cache()
    monkeypatch.setenv("REMBG_CACHE_SIZE", "2")
    monkeypatch.setattr(rt, "new_session", lambda name, **kwargs: f"sess:{name}")

    rt.get_rembg_session("m1")
    rt.get_rembg_session("m2")
    assert get_loaded_rembg_models() == ["m1", "m2"]
    rt.get_rembg_session("m3")
    assert get_loaded_rembg_models() == ["m2", "m3"]
    clear_rembg_cache()
