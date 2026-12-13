from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

import harmonizer_mcp
from harmonizer_core import (
    audit_asset_compliance_impl,
    create_master_palette_impl,
    detect_runtime_devices,
    harmonize_audio_impl,
    harmonize_sprite_impl,
)


def _make_synthetic_sprite(path: Path, size: int = 128) -> None:
    img = Image.new("RGBA", (size, size), (240, 240, 245, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([24, 20, size - 24, size - 36], fill=(64, 156, 224, 255))
    draw.rectangle([42, 60, size - 42, size - 16], fill=(224, 176, 64, 255))
    draw.rectangle([50, 36, 60, 48], fill=(32, 32, 48, 255))
    draw.rectangle([size - 60, 36, size - 50, 48], fill=(32, 32, 48, 255))
    img.save(path, format="PNG")


def _make_synthetic_wav(path: Path, sr: int = 48000, seconds: float = 2.0) -> None:
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False)
    freq = np.linspace(330.0, 660.0, len(t))
    wave = 0.045 * np.sin(2.0 * np.pi * freq * t)
    stereo = np.stack([wave, 0.9 * wave], axis=1).astype(np.float32)
    sf.write(str(path), stereo, sr, subtype="PCM_16")


async def _check_mcp_tools() -> list[str]:
    tools = await harmonizer_mcp.mcp.list_tools()
    if isinstance(tools, dict):
        return sorted(tools.keys())
    return sorted(getattr(t, "name", str(t)) for t in tools)


def main() -> None:
    devices = detect_runtime_devices()
    print("Runtime devices:", json.dumps(devices))

    expected_tools = {
        "create_master_palette",
        "harmonize_sprite",
        "batch_harmonize_sprites",
        "harmonize_audio",
        "batch_harmonize_audio",
        "audit_asset_compliance",
    }
    registered = set(asyncio.run(_check_mcp_tools()))
    missing = expected_tools - registered
    assert not missing, f"Missing MCP tools: {missing}"
    print("Registered MCP tools:", sorted(registered))

    with tempfile.TemporaryDirectory(prefix="harmonizer_smoke_") as tmp:
        root = Path(tmp)
        raw_dir = root / "raw"
        out_dir = root / "assets"
        sprites_out = out_dir / "sprites"
        audio_out = out_dir / "audio"
        raw_dir.mkdir(parents=True)
        sprites_out.mkdir(parents=True)
        audio_out.mkdir(parents=True)

        ref_png = raw_dir / "ref_sprite.png"
        test_png = raw_dir / "test_sprite.png"
        test_wav = raw_dir / "test_sfx.wav"
        _make_synthetic_sprite(ref_png, 128)
        _make_synthetic_sprite(test_png, 128)
        _make_synthetic_wav(test_wav, 48000, 2.0)

        palette_png = out_dir / "master_palette.png"
        pal_res = create_master_palette_impl(
            reference_images=[str(ref_png), "#409ce0", "#e0b040", "#202030"],
            num_colors=12,
            output_path=str(palette_png),
        )
        print("Palette result:", json.dumps(pal_res))
        assert palette_png.is_file()

        spr_out = sprites_out / "hero.png"
        spr_res = harmonize_sprite_impl(
            input_path=str(test_png),
            output_path=str(spr_out),
            palette_path=str(palette_png),
            mode="pixel",
            target_size=32,
            outline_hex="#141013",
            outline_px=1,
            anchor="bottom-center",
        )
        print("Sprite result:", json.dumps(spr_res))
        with Image.open(spr_out) as im:
            assert im.size == (32, 32), f"Expected 32x32, got {im.size}"

        aud_out = audio_out / "sfx_click.wav"
        aud_res = harmonize_audio_impl(
            input_path=str(test_wav),
            output_path=str(aud_out),
            target_lufs=-16.0,
            sample_rate=44100,
            dsp_preset="retro_16bit",
        )
        print("Audio result:", json.dumps(aud_res))
        assert aud_res["sample_rate"] == 44100

        manifest_path = out_dir / "style_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "visual": {
                        "palette_path": "master_palette.png",
                        "mode": "pixel",
                        "target_size": 32,
                        "grid_size": 32,
                        "outline_hex": "#141013",
                        "outline_px": 1,
                        "anchor": "bottom-center",
                    },
                    "audio": {
                        "target_lufs": -16.0,
                        "lufs_tolerance": 2.0,
                        "sample_rate": 44100,
                        "dsp_preset": "retro_16bit",
                        "format": "wav",
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        audit_res = audit_asset_compliance_impl(str(out_dir), str(manifest_path))
        print("Audit result:", json.dumps(audit_res, indent=2))
        assert audit_res["passed"] is True, f"Audit failed: {audit_res['failures']}"
        assert audit_res["image_count"] == 1
        assert audit_res["audio_count"] == 1
        print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
