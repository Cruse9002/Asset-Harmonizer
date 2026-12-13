from __future__ import annotations

import os
from pathlib import Path

import pytest

from asset_harmonizer.errors import INVALID_MANIFEST, UNMOUNTED_PATH, HarmonizerError
from asset_harmonizer.io_utils import atomic_temp_path, atomic_write_json, atomic_write_text
from asset_harmonizer.manifest import load_manifest, resolve_effective_audio, resolve_effective_visual
from asset_harmonizer.paths import translate_path


def test_translate_path_multi_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOST_WORKSPACE_ROOT", "C:/Users/elect/.gemini/antigravity/scratch")
    monkeypatch.setenv("CONTAINER_WORKSPACE_ROOT", "/workspace")
    monkeypatch.setenv("WORKSPACE_ROOTS", "C:/Users/elect/Documents/Game Development=/projects")

    assert translate_path(r"C:\Users\elect\.gemini\antigravity\scratch\foo\bar.png") == "/workspace/foo/bar.png"
    assert translate_path(r"C:\Users\elect\Documents\Game Development\Mega Miner\assets\hero.png") == "/projects/Mega Miner/assets/hero.png"
    assert translate_path("/projects/Mega Miner/a.png") == "/projects/Mega Miner/a.png"
    assert translate_path("#ff00aa") == "#ff00aa"


def test_translate_path_rejects_unmounted_windows_drive(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.name == "nt":
        pytest.skip("Unmounted Windows path rejection runs inside Linux container")
    monkeypatch.setenv("HOST_WORKSPACE_ROOT", "C:/Users/elect/.gemini/antigravity/scratch")
    monkeypatch.setenv("WORKSPACE_ROOTS", "")
    with pytest.raises(HarmonizerError) as exc_info:
        translate_path(r"D:\Random\Folder\sprite.png")
    assert exc_info.value.code == UNMOUNTED_PATH
    assert "mounted_roots" in exc_info.value.details


def test_atomic_temp_path_preserves_extension(tmp_path: Path) -> None:
    target = tmp_path / "hit.opus"
    seen_suffix = ""
    with atomic_temp_path(target) as tmp:
        seen_suffix = tmp.suffix
        assert tmp.name.startswith(".hit.")
        assert ".tmp." in tmp.name
        tmp.write_bytes(b"opus-bytes")
    assert seen_suffix == ".opus"
    assert target.read_bytes() == b"opus-bytes"

    # Error leaves original intact and cleans temp file
    atomic_write_text(target, "original")
    with pytest.raises(RuntimeError):
        with atomic_temp_path(target) as tmp:
            tmp.write_text("partial", encoding="utf-8")
            raise RuntimeError("boom")
    assert target.read_text(encoding="utf-8") == "original"
    assert not list(tmp_path.glob("*.tmp*"))


def test_manifest_v2_overrides_and_validation(tmp_path: Path) -> None:
    pal = tmp_path / "pal.png"
    pal.write_bytes(b"placeholder")
    mpath = tmp_path / "style_manifest.json"
    atomic_write_json(
        mpath,
        {
            "visual": {"palette_path": "pal.png", "outline_px": 1, "mode": "pixel"},
            "audio": {"target_lufs": -16.0, "channels": "preserve"},
            "overrides": [
                {"glob": "tiles/**", "visual": {"outline_px": 0}, "audio": {"loopable": True}},
                {"glob": "sfx/3d/**", "audio": {"channels": "mono", "target_lufs": -14.0}},
            ],
        },
    )
    manifest, base_dir = load_manifest(str(mpath))
    tile_vis = resolve_effective_visual(manifest, base_dir, rel_path="tiles/grass.png")
    hero_vis = resolve_effective_visual(manifest, base_dir, rel_path="chars/hero.png")
    sfx_aud = resolve_effective_audio(manifest, rel_path="sfx/3d/hit.wav")
    assert tile_vis["outline_px"] == 0
    assert hero_vis["outline_px"] == 1
    assert sfx_aud["channels"] == "mono"
    assert sfx_aud["target_lufs"] == -14.0

    bad = tmp_path / "bad.json"
    bad.write_text("{not-json", encoding="utf-8")
    with pytest.raises(HarmonizerError) as exc_info:
        load_manifest(str(bad))
    assert exc_info.value.code == INVALID_MANIFEST
