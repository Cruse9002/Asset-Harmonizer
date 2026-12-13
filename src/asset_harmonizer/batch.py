from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from asset_harmonizer import __version__
from asset_harmonizer.audio import harmonize_audio_impl
from asset_harmonizer.errors import FILE_NOT_FOUND, HarmonizerError
from asset_harmonizer.io_utils import atomic_write_json
from asset_harmonizer.manifest import (
    _glob_matches,
    load_manifest,
    resolve_effective_audio,
    resolve_effective_visual,
)
from asset_harmonizer.paths import translate_path
from asset_harmonizer.sprite import harmonize_sprite_impl

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga"}
AUDIO_EXTS = {".wav", ".ogg", ".flac", ".mp3", ".opus"}

ProgressCallback = Callable[[int, int, str], None]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_cache(cache_path: Path) -> dict[str, str]:
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _matches_globs(rel_posix: str, include_globs: list[str] | None, exclude_globs: list[str] | None) -> bool:
    if include_globs:
        if not any(_glob_matches(rel_posix, g) for g in include_globs):
            return False
    if exclude_globs:
        if any(_glob_matches(rel_posix, g) for g in exclude_globs):
            return False
    return True


def _compute_sprite_key(src: Path, pal_path: Path, eff_cfg: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(__version__.encode("utf-8"))
    h.update(_sha256_file(src).encode("utf-8"))
    h.update(_sha256_file(pal_path).encode("utf-8"))
    h.update(json.dumps(eff_cfg, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def _compute_audio_key(src: Path, eff_cfg: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(__version__.encode("utf-8"))
    h.update(_sha256_file(src).encode("utf-8"))
    h.update(json.dumps(eff_cfg, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def batch_harmonize_sprites_impl(
    input_dir: str,
    output_dir: str,
    manifest_path: str,
    max_workers: int | None = None,
    skip_unchanged: bool = True,
    continue_on_error: bool = True,
    include_globs: list[str] | None = None,
    exclude_globs: list[str] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    in_d = Path(translate_path(input_dir))
    out_d = Path(translate_path(output_dir))
    if not in_d.is_dir():
        raise HarmonizerError(FILE_NOT_FOUND, f"Input directory not found: {input_dir}")
    out_d.mkdir(parents=True, exist_ok=True)

    manifest, base_dir = load_manifest(manifest_path)
    cache_path = out_d / ".harmonizer_cache.json"
    cache = _load_cache(cache_path) if skip_unchanged else {}

    jobs: list[tuple[Path, Path, str, dict[str, Any], str]] = []
    skipped: list[dict[str, Any]] = []
    new_cache = dict(cache)

    for src in sorted(in_d.rglob("*")):
        if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
            continue
        rel_posix = src.relative_to(in_d).as_posix()
        if not _matches_globs(rel_posix, include_globs, exclude_globs):
            continue
        dst = out_d / src.relative_to(in_d).with_suffix(".png")
        vis = resolve_effective_visual(manifest, base_dir, rel_path=rel_posix)
        pal_path = Path(vis["_resolved_palette_path"])
        key = _compute_sprite_key(src, pal_path, vis)
        cache_id = f"sprite:{rel_posix}"
        if skip_unchanged and dst.is_file() and cache.get(cache_id) == key:
            skipped.append({"output_path": str(dst), "source": rel_posix, "skipped": True})
            continue
        jobs.append((src, dst, rel_posix, vis, key))

    total = len(jobs) + len(skipped)
    if progress_cb and skipped:
        progress_cb(len(skipped), total, f"Skipped {len(skipped)} cached sprites")

    workers = max(1, int(max_workers)) if max_workers is not None else min(4, max(1, os.cpu_count() or 2))
    processed: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    completed = len(skipped)

    def _run_one(job: tuple[Path, Path, str, dict[str, Any], str]) -> tuple[str, str, dict[str, Any]]:
        src, dst, rel_posix, vis, key = job
        res = harmonize_sprite_impl(
            input_path=str(src),
            output_path=str(dst),
            palette_path=vis["_resolved_palette_path"],
            mode=vis.get("mode", "pixel"),
            target_size=vis.get("target_size", 64),
            outline_hex=vis.get("outline_hex", "#141013"),
            outline_px=int(vis.get("outline_px", 1)),
            anchor=vis.get("anchor", "bottom-center"),
            bg_removal=vis.get("bg_removal", "auto"),
            bg_tolerance=int(vis.get("bg_tolerance", 18)),
            decontaminate=bool(vis.get("decontaminate", True)),
            post_process_mask=bool(vis.get("post_process_mask", True)),
            dither=vis.get("dither", "none"),
            dither_strength=float(vis.get("dither_strength", 0.08)),
            lightness_weight=float(vis.get("lightness_weight", 1.2)),
            outline_style=vis.get("outline_style", "outer"),
            outline_connectivity=int(vis.get("outline_connectivity", 4)),
            pixeloe_mode=vis.get("pixeloe_mode", "contrast"),
            pixel_size=vis.get("pixel_size"),
            thickness=vis.get("thickness"),
            sharpen_mode=vis.get("sharpen_mode"),
            despeckle=bool(vis.get("despeckle", False)),
            padding_px=int(vis.get("padding_px", 0)),
        )
        return rel_posix, key, res

    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, j): j for j in jobs}
            for fut in as_completed(futs):
                _, _, rel_posix, _, _ = futs[fut]
                try:
                    r_rel, key, res = fut.result()
                    processed.append(res)
                    new_cache[f"sprite:{r_rel}"] = key
                except Exception as exc:
                    if not continue_on_error:
                        raise
                    err_code = exc.code if isinstance(exc, HarmonizerError) else "PROCESSING_FAILED"
                    errors.append({"file": rel_posix, "error_code": err_code, "message": str(exc)})
                finally:
                    completed += 1
                    if progress_cb:
                        progress_cb(completed, total, f"Processed {rel_posix}")

    atomic_write_json(cache_path, new_cache)
    processed.sort(key=lambda r: r.get("output_path", ""))
    return {
        "processed_count": len(processed),
        "skipped_count": len(skipped),
        "failed_count": len(errors),
        "files": processed + skipped,
        "errors": errors,
    }


def batch_harmonize_audio_impl(
    input_dir: str,
    output_dir: str,
    manifest_path: str,
    max_workers: int | None = None,
    skip_unchanged: bool = True,
    continue_on_error: bool = True,
    include_globs: list[str] | None = None,
    exclude_globs: list[str] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    in_d = Path(translate_path(input_dir))
    out_d = Path(translate_path(output_dir))
    if not in_d.is_dir():
        raise HarmonizerError(FILE_NOT_FOUND, f"Input directory not found: {input_dir}")
    out_d.mkdir(parents=True, exist_ok=True)

    manifest, _ = load_manifest(manifest_path)
    cache_path = out_d / ".harmonizer_cache.json"
    cache = _load_cache(cache_path) if skip_unchanged else {}

    jobs: list[tuple[Path, Path, str, dict[str, Any], str]] = []
    skipped: list[dict[str, Any]] = []
    new_cache = dict(cache)

    for src in sorted(in_d.rglob("*")):
        if not src.is_file() or src.suffix.lower() not in AUDIO_EXTS:
            continue
        rel_posix = src.relative_to(in_d).as_posix()
        if not _matches_globs(rel_posix, include_globs, exclude_globs):
            continue
        aud = resolve_effective_audio(manifest, rel_path=rel_posix)
        ext = str(aud.get("format", "wav")).lstrip(".")
        dst = out_d / src.relative_to(in_d).with_suffix(f".{ext}")
        key = _compute_audio_key(src, aud)
        cache_id = f"audio:{rel_posix}"
        if skip_unchanged and dst.is_file() and cache.get(cache_id) == key:
            skipped.append({"output_path": str(dst), "source": rel_posix, "skipped": True})
            continue
        jobs.append((src, dst, rel_posix, aud, key))

    total = len(jobs) + len(skipped)
    if progress_cb and skipped:
        progress_cb(len(skipped), total, f"Skipped {len(skipped)} cached audio files")

    workers = max(1, int(max_workers)) if max_workers is not None else min(4, max(1, os.cpu_count() or 2))
    processed: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    completed = len(skipped)

    def _run_one(job: tuple[Path, Path, str, dict[str, Any], str]) -> tuple[str, str, dict[str, Any]]:
        src, dst, rel_posix, aud, key = job
        res = harmonize_audio_impl(
            input_path=str(src),
            output_path=str(dst),
            target_lufs=float(aud.get("target_lufs", -16.0)),
            sample_rate=int(aud.get("sample_rate", 44100)),
            dsp_preset=aud.get("dsp_preset", "clean_game"),
            vst3_paths=aud.get("vst3_paths"),
            dsp_chain=aud.get("dsp_chain"),
            channels=aud.get("channels", "preserve"),
            remove_dc=bool(aud.get("remove_dc", True)),
            trim_silence=bool(aud.get("trim_silence", False)),
            silence_threshold_db=float(aud.get("silence_threshold_db", -50.0)),
            fade_ms=float(aud.get("fade_ms", 3.0)),
            loopable=bool(aud.get("loopable", False)),
            loop_crossfade_ms=float(aud.get("loop_crossfade_ms", 80.0)),
            bit_depth=int(aud.get("bit_depth", 16)),
        )
        return rel_posix, key, res

    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, j): j for j in jobs}
            for fut in as_completed(futs):
                _, _, rel_posix, _, _ = futs[fut]
                try:
                    r_rel, key, res = fut.result()
                    processed.append(res)
                    new_cache[f"audio:{r_rel}"] = key
                except Exception as exc:
                    if not continue_on_error:
                        raise
                    err_code = exc.code if isinstance(exc, HarmonizerError) else "PROCESSING_FAILED"
                    errors.append({"file": rel_posix, "error_code": err_code, "message": str(exc)})
                finally:
                    completed += 1
                    if progress_cb:
                        progress_cb(completed, total, f"Processed {rel_posix}")

    atomic_write_json(cache_path, new_cache)
    processed.sort(key=lambda r: r.get("output_path", ""))
    return {
        "processed_count": len(processed),
        "skipped_count": len(skipped),
        "failed_count": len(errors),
        "files": processed + skipped,
        "errors": errors,
    }
