from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from asset_harmonizer.audio import (
    load_audio_2d,
    measure_dc_offset,
    measure_leading_silence_ms,
    measure_lufs_in_memory,
    measure_true_peak_db,
    probe_audio_file,
)
from asset_harmonizer.batch import AUDIO_EXTS, IMAGE_EXTS, ProgressCallback
from asset_harmonizer.color import load_palette_cached, parse_hex, parse_target_size, rgb_to_u32, to_hex
from asset_harmonizer.errors import FILE_NOT_FOUND, HarmonizerError
from asset_harmonizer.io_utils import atomic_save_image
from asset_harmonizer.manifest import load_manifest, resolve_effective_audio, resolve_effective_visual
from asset_harmonizer.paths import translate_path


def _u32_to_hex(val: int) -> str:
    return to_hex(((val >> 16) & 0xFF, (val >> 8) & 0xFF, val & 0xFF))


def _audit_single_image(
    f: Path,
    rel_posix: str,
    manifest: dict[str, Any],
    base_dir: Path,
) -> dict[str, Any]:
    vis = resolve_effective_visual(manifest, base_dir, rel_path=rel_posix)
    pal_path = Path(vis["_resolved_palette_path"])
    _, _, allowed_u32 = load_palette_cached(pal_path)
    allowed_u32 = set(allowed_u32)
    outline_hex = vis.get("outline_hex")
    outline_px = int(vis.get("outline_px", 1))
    if outline_hex and outline_px > 0:
        r, g, b = parse_hex(str(outline_hex))
        allowed_u32.add((r << 16) | (g << 8) | b)

    mode = str(vis.get("mode", "pixel")).lower().strip()
    tw, th = parse_target_size(vis.get("target_size", 64))
    grid = vis.get("grid_size")
    gw, gh = parse_target_size(grid) if grid else (tw, th)

    with Image.open(f) as im:
        rgba = im.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.uint8)
        w, h = rgba.size

    alpha = arr[:, :, 3]
    opaque_mask = alpha > 0
    issues: list[str] = []

    if not np.any(opaque_mask):
        issues.append("image is completely transparent")
    if mode == "pixel" and np.any((alpha > 0) & (alpha < 255)):
        issues.append("semi-transparent alpha pixels present in pixel mode")
    if w % gw != 0 or h % gh != 0:
        issues.append(f"size {w}x{h} not aligned to grid {gw}x{gh}")

    unique_u32 = set(int(v) for v in np.unique(rgb_to_u32(arr[:, :, :3][opaque_mask])).tolist()) if np.any(opaque_mask) else set()
    off_pal = unique_u32 - allowed_u32
    if off_pal:
        sample = [_u32_to_hex(c) for c in sorted(off_pal)[:5]]
        issues.append(f"{len(off_pal)} off-palette colors (e.g. {sample})")

    max_colors = vis.get("max_colors")
    if max_colors is not None and len(unique_u32) > int(max_colors):
        issues.append(f"color count {len(unique_u32)} exceeds max_colors {int(max_colors)}")

    if bool(vis.get("check_edge_clipping", False)) and outline_px > 0 and np.any(opaque_mask):
        border_opaque = (
            np.any(opaque_mask[0, :])
            or np.any(opaque_mask[-1, :])
            or np.any(opaque_mask[:, 0])
            or np.any(opaque_mask[:, -1])
        )
        if border_opaque:
            # Allow pure outline color touching edge? Strict clipping check flags opaque edge pixels
            issues.append("opaque pixels touch canvas edge (possible outline/sprite clipping)")

    if bool(vis.get("check_orphans", False)) and mode == "pixel" and np.any(opaque_mask):
        num_lbls, _, stats, _ = cv2.connectedComponentsWithStats(opaque_mask.astype(np.uint8), connectivity=8)
        orphans = sum(1 for lbl in range(1, num_lbls) if int(stats[lbl, cv2.CC_STAT_AREA]) == 1)
        if orphans > 0:
            issues.append(f"{orphans} isolated 1px orphan pixels detected")

    passed = len(issues) == 0
    report: dict[str, Any] = {
        "file": str(f),
        "size": [w, h],
        "unique_colors": len(unique_u32),
        "passed": passed,
        "issues": issues,
    }
    if not passed:
        report["suggested_fix"] = {
            "tool": "harmonize_sprite",
            "arguments": {
                "input_path": str(f),
                "output_path": str(f),
                "palette_path": str(pal_path),
                "mode": mode,
                "target_size": [tw, th],
                "outline_hex": outline_hex,
                "outline_px": outline_px,
            },
        }
    return report


def _audit_single_audio(f: Path, rel_posix: str, manifest: dict[str, Any]) -> dict[str, Any]:
    aud = resolve_effective_audio(manifest, rel_path=rel_posix)
    target_sr = int(aud.get("sample_rate", 44100))
    target_lufs = float(aud.get("target_lufs", -16.0))
    lufs_tol = float(aud.get("lufs_tolerance", 2.0))
    max_tp = float(aud.get("max_true_peak_db", -0.5))
    max_dc = float(aud.get("max_dc_offset", 0.02))
    max_lead_ms = aud.get("max_leading_silence_ms")
    req_channels = str(aud.get("channels", "preserve")).lower().strip()

    probed = probe_audio_file(f)
    actual_sr = int(probed["sample_rate"])
    actual_ch = int(probed["channels"])
    duration_sec = float(probed["duration_sec"])

    issues: list[str] = []
    if duration_sec <= 0.0:
        issues.append("audio duration is zero")
        measured_lufs = -70.0
        true_peak_db = -120.0
        dc_offset = 0.0
        lead_ms = 0.0
    else:
        buf, _ = load_audio_2d(f, actual_sr)
        measured_lufs = measure_lufs_in_memory(buf, actual_sr)
        true_peak_db = measure_true_peak_db(buf)
        dc_offset = measure_dc_offset(buf)
        lead_ms = measure_leading_silence_ms(buf, actual_sr)

        if actual_sr != target_sr:
            issues.append(f"sample_rate {actual_sr} != {target_sr}")
        if not np.isfinite(measured_lufs) or abs(measured_lufs - target_lufs) > lufs_tol:
            issues.append(f"LUFS {measured_lufs:.2f} outside {target_lufs}±{lufs_tol}")
        if true_peak_db > max_tp:
            issues.append(f"true_peak {true_peak_db:.2f} dBTP > {max_tp} dBTP")
        if dc_offset > max_dc:
            issues.append(f"dc_offset {dc_offset:.4f} > {max_dc}")
        if max_lead_ms is not None and lead_ms > float(max_lead_ms):
            issues.append(f"leading silence {lead_ms:.1f}ms > {float(max_lead_ms):.1f}ms")
        if req_channels == "mono" and actual_ch != 1:
            issues.append(f"channels {actual_ch} != 1 (mono)")
        elif req_channels == "stereo" and actual_ch != 2:
            issues.append(f"channels {actual_ch} != 2 (stereo)")

    passed = len(issues) == 0
    report: dict[str, Any] = {
        "file": str(f),
        "sample_rate": actual_sr,
        "channels": actual_ch,
        "duration_sec": round(duration_sec, 3),
        "measured_lufs": round(measured_lufs, 2),
        "true_peak_db": round(true_peak_db, 2),
        "dc_offset": round(dc_offset, 5),
        "leading_silence_ms": round(lead_ms, 1),
        "passed": passed,
        "issues": issues,
    }
    if not passed:
        report["suggested_fix"] = {
            "tool": "harmonize_audio",
            "arguments": {
                "input_path": str(f),
                "output_path": str(f),
                "target_lufs": target_lufs,
                "sample_rate": target_sr,
                "dsp_preset": aud.get("dsp_preset", "clean_game"),
                "channels": req_channels,
                "remove_dc": True,
                "trim_silence": max_lead_ms is not None,
            },
        }
    return report


def _render_failure_contact_sheet(image_reports: list[dict[str, Any]], report_path: Path) -> None:
    if not image_reports:
        return
    cols = min(6, len(image_reports))
    rows = (len(image_reports) + cols - 1) // cols
    cell = 96
    sheet = Image.new("RGBA", (cols * cell, rows * cell), (24, 24, 32, 255))
    draw = ImageDraw.Draw(sheet)
    for idx, rep in enumerate(image_reports):
        gx, gy = idx % cols, idx // cols
        x0, y0 = gx * cell, gy * cell
        with Image.open(rep["file"]) as im:
            thumb = im.convert("RGBA")
            scale = min((cell - 16) / max(1, thumb.width), (cell - 16) / max(1, thumb.height))
            tw = max(1, int(round(thumb.width * scale)))
            th = max(1, int(round(thumb.height * scale)))
            thumb = thumb.resize((tw, th), Image.Resampling.NEAREST)
            sheet.paste(thumb, (x0 + (cell - tw) // 2, y0 + (cell - th) // 2), thumb)
        border_col = (56, 183, 100, 255) if rep["passed"] else (224, 60, 40, 255)
        draw.rectangle([x0 + 1, y0 + 1, x0 + cell - 2, y0 + cell - 2], outline=border_col, width=3)
    atomic_save_image(report_path, sheet, fmt="PNG")


def audit_asset_compliance_impl(
    asset_dir: str,
    manifest_path: str,
    report_image_path: str | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    root = Path(translate_path(asset_dir))
    if not root.is_dir():
        raise HarmonizerError(FILE_NOT_FOUND, f"Asset directory not found: {asset_dir}")
    manifest, base_dir = load_manifest(manifest_path)

    vis_default = resolve_effective_visual(manifest, base_dir)
    default_pal_resolved = Path(vis_default["_resolved_palette_path"]).resolve()
    rep_img_resolved = Path(translate_path(report_image_path)).resolve() if report_image_path else None

    img_files: list[tuple[Path, str]] = []
    aud_files: list[tuple[Path, str]] = []
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        resolved = f.resolve()
        if resolved == default_pal_resolved or (rep_img_resolved and resolved == rep_img_resolved):
            continue
        if f.name.endswith("_preview.png") or f.name.startswith("."):
            continue
        rel_posix = f.relative_to(root).as_posix()
        suf = f.suffix.lower()
        if suf in IMAGE_EXTS:
            img_files.append((f, rel_posix))
        elif suf in AUDIO_EXTS:
            aud_files.append((f, rel_posix))

    total = len(img_files) + len(aud_files)
    done = 0
    image_reports: list[dict[str, Any]] = []
    audio_reports: list[dict[str, Any]] = []
    workers = min(4, max(1, os.cpu_count() or 2))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        img_futs = {pool.submit(_audit_single_image, f, rel, manifest, base_dir): rel for f, rel in img_files}
        aud_futs = {pool.submit(_audit_single_audio, f, rel, manifest): rel for f, rel in aud_files}

        for fut in as_completed(img_futs):
            rel = img_futs[fut]
            image_reports.append(fut.result())
            done += 1
            if progress_cb:
                progress_cb(done, total, f"Audited {rel}")

        for fut in as_completed(aud_futs):
            rel = aud_futs[fut]
            audio_reports.append(fut.result())
            done += 1
            if progress_cb:
                progress_cb(done, total, f"Audited {rel}")

    image_reports.sort(key=lambda r: r["file"])
    audio_reports.sort(key=lambda r: r["file"])

    failures: list[str] = []
    for rep in image_reports:
        if not rep["passed"]:
            failures.append(f"{Path(rep['file']).name}: {'; '.join(rep['issues'])}")
    for rep in audio_reports:
        if not rep["passed"]:
            failures.append(f"{Path(rep['file']).name}: {'; '.join(rep['issues'])}")

    result: dict[str, Any] = {
        "passed": len(failures) == 0,
        "image_count": len(image_reports),
        "audio_count": len(audio_reports),
        "failures": failures,
        "images": image_reports,
        "audio": audio_reports,
    }
    if rep_img_resolved is not None:
        _render_failure_contact_sheet(image_reports, rep_img_resolved)
        result["report_image_path"] = str(rep_img_resolved)
    return result
