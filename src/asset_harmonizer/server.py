from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from fastmcp.utilities.types import Image as FastMCPImage
from mcp.types import TextContent, ToolAnnotations
from PIL import Image
from starlette.requests import Request
from starlette.responses import JSONResponse

from asset_harmonizer import __version__
from asset_harmonizer.audit import audit_asset_compliance_impl
from asset_harmonizer.audio import DSP_PRESET_DESCRIPTIONS, harmonize_audio_impl
from asset_harmonizer.batch import batch_harmonize_audio_impl, batch_harmonize_sprites_impl
from asset_harmonizer.errors import HarmonizerError
from asset_harmonizer.expansion.atlas import pack_sprite_atlas_impl
from asset_harmonizer.expansion.normal_map import generate_normal_map_impl
from asset_harmonizer.expansion.preview import create_preview_sheet_impl
from asset_harmonizer.expansion.spritesheet import harmonize_spritesheet_impl
from asset_harmonizer.generators.foley import BIOMES, FOLEY_TYPES, MATERIALS, generate_foley_sfx_impl
from asset_harmonizer.generators.procedural import generate_procedural_sprite_impl
from asset_harmonizer.generators.retro_sfx import RETRO_PRESETS, generate_retro_sfx_impl
from asset_harmonizer.generators.svg import render_svg_sprite_impl
from asset_harmonizer.manifest import get_manifest_json_schema
from asset_harmonizer.palette import BUILT_IN_PALETTES, create_master_palette_impl
from asset_harmonizer.paths import get_mounted_roots
from asset_harmonizer.runtime import detect_runtime_devices, get_loaded_rembg_models
from asset_harmonizer.sprite import harmonize_sprite_impl

mcp = FastMCP("asset-harmonizer")

_READ_ONLY_ANNOT = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)
_WRITE_IDEMPOTENT_ANNOT = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> JSONResponse:
    tools = await mcp.list_tools()
    return JSONResponse(
        {
            "status": "healthy",
            "service": "asset-harmonizer",
            "version": __version__,
            "tool_count": len(tools),
            "devices": detect_runtime_devices(),
            "loaded_rembg_models": get_loaded_rembg_models(),
            "mounted_roots": [{"host": h, "container": c} for h, c in get_mounted_roots()],
        }
    )


def _encode_capped_preview(image_path: str, max_dim: int = 1024, pixel_art: bool = True) -> bytes:
    with Image.open(image_path) as im:
        rgba = im.convert("RGBA")
        w, h = rgba.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
            rgba = rgba.resize((nw, nh), resample)
        buf = io.BytesIO()
        rgba.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def _with_preview(
    result: dict[str, Any],
    return_preview: bool,
    path_key: str = "output_path",
    preview_max_dim: int = 1024,
    pixel_art: bool = True,
) -> Any:
    if not return_preview:
        return result
    img_path = result.get(path_key)
    if not img_path or not Path(str(img_path)).is_file():
        return result
    png_bytes = _encode_capped_preview(str(img_path), max_dim=preview_max_dim, pixel_art=pixel_art)
    img_block = FastMCPImage(data=png_bytes, format="png").to_image_content()
    return ToolResult(
        content=[TextContent(type="text", text=json.dumps(result)), img_block],
        structured_content=result,
    )


async def _run_sync(
    fn: Callable[..., dict[str, Any]],
    ctx: Context | None = None,
    with_progress: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    loop = asyncio.get_running_loop()

    def _progress_cb(completed: int, total: int, message: str) -> None:
        if ctx is None:
            return
        try:
            loop.call_soon_threadsafe(
                lambda c=completed, t=total, m=message: asyncio.ensure_future(
                    ctx.report_progress(progress=c, total=t, message=m)
                )
            )
        except Exception:
            pass

    if with_progress:
        kwargs["progress_cb"] = _progress_cb

    def _invoke() -> dict[str, Any]:
        with contextlib.redirect_stdout(sys.stderr):
            return fn(**kwargs)

    return await asyncio.to_thread(_invoke)


def _error_result(exc: HarmonizerError) -> ToolResult:
    payload = exc.to_dict()
    return ToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        structured_content=payload,
        is_error=True,
    )


# ---------------------------------------------------------------------------
# MCP Resources
# ---------------------------------------------------------------------------


@mcp.resource("harmonizer://presets/dsp", mime_type="application/json")
def resource_dsp_presets() -> str:
    """List all built-in Pedalboard DSP presets and descriptions."""
    return json.dumps({"presets": DSP_PRESET_DESCRIPTIONS}, indent=2)


@mcp.resource("harmonizer://presets/palettes", mime_type="application/json")
def resource_palette_presets() -> str:
    """List all built-in retro game color palettes with hex swatches."""
    return json.dumps({"palettes": BUILT_IN_PALETTES}, indent=2)


@mcp.resource("harmonizer://presets/foley", mime_type="application/json")
def resource_foley_presets() -> str:
    """List supported physical foley types, materials, biomes, and retro SFX presets."""
    return json.dumps(
        {
            "foley_types": FOLEY_TYPES,
            "materials": sorted(MATERIALS.keys()),
            "biomes": BIOMES,
            "retro_presets": RETRO_PRESETS,
        },
        indent=2,
    )


@mcp.resource("harmonizer://manifest/schema", mime_type="application/json")
def resource_manifest_schema() -> str:
    """Return the JSON Schema for style_manifest.json (v2)."""
    return json.dumps(get_manifest_json_schema(), indent=2)


# ---------------------------------------------------------------------------
# Core 10 Upgraded Tools
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def create_master_palette(
    reference_images: list[str] | None = None,
    num_colors: int = 16,
    output_path: str = "palette.png",
    preset: str | None = None,
    method: str = "oklab_kmeans",
    sort_by: str = "luminance",
    export_formats: list[str] | None = None,
    return_preview: bool = False,
) -> Any:
    """Extract a unified Oklab master palette from reference sprites, hexes, or retro presets and save PNG/GPL/HEX."""
    try:
        res = await _run_sync(
            create_master_palette_impl,
            reference_images=reference_images,
            num_colors=num_colors,
            output_path=output_path,
            preset=preset,
            method=method,
            sort_by=sort_by,
            export_formats=export_formats,
        )
        prev_key = "palette_path"
        if return_preview and "preview" in (res.get("exported_files") or {}):
            res["_preview_path"] = res["exported_files"]["preview"]
            prev_key = "_preview_path"
        out = _with_preview(res, return_preview, path_key=prev_key, pixel_art=True)
        res.pop("_preview_path", None)
        return out
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def harmonize_sprite(
    input_path: str,
    output_path: str,
    palette_path: str,
    mode: str = "pixel",
    target_size: int | list[int] | str = 64,
    outline_hex: str | None = "#141013",
    outline_px: int = 1,
    anchor: str = "bottom-center",
    skip_rembg: bool = False,
    bg_removal: str = "auto",
    bg_tolerance: int = 18,
    decontaminate: bool = True,
    post_process_mask: bool = True,
    dither: str = "none",
    dither_strength: float = 0.08,
    lightness_weight: float = 1.2,
    outline_style: str = "outer",
    outline_connectivity: int = 4,
    pixeloe_mode: str = "contrast",
    pixel_size: int | None = None,
    thickness: int | None = None,
    sharpen_mode: str | None = None,
    despeckle: bool = False,
    padding_px: int = 0,
    preserve_canvas: bool = False,
    return_preview: bool = False,
) -> Any:
    """Isolate foreground, linear-light resize / PixelOE pixelize, Oklab-dither to palette, and apply outline."""
    try:
        res = await _run_sync(
            harmonize_sprite_impl,
            input_path=input_path,
            output_path=output_path,
            palette_path=palette_path,
            mode=mode,
            target_size=target_size,
            outline_hex=outline_hex,
            outline_px=outline_px,
            anchor=anchor,
            skip_rembg=skip_rembg,
            bg_removal=bg_removal,
            bg_tolerance=bg_tolerance,
            decontaminate=decontaminate,
            post_process_mask=post_process_mask,
            dither=dither,
            dither_strength=dither_strength,
            lightness_weight=lightness_weight,
            outline_style=outline_style,
            outline_connectivity=outline_connectivity,
            pixeloe_mode=pixeloe_mode,
            pixel_size=pixel_size,
            thickness=thickness,
            sharpen_mode=sharpen_mode,
            despeckle=despeckle,
            padding_px=padding_px,
            preserve_canvas=preserve_canvas,
        )
        return _with_preview(res, return_preview, pixel_art=(mode.lower().strip() == "pixel"))
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def batch_harmonize_sprites(
    input_dir: str,
    output_dir: str,
    manifest_path: str,
    max_workers: int | None = None,
    skip_unchanged: bool = True,
    continue_on_error: bool = True,
    include_globs: list[str] | None = None,
    exclude_globs: list[str] | None = None,
    ctx: Context | None = None,
) -> Any:
    """Batch-harmonize all sprites in input_dir in parallel with SHA-256 caching and manifest overrides."""
    try:
        return await _run_sync(
            batch_harmonize_sprites_impl,
            ctx=ctx,
            with_progress=True,
            input_dir=input_dir,
            output_dir=output_dir,
            manifest_path=manifest_path,
            max_workers=max_workers,
            skip_unchanged=skip_unchanged,
            continue_on_error=continue_on_error,
            include_globs=include_globs,
            exclude_globs=exclude_globs,
        )
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def harmonize_audio(
    input_path: str,
    output_path: str,
    target_lufs: float = -16.0,
    sample_rate: int = 44100,
    dsp_preset: str = "clean_game",
    vst3_paths: list[str] | None = None,
    dsp_chain: list[dict[str, Any]] | None = None,
    channels: str = "preserve",
    remove_dc: bool = True,
    trim_silence: bool = False,
    silence_threshold_db: float = -50.0,
    fade_ms: float = 3.0,
    loopable: bool = False,
    loop_crossfade_ms: float = 80.0,
    true_peak_ceiling_db: float | None = None,
    bit_depth: int = 16,
    variations: int = 1,
    variation_mode: str = "varispeed",
) -> Any:
    """Normalize LUFS in float32 RAM (pyloudnorm), apply Pedalboard DSP, enforce 4x true-peak headroom, and export."""
    try:
        return await _run_sync(
            harmonize_audio_impl,
            input_path=input_path,
            output_path=output_path,
            target_lufs=target_lufs,
            sample_rate=sample_rate,
            dsp_preset=dsp_preset,
            vst3_paths=vst3_paths,
            dsp_chain=dsp_chain,
            channels=channels,
            remove_dc=remove_dc,
            trim_silence=trim_silence,
            silence_threshold_db=silence_threshold_db,
            fade_ms=fade_ms,
            loopable=loopable,
            loop_crossfade_ms=loop_crossfade_ms,
            true_peak_ceiling_db=true_peak_ceiling_db,
            bit_depth=bit_depth,
            variations=variations,
            variation_mode=variation_mode,
        )
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def batch_harmonize_audio(
    input_dir: str,
    output_dir: str,
    manifest_path: str,
    max_workers: int | None = None,
    skip_unchanged: bool = True,
    continue_on_error: bool = True,
    include_globs: list[str] | None = None,
    exclude_globs: list[str] | None = None,
    ctx: Context | None = None,
) -> Any:
    """Batch-harmonize all audio files in input_dir in parallel with SHA-256 caching and manifest overrides."""
    try:
        return await _run_sync(
            batch_harmonize_audio_impl,
            ctx=ctx,
            with_progress=True,
            input_dir=input_dir,
            output_dir=output_dir,
            manifest_path=manifest_path,
            max_workers=max_workers,
            skip_unchanged=skip_unchanged,
            continue_on_error=continue_on_error,
            include_globs=include_globs,
            exclude_globs=exclude_globs,
        )
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_READ_ONLY_ANNOT)
async def audit_asset_compliance(
    asset_dir: str,
    manifest_path: str,
    report_image_path: str | None = None,
    ctx: Context | None = None,
) -> Any:
    """Deep-inspect all images and audio files in asset_dir against style_manifest.json with suggested fixes."""
    try:
        return await _run_sync(
            audit_asset_compliance_impl,
            ctx=ctx,
            with_progress=True,
            asset_dir=asset_dir,
            manifest_path=manifest_path,
            report_image_path=report_image_path,
        )
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def render_svg_sprite(
    svg_code_or_path: str,
    output_path: str,
    width: int = 64,
    height: int = 64,
    auto_harmonize: bool = True,
    manifest_path: str | None = None,
    skip_rembg: bool = True,
    preserve_viewbox: bool = True,
    supersample: int = 4,
    return_preview: bool = False,
) -> Any:
    """Rasterize SVG via resvg-py/CairoSVG with 4x supersampling & palette tokens, optionally harmonizing via manifest."""
    try:
        res = await _run_sync(
            render_svg_sprite_impl,
            svg_code_or_path=svg_code_or_path,
            output_path=output_path,
            width=width,
            height=height,
            auto_harmonize=auto_harmonize,
            manifest_path=manifest_path,
            skip_rembg=skip_rembg,
            preserve_viewbox=preserve_viewbox,
            supersample=supersample,
        )
        return _with_preview(res, return_preview, pixel_art=(res.get("mode", "pixel") == "pixel"))
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def generate_procedural_sprite(
    generator_type: str,
    params: dict[str, Any] | None = None,
    output_path: str = "procedural_sprite.png",
    auto_harmonize: bool = True,
    manifest_path: str | None = None,
    return_preview: bool = False,
) -> Any:
    """Generate procedural 2D sprites (tileset_noise, cellular_foliage, particle_burst, ui_frame) using NumPy + Pillow."""
    try:
        res = await _run_sync(
            generate_procedural_sprite_impl,
            generator_type=generator_type,
            params=params,
            output_path=output_path,
            auto_harmonize=auto_harmonize,
            manifest_path=manifest_path,
        )
        return _with_preview(res, return_preview, pixel_art=True)
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def generate_retro_sfx(
    preset: str = "pickup",
    seed: int = 42,
    duration: float | None = None,
    custom_params: dict[str, Any] | None = None,
    output_path: str = "retro_sfx.wav",
    auto_harmonize: bool = True,
    manifest_path: str | None = None,
    variations: int = 1,
) -> Any:
    """Deterministically synthesize retro/arcade SFX & melodic cues via pyfxr (pickup..custom, arpeggio, fanfare, ui_confirm/cancel)."""
    try:
        return await _run_sync(
            generate_retro_sfx_impl,
            preset=preset,
            seed=seed,
            duration=duration,
            custom_params=custom_params,
            output_path=output_path,
            auto_harmonize=auto_harmonize,
            manifest_path=manifest_path,
            variations=variations,
        )
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def generate_foley_sfx(
    foley_type: str = "impact",
    duration: float = 0.8,
    seed: int = 42,
    output_path: str = "foley_sfx.wav",
    auto_harmonize: bool = True,
    manifest_path: str | None = None,
    material: str = "stone",
    biome: str = "wind",
    intensity: float = 0.7,
    loopable: bool = False,
    variations: int = 1,
) -> Any:
    """Synthesize material-aware modal/physical foley and seamless loopable ambience via NumPy + SciPy."""
    try:
        return await _run_sync(
            generate_foley_sfx_impl,
            foley_type=foley_type,
            duration=duration,
            seed=seed,
            output_path=output_path,
            auto_harmonize=auto_harmonize,
            manifest_path=manifest_path,
            material=material,
            biome=biome,
            intensity=intensity,
            loopable=loopable,
            variations=variations,
        )
    except HarmonizerError as exc:
        return _error_result(exc)


# ---------------------------------------------------------------------------
# Phase 4 Companion Expansion Tools (4 New Tools)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def harmonize_spritesheet(
    input_path: str,
    output_path: str,
    palette_path: str | None = None,
    manifest_path: str | None = None,
    cols: int | None = None,
    rows: int | None = None,
    frame_width: int | None = None,
    frame_height: int | None = None,
    target_frame_size: int | list[int] | str | None = None,
    align_mode: str = "shared_bbox",
    atlas_format: str = "json",
    fps: int = 12,
    mode: str | None = None,
    dither: str | None = None,
    dither_strength: float = 0.08,
    lightness_weight: float = 1.2,
    outline_hex: str | None = None,
    outline_px: int | None = None,
    outline_style: str | None = None,
    outline_connectivity: int = 4,
    anchor: str | None = None,
    bg_removal: str = "auto",
    padding_px: int = 0,
    despeckle: bool = False,
    return_preview: bool = False,
) -> Any:
    """Slice a spritesheet, uniformly align/harmonize all frames using shared union bbox, and emit JSON metadata."""
    try:
        res = await _run_sync(
            harmonize_spritesheet_impl,
            input_path=input_path,
            output_path=output_path,
            palette_path=palette_path,
            manifest_path=manifest_path,
            cols=cols,
            rows=rows,
            frame_width=frame_width,
            frame_height=frame_height,
            target_frame_size=target_frame_size,
            align_mode=align_mode,
            atlas_format=atlas_format,
            fps=fps,
            mode=mode,
            dither=dither,
            dither_strength=dither_strength,
            lightness_weight=lightness_weight,
            outline_hex=outline_hex,
            outline_px=outline_px,
            outline_style=outline_style,
            outline_connectivity=outline_connectivity,
            anchor=anchor,
            bg_removal=bg_removal,
            padding_px=padding_px,
            despeckle=despeckle,
        )
        return _with_preview(res, return_preview, pixel_art=True)
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def pack_sprite_atlas(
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
    return_preview: bool = False,
) -> Any:
    """Pack harmonized sprites into a MaxRects POT texture atlas with 1px edge extrusion and engine JSON metadata."""
    try:
        res = await _run_sync(
            pack_sprite_atlas_impl,
            input_dir=input_dir,
            output_image_path=output_image_path,
            output_metadata_path=output_metadata_path,
            padding=padding,
            extrude=extrude,
            power_of_two=power_of_two,
            max_size=max_size,
            trim_transparent=trim_transparent,
            atlas_format=atlas_format,
            allow_multi_page=allow_multi_page,
        )
        return _with_preview(res, return_preview, path_key="output_image_path", pixel_art=True)
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def generate_normal_map(
    input_path: str,
    output_path: str,
    strength: float = 2.0,
    blur_sigma: float = 0.0,
    height_mode: str = "luminance_alpha",
    invert_y: bool = False,
    return_preview: bool = False,
) -> Any:
    """Generate a deterministic 2D tangent-space normal map from a sprite/tile preserving its exact alpha mask."""
    try:
        res = await _run_sync(
            generate_normal_map_impl,
            input_path=input_path,
            output_path=output_path,
            strength=strength,
            blur_sigma=blur_sigma,
            height_mode=height_mode,
            invert_y=invert_y,
        )
        return _with_preview(res, return_preview, pixel_art=False)
    except HarmonizerError as exc:
        return _error_result(exc)


@mcp.tool(annotations=_WRITE_IDEMPOTENT_ANNOT)
async def create_preview_sheet(
    output_path: str,
    asset_dir: str | None = None,
    image_paths: list[str] | None = None,
    manifest_path: str | None = None,
    columns: int = 6,
    tile_scale: int = 2,
    bg_checkerboard: bool = True,
    include_palette_strip: bool = True,
    return_preview: bool = True,
) -> Any:
    """Render a labeled contact sheet with checkerboard transparency and optional palette header strip for visual QA."""
    try:
        res = await _run_sync(
            create_preview_sheet_impl,
            output_path=output_path,
            asset_dir=asset_dir,
            image_paths=image_paths,
            manifest_path=manifest_path,
            columns=columns,
            tile_scale=tile_scale,
            bg_checkerboard=bg_checkerboard,
            include_palette_strip=include_palette_strip,
        )
        return _with_preview(res, return_preview, pixel_art=True)
    except HarmonizerError as exc:
        return _error_result(exc)


def main() -> None:
    transport = os.environ.get("MCP_TRANSPORT", "http").strip().lower()
    if transport == "stdio":
        mcp.run()
    else:
        host = os.environ.get("MCP_HOST", "0.0.0.0")
        port = int(os.environ.get("MCP_PORT", "8788"))
        path = os.environ.get("MCP_PATH", "/mcp")
        mcp.run(transport="http", host=host, port=port, path=path)


if __name__ == "__main__":
    main()
