from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from asset_harmonizer.errors import FILE_NOT_FOUND
from asset_harmonizer.server import mcp


@pytest.mark.asyncio
async def test_mcp_tools_annotations_and_resources() -> None:
    tools = await mcp.list_tools()
    by_name = {t.name: t for t in tools}
    expected = {
        "create_master_palette",
        "harmonize_sprite",
        "batch_harmonize_sprites",
        "harmonize_audio",
        "batch_harmonize_audio",
        "audit_asset_compliance",
        "render_svg_sprite",
        "generate_procedural_sprite",
        "generate_retro_sfx",
        "generate_foley_sfx",
        "harmonize_spritesheet",
        "pack_sprite_atlas",
        "generate_normal_map",
        "create_preview_sheet",
    }
    assert expected == set(by_name.keys())
    assert by_name["audit_asset_compliance"].annotations.read_only_hint is True
    assert by_name["harmonize_sprite"].annotations.idempotent_hint is True

    resources = await mcp.list_resources()
    uris = {str(r.uri) for r in resources}
    assert {
        "harmonizer://presets/dsp",
        "harmonizer://presets/palettes",
        "harmonizer://presets/foley",
        "harmonizer://manifest/schema",
    }.issubset(uris)

    for uri in uris:
        res = await mcp.read_resource(uri)
        payload = json.loads(res.contents[0].content)
        assert isinstance(payload, dict)


@pytest.mark.asyncio
async def test_mcp_return_preview_capped_and_structured_errors(tmp_path: Path) -> None:
    # Create oversized 1536x1536 image and verify create_preview_sheet inline preview caps <= 1024px
    big = tmp_path / "big.png"
    Image.new("RGBA", (1536, 1536), (64, 156, 224, 255)).save(big, format="PNG")
    out_sheet = tmp_path / "sheet.png"

    res = await mcp.call_tool(
        "create_preview_sheet",
        {"output_path": str(out_sheet), "image_paths": [str(big)], "tile_scale": 1, "return_preview": True},
    )
    assert not res.is_error
    img_blocks = [c for c in res.content if getattr(c, "type", None) == "image"]
    assert len(img_blocks) == 1
    raw_png = base64.b64decode(img_blocks[0].data)
    with Image.open(io.BytesIO(raw_png)) as prev_im:
        assert max(prev_im.size) <= 1024

    # Structured error code on missing file
    err_res = await mcp.call_tool(
        "harmonize_sprite",
        {
            "input_path": str(tmp_path / "missing.png"),
            "output_path": str(tmp_path / "out.png"),
            "palette_path": str(tmp_path / "pal.png"),
        },
    )
    assert err_res.is_error is True
    assert err_res.structured_content["error_code"] == FILE_NOT_FOUND
