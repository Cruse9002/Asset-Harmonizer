from __future__ import annotations

import json
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def _parse_mcp_response(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("{"):
        return json.loads(raw)
    for line in raw.splitlines():
        if line.startswith("data: "):
            payload = line[6:].strip()
            if payload:
                return json.loads(payload)
    raise ValueError(f"Unexpected MCP response: {raw[:300]}")


class McpHttpClient:
    def __init__(self, url: str) -> None:
        self.url = url
        self.session_id: str | None = None
        self._id = 0

    def _post(self, body: dict[str, Any], timeout: float = 120.0) -> dict[str, Any] | None:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
            if sid:
                self.session_id = sid
            text = resp.read().decode("utf-8", errors="replace")
            if not text.strip():
                return None
            return _parse_mcp_response(text)

    def initialize(self) -> dict[str, Any]:
        self._id += 1
        res = self._post(
            {
                "jsonrpc": "2.0",
                "id": self._id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "verify-mcp", "version": "2.0"},
                },
            }
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        assert res is not None and "result" in res, f"Init failed on {self.url}: {res}"
        return res["result"]

    def list_tools(self) -> list[str]:
        self._id += 1
        res = self._post({"jsonrpc": "2.0", "id": self._id, "method": "tools/list", "params": {}})
        assert res is not None and "result" in res, f"tools/list failed on {self.url}: {res}"
        return [t["name"] for t in res["result"]["tools"]]

    def list_resources(self) -> list[str]:
        self._id += 1
        res = self._post({"jsonrpc": "2.0", "id": self._id, "method": "resources/list", "params": {}})
        assert res is not None and "result" in res, f"resources/list failed on {self.url}: {res}"
        return [r["uri"] for r in res["result"]["resources"]]

    def call_tool_raw(self, name: str, arguments: dict[str, Any], timeout: float = 240.0) -> dict[str, Any]:
        self._id += 1
        res = self._post(
            {
                "jsonrpc": "2.0",
                "id": self._id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
            timeout=timeout,
        )
        assert res is not None and "result" in res, f"tools/call {name} failed: {res}"
        return res["result"]

    def call_tool(self, name: str, arguments: dict[str, Any], timeout: float = 240.0) -> dict[str, Any]:
        result = self.call_tool_raw(name, arguments, timeout=timeout)
        if result.get("isError"):
            raise RuntimeError(f"MCP tool {name} returned error: {result}")
        if "structuredContent" in result and isinstance(result["structuredContent"], dict):
            return result["structuredContent"]
        for item in result.get("content", []):
            if item.get("type") == "text":
                try:
                    return json.loads(item["text"])
                except Exception:
                    return {"text": item["text"]}
        return result


def main() -> None:
    print("=== 1. HTTP Health Endpoint ===")
    health_url = "http://127.0.0.1:8788/health"
    for attempt in range(45):
        try:
            code, body = _http_get(health_url, timeout=5.0)
            print(f"asset-harmonizer ({health_url}): HTTP {code} -> {body[:200].strip()}")
            health_json = json.loads(body)
            assert health_json["version"] == "1.0.0"
            assert health_json["tool_count"] == 14
            break
        except Exception as exc:
            if attempt == 44:
                raise RuntimeError(f"asset-harmonizer health check failed: {exc}") from exc
            time.sleep(2.0)

    print("\n=== 2. MCP Handshake, 14 Tools & 4 Resources Discovery ===")
    mcp_url = "http://127.0.0.1:8788/mcp"
    client = McpHttpClient(mcp_url)
    info = client.initialize()
    tools = client.list_tools()
    resources = client.list_resources()
    print(f"asset-harmonizer ({info.get('serverInfo', {}).get('name')}): {tools}")
    print("Resources:", resources)
    expected_tools = {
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
    assert expected_tools.issubset(set(tools)), f"Missing tools: {expected_tools - set(tools)}"
    expected_resources = {
        "harmonizer://presets/dsp",
        "harmonizer://presets/palettes",
        "harmonizer://presets/foley",
        "harmonizer://manifest/schema",
    }
    assert expected_resources.issubset(set(resources)), f"Missing resources: {expected_resources - set(resources)}"

    print("\n=== 3. Full v1.0 Pipeline & Expansion Verification (Host Windows Paths) ===")
    smoke_root = Path(r"C:\Users\elect\.gemini\antigravity\scratch\_harmonizer_verify")
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    raw_dir = smoke_root / "_raw"
    out_dir = smoke_root / "assets"
    (raw_dir / "sprites").mkdir(parents=True)
    (out_dir / "sprites").mkdir(parents=True)
    (out_dir / "audio").mkdir(parents=True)
    (smoke_root / "extras").mkdir(parents=True)

    try:
        pal_path = out_dir / "master_palette.png"
        pal_res = client.call_tool(
            "create_master_palette",
            {
                "preset": "pico8",
                "num_colors": 16,
                "output_path": str(pal_path),
                "export_formats": ["gpl", "hex"],
            },
        )
        print("create_master_palette:", json.dumps(pal_res))
        assert pal_path.is_file()

        manifest_path = out_dir / "style_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "visual": {
                        "palette_path": str(pal_path),
                        "mode": "pixel",
                        "target_size": 32,
                        "grid_size": 32,
                        "outline_hex": "#000000",
                        "outline_px": 1,
                        "anchor": "bottom-center",
                    },
                    "audio": {
                        "target_lufs": -16.0,
                        "lufs_tolerance": 2.0,
                        "sample_rate": 44100,
                        "dsp_preset": "clean_game",
                        "format": "wav",
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # SVG sprite with palette token injection
        svg_xml = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            '<polygon points="32,6 56,32 32,58 8,32" fill="{{palette[12]}}" stroke="{{outline}}" stroke-width="2"/>'
            '<polygon points="32,14 48,32 32,50 16,32" fill="{{palette[7]}}"/>'
            "</svg>"
        )
        svg_out = out_dir / "sprites" / "gem_svg.png"
        res_svg = client.call_tool(
            "render_svg_sprite",
            {
                "svg_code_or_path": svg_xml,
                "output_path": str(svg_out),
                "width": 64,
                "height": 64,
                "auto_harmonize": True,
                "manifest_path": str(manifest_path),
            },
        )
        print("render_svg_sprite:", json.dumps(res_svg))
        assert svg_out.is_file()

        # Procedural sprites (all 4 types)
        for gtype, extra_params, fname in [
            ("tileset_noise", {"width": 64, "height": 64, "pattern": "worley", "seed": 7}, "tile_grass.png"),
            ("cellular_foliage", {"width": 64, "height": 64, "style": "tree_canopy", "seed": 11}, "tree_ca.png"),
            ("particle_burst", {"width": 64, "height": 64, "frames": 3, "style": "explosion", "seed": 5}, "boom_strip.png"),
            ("ui_frame", {"width": 64, "height": 64, "variant": "health_bar", "corner_radius": 4, "fill_ratio": 0.8}, "hud_bar.png"),
        ]:
            proc_out = out_dir / "sprites" / fname
            res_proc = client.call_tool(
                "generate_procedural_sprite",
                {
                    "generator_type": gtype,
                    "params": extra_params,
                    "output_path": str(proc_out),
                    "auto_harmonize": True,
                    "manifest_path": str(manifest_path),
                },
            )
            print(f"generate_procedural_sprite ({gtype}):", json.dumps(res_proc))
            assert proc_out.is_file()

        # Retro & Foley SFX (with material & loopable)
        retro_out = out_dir / "audio" / "coin_retro.wav"
        res_retro = client.call_tool(
            "generate_retro_sfx",
            {
                "preset": "arpeggio",
                "seed": 42,
                "output_path": str(retro_out),
                "auto_harmonize": True,
                "manifest_path": str(manifest_path),
            },
        )
        print("generate_retro_sfx:", json.dumps(res_retro))
        assert retro_out.is_file()

        foley_out = out_dir / "audio" / "step_metal.wav"
        res_foley = client.call_tool(
            "generate_foley_sfx",
            {
                "foley_type": "footstep",
                "material": "metal",
                "duration": 0.4,
                "seed": 99,
                "output_path": str(foley_out),
                "auto_harmonize": True,
                "manifest_path": str(manifest_path),
            },
        )
        print("generate_foley_sfx:", json.dumps(res_foley))
        assert foley_out.is_file()

        # Expansion 1: harmonize_spritesheet
        raw_sheet = raw_dir / "walk_raw.png"
        sh_im = Image.new("RGBA", (128, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(sh_im)
        d.rectangle([20, 12, 44, 52], fill=(41, 173, 255, 255))
        d.rectangle([64 + 12, 12, 64 + 52, 52], fill=(41, 173, 255, 255))
        sh_im.save(raw_sheet, format="PNG")
        sheet_out = out_dir / "sprites" / "walk_sheet.png"
        res_sheet = client.call_tool(
            "harmonize_spritesheet",
            {
                "input_path": str(raw_sheet),
                "output_path": str(sheet_out),
                "manifest_path": str(manifest_path),
                "cols": 2,
                "rows": 1,
                "target_frame_size": 32,
                "bg_removal": "none",
            },
        )
        print("harmonize_spritesheet:", json.dumps(res_sheet))
        assert sheet_out.is_file()

        # Expansion 2: pack_sprite_atlas
        atlas_img = smoke_root / "extras" / "atlas.png"
        res_atlas = client.call_tool(
            "pack_sprite_atlas",
            {
                "input_dir": str(out_dir / "sprites"),
                "output_image_path": str(atlas_img),
                "extrude": 1,
                "padding": 2,
            },
        )
        print("pack_sprite_atlas:", json.dumps(res_atlas))
        assert atlas_img.is_file()

        # Expansion 3: generate_normal_map
        nmap_out = smoke_root / "extras" / "gem_n.png"
        res_nmap = client.call_tool(
            "generate_normal_map",
            {"input_path": str(svg_out), "output_path": str(nmap_out), "strength": 2.0},
        )
        print("generate_normal_map:", json.dumps(res_nmap))
        assert nmap_out.is_file()

        # Expansion 4: create_preview_sheet (with inline return_preview=True)
        prev_out = smoke_root / "extras" / "preview_sheet.png"
        raw_prev = client.call_tool_raw(
            "create_preview_sheet",
            {
                "output_path": str(prev_out),
                "asset_dir": str(out_dir / "sprites"),
                "manifest_path": str(manifest_path),
                "return_preview": True,
            },
        )
        assert not raw_prev.get("isError"), f"create_preview_sheet failed: {raw_prev}"
        assert any(c.get("type") == "image" for c in raw_prev.get("content", []))
        assert prev_out.is_file()
        print("create_preview_sheet: OK (inline ImageContent verified)")

        # Structured error verification on unmounted path
        err_res = client.call_tool_raw(
            "harmonize_sprite",
            {
                "input_path": r"D:\NonExistentUnmounted\foo.png",
                "output_path": str(smoke_root / "extras" / "x.png"),
                "palette_path": str(pal_path),
            },
        )
        assert err_res.get("isError") is True
        assert err_res["structuredContent"]["error_code"] == "UNMOUNTED_PATH"
        print("Structured error check (UNMOUNTED_PATH): OK")

        # Audit gate
        audit_res = client.call_tool(
            "audit_asset_compliance",
            {"asset_dir": str(out_dir), "manifest_path": str(manifest_path)},
        )
        print("audit_asset_compliance:", json.dumps(audit_res, indent=2))
        assert audit_res["passed"] is True, f"Audit failed: {audit_res}"
        assert audit_res["image_count"] == 6
        assert audit_res["audio_count"] == 2
        print("\nALL ASSET-HARMONIZER v1.0 MCP CHECKS PASSED")
    finally:
        if smoke_root.exists():
            shutil.rmtree(smoke_root, ignore_errors=True)


if __name__ == "__main__":
    main()
