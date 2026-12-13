# Mandatory Zero-AI Dockerized 2D/3D Asset Acquisition, Generation & Harmonization Pipeline

All local asset pipeline services run deterministically on CPU inside Docker on `127.0.0.1` (`asset-harmonizer` from `C:\Users\elect\Documents\Custom MCP Tools\Asset Harmonizer\docker-compose.yml`; sibling services `asset-search`, `libresprite`, and `assetmcp` from `C:\Users\elect\tools\asset-pipeline-docker\docker-compose.yml`) with `${HOST_WORKSPACE_ROOT}:/workspace` mounted (`HOST_WORKSPACE_ROOT=C:/Users/elect/.gemini/antigravity/scratch`) and `${HOST_PROJECTS_ROOT}:/projects` mounted via `WORKSPACE_ROOTS`, plus remote CC0 SFX search/download via `sfxmint`:
- `sfxmint` (`https://sfxmint.com/mcp?ref=keys`, remote Streamable HTTP with free `sfxmint.com/key` Bearer header in `mcp_config.json`, zero local RAM; CC0 library search & WAV/MP3 downloads only — never paid sound generation)
- `assetmcp` (`http://127.0.0.1:8790/mcp`, Dockerized `evonar543/ASSETMCP`, `ASSETMCP_LIBRARY_DIR=/workspace`; covers Kenney, OpenGameArt, Openverse, ambientCG, Poly Haven, Quaternius, itch.io)
- `asset-search` (`docker exec -i asset-search node dist/cli.js mcp`, Web UI: `http://127.0.0.1:8787`, `ASSET_DOWNLOAD_DIR=/workspace`)
- `asset-harmonizer` (`http://127.0.0.1:8788/mcp`, standalone Compose project v1.0.0 at `C:\Users\elect\Documents\Custom MCP Tools\Asset Harmonizer\docker-compose.yml`, translates `HOST_WORKSPACE_ROOT` -> `/workspace` and `WORKSPACE_ROOTS` -> `/projects`; fails fast with `UNMOUNTED_PATH` on unmounted host paths)
- `libresprite` (`http://127.0.0.1:8789/mcp`, auto-translates `HOST_WORKSPACE_ROOT` script paths to `/workspace/...`)

Follow this **Search-First (Multi-Source CC0) → Deterministic Code Generation → Harmonize-Always** protocol automatically for every project using sprites, textures, models, or audio:

1. **Manifest first (`assets/style_manifest.json` v2):**
   - Inspect `harmonizer://manifest/schema`, `harmonizer://presets/palettes`, `harmonizer://presets/dsp`, and `harmonizer://presets/foley` MCP Resources when setting up a project.
   - Ensure `assets/style_manifest.json` exists before sourcing or generating any asset:
     - `visual`: `palette_path` (lossless PNG swatch from `create_master_palette`), `mode` (`"pixel"` or `"hd"`), `target_size` / `grid_size`, `outline_hex`, `outline_px`, `outline_style` (`"outer"`, `"inner"`, `"sel_out"`), `outline_connectivity` (`4` or `8`), `dither` (`"none"`, `"bayer2"`, `"bayer4"`, `"bayer8"`, `"floyd_steinberg"`), `lightness_weight` (`1.2`), `bg_removal` (`"auto"`, `"floodfill"`, `"chroma"`, `"isnet-anime"`, `"birefnet-general-lite"`, `"u2net"`, `"none"`), `anchor` (`"bottom-center"`, `"center"`, etc.).
     - `audio`: `target_lufs` (e.g. `-16.0`), `lufs_tolerance` (`2.0`), `max_true_peak_db` (`-1.0`), `sample_rate` (`44100`), `channels` (`"preserve"`, `"mono"`, `"stereo"`), `dsp_preset` (`"clean_game"`, `"cozy_room"`, `"retro_8bit"`, `"retro_16bit"`, `"arcade_punch"`, `"ui_crisp"`, `"radio_comms"`, `"cave_echo"`, `"lofi_tape"`, `"underwater"`, `"ambient_bed"`, `"none"`), `format` (`"wav"`, `"ogg"`, `"opus"`, `"mp3"`, `"flac"`), `remove_dc` (`true`), `trim_silence`, `loopable`.
     - `overrides`: Optional list of `{ "glob": "tiles/**", "visual": { ... }, "audio": { ... } }` rules for per-category settings.

2. **Step 1 — Search & Download CC0 Assets First (Zero Generation Until Exhausted):**
   - **2D Art, Icons, Textures, 3D Models & Kenney/OGA Packs:** Query `asset-search` (`arielshad/3d-asset-server`) and `assetmcp` (`evonar543/ASSETMCP` covering Kenney, OpenGameArt, Openverse, ambientCG, Poly Haven, Quaternius, itch.io) **strictly filtered to CC0 by default** (`free_only: true` on `asset-search`; `license_policy="safe"` and `license == "CC0"` / `attribution_required == false` on `assetmcp`, unless `style_manifest.json` explicitly permits attribution licenses).
   - **Game/UI Sound Effects & Audio Loops:**
     - Query `sfxmint` first for targeted CC0 game/UI SFX (free `sfxmint.com/key` library search and WAV/MP3 downloads only; no attribution required, never use paid sound generation).
     - Query `assetmcp` (Openverse, OpenGameArt, Kenney) and `asset-search` for CC0 sound packs, ambience, and music loops.
   - Save all raw downloads and extracted packs into `assets/_raw/` (never directly into `assets/`).

3. **Step 2 — Deterministic Code Generation Fallback (`asset-harmonizer` + `libresprite`):**
   - Only generate from scratch when `sfxmint`, `assetmcp`, and `asset-search` return no suitable CC0 match:
     - **Bespoke 2D sprites, icons & props:** Write clean `<svg>` markup (optionally using `{{palette[0]}}` / `{{outline}}` tokens) and call `render_svg_sprite` (`resvg-py` / `CairoSVG`, `4x` supersampled, `skip_rembg=True`), or call `generate_procedural_sprite` (`tileset_noise` with `fbm`/`worley`/`warped`/`brick`/`wood`/`autotile`, `cellular_foliage`, `particle_burst`, `ui_frame`). Use `libresprite` (`run_script`) for manual pixel edits.
     - **Bespoke SFX:** Call `generate_retro_sfx` (`pyfxr` presets `pickup`..`custom`, plus `arpeggio`, `fanfare`, `ui_confirm`, `ui_cancel`, and `variations`) for arcade/UI cues, or `generate_foley_sfx` (NumPy/SciPy modal/physical synthesis with `material`, `biome`, `intensity`, `loopable`, and `variations`) for organic foley/ambience.
     - Pass `auto_harmonize=True` (with `manifest_path`) to chain generated outputs directly through harmonization.

4. **Step 3 — Mandatory Harmonization, Expansion & Audit Gate:**
   - Never place raw downloaded or generated files straight into `assets/`.
   - Every downloaded or generated audio clip **must** pass through `harmonize_audio` / `batch_harmonize_audio` (in-memory `pyloudnorm` LUFS + `Pedalboard` DSP + 4× oversampled true-peak protection).
   - Every sprite **must** pass through `harmonize_sprite` / `batch_harmonize_sprites` (or `harmonize_spritesheet` for animated sheets with shared union-bbox alignment).
   - Use companion tools when needed: `pack_sprite_atlas` (MaxRects + 1px edge extrusion for Flame/Godot/Phaser), `generate_normal_map` (2D tangent-space normals), and `create_preview_sheet` (checkerboard QA contact sheet with `return_preview=True`).
   - The project **must** pass `audit_asset_compliance` (`passed: true`) before completing any asset task.
   - For Flutter projects, sync `pubspec.yaml` asset declarations via `flutter` MCP tools after harmonization.

5. **Docker lifecycle:**
   - If `asset-harmonizer` fails, inspect `docker compose -f "C:\Users\elect\Documents\Custom MCP Tools\Asset Harmonizer\docker-compose.yml" ps` and recover with `up -d` / `up -d --build`.
   - If `asset-search`, `libresprite`, or `assetmcp` fails, inspect `docker compose -f C:\Users\elect\tools\asset-pipeline-docker\docker-compose.yml" ps` and recover with `up -d` / `up -d --build`.
