from __future__ import annotations

import glob
import os
import re
import shutil
from pathlib import Path

from asset_harmonizer.errors import UNMOUNTED_PATH, HarmonizerError

_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{3}$|^#?[0-9a-fA-F]{6}$")
_WIN_ABS_RE = re.compile(r"^[A-Za-z]:[/\\]")
_POSIX_DRV_RE = re.compile(r"^/(?:mnt/)?[A-Za-z]/")


def get_mounted_roots() -> list[tuple[str, str]]:
    """Return configured (host_root, container_root) pairs sorted longest host prefix first."""
    pairs: list[tuple[str, str]] = []
    host_raw = os.environ.get("HOST_WORKSPACE_ROOT", "").strip().strip('"').strip("'")
    cont_raw = os.environ.get("CONTAINER_WORKSPACE_ROOT", "/workspace").strip().strip('"').strip("'")
    if host_raw:
        pairs.append((host_raw.replace("\\", "/").rstrip("/"), cont_raw.rstrip("/") or "/workspace"))

    extra = os.environ.get("WORKSPACE_ROOTS", "").strip().strip('"').strip("'")
    if extra:
        for entry in extra.split(";"):
            entry = entry.strip()
            if not entry or "=" not in entry:
                continue
            h_part, c_part = entry.split("=", 1)
            h_norm = h_part.strip().strip('"').strip("'").replace("\\", "/").rstrip("/")
            c_norm = c_part.strip().strip('"').strip("'").rstrip("/")
            if h_norm and c_norm:
                pairs.append((h_norm, c_norm))

    # Deduplicate keeping longest host prefixes first
    seen: set[tuple[str, str]] = set()
    unique: list[tuple[str, str]] = []
    for h, c in sorted(pairs, key=lambda x: len(x[0]), reverse=True):
        key = (h.lower(), c)
        if key not in seen:
            seen.add(key)
            unique.append((h, c))
    return unique


def _host_candidates(host_norm: str) -> list[str]:
    cands = [host_norm]
    if len(host_norm) >= 2 and host_norm[1] == ":":
        drv = host_norm[0].lower()
        tail = host_norm[2:]
        cands.append(f"/{drv}{tail}")
        cands.append(f"/mnt/{drv}{tail}")
    return cands


def translate_path(path_str: str) -> str:
    """Map host workspace paths (Windows or POSIX) into mounted container paths.

    Raises HarmonizerError(UNMOUNTED_PATH) if a host absolute path is outside all mounted roots.
    """
    if not path_str:
        return path_str
    s = path_str.strip()
    if _HEX_RE.fullmatch(s):
        return s

    roots = get_mounted_roots()
    norm = s.replace("\\", "/")

    # Already inside a mounted container root (or running directly on host where container_root == host)
    for _, container_root in roots:
        if norm == container_root or norm.startswith(container_root + "/"):
            return norm

    norm_low = norm.lower()
    for host_norm, container_root in roots:
        for cand in _host_candidates(host_norm):
            cand_low = cand.lower()
            if norm_low == cand_low:
                return container_root
            if norm_low.startswith(cand_low + "/"):
                rel = norm[len(cand) :].lstrip("/")
                return f"{container_root}/{rel}" if rel else container_root

    # Reject unmounted Windows/WSL host paths rather than creating stray /app/c: dirs in container
    if os.name != "nt" and (_WIN_ABS_RE.match(s) or _POSIX_DRV_RE.match(norm)):
        mounted_desc = [f"{h} -> {c}" for h, c in roots]
        raise HarmonizerError(
            UNMOUNTED_PATH,
            (
                f"Host path '{path_str}' is outside all mounted Docker workspace roots. "
                f"Mount it via HOST_WORKSPACE_ROOT or WORKSPACE_ROOTS in docker-compose.yml/.env. "
                f"Configured roots: {mounted_desc}"
            ),
            details={
                "path": path_str,
                "mounted_roots": [{"host": h, "container": c} for h, c in roots],
            },
        )
    return s


def find_binary(name: str) -> str:
    """Resolve CLI binary from PATH or standard user-local install paths."""
    found = shutil.which(name)
    if found:
        return found
    if name == "magick":
        conv = shutil.which("convert")
        if conv:
            return conv
    home = Path.home()
    local_app = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
    exe = f"{name}.exe" if os.name == "nt" and not name.endswith(".exe") else name
    candidates = [
        local_app / "Microsoft" / "WinGet" / "Links" / exe,
        home / "tools" / "bin" / "imagemagick" / exe,
        home / "tools" / "bin" / "libresprite" / exe,
    ]
    for pattern in (
        str(local_app / "Microsoft" / "WinGet" / "Packages" / "Gyan.FFmpeg*" / "*" / "bin" / exe),
        str(home / "tools" / "bin" / "*" / exe),
        str(home / "tools" / "bin" / "*" / "*" / exe),
        rf"C:\Program Files\ImageMagick*\{exe}",
    ):
        candidates.extend(Path(p) for p in glob.glob(pattern))
    for path in candidates:
        if path.is_file():
            return str(path)
    raise FileNotFoundError(f"Required binary '{name}' not found on PATH or user tool paths.")


def _ensure_ffmpeg_env() -> tuple[str, str]:
    ffmpeg_bin = find_binary("ffmpeg")
    ffprobe_bin = find_binary("ffprobe")
    bin_dir = str(Path(ffmpeg_bin).parent)
    if bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("FFMPEG_PATH", ffmpeg_bin)
    return ffmpeg_bin, ffprobe_bin
