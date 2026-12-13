from __future__ import annotations

import json
import os
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from PIL import Image


@contextmanager
def atomic_temp_path(target_path: Path) -> Iterator[Path]:
    """Yield an extension-preserving sibling temp path and atomically commit via os.replace()."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stem = target.stem or "file"
    suffix = target.suffix
    pid = os.getpid()
    tid = threading.get_ident()
    nonce = uuid.uuid4().hex[:8]
    tmp = target.parent / f".{stem}.{pid}.{tid}.{nonce}.tmp{suffix}"
    try:
        yield tmp
        if tmp.exists():
            os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def atomic_write_bytes(target_path: Path, data: bytes) -> Path:
    """Atomically write raw bytes to target_path."""
    with atomic_temp_path(target_path) as tmp:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    return target_path


def atomic_write_text(target_path: Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to target_path."""
    return atomic_write_bytes(target_path, text.encode(encoding))


def atomic_write_json(target_path: Path, payload: Any, indent: int = 2) -> Path:
    """Atomically write JSON to target_path."""
    return atomic_write_text(target_path, json.dumps(payload, indent=indent))


def atomic_save_image(
    target_path: Path,
    img: Image.Image,
    fmt: str | None = None,
    **save_kwargs: Any,
) -> Path:
    """Atomically save a Pillow Image via an extension-preserving temp file."""
    with atomic_temp_path(target_path) as tmp:
        kwargs = dict(save_kwargs)
        if fmt:
            kwargs["format"] = fmt
        img.save(tmp, **kwargs)
    return target_path
