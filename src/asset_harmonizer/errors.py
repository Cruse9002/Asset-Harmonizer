from __future__ import annotations

from typing import Any

UNMOUNTED_PATH = "UNMOUNTED_PATH"
FILE_NOT_FOUND = "FILE_NOT_FOUND"
EMPTY_ALPHA_MASK = "EMPTY_ALPHA_MASK"
ATLAS_OVERFLOW = "ATLAS_OVERFLOW"
INVALID_MANIFEST = "INVALID_MANIFEST"
UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
INVALID_PARAMETER = "INVALID_PARAMETER"
PALETTE_EMPTY = "PALETTE_EMPTY"
PROCESSING_FAILED = "PROCESSING_FAILED"


class HarmonizerError(Exception):
    """Typed exception carrying a machine-readable error_code for MCP tool recovery."""

    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details: dict[str, Any] = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "message": self.message,
            "details": self.details,
        }

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"
