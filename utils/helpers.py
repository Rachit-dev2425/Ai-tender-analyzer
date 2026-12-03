"""Small shared helpers."""
from __future__ import annotations

import hashlib
import re


def file_hash(data: bytes) -> str:
    """Stable SHA-256 id for an uploaded file (used as document id / cache key)."""
    return hashlib.sha256(data).hexdigest()


def short_id(doc_id: str) -> str:
    return doc_id[:8]


def safe_filename(name: str) -> str:
    """Strip path components and odd characters from a user-supplied filename."""
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w.\- ]", "_", name).strip()
    return name or "document.pdf"


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{num_bytes} B"
