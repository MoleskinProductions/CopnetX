from __future__ import annotations
from typing import Optional
import hashlib

def hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()

def changed(prev_hash: Optional[str], s: str, min_chars: int = 12) -> tuple[bool, str]:
    s_norm = (s or "").strip()
    if len(s_norm) < min_chars:
        return False, prev_hash or ""
    h = hash_text(s_norm)
    return (prev_hash != h), h
