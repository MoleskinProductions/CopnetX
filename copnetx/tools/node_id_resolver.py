from __future__ import annotations
from typing import Dict, List, Tuple
import re
from difflib import SequenceMatcher

_word = re.compile(r"[a-z0-9]+")

def _norm(s: str) -> str:
    return " ".join(_word.findall((s or "").lower()))

def _best_match(label: str, candidates: List[str], thresh: float = 0.78) -> Tuple[str|None, float]:
    lab = _norm(label)
    best, score = None, 0.0
    for c in candidates:
        r = SequenceMatcher(None, lab, _norm(c)).ratio()
        if r > score:
            best, score = c, r
    return (best if score >= thresh else None, score)

def build_registry(nodes_db: dict) -> List[str]:
    names: List[str] = []
    if isinstance(nodes_db, dict):
        if "nodes" in nodes_db and isinstance(nodes_db["nodes"], list):
            for n in nodes_db["nodes"]:
                if isinstance(n, dict):
                    for k in ("name", "label", "type", "node_type"):
                        if isinstance(n.get(k), str):
                            names.append(n[k])
        else:
            names.extend([k for k in nodes_db.keys() if isinstance(k, str)])
    return sorted(set(names))

def resolve_label(label: str, registry: List[str]) -> Tuple[str|None, float]:
    return _best_match(label, registry)
