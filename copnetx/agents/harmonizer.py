from __future__ import annotations
from typing import Dict, Any
from .shared import simple_chain

HARMONIZER_SYS = (
    "You are the Harmonizer. Compare Vision vs Structure manifests. "
    "Flag divergences, request targeted re-checks, and produce a discrepancy report. "
    "Never duplicate facts; point to disagreements and propose next sampling/densification steps."
)

def build_chain(model: str):
    return simple_chain(model, HARMONIZER_SYS)
