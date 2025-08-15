from __future__ import annotations
from typing import Dict, Any
from .shared import simple_chain

REASONER_SYS = (
    "You are the Reasoner, orchestrating the multi-agent pass. "
    "Fuse transcript semantics with Vision/Structure outputs. "
    "Create sticky-note ('note') and netbox labels and attach them to relevant nodes. "
    "Output a final, consistent JSON graph, or a list of targeted follow-ups if confidence is low."
)

def build_chain(model: str):
    return simple_chain(model, REASONER_SYS)
