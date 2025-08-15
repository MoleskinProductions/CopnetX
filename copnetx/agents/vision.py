from __future__ import annotations
from typing import Dict, Any, List
from .shared import simple_chain

VISION_SYS = (
    "You are Vision, a meticulous UI observer for Houdini's Copernicus context. "
    "Track new nodes, wires, parameter changes, cursor movements, and pane shifts. "
    "When text is small or ambiguous, call OCR. When the network view zooms/moves, request node/wire bounding boxes. "
    "Respond with a compact JSON patch of observations for the current frame."
)

def build_chain(model: str):
    return simple_chain(model, VISION_SYS)
