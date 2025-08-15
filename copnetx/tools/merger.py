from __future__ import annotations
from typing import Dict, List
from ..types.schemas import NodeItem, EdgeItem, FrameObservation

def merge_observations(obs: List[FrameObservation]) -> Dict[str, NodeItem]:
    """
    Collapse per-frame node observations into persistent NodeItems.

    TODO:
      - Track identities across frames
      - Consolidate bbox/position over time
      - Aggregate parameter changes
    """
    return {}
