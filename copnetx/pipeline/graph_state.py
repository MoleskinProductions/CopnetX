from __future__ import annotations
from typing import Dict, Any, List
from pydantic import BaseModel, Field
from ..types.schemas import FrameObservation, GraphDoc, NodeItem, EdgeItem, NoteItem

class GlobalState(BaseModel):
    frames: List[FrameObservation] = Field(default_factory=list)
    graph: GraphDoc = GraphDoc(nodes=[], edges=[], notes=[])
    pending_queries: List[str] = Field(default_factory=list)
    discrepancy_report: List[str] = Field(default_factory=list)
    confidence: float = 0.0
