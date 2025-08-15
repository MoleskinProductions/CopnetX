from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Tuple, Literal, Any
import time

BBox = Tuple[int, int, int, int]  # x, y, w, h

class Port(BaseModel):
    name: str
    dtype: str
    index: int

class NodeObservation(BaseModel):
    local_id: str
    label_text: Optional[str] = None
    node_type: Optional[str] = None
    bbox: Optional[BBox] = None
    confidence: float = 0.0
    in_ports: List[Port] = Field(default_factory=list)
    out_ports: List[Port] = Field(default_factory=list)

class ParamChange(BaseModel):
    key: str
    value: Any
    bbox: Optional[BBox] = None
    confidence: float = 0.0

class FrameObservation(BaseModel):
    frame_index: int
    t_sec: float
    cursor_xy: Optional[Tuple[int, int]] = None
    ui_regions: Dict[str, BBox] = Field(default_factory=dict)  # e.g., {"network": (x,y,w,h)}
    nodes: List[NodeObservation] = Field(default_factory=list)
    wires: List[Tuple[str, str]] = Field(default_factory=list)  # connections via local_ids
    param_changes: List[ParamChange] = Field(default_factory=list)
    events: List[str] = Field(default_factory=list)

class NodeItem(BaseModel):
    uid: str
    name: Optional[str] = None
    node_type: Optional[str] = None
    ports_in: List[Port] = Field(default_factory=list)
    ports_out: List[Port] = Field(default_factory=list)
    position: Optional[Tuple[int, int]] = None
    bbox: Optional[BBox] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    life: Tuple[int, int] | None = None  # first_seen, last_seen
    confidence: float = 0.0

class EdgeItem(BaseModel):
    source: str
    target: str
    etype: Literal["wire", "note", "netbox"] = "wire"
    label: Optional[str] = None
    attributes: Dict[str, Any] = Field(default_factory=dict)

class NoteItem(BaseModel):
    uid: str
    text: str
    bbox: Optional[BBox] = None
    attached_to: List[str] = Field(default_factory=list)

class GraphDoc(BaseModel):
    nodes: List[NodeItem]
    edges: List[EdgeItem]
    notes: List[NoteItem] = Field(default_factory=list)
    meta: Dict[str, Any] = Field(default_factory=lambda: {"created_at": time.time()})

    def to_node_link(self) -> Dict:
        # Convert to a NetworkX-ish node-link format
        return {
            "directed": True,
            "multigraph": False,
            "graph": self.meta,
            "nodes": [n.model_dump() for n in self.nodes],
            "links": [e.model_dump() for e in self.edges],
            "notes": [x.model_dump() for x in self.notes],
        }
