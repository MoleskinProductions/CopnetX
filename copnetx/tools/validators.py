from __future__ import annotations
from typing import Dict, List, Tuple
from ..types.schemas import NodeItem, EdgeItem

def validate_port_compatibility(nodes: Dict[str, NodeItem], edges: List[EdgeItem], cop_nodes_db: dict) -> List[str]:
    """Use port signatures from cop_nodes_agentic_v3.json to flag impossible connections."""
    issues = []
    # TODO: Implement once the real schema of cop_nodes_agentic_v3.json is finalized.
    return issues

def run_validation_hooks(nodes: Dict[str, NodeItem], edges: List[EdgeItem], hooks: dict) -> List[str]:
    """Run per-node hooks to sanity-check common mistakes."""
    return []
