from __future__ import annotations
from pathlib import Path
import orjson as json
from ..types.schemas import GraphDoc

def save_graph(doc: GraphDoc, path: str | Path):
    with open(path, "wb") as f:
        f.write(json.dumps(doc.to_node_link()))
