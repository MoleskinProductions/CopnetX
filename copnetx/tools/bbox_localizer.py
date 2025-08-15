from __future__ import annotations
from typing import Dict, Tuple
import orjson as json

BBox = Tuple[int, int, int, int]

def load_rois_from_json(path: str) -> Dict[str, BBox]:
    with open(path, "rb") as f:
        data = json.loads(f.read())
    # Expect: {"network": [x,y,w,h], "params": [x,y,w,h], ...}
    out = {}
    for k, v in data.items():
        out[k] = tuple(int(x) for x in v)  # type: ignore
    return out
