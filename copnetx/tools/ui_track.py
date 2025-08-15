from __future__ import annotations
from typing import Dict, Tuple
from PIL import Image, ImageDraw
import json

BBox = Tuple[int,int,int,int]

def _clamp_bbox(W: int, H: int, bbox: BBox) -> BBox:
    x, y, w, h = bbox
    x = max(0, min(int(x), W))
    y = max(0, min(int(y), H))
    w = max(0, min(int(w), W - x))
    h = max(0, min(int(h), H - y))
    return (x, y, w, h)
def _to_bbox(val, W, H):
    # allow [x,y,w,h] in pixels OR [fx,fy,fw,fh] as 0..1 fractions
    x,y,w,h = val
    is_frac = all(isinstance(t,(int,float)) and 0 <= t <= 1 for t in (x,y,w,h))
    if is_frac:
        x = int(x * W); y = int(y * H); w = int(w * W); h = int(h * H)
    else:
        x = int(x); y = int(y); w = int(w); h = int(h)
    return _clamp_bbox(W, H, (x,y,w,h))

def load_rois_from_json(path: str, img: Image.Image) -> Dict[str, BBox]:
    W, H = img.size
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "regions" in data:
        data = data["regions"]
    out = {}
    for k in ("network", "params"):
        if k in data and isinstance(data[k], (list, tuple)) and len(data[k]) == 4:
            out[k] = _to_bbox(data[k], W, H)
    if "network" not in out:
        out["network"] = (0, 0, W, H)
    if "params" not in out:
        out["params"] = (0, 0, 0, 0)
    return out


def detect_rois(img: Image.Image) -> Dict[str, BBox]:
    W, H = img.size
    nw = max(1, int(W * 0.65))
    pw = max(0, W - nw)
    network = _clamp_bbox(W, H, (0, 0, nw, H))
    params  = _clamp_bbox(W, H, (nw, 0, pw, H))
    if network[2] < 32 or network[3] < 32:
        network = (0, 0, W, H)
        params  = (0, 0, 0, 0)
    return {"network": network, "params": params}

def crop(img: Image.Image, bbox: BBox) -> Image.Image:
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return img.crop((0, 0, 1, 1))
    return img.crop((x, y, x + w, y + h))

def draw_rois(img: Image.Image, rois: Dict[str, BBox]) -> Image.Image:
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for name, (x, y, w, h) in rois.items():
        if w <= 0 or h <= 0:
            continue
        d.rectangle([x, y, x + w, y + h], outline=255, width=3)
        d.text((x + 4, max(0, y - 14)), name, fill=255)
    return out
