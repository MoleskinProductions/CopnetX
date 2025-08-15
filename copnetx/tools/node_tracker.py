from __future__ import annotations
from typing import List, Tuple, Dict
from PIL import Image
import numpy as np
import cv2
import os
from ..types.schemas import NodeObservation
from .node_detector import detect_node_boxes
from .ocr import image_to_data_safe

STOPWORDS = set([
    "view","name","size","default","type","modified","inside","exporting","copernicus",
    "file","kb","mb","gb","project","recordings","window","pane","new","open"
])

def _is_good_label(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if len(t) > 32:
        return False
    alnum = sum(ch.isalnum() for ch in t)
    if alnum < 2 or alnum/len(t) < 0.45:
        return False
    if t.lower() in STOPWORDS:
        return False
    return True

def _ocr_title(rgb: np.ndarray, x: int, y: int, w: int, h: int, up: float = 1.8) -> Tuple[str, float]:
    # OCR only the top band where the node title lives
    Hband = max(12, int(0.18 * h))
    y2 = min(rgb.shape[0], y + Hband)
    x2 = min(rgb.shape[1], x + w)
    if y >= y2 or x >= x2:
        return "", 0.0
    band = rgb[y:y2, x:x2]
    if band.size == 0:
        return "", 0.0
    band = cv2.resize(band, (max(1,int(w*up)), max(1,int((y2-y)*up))), interpolation=cv2.INTER_CUBIC)
    g = cv2.cvtColor(band, cv2.COLOR_RGB2GRAY)
    g = cv2.convertScaleAbs(g, alpha=1.2, beta=10)  # mild contrast pop
    from PIL import Image as PILImage
    pil = PILImage.fromarray(g)
    cfgs = [
        "--oem 3 --psm 7 -c preserve_interword_spaces=1 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_+.-",
        "--oem 3 --psm 6 -c preserve_interword_spaces=1 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_+.-",
    ]
    d = image_to_data_safe(pil, lang="eng", configs=cfgs)
    words = [(t,c) for t,c in zip(d.get("text", []), d.get("conf", [])) if (t or "").strip()]
    if not words:
        return "", 0.0
    text = " ".join(t.strip() for t,_ in words)
    confs = []
    for _,c in words:
        try:
            cval = float(c)
            if cval >= 0: confs.append(cval)
        except Exception:
            pass
    avgc = sum(confs)/max(1,len(confs)) if confs else 0.0
    return text, avgc

def detect_nodes_and_wires(network_img: Image.Image) -> Tuple[List[NodeObservation], List[Tuple[str, str]]]:
    # Convert PIL -> np rgb
    rgb = np.array(network_img.convert("RGB"))
    H, W = rgb.shape[:2]
    if W < 32 or H < 16:
        return [], []

    boxes = detect_node_boxes(rgb)
    nodes: List[NodeObservation] = []

    for (x, y, w, h) in boxes:
        label, conf = _ocr_title(rgb, x, y, w, h, up=float(os.getenv("COPNETX_TITLE_UPSCALE","1.8")))
        if label and not _is_good_label(label):
            # likely UI text; blank but keep the node box
            label, conf = "", 0.0
        lid = f"{(label or 'node')}_{x}_{y}"
        nodes.append(NodeObservation(
            local_id=lid,
            label_text=label or "",
            bbox=(x, y, w, h),
            confidence=conf
        ))

    wires: List[Tuple[str, str]] = []  # wire detection TBD
    return nodes, wires
