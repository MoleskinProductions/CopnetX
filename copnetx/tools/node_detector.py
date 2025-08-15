from __future__ import annotations
from typing import List, Tuple
import numpy as np
import cv2

BBox = Tuple[int,int,int,int]

def _nms(boxes: List[BBox], iou_thresh: float = 0.50) -> List[BBox]:
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.float32)
    x1, y1, w, h = b[:,0], b[:,1], b[:,2], b[:,3]
    x2, y2 = x1 + w, y1 + h
    scores = w * h  # use area as score; simple but effective here
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        union = (w[i]*h[i]) + (w[order[1:]]*h[order[1:]]) - inter + 1e-6
        iou = inter / union
        order = order[1:][iou < iou_thresh]
    return [boxes[i] for i in keep]

def detect_node_boxes(rgb: np.ndarray) -> List[BBox]:
    """Detect candidate Houdini node boxes in the network crop using classical CV.
    Steps: grayscale -> bilateral -> Canny -> dilate -> contours -> geometric filters -> NMS.
    """
    H, W = rgb.shape[:2]
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.bilateralFilter(g, d=5, sigmaColor=40, sigmaSpace=40)
    edges = cv2.Canny(g, 50, 150)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[BBox] = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 60 or h < 30:      # too small to be a node
            continue
        if w > 0.95*W or h > 0.95*H:  # likely the whole panel
            continue
        area = cv2.contourArea(c)
        rect_area = float(w*h)
        if rect_area <= 0:
            continue
        rectangularity = area / rect_area
        if rectangularity < 0.55:
            continue
        ar = w / float(h)
        if ar < 0.8 or ar > 8.0:
            continue
        boxes.append((x, y, w, h))

    return _nms(boxes, iou_thresh=0.50)
