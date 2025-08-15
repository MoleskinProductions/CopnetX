from __future__ import annotations
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
from collections import Counter
from difflib import SequenceMatcher

BBox = Tuple[int,int,int,int]

def iou(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax+aw, ay+ah
    bx2, by2 = bx+bw, by+bh
    inter_w = max(0, min(ax2, bx2) - max(ax, bx))
    inter_h = max(0, min(ay2, by2) - max(ay, by))
    inter = inter_w * inter_h
    if inter <= 0: return 0.0
    union = aw*ah + bw*bh - inter
    return inter / max(1.0, union)

def label_sim(a: str, b: str) -> float:
    if not a or not b: return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

STOPWORDS = set([
    "view","name","size","default","type","modified","inside","exporting","copernicus",
    "file","kb","mb","gb","project","recordings","window","pane","new","open"
])

@dataclass
class Track:
    tid: int
    first_seen: int
    last_seen: int
    bbox: BBox
    label_hist: Counter = field(default_factory=Counter)
    conf_sum: float = 0.0
    conf_n: int = 0
    misses: int = 0

    def add(self, frame_idx: int, bbox: BBox, label: Optional[str], conf: float):
        self.last_seen = frame_idx
        self.bbox = bbox
        if label:
            self.label_hist[label] += 1
        self.conf_sum += max(0.0, conf)
        self.conf_n += 1
        self.misses = 0

    @property
    def best_label(self) -> Optional[str]:
        if not self.label_hist: return None
        return self.label_hist.most_common(1)[0][0]

    @property
    def avg_conf(self) -> float:
        return self.conf_sum / max(1, self.conf_n)

class TrackManager:
    def __init__(self, iou_thresh: float = 0.25, label_weight: float = 0.3, max_miss: int = 6):
        self.iou_thresh = iou_thresh
        self.label_weight = label_weight
        self.max_miss = max_miss
        self._next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, detections: List[Tuple[BBox, Optional[str], float]], frame_idx: int) -> Dict[int, Tuple[BBox, Optional[str], float]]:
        assigns: Dict[int, int] = {}
        det_used = set()
        track_used = set()
        pairs = []
        for tid, tr in self.tracks.items():
            for j, (bbox, label, conf) in enumerate(detections):
                iou_score = iou(tr.bbox, bbox)
                lab_sim = label_sim(tr.best_label or "", label or "")
                score = 0.7 * iou_score + self.label_weight * lab_sim
                pairs.append((score, tid, j))
        pairs.sort(reverse=True)

        for score, tid, j in pairs:
            if score < self.iou_thresh:
                continue
            if tid in track_used or j in det_used:
                continue
            assigns[j] = tid
            track_used.add(tid)
            det_used.add(j)

        out: Dict[int, Tuple[BBox, Optional[str], float]] = {}
        for j, (bbox, label, conf) in enumerate(detections):
            if j in assigns:
                tid = assigns[j]
                tr = self.tracks[tid]
                tr.add(frame_idx, bbox, label, conf)
                out[tid] = (bbox, label, conf)

        for j, (bbox, label, conf) in enumerate(detections):
            if j in det_used:
                continue
            lab = (label or "").strip().lower()
            if len(lab) < 3 or any(sw in lab for sw in STOPWORDS):
                continue
            tid = self._next_id; self._next_id += 1
            tr = Track(tid=tid, first_seen=frame_idx, last_seen=frame_idx, bbox=bbox)
            tr.add(frame_idx, bbox, label, conf)
            self.tracks[tid] = tr
            out[tid] = (bbox, label, conf)

        dead = []
        for tid, tr in self.tracks.items():
            if tid in track_used:
                continue
            tr.misses += 1
            if tr.misses > self.max_miss:
                dead.append(tid)
        for tid in dead:
            self.tracks.pop(tid, None)

        return out
