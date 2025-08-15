from __future__ import annotations
from typing import List, Tuple
import srt, datetime

def load_srt(path: str):
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    subs = list(srt.parse(content))
    # Return as list of (start_sec, end_sec, text)
    triples: List[Tuple[float, float, str]] = []
    for s in subs:
        start = s.start.total_seconds()
        end = s.end.total_seconds()
        triples.append((start, end, s.content))
    return triples

def align_frame_to_subtitle(t: float, triples: List[Tuple[float, float, str]]) -> List[str]:
    return [text for (a, b, text) in triples if a <= t <= b]
