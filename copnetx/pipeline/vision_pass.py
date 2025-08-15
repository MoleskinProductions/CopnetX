from __future__ import annotations
from typing import List, Optional
from pathlib import Path
from PIL import Image, ImageDraw
import os
from ..types.schemas import FrameObservation, ParamChange
from ..tools.video_sampler import sample_frames
from ..tools.ui_track import detect_rois, crop, load_rois_from_json, draw_rois
from ..tools.ocr import extract_text
from ..tools.node_tracker import detect_nodes_and_wires
from ..tools.change_detect import changed

def _ensure_dir(p: str | Path):
    Path(p).mkdir(parents=True, exist_ok=True)

def run_vision_pass(
    video_path: str,
    out_frames_dir: str,
    fps: float,
    rois_path: Optional[str] = None,
    debug: bool = False,
    debug_frames: int = 50,
) -> List[FrameObservation]:
    observations: List[FrameObservation] = []
    prev_params_hash: Optional[str] = None

    MAX_W = int(os.getenv("COPNETX_MAX_WIDTH", "1920"))
    dbg_dir = Path(os.getenv("COPNETX_DEBUG_DIR", ".copnetx/debug"))
    if debug:
        _ensure_dir(dbg_dir)

    for idx, frame_path in sample_frames(video_path, out_frames_dir, fps=fps):
        with Image.open(frame_path) as im:
            if im.width > MAX_W:
                h = int(im.height * (MAX_W / im.width))
                im = im.resize((MAX_W, h), Image.Resampling.LANCZOS)

            rois = detect_rois(im)
            if rois_path and os.path.exists(rois_path):
                try:
                    rois = load_rois_from_json(rois_path, im)
                except Exception as e:
                    print(f"[warn] failed to load ROIs from {rois_path}: {e}")

            if debug and idx < debug_frames:
                draw_rois(im, rois).save(dbg_dir / f"frame_{idx:05d}_rois.png")

            net_img = crop(im, rois.get("network", (0, 0, im.width, im.height)))
            prm_img = crop(im, rois.get("params", (0, 0, 0, 0)))

            if net_img.width < 32 or net_img.height < 16:
                nodes, wires = [], []
            else:
                nodes, wires = detect_nodes_and_wires(net_img)

            if debug and idx < debug_frames:
                ov = net_img.convert("RGB").copy()
                d = ImageDraw.Draw(ov)
                for n in nodes:
                    x, y, w, h = n.bbox
                    d.rectangle([x, y, x+w, y+h], outline=255, width=2)
                    d.text((x, max(0, y-12)), f"{n.label_text} {int(n.confidence)}", fill=255)
                ov.save(dbg_dir / f"frame_{idx:05d}_net_overlay.png")
                net_img.save(dbg_dir / f"frame_{idx:05d}_net_crop.png")
                if prm_img.width > 1 and prm_img.height > 1:
                    prm_img.save(dbg_dir / f"frame_{idx:05d}_params_crop.png")

            pchanges: List[ParamChange] = []
            if prm_img.width > 1 and prm_img.height > 1:
                o = extract_text(prm_img, psm=6, oem=3, lang="eng", grayscale=True)
                txt = o.get("text", "")
                is_changed, prev_params_hash = changed(prev_params_hash, txt, min_chars=10)
                if is_changed:
                    pchanges.append(ParamChange(key="__pane_text__", value=txt, confidence=o.get("confidence", 0.0)))

            obs = FrameObservation(
                frame_index=idx,
                t_sec=idx / fps if fps > 0 else 0.0,
                ui_regions=rois,
                nodes=nodes,
                wires=wires,
                param_changes=pchanges,
                events=[],
            )
            observations.append(obs)
    return observations
