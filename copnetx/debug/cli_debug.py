from __future__ import annotations
import typer, os, orjson as json
from pathlib import Path
from typing import List, Optional, Tuple
from PIL import Image, ImageDraw
from ..tools.ui_track import detect_rois, load_rois_from_json, crop, draw_rois
from ..tools.node_tracker import detect_nodes_and_wires
from ..tools.video_sampler import sample_frames
from ..tools.tracker import TrackManager
from ..types.schemas import NodeItem

dbg = typer.Typer(help="Debug utilities for stepwise diagnosis")

def _ensure_dir(p: str | Path):
    Path(p).mkdir(parents=True, exist_ok=True)

@dbg.command()
def roi(frames_dir: str = typer.Option(".copnetx/frames", help="Frames root"),
        frame: int = typer.Option(0, help="Frame index to visualize"),
        rois: str = typer.Option("", help="Optional rois.json path"),
        out: str = typer.Option(".copnetx/debug", help="Output folder")):
    _ensure_dir(out)
    frames = sorted([f for f in os.listdir(frames_dir) if f.endswith(".png")])
    if not frames:
        typer.echo("[roi] no frames found")
        raise typer.Exit(code=1)
    f = frames[min(frame, len(frames)-1)]
    im = Image.open(Path(frames_dir) / f)
    r = detect_rois(im)
    if rois and os.path.exists(rois):
        r = load_rois_from_json(rois, im)
    draw_rois(im, r).save(Path(out) / f"roi_{frame:05d}.png")
    typer.echo(f"[roi] wrote {Path(out) / f'roi_{frame:05d}.png'}; regions={r}")

@dbg.command()
def ocr(frames_dir: str = typer.Option(".copnetx/frames", help="Frames root"),
        frames: List[int] = typer.Argument(None),
        rois: str = typer.Option("", help="rois.json"),
        out: str = typer.Option(".copnetx/debug", help="Output folder")):
    _ensure_dir(out)
    allf = sorted([f for f in os.listdir(frames_dir) if f.endswith(".png")])
    if not allf:
        typer.echo("[ocr] no frames found"); raise typer.Exit(code=1)
    if not frames:
        frames = [0]
    for idx in frames:
        f = allf[min(idx, len(allf)-1)]
        im = Image.open(Path(frames_dir) / f)
        r = detect_rois(im)
        if rois and os.path.exists(rois):
            r = load_rois_from_json(rois, im)
        net = crop(im, r.get("network", (0,0,im.width,im.height)))
        nodes, wires = detect_nodes_and_wires(net)
        # overlay
        ov = net.convert("RGB").copy(); d = ImageDraw.Draw(ov)
        for n in nodes:
            x,y,w,h = n.bbox
            d.rectangle([x,y,x+w,y+h], outline=255, width=2)
            d.text((x, max(0,y-12)), f"{n.label_text} {int(n.confidence)}", fill=255)
        ov.save(Path(out) / f"ocr_{idx:05d}.png")
        # jsonl dets
        rec = {"frame": idx, "dets": [{"bbox": n.bbox, "text": n.label_text, "conf": n.confidence} for n in nodes]}
        with open(Path(out) / "detections.jsonl", "ab") as fp:
            fp.write(json.dumps(rec) + b"\n")
        typer.echo(f"[ocr] frame={idx} dets={len(nodes)} -> {Path(out) / f'ocr_{idx:05d}.png'}")

@dbg.command()
def tracks(frames_dir: str = typer.Option(".copnetx/frames", help="Frames root"),
           start: int = typer.Option(0, help="Start frame index"),
           end: int = typer.Option(50, help="End frame index (inclusive)"),
           rois: str = typer.Option("", help="rois.json"),
           iou_thresh: float = typer.Option(0.10, help="Tracker IoU threshold"),
           max_miss: int = typer.Option(20, help="Max frames to keep missing tracks alive"),
           out: str = typer.Option(".copnetx/debug", help="Output folder")):
    _ensure_dir(out)
    allf = sorted([f for f in os.listdir(frames_dir) if f.endswith(".png")])
    if not allf:
        typer.echo("[tracks] no frames found"); raise typer.Exit(code=1)
    end = min(end, len(allf)-1)
    from ..tools.tracker import TrackManager
    tm = TrackManager(iou_thresh=iou_thresh, label_weight=0.3, max_miss=max_miss)
    for idx in range(start, end+1):
        f = allf[idx]; im = Image.open(Path(frames_dir) / f)
        r = detect_rois(im)
        if rois and os.path.exists(rois):
            r = load_rois_from_json(rois, im)
        net = crop(im, r.get("network", (0,0,im.width,im.height)))
        nodes,_ = detect_nodes_and_wires(net)
        dets = [(n.bbox, n.label_text, float(n.confidence or 0.0)) for n in nodes if n.bbox]
        tm.update(dets, idx)
        typer.echo(f"[tracks] frame={idx} dets={len(dets)} tracks={len(tm.tracks)}")
    # dump CSV
    csv = Path(out) / "tracks.csv"
    with open(csv, "w", encoding="utf-8") as fp:
        fp.write("tid,best_label,first_seen,last_seen,avg_conf,bx,by,bw,bh\n")
        for tid,tr in tm.tracks.items():
            x,y,w,h = tr.bbox or (0,0,0,0)
            fp.write(f"{tid},{(tr.best_label or '').replace(',', ' ')},{tr.first_seen},{tr.last_seen},{tr.avg_conf:.2f},{x},{y},{w},{h}\n")
    typer.echo(f"[tracks] wrote {csv}")

@dbg.command()
def structure(video: str = typer.Option(..., help="Path to input mp4"),
              rois: str = typer.Option("", help="rois.json"),
              fps: float = typer.Option(2.0, help="fps sampling"),
              frames_dir: str = typer.Option(".copnetx/frames", help="frames dir"),
              out: str = typer.Option(".copnetx/debug/structure_nodes.json", help="output nodes json")):
    Path(frames_dir).mkdir(parents=True, exist_ok=True)
    # sample frames fresh
    for idx, fpath in sample_frames(video, frames_dir, fps=fps):
        if idx >= 50: break  # quick pass
    # run detections + tracking, registry-agnostic
    allf = sorted([f for f in os.listdir(frames_dir) if f.endswith(".png")])[80:180]
    from ..tools.tracker import TrackManager
    tm = TrackManager(iou_thresh=float(os.getenv("COPNETX_IOU_THRESH","0.10")),
                      label_weight=0.3,
                      max_miss=int(os.getenv("COPNETX_MAX_MISS","20")))
    for idx,f in enumerate(allf):
        im = Image.open(Path(frames_dir) / f)
        r = detect_rois(im)
        if rois and os.path.exists(rois):
            r = load_rois_from_json(rois, im)
        net = crop(im, r.get("network", (0,0,im.width,im.height)))
        nodes,_ = detect_nodes_and_wires(net)
        dets = [(n.bbox, n.label_text, float(n.confidence or 0.0)) for n in nodes if n.bbox]
        tm.update(dets, idx)
    nodes_out = []
    for tid,tr in tm.tracks.items():
        x,y,w,h = tr.bbox or (0,0,0,0)
        nodes_out.append({"uid": str(tid),
                          "name": tr.best_label or f"node_{tid}",
                          "bbox": [x,y,w,h],
                          "life": [tr.first_seen, tr.last_seen],
                          "confidence": tr.avg_conf})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(json.dumps(nodes_out, option=json.OPT_INDENT_2))
    typer.echo(f"[structure] wrote {out} with {len(nodes_out)} nodes")
