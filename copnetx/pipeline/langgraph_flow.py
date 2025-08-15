from __future__ import annotations
from typing import Dict, List
from langgraph.graph import StateGraph, END
from .graph_state import GlobalState
from ..pipeline.vision_pass import run_vision_pass
from ..tools.srt_loader import load_srt, align_frame_to_subtitle
from ..types.schemas import NodeItem, EdgeItem, NoteItem
from ..tools.tracker import TrackManager
from ..tools.node_id_resolver import build_registry, resolve_label
import os

MATCH_THRESH = float(os.getenv("COPNETX_MATCH_THRESH", "0.40"))
OCR_MIN_CONF = float(os.getenv("COPNETX_OCR_CONF_MIN", "28"))
IOU_THRESH   = float(os.getenv("COPNETX_IOU_THRESH", "0.10"))
MAX_MISS     = int(os.getenv("COPNETX_MAX_MISS", "20"))
RECALL_FIRST = False  # for this pass only


def build_flow(models: Dict[str, str],
               nodes_db: dict,
               video_path: str,
               fps: float,
               frames_dir: str,
               srt_path: str = "",
               rois_path: str | None = None,
               debug: bool = False,
               debug_frames: int = 50) -> StateGraph:
    g = StateGraph(GlobalState)
    triples: List[tuple[float, float, str]] = []
    if srt_path:
        try:
            triples = load_srt(srt_path)
        except Exception as e:
            print(f"[warn] Failed to load SRT: {e}")
    REGISTRY: List[str] | None = None

    def vision_step(state: GlobalState) -> GlobalState:
        if not state.frames:
            state.frames = run_vision_pass(video_path, frames_dir, fps=fps, rois_path=rois_path, debug=debug, debug_frames=debug_frames)
        return state

    def structure_step(state: GlobalState) -> GlobalState:
        
        nonlocal REGISTRY
        if REGISTRY is None:
            REGISTRY = build_registry(nodes_db)

        tm = TrackManager(iou_thresh=IOU_THRESH, label_weight=0.3, max_miss=MAX_MISS)

        for fr in state.frames:
            dets = []                           # ← always define
            if not getattr(fr, "nodes", None):  # ← nothing detected this frame
                tm.update(dets, fr.frame_index)
                # optional dbg: print(f"[dbg] frame {fr.frame_index}: dets_in=0")
                continue

            for n in fr.nodes:
                if not n.bbox:
                    continue
                if RECALL_FIRST:
                    if float(n.confidence or 0.0) >= OCR_MIN_CONF:
                        dets.append((n.bbox, n.label_text, float(n.confidence or 0.0)))
                    continue
                node_type, score = resolve_label(n.label_text or "", REGISTRY or [])
                if (score or 0.0) < MATCH_THRESH and (n.confidence or 0.0) < OCR_MIN_CONF:
                    continue
                dets.append((n.bbox, n.label_text, float(n.confidence or 0.0)))

            # optional dbg: print(f"[dbg] frame {fr.frame_index}: dets_in={len(dets)}")
            tm.update(dets, fr.frame_index)
            print(f"[dbg] frame {fr.frame_index}: dets_in={len(dets)}",[d[1] for d in dets[:5]])

        nodes: List[NodeItem] = []
        for tid, tr in tm.tracks.items():
            name = tr.best_label or f"node_{tid}"
            node_type, score = resolve_label(name, REGISTRY or [])
            nodes.append(NodeItem(
                uid=str(tid),
                name=name,
                node_type=node_type,
                bbox=tr.bbox,
                life=(tr.first_seen, tr.last_seen),
                confidence=tr.avg_conf * (0.5 + 0.5*(score or 0.0)),
            ))
        state.graph.nodes = nodes
        state.graph.edges = []
        return state

    def harmonizer_step(state: GlobalState) -> GlobalState:
        if not state.graph.nodes and triples:
            state.discrepancy_report.append("No visual nodes; transcript mentions exist.")
        return state

    def reasoner_step(state: GlobalState) -> GlobalState:
        if not triples or not state.graph.nodes:
            return state
        seen, bits = set(), []
        for fr in state.frames:
            for t in align_frame_to_subtitle(fr.t_sec, triples):
                if t not in seen:
                    seen.add(t); bits.append(t)
        if bits:
            text = "\n".join(bits[:60])
            attach = [n.uid for n in state.graph.nodes[:50]]
            state.graph.notes.append(NoteItem(uid="note_transcript", text=text, attached_to=attach))
        if not any(n.node_type == "netbox" for n in state.graph.nodes):
            nb = NodeItem(uid="netbox_0", name="Transcript Summary", node_type="netbox")
            state.graph.nodes.append(nb)
            for tgt in [n.uid for n in state.graph.nodes if n.uid != nb.uid][:100]:
                state.graph.edges.append(EdgeItem(source=nb.uid, target=tgt, etype="netbox"))
        return state

    g.add_node("vision", vision_step)
    g.add_node("structure", structure_step)
    g.add_node("harmonizer", harmonizer_step)
    g.add_node("reasoner", reasoner_step)
    g.set_entry_point("vision")
    g.add_edge("vision", "structure")
    g.add_edge("structure", "harmonizer")
    g.add_edge("harmonizer", "reasoner")
    g.add_edge("reasoner", END)
    return g

def run_flow(models: Dict[str, str],
             nodes_db: dict,
             video_path: str,
             fps: float,
             frames_dir: str,
             srt_path: str = "",
             rois_path: str | None = None,
             debug: bool = False,
             debug_frames: int = 50) -> GlobalState:
    graph = build_flow(models, nodes_db, video_path, fps, frames_dir, srt_path, rois_path=rois_path, debug=debug, debug_frames=debug_frames)
    app = graph.compile()
    out = app.invoke(GlobalState())
    if isinstance(out, dict):
        out = GlobalState(**out)
    return out
