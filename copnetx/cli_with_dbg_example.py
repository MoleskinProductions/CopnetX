from __future__ import annotations
import typer
from pathlib import Path
from rich import print
import orjson as json
from .config import Cfg
from .tools.video_sampler import sample_frames
from .tools.persistence import save_graph
from .pipeline.langgraph_flow import run_flow
from .debug.cli_debug import dbg as dbg_app

app = typer.Typer(help="copnetx – Houdini Copernicus node network extractor")
app.add_typer(dbg_app, name="dbg")

@app.command()
def sample(video: str, out: str = ".copnetx/frames", fps: float = 2.0, ffmpeg_cmd: str = "ffmpeg"):
    for i, path in sample_frames(video, out, fps=fps, ffmpeg_cmd=ffmpeg_cmd):
        print(f"[green]Saved frame {i}[/green]: {path}")
    print("[bold cyan]Done.[/bold cyan]")

@app.command()
def run(
    video: str,
    nodes: str,
    srt: str = "",
    config: str = "config.yaml",
    out_graph: str = "graph.json",
    rois: str = "",
    debug: bool = False,
    debug_frames: int = 50,
):
    cfg = Cfg.load(config)
    models = {
        "vision": cfg.get("agents.vision_model", "qwen2-vl:7b"),
        "structure": cfg.get("agents.structure_model", "llama3.1:8b"),
        "harmonizer": cfg.get("agents.harmonizer_model", "llama3.1:8b"),
        "reasoner": cfg.get("agents.reasoner_model", "llama3.1:8b"),
    }
    fps = float(cfg.get("video.fps", 2.0))
    frames_dir = Path(cfg.get("paths.workdir", ".copnetx")) / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    with open(nodes, "rb") as f:
        nodes_db = json.loads(f.read())

    result = run_flow(models, nodes_db, video, fps, str(frames_dir), srt, rois_path=(rois or None), debug=debug, debug_frames=debug_frames)
    save_graph(result.graph, out_graph)
    print(f"[bold green]Wrote:[/bold green] {out_graph}")
