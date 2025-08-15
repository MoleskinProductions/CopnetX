from __future__ import annotations
import typer
from pathlib import Path
from rich import print
import orjson as json
from .config import Cfg
from .tools.video_sampler import sample_frames
from .tools.persistence import save_graph
from .pipeline.langgraph_flow import run_flow
# add these two lines near the top of copnetx/cli.py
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
    video: str = typer.Option(..., help="Path to input mp4"),
    nodes: str = typer.Option(..., help="Path to cop_nodes_agentic_v3.json (or harmonized tags json)"),
    srt: str = typer.Option("", help="Optional .srt transcript"),
    config: str = typer.Option("config.yaml", help="Config file"),
    out_graph: str = typer.Option("graph.json", help="Output graph path"),
    rois: str = typer.Option("", help="Optional ROI json with {network:[x,y,w,h], params:[x,y,w,h]}"),
    debug: bool = typer.Option(False, help="Write ROI + detection overlay images to .copnetx/debug"),
    debug_frames: int = typer.Option(50, help="Limit number of debug frames saved"),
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
