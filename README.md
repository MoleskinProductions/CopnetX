# copnetx

A scaffolding for a Houdini Copernicus node network extractor using a LangGraph/LangChain multi-agent workflow orchestrated over Ollama.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .  # or: pip install -r requirements.txt
copnetx --help
```

## Inputs

- `video`: path to an mp4
- `srt`:   path to a .srt transcript (optional)
- `nodes`: path to your `cop_nodes_agentic_v3.json`

## Outputs

- `graph.json`: NetworkX node-link JSON with sticky-note and netbox semantics
- Logs and intermediate observations under `.copnetx/`
