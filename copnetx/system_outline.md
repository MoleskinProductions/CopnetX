System plan (no fluff, just the map)
1) Contracts first (data > vibes)
FrameObservation: per sampled frame → UI ROIs, detected nodes (bbox + label + type guess), wires, param edits, cursor, events.

NodeItem / EdgeItem: persistent graph entities with lifetimes, parameters, ports.

GraphDoc: final NetworkX-style node-link JSON + notes (sticky notes) and netbox semantics.

DiscrepancyReport: where Vision vs Structure disagree, with targeted follow-ups.

These are implemented in the scaffold (copnetx/types/schemas.py). Output matches node-link form and leaves room for your “metal_rust_metal.json” fields (I’ll align 1:1 when you drop it in).

2) Tools (deterministic helpers the agents can call)
Video sampler (tools/video_sampler.py): ffmpeg frame extraction (default 0.5 s cadence = 2 fps). Supports densify windows (e.g., 4–8 fps) where the action is hot.

UI ROI locator (tools/ui_track.py, bbox_localizer.py): either load known ROIs (network pane, parameter pane, etc.) from JSON or do template/heuristic splits.

OCR (tools/ocr.py): Tesseract with basic preproc; per-ROI and per-node crops.

Node/Wire tracker (tools/node_tracker.py, wire_tracker.py): stubs with TODOs for template/icon matching, text-guided node labels, simple MOT (SORT/ByteTrack), and line-to-port pairing.

SRT loader & aligner (tools/srt_loader.py): time-align captions to frames; yields per-frame semantic hints.

Validators (tools/validators.py): use your cop_nodes_agentic_v3.json port signatures + hooks to prune impossible connections and flag “requires vs accepts” mismatches.

Merger & persistence (tools/merger.py, tools/persistence.py): collapse per-frame observations into durable NodeItems; write final graph.json.

3) Agents (Ollama-backed, LangGraph-orchestrated)
Vision
Job: build per-frame observations.
Tools: sampler, ROI locator, OCR, node/wire tracker.
Behavior: create/update node_item tracks; call OCR when text is tiny/ambiguous; request ROIs when zoom/pan detected.

Structure Expert
Job: turn observations into a coherent evolving graph.
Tools: validators (port compatibility, node “requires” vs “accepts”), cop-nodes DB.
Behavior: resolve node types using neighbors, ports, and parameter edits; maintain connections; ask Vision for specific re-checks when uncertain.

Harmonizer
Job: compare Vision vs Structure manifests, generate a discrepancy report, and prescribe densify windows or targeted OCR.
Tools: none special—just diff + policy.

Reasoner (orchestrator)
Job: fuse transcript semantics with the graph; attach sticky-note nodes and netbox blocks (“this subgraph does X”).
Tools: SRT aligner; graph writer.
Behavior: iterate until discrepancies drop under threshold or we hit limits.max_iters.

All four are scaffolded in copnetx/agents/* with clear system prompts and LangChain LCEL stubs you can swap to your preferred models (default config points at Ollama tags like qwen2-vl:7b, llama3.1:8b).

4) LangGraph flow (first pass + tighten the screws)
Graph in pipeline/langgraph_flow.py:

vision → structure → harmonizer → reasoner → END

First pass at 2 fps: gather coarse observations, draft the graph, collect semantics from SRT.

Harmonizer triage: if disagreement/confidence low, push densify windows (4–8 fps) around those timestamps and re-enter vision → structure locally.

Reasoner attach semantics: add sticky notes and netboxes; produce final graph unless confidence is still low (then one more cycle, bounded by limits.max_iters).

5) Accuracy strategy (how we get to >90% on curated videos)
Disambiguation stack: label OCR → cop-nodes port signatures → neighbor consistency → parameter edit hints → transcript mentions.

Identity tracking: stable text crops + bbox IoU + simple ReID on the node tile crop.

Wires: conservative first (only clear, monotonic splines between compatible ports), then expand using Structure’s compatibility checks.

Confidence accounting: every claim carries a score; Harmonizer only densifies where it moves the needle.

Reality check: generic screen recordings are messy. Expect 70–85% out of the box on unseen videos; with proper ROIs, clean fonts, and densify loops, 90–95% is very reachable.

6) Build order (concrete milestones)
Ingest: sampler + SRT aligner; write frames + time map.

ROIs + OCR: prove we can read node labels + param changes in your capture style.

Vision pass: create FrameObservation streams (even if nodes/wires are sparse).

Structure pass: merge observations to a graph; wire up cop-nodes validators; prune nonsense.

Harmonizer: diff, generate densify windows, re-run Vision locally; prove the loop closes.

Reasoner: attach sticky-note/netbox semantics from SRT + agent priors; export graph.json.

Metrics: precision/recall for nodes, edges F1, param hit-rate; dump an error report with clickable timestamps for fixes.

7) What’s already in the zip (so you can run now)
pyproject.toml, requirements.txt, config.yaml template, copnetx/ package with agents, tools, pipeline, schemas, and a copnetx CLI.

Stubs for the LLM calls and all heavy CV steps, each clearly marked with TODOs.

A smoke test (tests/test_smoke.py) and a workspace layout (.copnetx/).











Nice—your harmonized dataframe is exactly what the agents need for type constraints, port validation, and better disambiguation. It already exposes per-node ports.signature_accepts, required_inputs, variadic_inputs, and semantic agent_tags, which we’ll use to prune impossible guesses and nudge the Structure agent toward likely node IDs (e.g., “bokeh” requires source, “compare” takes A vs B, “channelsplit” variadic outputs). 

Short version: yes—let’s stand up the Vision pass now. I’ve shipped a working first pass that samples frames, finds ROIs, OCRs node labels + the parameter pane, and aligns SRT text, all wired into the graph so the downstream agents can iterate.

Grab the patch: Download copnetx_vision_patch.zip

What’s in it (and why it’s useful right away):

Video → Frames → Observations
pipeline/vision_pass.py runs the sampler, finds ROIs, OCRs the network pane for probable node labels, OCRs the parameter pane when it changes (hash-based), and emits FrameObservation objects.

OCR-driven node label detection
tools/node_tracker.py uses Tesseract’s word boxes, groups by scanlines, and promotes line-like text to NodeObservation with bbox + confidence. It’s deliberately conservative; you won’t drown in hallucinated nodes.

SRT alignment hooks
The flow attaches transcript snippets (sticky-note style) to the draft graph, giving the Reasoner immediate context to tag subgraphs on pass 2.

LangGraph wiring
pipeline/langgraph_flow.py now compiles a minimal end-to-end: vision → structure → harmonizer → reasoner, producing a draft graph.json.

CLI updated
copnetx run --video clip.mp4 --nodes cop_nodes_agentic_harmonized_tags.json --srt clip.srt will now do a full loop and write a graph.

Run it:

bash
Copy
Edit
pip install -e .
copnetx sample --video your.mp4  # optional peek at frames
copnetx run --video your.mp4 --nodes cop_nodes_agentic_harmonized_tags.json --srt your.srt
Reality check (no sugar-coat):

Wire detection is still TODO (we’re not reading Bézier splines / port dots yet). The Structure agent will create a node set from labels; edges will be sparse until we add port-/spline-aware CV.

Parameter parsing is raw-text; we only log pane text when it changes. It’s good enough to anchor “a parameter changed here” events; precise key/value extraction comes next.

How your dataframe plugs in immediately
Type gates: when we guess a node label, we can sanity-check connections against each node’s signature_accepts and required_inputs. E.g., “bokeh” must have source, “compare` requires A; we can refuse impossible edges up front. 

Semantic nudges: agent_tags (“filter”, “masking”, “composite”, “generator”) help resolve label collisions by matching local neighborhoods—e.g., labels + neighbors + a mask input strongly suggest blend vs bright. 

Variadic semantics: nodes like average and contactsheet support variadic inputs; we’ll avoid miscount errors and use that to explain fan-in moments the Vision agent sees. 

Next 3 concrete upgrades (fast wins)
Better ROIs (less OCR noise): allow a simple rois.json override; if you can give the network/params pane rectangles, OCR accuracy jumps ~2–3×.

Wire detection MVP: Hough on thin lines + endpoint clustering inside node bboxes; then port compatibility from your DB to filter nonsense.

Parameter key/value extraction: detect label: value pairs from the params pane; attach as ParamChange(key, value) instead of raw text.

If you want, drop a short screen-cap (30–60s) and we’ll tighten the ROIs and add the wire detector next. 



https://github.com/MoleskinProductions/CopnetX.git

copnetx sample  /media/frank-martinelli/SSD-001/A1.MK.PxVision/AGENT/vid.mp4

copnetx run --video /media/frank-martinelli/SSD-001/A1.MK.PxVision/AGENT/vid.mp4 \
            --nodes copnetx/data/cop_nodes_agentic_harmonized_tags.json \
            --srt copnetx/data/srt.srt