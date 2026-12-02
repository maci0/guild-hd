# AGENTS.md: guild-hd

Extracts every Europa 1400: The Guild Gold asset into `original/` (game VFS layout)
and rebuilds images and 3D models in HD under `hd/`. Global rules in the user's
AGENTS.md apply; this file narrows them.

## Layout

- `scripts/extract.py`: game install -> `original/`. Uses the pinned
  `europa-1400-tools` decoders per file; failures to `reports/extract-failures.tsv`.
- `scripts/upscale.py`: every `.bmp`/`.png` in `original/` -> lossless PNG in `hd/`.
- `scripts/models.py` + `scripts/blender_subdivide.py`: every `.bgf` -> subdivided `.glb` in `hd/`.
- `scripts/materials.py`: BGF material tag parser (colour key flag), shared by both HD passes.
- `scripts/bgf_gltf.py`: BGF -> glTF writer used for `original/**.glb` and the HD model prep.
- `scripts/fonts.py`, `scripts/vectorize.py`: bitmap fonts -> OTF, flat UI art -> SVG.
- `scripts/enhance_speech.py`, `scripts/enhance_audio.py`: self-contained uv scripts (own ROCm
  torch); voice (LavaSR) and effects/music (AudioSR) -> 48 kHz FLAC. Model choices: `docs/regen.md`.
- `scripts/props3d.py` (+ `blender_render_input.py`, `blender_align.py`, `qwen_edit.py`,
  `comfy.py`, `comfy_workflow.py`, `workflows/`): coarse props -> image edit -> TRELLIS.2 ->
  aligned HD glb, generated on a remote ComfyUI (DGX Spark). See `docs/regen.md`.
- `scripts/catalog.py`: indexes every file in `original/`, recommends a next step per asset;
  writes `reports/catalog.{sqlite,csv}`, `docs/catalog-summary.md` and
  `docs/catalog-decisions.tsv`. Rules: `docs/catalog.md`.
- `docs/provenance.md`: provenance ledger. Every change to a deliverable gets an entry.
- `original/`, `hd/`, `reports/`, `.scratch/`, `.venv/`: generated, gitignored.

## Rules

- `original/` is byte-exact game data plus decoded siblings; never edit it by hand.
  Re-extract by deleting it and rerunning `extract.py`.
- Path layout follows the engine VFS: `resources/<Archive>.bin` mounts as
  `resources/<archive>/` (guild-rebrew `src/Develop/Units/vfs/vfs.c`, `vfs_ScanArchive`).
- Format facts come from the guild-rebrew decomp or the pinned community parsers;
  cite the function or file in code comments.
- Blender must run with a PATH free of home-directory interpreters (`models.py` does this).
