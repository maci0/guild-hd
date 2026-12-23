# AGENTS.md: guild-hd

Extracts every Europa 1400: The Guild Gold asset into `original/` (game VFS layout) and
rebuilds images, audio, video and 3D models in HD under `hd/`. Narrows the user's global
AGENTS.md.

## Layout

- `scripts/extract.py`: game install -> `original/`, pinned `europa-1400-tools` decoders per
  file; failures -> `reports/extract-failures.tsv`.
- `scripts/upscale.py`: every `.bmp`/`.png` in `original/` -> lossless PNG in `hd/`; x4 passes on a
  ComfyUI server (`comfy.upscale_graph`), Lanczos fallback per image -> `reports/upscale-fallback.tsv`.
- `scripts/models.py` + `blender_subdivide.py`: every `.bgf` -> subdivided `.glb` in `hd/`.
- `scripts/materials.py`: BGF material tag parser (colour key flag), shared by both HD passes.
- `scripts/bgf_gltf.py`: BGF -> glTF for `original/**.glb` and the HD model prep.
- `scripts/fonts.py`, `vectorize.py`: bitmap fonts -> OTF; flat UI art -> SVG.
- `scripts/enhance_speech.py` (LavaSR, ROCm torch), `enhance_audio.py` (AudioSR, torch index
  per host): self-contained uv scripts -> 48 kHz FLAC.
- `scripts/props3d.py` (+ `blender_render_input.py`, `blender_align.py`, `prop_check.py`,
  `qwen_edit.py`, `comfy.py`, `comfy_workflow.py`, `workflows/`): coarse props -> image edit ->
  TRELLIS.2 -> aligned, gated HD glb.
- `scripts/refine3d.py` (+ `blender_refine_input.py`, `blender_bake_hd.py`, `refine_runner.sh`,
  `comfy_nodes/guild_voxel/`, a ComfyUI custom node): TRELLIS.2 conditioned on an existing model's
  surface voxels and four rig renders, HD textures baked on; `check` gates, `install` takes reviewed ids
  and archives the replaced model -> `reports/refine3d.tsv`; experimental.
- `scripts/video.py`: movies -> SeedVR2 -> `hd/Movie/*.mkv`.
- `scripts/repaint.py`: unique-layout textures, painted 2D, foliage -> Qwen repaint + ESRGAN, gated.
- `scripts/pbr_maps.py`: derived height/normal maps; `scripts/chord.py`: CHORD PBR maps
  (research-only licence).
- props3d, video, chord, repaint and enhance_audio run on remote ComfyUI/uv GPU hosts (DGX Sparks).
  Model choices and status: `docs/regen.md`.
- `scripts/photoreal/`: one path-traced 8K still, a goldsmith's bench of about 1400. `layout.py` (set and
  camera), `look.py` (light), `parts/*.py` (one module per maker), `scene.py` (assembly), `tiles.py`,
  `farm.py` (Sortie workers), `develop.py` (denoise, lens, film). No game assets. See `docs/regen.md`.
- `gallery/` (static page) + `scripts/gallery_*.py`: public site on the `gh-pages` branch. Independently built
  work, names and references only. Never publish game files. See `docs/regen.md`.
- `scripts/catalog.py`: indexes every file in `original/`, recommends a next step per asset ->
  `reports/catalog.{sqlite,csv}`, `docs/catalog-summary.md`, `docs/catalog-decisions.tsv`.
  Rules: `docs/catalog.md`.
- `browser/` (static HTML/CSS/JS): asset browser over `reports/browser-index.json`
  (`scripts/browser_index.py`); thumbnails and lossless browser-playable copies in
  `reports/browser/` (`scripts/browser_media.py`); served by `scripts/serve.ts` (Bun, 127.0.0.1,
  HTTP Range). HTML and CSS pass `vnu` (`--css` for the stylesheet).
- `docs/provenance.md`: provenance ledger; every change to a deliverable gets an entry.
- Generated, gitignored: `original/`, `hd/`, `reports/`, `.scratch/`, `.venv/`, `archive/`.
- `archive/<date>-<reason>/`: every replaced `hd/` file under `replaced/hd/<same path>`, plus the
  verdicts and candidates behind the change; never deleted.

## Rules

- `original/` is byte-exact game data plus decoded siblings. Never hand-edit it; re-extract by
  deleting it and rerunning `extract.py`.
- Paths follow the engine VFS: `resources/<Archive>.bin` mounts as `resources/<archive>/`
  (guild-rebrew `src/Develop/Units/vfs/vfs.c`, `vfs_ScanArchive`).
- Format facts come from the guild-rebrew decomp or the pinned community parsers; cite the
  function or file in a code comment.
- Run Blender with a PATH free of home-directory interpreters (`models.py` does this).
- `models.py` skips existing outputs, so a rebuild deletes the `hd/` glbs it should replace first.
  Never delete generated models: paths whose latest `reports/props3d.tsv` status is `ok` or
  `review-ok`, and paths in `reports/refine3d.tsv` with status `installed`. Move the others to
  `archive/<date>-<reason>/replaced/`.
- Blender publishes no Linux ARM64 release (download.blender.org, 4.5 to 5.3), so Blender steps
  (`models.py`, `refine3d.py check`, props3d install) run locally; GPU stages and their ComfyUI
  clients run on the Sparks.
