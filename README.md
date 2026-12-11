<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" alt="guild-hd" width="350">
  </picture>
</h1>

Every asset of *Europa 1400: The Guild Gold*, extracted into the engine's own folder
layout, plus an HD rebuild: 4K lossless PNG textures, 4x UI art and higher-poly models.

The game stores data in ZIP archives renamed `.bin`, a custom sprite bank (`.GFX`), sound
banks (`.sbf`) and its own mesh format (`.bgf`). `scripts/extract.py` unpacks it all beside
decoded standard-format copies; `scripts/upscale.py` and `scripts/models.py` rebuild images
and models from that tree.

## Layout

```
original/                      game files, byte-exact, + decoded siblings
  resources/textures/**.bmp      3002 model textures   (TEXTURES.bin)
  resources/objects/**.bgf/.glb  3023 models + glTF     (OBJECTS.bin; 1 more in scenes/)
  resources/animations/**.baf    vertex animations     (animations.bin)
  resources/{groups,scenes,scripts,forms,textbin_english}/   other archives
  gfx/GILDE_ADD_ON_ENGLISH/<bank>/*.png   3739 UI sprites from the .GFX
  gfx/BMP/**                     maps, ground plans, portraits
  sfx/**/<x>.sbf -> <x>/*.wav|mp3   sound banks unpacked (stored codec, not re-encoded)
  msx/ Movie/ Data/ *.ini        music, intro videos, tables
hd/                            same relative paths
  resources/textures/**.png      long side 4096; colour-keyed ones RGBA
  resources/objects/**.glb       Catmull-Clark level 2, 4K textures embedded
  gfx/**.png                     4x, alpha kept
```

`resources/X.bin` becomes `resources/x/` because the engine mounts it there
(guild-rebrew `src/Develop/Units/vfs/vfs.c`, `vfs_ScanArchive`).

## Run

The repository holds only tooling: no game files, extracted assets or HD derivatives. You
need your own copy of *Europa 1400: The Guild Gold*.

```bash
uv sync
uv run scripts/extract.py /path/to/Europa1400Gold        # ~6 min -> original/
# a ComfyUI server with RealESRGAN_x4plus.pth in models/upscale_models/, here through a tunnel
ssh -f -N -L 18188:127.0.0.1:8188 gpu-host
uv run scripts/upscale.py --comfy http://127.0.0.1:18188  # hours
uv run scripts/models.py --workers 8                      # needs Blender on PATH, ~10 min
uv run pytest
```

`upscale.py` and `models.py` resume (existing outputs are skipped); `extract.py` refuses to
run over an existing `original/`. Failures and gaps go to `reports/*.tsv`; an upscale that fails
its check against the input finishes with Lanczos (`reports/upscale-fallback.tsv`).

## How the HD pass works

- **Textures:** Real-ESRGAN x4plus, repeated while the input is at most 1024 px, then
  Lanczos to exactly 4096 on the long side. Wrap padding keeps tiling textures seamless.
- **Colour key:** the engine draws pure black as transparent only on materials with the
  colour-key flag (BGF material tag `0x0b`, bit 0; decoded in `scripts/materials.py` from
  the GoldTL handler table). Those 161 textures get a hard alpha cutout; the rest stay
  opaque even where black.
- **Models:** `scripts/bgf_gltf.py` builds them from the `.bgf`, keeping faces the community
  converter drops; Blender then merges seams, creases edges sharper than 35 degrees,
  subdivides twice (about 24x the triangles) and shades smooth by angle.

## Viewing

Every `.glb` embeds its textures, so it opens standalone, including in Flatpak viewers such
as Exhibit, which get only the opened file through the document portal. HD models are large
(a 4K PNG per texture used; ~115 GB in total). `models.py` embeds the PNGs from
`hd/resources/textures`, so run it after `upscale.py`.

`browser/` is a static page for browsing every catalogued asset: filters by kind, action, repaint or
prop status and folder; a thumbnail per asset (image, model render, waveform, movie poster); per
asset the original beside every HD output (images, derived and CHORD maps, original and HD glb in
`<model-viewer>`, audio, video, fonts; text or hex dump for data files). "Sync views" (on by
default) gives every view the same camera, image zoom/pan and video position.

```bash
uv run scripts/browser_media.py      # thumbnails + browser-playable copies in reports/browser/ (3 GB)
uv run scripts/browser_index.py      # reports/browser-index.json; rerun when outputs change
bun scripts/serve.ts                 # 127.0.0.1:8000 with HTTP Range (http.server has none: no video seeking)
# open http://127.0.0.1:8000/browser/
```

Browsers decode neither MPEG-1, MP2 nor IMA ADPCM (6,045 of the 6,080 original WAVs), so those play
from copies in `reports/browser/` whose decoded frames and samples match the source: original
movies as lossless VP9 + FLAC MP4, HD mkv with the H.264 stream copied + FLAC MP4, WAVs as FLAC.

## Status

Done: extraction of all archives, sprites, sounds, models (glTF), groups/scenes/tables (JSON);
HD textures, sprites, UI bitmaps and models; AI-restored speech, effects, music and movies,
regenerated props, OTF fonts, SVG UI art and PBR maps ([docs/regen.md](docs/regen.md)).

Not done:
- Animations: `.baf` files are extracted raw; they animate original vertex indices, which
  the subdivided HD meshes lack.
- Character skins are composited by the engine at runtime from part names (`bauer_hose`, ...);
  those material slots stay untextured.
- Foliage alpha, skies and repainted textures/painted 2D: open ([docs/regen.md](docs/regen.md)).
- `textbin_english/*.res`, `forms/*.form`, `scripts/*.esc` are extracted raw, not decoded.
- 4 of 440 group files (`.ogr`) use an element type the community parser does not know.

Provenance of every decision: [docs/provenance.md](docs/provenance.md).

## Catalog

`uv run scripts/catalog.py` indexes all 24,573 files in `original/` with measurements (size,
colours, flatness, tiling, triangle count, sample rate, ...) and one recommended next step
each: keep the HD result, regenerate with a named class of AI model, recreate, vectorise to
SVG, or rebuild as a font. Overview: [docs/catalog-summary.md](docs/catalog-summary.md);
every asset with its decision: [docs/catalog-decisions.tsv](docs/catalog-decisions.tsv);
method: [docs/catalog.md](docs/catalog.md); model per category and status:
[docs/regen.md](docs/regen.md).
