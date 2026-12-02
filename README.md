# guild-hd

Every asset of *Europa 1400: The Guild Gold*, extracted into the folder layout the
engine itself resolves, plus an HD rebuild: 4K lossless PNG textures, 4x UI art and
higher-poly models.

The game keeps its data in ZIP archives renamed `.bin`, a custom sprite bank (`.GFX`),
sound banks (`.sbf`) and its own mesh format (`.bgf`). `scripts/extract.py` unpacks all
of it next to decoded, standard-format copies; `scripts/upscale.py` and
`scripts/models.py` rebuild the images and models from that tree.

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

`resources/X.bin` becomes `resources/x/` because that is how the engine mounts it
(guild-rebrew `src/Develop/Units/vfs/vfs.c`, `vfs_ScanArchive`).

## Run

This repository contains only the tooling. It ships no game files, extracted assets or HD
derivatives; you need your own copy of *Europa 1400: The Guild Gold*.

```bash
uv sync
uv run scripts/extract.py /path/to/Europa1400Gold        # ~6 min -> original/
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip
# sha256 e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96
unzip realesrgan-ncnn-vulkan-20220424-ubuntu.zip -d .scratch/tools/realesrgan
uv run scripts/upscale.py .scratch/tools/realesrgan/realesrgan-ncnn-vulkan --gpus 0,1   # hours
uv run scripts/models.py --workers 8                      # needs Blender on PATH, ~10 min
uv run pytest
```

`upscale.py` and `models.py` resume (existing outputs are skipped); `extract.py` refuses to
run over an existing `original/`. Failures and gaps land in
`reports/*.tsv`.

## How the HD pass works

- **Textures:** Real-ESRGAN x4plus, repeated while the input is at most 1024 px, then
  Lanczos to exactly 4096 on the long side. Wrap padding keeps tiling textures seamless.
- **Colour key:** the engine draws pure black as transparent only on materials with the
  colour-key flag (BGF material tag `0x0b`, bit 0; decoded in `scripts/materials.py` from
  the GoldTL handler table). Those 161 textures get a hard alpha cutout; the others stay
  opaque even where they contain black.
- **Models:** built from the `.bgf` by `scripts/bgf_gltf.py` (keeps the faces the community
  converter drops), then Blender merges seams, creases edges sharper than 35 degrees,
  subdivides twice (about 24x the triangles) and shades smooth by angle.

## Viewing

Every `.glb` embeds its textures, so it opens standalone, including in Flatpak viewers
such as Exhibit, which receive only the opened file through the document portal. HD models
are large (a model carries a 4K PNG per texture it uses; ~115 GB for all of them).
`models.py` embeds the PNGs from `hd/resources/textures`, so run it after `upscale.py`.

## Status

Done: extraction of all archives, sprites, sounds, models (glTF), groups/scenes/tables (JSON);
HD textures, sprites, UI bitmaps; HD models.

Not done:
- Animations: `.baf` files are extracted raw. They animate original vertex indices, which
  the subdivided HD meshes no longer have.
- Character skins are composited by the engine at runtime from part names (`bauer_hose`, ...);
  those material slots stay untextured.
- Audio and video are extracted, not remastered.
- `textbin_english/*.res`, `forms/*.form`, `scripts/*.esc` are extracted raw, not decoded.
- 4 of 440 group files (`.ogr`) use an element type the community parser does not know.

Provenance of every decision: [docs/provenance.md](docs/provenance.md).

## Catalog

`uv run scripts/catalog.py` indexes all 24,573 files in `original/` with measurements
(size, colours, flatness, tiling, triangle count, sample rate, ...) and one recommended
next step each: keep the HD result, regenerate with a named class of AI model, recreate,
vectorise to SVG, or rebuild as a font. Overview:
[docs/catalog-summary.md](docs/catalog-summary.md); every asset with its decision:
[docs/catalog-decisions.tsv](docs/catalog-decisions.tsv); method: [docs/catalog.md](docs/catalog.md);
model per category and status: [docs/regen.md](docs/regen.md).
