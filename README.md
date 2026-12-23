<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" alt="guild-hd" width="350">
  </picture>
</h1>

Every asset of *Europa 1400: The Guild Gold*, extracted into the engine's own folder
layout, plus an HD rebuild: 4K lossless PNG textures, 4x UI art and higher-poly models.

[The Guild HD gallery](https://maci0.github.io/guild-hd/) ·
[Banners and city arms](https://maci0.github.io/guild-hd/?group=heraldry) ·
[Gothic fonts](https://maci0.github.io/guild-hd/fonts.html) ·
[Asset status](https://maci0.github.io/guild-hd/status.html) ·
[Recreation placeholders](https://maci0.github.io/guild-hd/status.html?filter=gap#slots)

The public gallery shows 1,185 works, including a
[path-traced goldsmith's bench](https://maci0.github.io/guild-hd/?art=3001) at
7680 × 4320, 306 miniatures from three angles and [seven animated fires](https://maci0.github.io/guild-hd/?group=motion).
Download individual images, explore the 12 fonts or check coverage by asset
type. The [local browser](browser/) also covers game assets and comparisons.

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

## Ultra artwork and Blender materials

The optional pack in `hd/ultra/` keeps the standard HD files available for comparison.
Open its GLBs in Blender with access to the whole directory. The shared image paths are
relative, so moving just a GLB can leave a model pink. In the asset browser, use the
**Load** buttons on the detail page to opt in to the larger files.

Build after the HD textures, catalog and reviewed models are in place. Run from the project root.

```sh
uv run scripts/detail.py
uv run scripts/surfaces.py
uv run scripts/fonts.py
uv run scripts/masters.py --workers 8
uv run scripts/models.py --ultra
uv run scripts/animations.py
find hd/resources/animations -name '*.glb' -print0 | xargs -0 -n 50 env -u VIRTUAL_ENV PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 -P scripts/blender_motion.py --
env -u VIRTUAL_ENV PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 -P scripts/blender_materials.py
uv run scripts/browser_index.py
```

The Fonts panel previews six redrawn Gothic faces and their six gold editions.
The OTFs live in `hd/gfx/fonts/` and `hd/ultra/gfx/fonts/`. The matching sprite
banks preserve original cell sizes at 4× and 8×. Archive the previous fonts and
sprite banks before regenerating them. Each face covers 390 characters, including
45 inline symbols mapped to private-use codes. See [the glyph notes](docs/regen.md#fonts).

Use **Load 8K master** in the browser to inspect individual 2D assets. The full-size
images are in `hd/ultra/masters/gfx/`. Existing 8K textures are in
`hd/ultra/resources/textures/`. The inventory in `reports/8k-masters.tsv` lists the
source, output dimensions and method for each file. Use the fixed-scale assets
for animation and UI layouts. The individual masters have different scale factors.
[Compare the game, previous HD and new renders](reports/Gilde-comparison.jpg),
[preview the interface](reports/Gilde-preview.png) or
[watch the instruments turn](reports/Gilde-instruments.webp).
`reports/Gilde-UI.zip` contains 2,085 rendered 8× PNGs and previews.
`reports/Gilde-Rendered-UI.zip` adds 1,694 editable Blender scenes. Some scenes
serve a whole animation. The modeled pieces include instruments, tools, wax
seals and enamel buttons. The reliefs combine packed paint with shaped surfaces
and fittings such as gold wire, gemstone settings and book clasps.
See [rendering and placement](docs/regen.md#rendered-controls).
See the [historical references](docs/heraldry.md) or open
`reports/Gilde-Heraldry-References.zip` for the comparison sheets and sources.
The eleven 8K packages cover the same 2,085 assets.

[Inspect full-resolution details](reports/Gilde-details.png) or see the
[inventory, portraits and backgrounds rebuild](docs/regen.md#inventory-portraits-and-backgrounds).
[Browse all 432 rebuilt miniatures](reports/Gilde-Solid.html) or
[compare twelve examples](reports/Gilde-Solid.jpg). Open the HTML page in
the project so it can read the original icons, earlier reliefs, three views
of each model and the links to the 8K images and Blender files. Search by
game name, object number or shared cell ID.
[Compare the nine hearths and stills](reports/Gilde-Hearths.jpg) with
their original icons and the previous Blender models.
[Compare ten workshop tools](reports/Gilde-Handtools.jpg), including
the screw clamp, wood plane and crank-operated grindstone. Each row shows
the original icon, two generations of Blender renders and the new side
and rear views.

[Watch the seven fire loops](reports/Gilde-Firelight/index.html) or
[open the standalone pack](reports/Gilde-Firelight.zip). Extract the ZIP
and open `index.html` locally. Each design includes an editable Blender
scene, an 8,192 × 8,192 still and a transparent 1,024 × 1,024 WebP loop.
The animated versions use a wider, fixed camera to leave room for sparks.
The game inventory keeps its static icons.

[Open the goldsmith's bench](reports/Gilde-Goldsmith-8K.png), a still of a
workshop about 1400. It uses no game files. Build it with the
[photoreal scripts](docs/regen.md#photoreal-still).

The live inventory now uses 641 free-standing scenes for 683 cells.
The 42 repeats share models and PNGs with their matching originals.
The [scene list](reports/Gilde-Collection.tsv) records each treatment,
face count, source and canvas size. The [inventory checks](reports/Gilde-Solid.tsv)
cover the 432 rebuilt designs. Portraits and backgrounds still use painted
art on shaped surfaces.

Choose a package in `reports/` for the assets you need.

| Package | Contents |
| --- | --- |
| `Gilde-Collection.zip` | 833 images at 8×, including 683 inventory cells, 142 portraits and eight settings |
| `Gilde-Inventory-8K.zip` | All 683 inventory cells with an 8,192-pixel long edge |
| `Gilde-Rendered-UI.zip` | The editable Blender scenes and 8× images, including the 641 inventory designs |
| `Gilde-Portraits-8K.zip` and `Gilde-Settings-8K.zip` | Portrait and setting masters |

All six ZIPs that carry the collection catalogue include the current
`collection.tsv`. The four with inventory images also include
`solid.jpg` and `solid.tsv`. See [how to refresh the packages](docs/regen.md#refresh-the-collection-packages).

[Remaining raster sources](reports/Gilde-remaining.tsv) covers the 147 red
crosses, two reserved slots and 38 ground-plan colour maps. The game reads
the colour maps as data.

`reports/Gilde-Town-8K.zip` includes 83 building miniatures, 88 map symbols
and 15 coins. `reports/Gilde-Town.zip` contains their 8× copies.
See the [town and treasury rebuild](docs/regen.md#town-and-treasury) for
the paired camera views and the coin reliefs.
`reports/Gilde-Miniatures-8K.zip` contains 210 room, council, activity, cursor
and control images. `reports/Gilde-Frames-8K.zip` contains 158 panel and trim
images. See the [studio rebuild notes](docs/regen.md#interface-miniatures-and-frames).
`reports/Gilde-Controls-8K.zip`
has 324 images including instruments, F-keys, buttons, map markers, event icons,
trade emblems and visible ground plans. `reports/Gilde-Tools-8K.zip` contains the 48 full-size tool renders.
`reports/Gilde-Regalia-8K.zip` contains the 131 full-size PNGs from the slider,
border, dropdown, status bar and dice pass.
`reports/Gilde-Illuminated-8K.zip` contains 111 full-size PNGs covering the cards,
heraldic shields, route numbers, magnifier, question mark and status icons.
`reports/Gilde-Armorial-8K.zip` contains 84 full-size PNGs covering the manuscript,
parchment, carved wood trim, window controls and nine city emblems. Both the UI
and Armorial packages include a motion preview in `motion.webp`.

Search the browser for `Bewegung/gehen_MANN.baf` to play a motion preview or open
the corresponding Blender scene. Keep each scene in the Ultra folder hierarchy so
its 8K textures resolve. See [motion and materials](docs/regen.md#motion-and-materials).

The separate `Guild.blend` file is a material library. Append from `Guild.blend/Material` or add the
`hd/ultra` folder as an asset library. Search by texture stem. The Blender materials
add height-based bump, fine surface relief and finish settings to the GLB maps.
The library and models that use CHORD share its **research-only** restriction.
See [the build notes](docs/regen.md#ultra-pack) for formats and limitations.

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
regenerated props, OTF fonts, rendered UI art and PBR maps ([docs/regen.md](docs/regen.md)).

Not done:
- Of 1,251 BAF files, 1,147 have playable GLBs and subdivided Blender scenes.
  The 104 clips without a compatible mesh have vertex caches only.
- Static material substitutes cover missing textures and clothes. The game's runtime
  outfit composition, per-action playback speeds and in-game loading remain unverified.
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
