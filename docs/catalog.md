# Asset catalog: method

`scripts/catalog.py` indexes every file in `original/` and gives each asset one next
step. Counts: [catalog-summary.md](catalog-summary.md). Every asset with its action, tool and
the rule that fired: [catalog-decisions.tsv](catalog-decisions.tsv). The same rows with all
measurements stay local: `reports/catalog.sqlite` (table `assets`), `reports/catalog.csv`.

```bash
uv run scripts/catalog.py        # ~2 min, rewrites reports/catalog.*
sqlite3 reports/catalog.sqlite "select path, reason, tool from assets where action='svg'"
```

## Actions

| action | meaning |
|---|---|
| `keep_hd` | the current `hd/` output is the right method |
| `ai_regen` | regenerate with a generative model; `tool` names the model class |
| `recreate` | new authored work; the source holds too little, or the asset is a system (rig, effect) |
| `svg` | flat-colour 2D art; vectorise |
| `font` | bitmap font glyphs; rebuild as an outline font |
| `data` | scripts, tables, containers, decoded siblings, editor markers |

Rules run in the order below; the first match wins and is recorded in `reason`.
Thresholds are named constants at the top of `scripts/catalog.py`.

## Textures (`resources/textures`)

1. `_DYNAMIC/Character` folders: character skin atlases, `recreate` with the characters.
2. Effects (`Partikel`, `Feuer_Rauch`, `Effekte`, `fx_`/`ef_` names): `recreate` as simulated flipbooks.
3. `_DYNAMIC/Editor`: level-editor marker colours, `data`.
4. `_DYNAMIC/Himmel`: skies, `ai_regen` as HDR environments.
5. Solid colour (no neighbouring pixels differ): `keep_hd`.
6. Long side <= 32 px: `recreate`.
7. Used by a colour-keyed material (`materials.py`): `ai_regen`, alpha-aware foliage generation.
8. Wrap seam <= 1.6x the interior neighbour step (tiles): `ai_regen`, PBR material generation.
9. Non-tiling and upscaled more than 16x: `ai_regen`, layout-locked img2img.
10. Otherwise `keep_hd`.

Model texture names that no shipped file resolves become `texture_missing` rows (`recreate`).

## 2D (`gfx`)

1. Glyphs of `_FONT` shapebanks: `font`.
2. <= 12 colours (4 bits per channel) cover 90% of pixels, >= 60% of neighbouring
   foreground pixels identical, side >= 16: `svg`. Foreground excludes the dominant colour.
3. Long side >= 256: `ai_regen`, diffusion repaint.
4. Otherwise `keep_hd`.

## Models (`*.bgf`)

1. Under `Character`, `Low_Poly_Character`, `Tiere`: `recreate` (model, rig, skin; the `.baf`
   morph animations index original vertices).
2. Under `Vegetation`: `recreate` with procedural vegetation.
3. Thin (smallest bbox side <= 0.08 of the largest): `keep_hd`.
4. Largest side > 100 units (wing chair 51, houses 400 to 800): architecture, `keep_hd`.
5. <= 12 triangles: box, `keep_hd`.
6. < 400 triangles: coarse prop, `ai_regen` with image-to-3D and retopology.
7. Otherwise `keep_hd`.

## Audio and video

- `msx` music (128 kbps MP3): `ai_regen`, artefact removal and super-resolution.
- `sfx/sprache_english` speech: `ai_regen`, speech enhancement and bandwidth extension.
- Other sound at <= 22050 Hz or ADPCM: `ai_regen`, audio super-resolution.
- `Movie` (640x480 MPEG-1): `ai_regen`, temporal video super-resolution.

## Calibration

Each threshold was set from contact sheets of the bucket it defines (`.scratch/view/sheet.py`
for images, Blender renders for models), not from the numbers alone:

- A colour count alone put a parchment, a wagon and a stone square into `svg`; the
  exact-neighbour measure removed them. A whole-image version still passed a stained-glass
  picture on black, hence foreground only.
- Creased-edge share sent floors, banners and a coffin to "organic"; replaced by bbox shape and size.
- Seam ratio alone cannot separate layouts from materials (doors and facades tile too);
  the PBR tool is seeded by the original so layouts survive.

## Limits

- Rules rank work; they do not grade output. Nothing compares HD results to ground truth.
- Folder rules depend on how the artists sorted files; 832 textures have no model reference
  (terrain, UI, runtime use) and are classed by measurements only.
- Painted heraldry, baked-in English text and multi-resolution UI variants (`_1024`, `_1152`)
  are not detected; they need a human pass.
