# Regeneration: model per category

The model for each `ai_regen`/`svg`/`font` catalog category (`docs/catalog.md`), why, and how
the output is checked. Research date 2026-12-02; licences as the projects state them. GPUs:
RX 7900 XTX (24 GB) and RX 6900 XT (16 GB), ROCm, PyTorch 2.13 from the `rocm7.1` wheel index.
Since the reboots of 2026-12-05 ~17:00 the 6900 XT is absent from `lspci`; Vulkan device 1 is
now the Ryzen iGPU, which loses the device on 4096 px ESRGAN jobs, so local ESRGAN uses device 0.

| category | tool | status | output |
|---|---|---|---|
| fonts (6 banks) | Gothic pen drawings, pathops and fontTools (`scripts/fonts.py`) | done | `hd/gfx/fonts/*.otf` |
| ground-plan colour maps (38) | vtracer, exact pixel-run fallback (`scripts/vectorize.py`) | done | `hd/**.svg` |
| speech (5520) | LavaSR v2, Apache-2.0 (`scripts/enhance_speech.py`) | done | `hd/sfx/**.flac` |
| sound effects (547), music (53) | AudioSR basic, MIT (`scripts/enhance_audio.py`), on the DGX Spark | done | `hd/sfx/**.flac`, `hd/msx/**.flac` |
| coarse props (651) | Qwen-Image-Edit-2511 + TRELLIS.2/Pixal3D (`scripts/props3d.py`), on the DGX Spark | reviewed 2026-12-08: 429 installed (340 good, 84 fair, 5 readmitted); 88 bad and 134 gate-rejected keep the subdivided model; the 88 rerun through `refine3d.py` (mesh-conditioned): 15 installed, the rest keep the subdivided model | `hd/resources/objects/**.glb` |
| unique-layout textures (732), painted 2D (148), foliage (97) | Qwen-Image-Edit-2511 layout-locked repaint + Real-ESRGAN x4 in ComfyUI (`scripts/repaint.py`), on spark2; SeedVR2 rejected | reviewed 2026-12-08: 618 installed (572 good, 46 fair); 73 review-rejected (10 of them now UniDAT2, one wood Lanczos plus x4plus detail, `archive/2026-12-08-rerun73`, `archive/2026-12-09-wood-detail`) and 286 gate-rejected keep ESRGAN HD; partial denoise not adopted | `hd/**.png` in place |
| intro/outro movies (5) | SeedVR2 3B int8 video (`scripts/video.py`), on the DGX Spark | done | `hd/Movie/*.mkv` |
| height + normal maps (1458 tiling textures) | derived from the HD colour (`scripts/pbr_maps.py`), local | done | `hd/**_height.png`, `_normal.png` |
| PBR maps, research use only (1458 tiling textures) | CHORD (`scripts/chord.py`), on the DGX Spark | done | `hd/**_chord_*.png` |
| subdivided HD models (2595 non-TRELLIS) | `models.py`: corner creases, opaque materials flattened onto black, CHORD maps embedded | rebuilt 2026-12-08, 0 failures; replaced models in `archive/2026-12-08-models-corners` | `hd/resources/**.glb` |
| skies (10) | kept as ESRGAN HD: horizontally tiling cloud bands, not panoramas | decided | |
| characters (162) + skins (353 + 113 missing parts), vegetation (80), effects (119), tiny (9) and missing (28) textures | authored rebuilds remain open. See the static material substitutions below | not scheduled | |

The local RX GPUs hung three times under ROCm (SeedVR2 on the 7900 XTX, AudioSR twice on the
6900 XT; kernel `GPU Hang`, ring reset) and the 7900 XTX drives the desktop, so generative jobs
run on a DGX Spark (GB10, 128 GB unified memory, CUDA 13, aarch64, PyTorch `cu130` wheels)
with a pinned ComfyUI 0.45.0 in `~/guild-hd-work/comfyui`.

## Fonts

The six banks use the Gothic drawings in `scripts/lettering.py`. The display cuts
(`_FONT`, +2, +4) have extra fine return strokes. The smaller menu cuts (+1, +3, +5)
use simpler letterforms. `scripts/fonts.py` sweeps a slanted broad pen over the paths,
unions the strokes, adds accents and sets tabular digits and pair spacing. Each face
covers 390 characters. These include printable Windows-1252, Latin Extended-A,
a capital sharp S, arrows and 45 private-use symbols. The gold editions use COLR
v0 layers with a CFF fallback. The ordinary text slots remain available. For
example, U+0040 is @ and U+E040 is the game's parenthesized TM glyph.

`scripts/font_symbols.py` draws inline symbols. Their private code is U+E000 plus
the decimal sprite index. Slots 17 through 19 use a lily, key and wheat stalk so
the denominations remain distinct in monochrome. These marks are new interpretations.
See `archive/2026-12-15-mint/character-map.png` and `symbols.tsv` in the same folder.

The six banks have 1,530 cells. Cairo draws 863 text and symbol cells from the
actual font outlines at each size. Seven cells preserve only source edge marks
and 660 are blank. Ink follows the source bounds except for two stray fragments
outside the coin and AP panel in `_FONT_19` and `_FONT_20`. Original cell dimensions
still determine layout. The letterforms and OTF spacing are a reconstruction.

## Motion and materials

`scripts/animations.py` reads the vertex blocks and key times described in
guild-rebrew's `d3_LoadBinaryAnimStream.c`. It checks candidate names, vertex count
and normalized edge lengths at three poses. Each accepted clip uses a representative
mesh. UV seams duplicate the corresponding vertex motion. GLB morph targets carry
position and normal changes. Preview playback is linear at 30 ticks per second.
The GLBs use relative HD image links. Blender scenes in `hd/ultra/resources/animations/`
use relative Ultra texture links. Their subdivision modifier evaluates after the
shape keys at level two in the viewport and level three for renders.

`reports/animations.tsv` maps each source to its preview or cache. For 104 clips with
no safe match the NPZ keeps `keys` and `positions` in the same coordinates as the GLBs.
The original BAF files retain auxiliary tracks and game metadata. The previews cover
vertex motion only. They do not change the static GLBs or patch the game executable.

The BGF footer may repeat a material. The parser's dictionary loses the repeats, so
`bgf_gltf.slots` restores them before assigning faces. The no-material index 255 is
preserved, following `d3_ReadFaceMaterialId.c`. When normal texture lookup fails, HD
exports can use the static substitutes in `texture_substitutes.py`. The current 158
substitutions are listed in `reports/material-substitutes.tsv`. The append-only
`models-missing-textures.tsv` also contains historical failures from earlier builds.
Substitutes can differ from the intended costume, UV layout or colour.

## SVG

vtracer polygon mode, no speckle filter. Each SVG is rasterised back with CairoSVG at source
size and compared premultiplied; a trace with any pixel off by more than 64 is replaced by
exact pixel runs, because splines dropped single-pixel ground-plan markers and rounded 1-px
notches that a mean-error check missed. All 38 ground-plan maps use pixel runs with zero wrong pixels
(`reports/vectorize.tsv`).

## Speech

LavaSR v2 (code `33ac040`, weights `YatharthS/LavaSR@b98dc8b`) leads AP-BWE, AudioSR and
NU-Wave2 on log-spectral distance in its own VCTK table and runs at thousands of times
realtime. It takes 16 kHz input, so its output keeps only the band above 0.95 of the source
Nyquist (10.5 kHz); below that is the source. Per-file checks (`reports/speech.tsv`): all 5520
have low-band correlation >= 0.99 with the source; generated energy above 11 kHz averages
0.02% of the total. Spectrograms show harmonic extension at -60 to -80 dB, no invented loud
content.

The GPU run aborted twice with glibc heap corruption after about 4000 and 22 files (same file
fine alone); the CPU run of the remaining 1424 finished cleanly, pointing at the ROCm path.
Not root-caused.

## Sound effects and music

AudioSR basic (`haoheliu/audiosr_basic`): general audio (music, effects, speech) to 48 kHz;
the most established open model, slow (diffusion, 50 DDIM steps, about realtime on the
6900 XT after a 3.5 min first-run kernel compile). Files run in 10.24 s windows with 1 s
crossfades. The source band below its measured cutoff (highest frequency within -80 dB of the
spectrum peak; 128 kbps MP3s are band-limited) is kept. `torchaudio.load` is routed to
soundfile because the torchcodec wheel does not load against ROCm torch.

## Textures and painted 2D: SeedVR2 rejected

SeedVR2 (ByteDance, Apache-2.0; native ComfyUI 0.45 nodes, 3B fp16 and 7B sharp fp16) on
`dc_AO_Mauerw_Aa` (128 px stone wall):

- From a 16x Lanczos input it barely restores (blurry).
- Chained 4x steps hallucinate the wrong material: stone becomes wood grain (3B) or
  plastic swirls (7B).
- Refining the ESRGAN result stays faithful and adds slight grain, about 30 s per texture.

The ESRGAN result was the best faithful option. At 2048x1536 (7B, painted 1024x768 screen)
the 7900 XTX hung during tiled VAE decode (`HW Exception ... GPU Hang`), affecting the desktop
shell on that GPU; the ring reset also killed the audio job on the other GPU. Real gains need
a model told what the surface is (prompted diffusion repaint, prompts from texture names),
not chosen yet.

## Props: image edit, then image-to-3D

Per prop (`scripts/props3d.py`): render the original glb (Blender EEVEE, three-quarter view,
1024 px); re-render it with Qwen-Image-Edit-2511 (Apache-2.0; Comfy-Org `fp8mixed` weights,
lightx2v Lightning 8-step LoRA, CFG 1), asking for realistic material detail with the shape
kept; run Comfy-Org's `3d_pixal3d_trellis2_image_to_model` template (TRELLIS.2 + Pixal3D, MIT;
BiRefNet, MoGe), converted to API form by `comfy_workflow.py`; decimate to 50k faces with
4096 px PBR maps baked from the full remesh. `blender_align.py` registers the result onto the
original (PCA frames over the 48 signed axis permutations, ICP with uniform scale) so size,
position and orientation match the game.

Evidence: from the raw low-poly render, TRELLIS.2 rebuilds the low-poly look (faceted mug,
same blotchy texture); from the edited render it builds stave construction and fittings.
lightx2v's "scaled" FP8 file loads in ComfyUI without its `weight_scale` tensors and outputs
noise, hence `fp8mixed`. A first prompt naming "metal wear, carvings, seams" turned dirt grave
mounds into panelled metal; the prompt now asks for detail that fits each material and no new
parts, and `install` rejects fits worse than 0.10 of the object's extent (good fits 0.01-0.06,
the failed mounds 0.16-0.17). About 2.5 min per prop on the GB10.

Running it (linger on at both hosts): on the Spark, enabled user services run ComfyUI
(`guild-hd-comfyui.service`, restarts always) and `props3d.py remote --follow`
(`guild-hd-props.service`, waits for ComfyUI, restarts on failure; an unreachable server ends
the run instead of marking props failed), so they survive a reboot of either host. The audio
jobs ran as detached processes and are finished. Locally, the enabled user timer
`guild-hd-props-sync.timer` (`~/.config/systemd/user/`, 10 min after boot, then every 20 min)
runs `render` (skips finished inputs) and `sync`, then pulls the Spark's audio outputs (`hd/`)
and reports (`reports/spark/`); a local reboot only delays installation, since results wait in
`~/guild-hd-work/props-out` on the Spark. Disable the timer once `reports/props3d.tsv` covers
all props.

### Outline and colour gate (added 2026-12-03)

Spot checks found invented parts (a lantern stuck to a barrel, a wax seal on a certificate)
although the edited input images were clean: the image-to-3D step guesses unseen sides, so a
check on the edited image cannot catch them. Rendering each aligned result from its input's
camera and comparing outlines also exposed fits the surface-distance gate had passed: collapsed
onto part of a flat object, or rotated thin objects such as ropes. `install` now renders every
fit from the input's camera (`blender_render_input.py`, framed by the original) and applies
`prop_check.py`: outline precision >= 0.95 and recall >= 0.75 within 8 px, and at most 4% of
interior cells with a local colour change. Thresholds were set from overlays of the first 346
installed props; 91 failed and fell back to the subdivided model. The check sees one view, so
parts invented on the far side still pass.

### Mesh-conditioned refine (`scripts/refine3d.py`, experimental)

For props where the edit-then-TRELLIS route invented a shape, `refine3d.py` conditions TRELLIS.2
on the existing HD model instead: its surface voxels (32³ or 64³) replace the structure stage,
and four renders from the Pixal3D rig replace the single image. `check` aligns each result,
bakes the source textures onto it (TRELLIS paints lit colour), renders it beside the source and
records the alignment distance and `prop_check` scores; `install` takes only reviewed ids that
also passed the gate (`--allow-gated` admits a gate-rejected id a review found good, never a
failed one), and archives each replaced model.

Run over the 88 review-rejected props at 32³ (2026-12-08/09; 72 s to 37 min per prop on a Spark;
per-id verdicts in `archive/2026-12-08-refine3d/verdicts.tsv`, scores in `check.tsv`, renders
in `evidence/`):

| verdict | count | what |
|---|---|---|
| good, installed | 15 | barrels, casks and barrel tables (12), the gunpowder barrel (p0393, gated at precision 0.943, installed on review), mortar and pestle, a smithy stump (p0261) |
| fair | 26 | close to the source with no gain; stump p0262 (gated, 0.941) shows a dark band and a stepped ledge under the top ring |
| bad | 40 | tall thin posts came back short and straight (stair pillars, house beams: 13), frames thickened, open shelves filled, thin legs merged, curtains shrunk |
| skipped | 7 | light-cone effect meshes and editor helpers (`DUMMY`, `LICHT`), never regenerated |

Rounded, closed props refine well; flat faces, thin parts and tall posts do not. A post one or two
voxels thick at 32³ loses its profile: `TREPPENPFEILER_GEHEIM_Ad` returns 4.7:1 instead of 5.4:1
and thicker in depth, so the uniform-scale alignment fits it at 77% of the height. The 64³
inkwell (over 2 h per stage) kept flat faces cleaner but flattened its sloped shoulder; 32³ stays.
The gate passed 16 of the 40 bad results, so every install follows a review of the renders.

## Movies

`scripts/video.py` cuts the five 640x480 MPEG-1 movies (25 fps, 4head 30 fps; ffprobe reports
field rates) locally into 250-frame FFV1 segments (lossless, all keyframes), because ComfyUI's
decoder could not seek inside the MPEG-1 files (second slice failed with `InvalidDataError`)
and its in-graph slicing returned 237 frames for a 250-frame span. Each segment is restored 2x
(1280x960) with Comfy-Org's SeedVR2 3B int8 video graph, temporal chunking on, colour matched
in CIELAB, H.264 CRF 12. `assemble` joins a movie only when every restored segment kept its
frame count, then muxes the original MP2 audio unchanged. On the JoWooD logo the restoration
sharpens the film's own crosshatched grain and cloud detail; about 4.5 min per 10 s segment
while sharing the GPU with the prop retries. Segments are restored independently, so grain can
jump slightly every 10 s.

## PBR maps

Current decision: CHORD maps for research use, beside the derived height and normal maps,
which stay for comparison.

### CHORD (adopted for research use only)

CHORD (Ubisoft La Forge, SIGGRAPH Asia 2025) is the one open model built to decompose a given
texture into base colour, normal, height, roughness and metalness, with official ComfyUI nodes.
Weights `Ubisoft/ubisoft-laforge-chord` are gated under the "Ubisoft Machine Learning License,
research-only, copyleft" (Hugging Face model card, checked 2026-12-05).

Superseded (option 2 evaluation, same day): no AI material model, derived maps only, revisit
if CHORD's licence changes or an aligned, permissively licensed decomposition model appears.
CHORD was rejected for conflicting with this project's permissive-weights policy and needing
the user to accept its licence personally. The user then chose CHORD and stated the project is
research-only, which the licence permits.

`scripts/chord.py` runs ubisoft/ComfyUI-Chord (`bd1b1c7`, installed in the Spark's ComfyUI) at
1024 px and writes `hd/<path>_chord_{basecolor,normal,roughness,metalness,height}.png`. The
node loads weights with `weights_only=True` and makes no network calls (audited at that
commit). CHORD outputs and anything built on them fall under that licence: research use only,
no redistribution outside its terms. Runs as `guild-hd-chord.service`; the local sync unit runs
`chord.py install`.

Test (shingles, planks, rock face; 1024 px): on shingles it recovers each row's overlap (a lip
along the lower edge) and a roughness map separating gaps from faces, which the derived maps
cannot; on planks and rock its normals are flatter than the derived ones, whose extra relief
comes partly from colour stains read as dents. About 5 s per texture on the Spark once loaded.

### Derived height and normal maps

Built after Marigold's rejection, from the HD colour itself (`scripts/pbr_maps.py`, the classic
Materialize-style method): luminance high-passed at 48 px (FFT, wrapping like the tile) so
shading and colour patches drop out, then a wrapped gradient into a tangent-space normal map,
OpenGL/glTF convention, 2048 px. Strength 6 was set on the four Marigold test materials
(median tilt 19/7/0/12 degrees, p95 53/34/14/44 for shingles, stone wall, planks, rock);
previews show shingle cracks and gaps, stone crevices, plank seams and rock fissures. Known
limit: darker reads as deeper, so dark stains, knots and painted patterns become false dents.
Not done: roughness (no reliable signal in a colour photo), and linking the maps into the HD
models (that means rebuilding the embedded-texture models).

### Rejected

- **Marigold V2** normals (Apache-2.0; ComfyUI native nodes, Comfy-Org template graph) on four
  tiling HD textures (shingles, stone wall, planks, rock face; 1024 px with 64 px wrap
  padding): median surface tilt 2.7 to 4.9 degrees, p95 at most 11 degrees (shingles), i.e.
  almost flat. Marigold estimates scene geometry, and a texture photographed head-on is a flat
  wall to it, so it does not recover the material relief a normal map needs. About 5 min per
  texture on the shared Spark. Graph kept in `.scratch/eval/marigold.py`.
- **StableMaterials** (OpenRAIL) and **MatFuse** (MIT): image input is only a global CLIP
  embedding (StableMaterials `pipeline.py` at `4d45273`, `__encode_image` returns
  `image_embeds`; the input is never VAE-encoded), so they generate a new material resembling
  the input, not maps aligned with it.

## Repaint (textures, painted 2D, foliage)

`scripts/repaint.py`: Qwen-Image-Edit-2511 repaints the current HD image at ~1 MP with
`qwen_edit.REPAINT_PROMPT` (layout, colours and text kept), then Real-ESRGAN x4 + Lanczos to the
hd/ size; the HD alpha is kept (foliage cutouts, sprites). About 30 s per image on spark2. Gate
against the original game image, both composited onto black through their alphas and box-
downscaled to 16 px: luminance correlation >= 0.80 and <= 1% of cells recoloured (chroma move
> 30 beyond the median). Set on an 8-image pilot of facades and doors: faithful repaints 0.83 to
0.97 and 0 to 0.4% recoloured; a repaint that turned cream infill green had 2.3% and is
rejected. A full-resolution gate failed: added detail alone dropped correlation to 0.78 to 0.90.
Previous ESRGAN versions are kept in `.scratch/repaint/esrgan/`; results in reports/repaint.tsv.
Every upscale is checked against its repaint before install (`upscale.check_upscale`, shrunk
back: mean luminance shift <= 8, std ratio 0.5 to 2, correlation >= 0.90 from input std 10); a
lost Vulkan device writes black at exit 0, and the first install wrote 691 black textures that
way. The Sparks also upscale the 286 rejected repaints, about 50 min of wasted GPU time.

Upscaler for the x4 step, tested 2026-12-06 on 12 passing repaints (map, painting, UI wood and
stone, shingles, slate, plaster, tiles, grass, metal, branches) on spark2 against two newer
clean-input models: 4xNomosUniDAT2_box (DAT2, CC-BY-4.0) and 4xNomos2_hq_atd (ATD, CC-BY-4.0).
Shrink-back PSNR vs the repaint, mean/worst: x4plus 35.7/24.2 dB, UniDAT2 46.2/41.8, ATD
44.2/37.3; Laplacian std 19.4, 8.2, 20.3; s per image (sharing the GPU) 19.5, 43.4, 70.4. Crop
sheets decide it: the Qwen repaints carry a fine regular grid (faint even in bicubic); UniDAT2 and
ATD reproduce it (their PSNR is fidelity to the artefact, ATD's detail score is the grid), and
UniDAT2 stays soft. x4plus, trained on degraded input, removes the grid and sharpens soft repaints
(snowy shingles, 24.2 dB: crisp branches, same layout). Real-ESRGAN x4plus stays.

CHORD normals are DirectX convention (green down): against the OpenGL derived maps the green
channel correlates -0.50 and -0.55 on shingles and rock while red agrees (0.54, 0.27).
`models.chord_maps` flips green and packs roughness (G) and metalness (B) for glTF.

## Review of all generated assets (2026-12-08)

Every class was judged by eye on contact sheets (original beside HD, plus centre crops), with a
measurement where one separates good from bad. Verdicts, sheets and every replaced file are in
`archive/2026-12-08-*/` (`verdicts.tsv` per class); replaced `hd/` files keep their path under
`replaced/hd/`.

- **42 images the first ESRGAN pass darkened or flattened** (`fix42`): each rerun on spark1 with
  x4plus, 4xNomosUniDAT2_box and 4xNomos2_hq_atd, one model chosen per class from crop sheets:
  UniDAT2 for the 22 font and symbol glyphs and 3 effects, ATD for the 16 dark and snow floors,
  x4plus for one `Kritzelkratz` texture (`choice.tsv`). x4plus alone fell back to Lanczos on 35
  of the 42. 63 models embedding them were rebuilt.
- **Props (651)**: of 512 installed TRELLIS models, 340 good, 84 fair, 88 bad (invented spigots,
  caps and lumps; colours turned dark, brown or black; lost markings; effect meshes and editor
  helpers that should never have been regenerated). The 88 went back to the subdivided original
  (`reports/props3d.tsv` status `review-rejected`). Of the 139 the outline gate had rejected,
  134 were rightly rejected and 5 matched the original (`review-ok`, installed).
- **Repaints (691)**: first pass on full images: 627 good, 38 fair, 26 bad. A second pass on
  original-beside-repaint sheets and centre crops found what the first missed: facades whose
  beams, panels, doors or windows moved; stone turned to polished gold; grey metal turned blue or
  rusty; maps with invented lakes and woods; white specks painted into black openings (the
  original's pure-black pixels are near-black in every ESRGAN version, bright in 105 repaints,
  `black_specks.tsv`). Final: 572 good, 46 fair, 73 bad. The 73 are back on their ESRGAN versions
  (`review-rejected`). The 16 px gate passes all of these: layout drift by a few cells and
  recolouring of small parts stay under its thresholds, and no edge-correlation scale tested
  (64 to 256 px) separated the bad facades from good ones either.
- **The 73 reverted repaints, upscaled again**: a fresh x4plus pass matches their ESRGAN versions,
  so the question was only whether another model beats x4plus. Partial-denoise Qwen repaints
  (`repaint.py --denoise`, 10 ids at 0.35, 0.5, 0.7) keep the layout but stay close to the
  ESRGAN input up to 0.5, and at 0.7 already redraw (thicker skull outlines); not adopted.
  UniDAT2 over all 73, ATD over 13 candidates: on most, UniDAT2 turns dither into contour bands
  and speckle and x4plus stays. 11 moved (`archive/2026-12-08-rerun73/choice.tsv`): UniDAT2 for
  10 where x4plus invented or lost content (a grid on plain metal, branches in a smoke gradient,
  a hard grid on a tarp, black glass, muddy rose window, heavy outlines on a sketch) or fell back
  to Lanczos; ATD for one wood that x4plus turned to grey marble. Two stay x4plus: a plank
  texture (the others add specks) and `sf_mrwr_30l_1n_Rat_schmalLi`, whose coarse colour dither
  none of the three handles (fair). 19 models embedding them were rebuilt. Reviewed by eye
  2026-12-09 (`archive/2026-12-09-wood-detail/verdicts.tsv`): 7 good, 3 fair (blotchy window
  panes, speckled rose-window glass, soft skull lines), each better than the x4plus it replaced.
  The ATD wood (`hz_flch_22a_2n_hellmitastloch`, 64 px source) was posterized into flat patches,
  as was UniDAT2; it is now a Lanczos base plus the x4plus detail finer than one source texel
  (`wood_cand.py` there, wrap-padded so it tiles like its source), keeping the source colour,
  grain layout and knot.
- **SVG (60)**: all good; regions, centre markers and gradients match.
- **PBR maps (1458)**: derived height and normal maps usable everywhere. CHORD reads mid-scale
  relief the derived maps miss (window muntins, bevelled tiles, iron bands); its median tilt is
  2.7 degrees against 4.9 for the derived maps, and the 47 maps with more than 2% of pixels past 45
  degrees are real bevels, not errors (`normal_tilt.tsv`).
- **ESRGAN HD images**: 48 random originals rerun with UniDAT2 and ATD: both turn the originals'
  dither and compression noise into coloured speckle on stone, plaster and tiles; x4plus
  denoises. x4plus stays for plain originals. Its weakness is fine grain smoothed away
  (`MARMOR1B`, `sf_kachel_boden4`).
- **Fonts**: the interim alpha traces were superseded by the [Gothic redraw](#fonts).
- **Movies**: SeedVR2 output good; frame counts match the originals.
- **HD models**: 24 random models rendered beside their originals found three faults, fixed in
  this round: subdivision rounded every crease chain (pentagon floors became ellipses, picture
  frames pillows), opaque materials showed the upscaler's RGB under a shared colour-keyed
  texture's alpha (113 materials in 82 BGFs, e.g. the cemetery gate), and one repaint
  (`mt_AO_rusty_Ai`) striped a machine. `blender_subdivide.py` now creases corner vertices where
  three creases meet or a crease turns by more than 35 degrees; `models.on_black` flattens such
  textures onto black, as the engine shows the BMP's key colour.
- `original/resources/textures/_DYNAMIC/Boden/Erde_high_2.bmp` is 26 bytes short in the game
  data; its last row is missing in every version.

## Ultra pack

The source for this pass is the reviewed HD tree. Keep `hd/ultra/` together. The 8K
images have four times the pixels of the 4K versions, and one decoded RGBA texture
can take 256 MiB before mipmaps. The standalone HD models remain the lighter option.

- `detail.py` doubles the HD colour images with a wrap-padded contrast pass on 3D
  textures and bicubic enlargement. It adds fine fibres along the dominant direction
  of timber, interlaced threads on fabric and grain on stone, metal, plaster, paper and
  ground in the corresponding material folders. The pattern repeats every 1,024 pixels.
  Artwork in unknown folders gets only the contrast and scale pass. The extra detail
  is procedural or interpolated. Source features lost at the original resolution
  cannot be recovered this way.
- `surfaces.py` packs tangent-space normals, height and ORM (red cavity occlusion,
  green roughness, blue metalness). It uses CHORD where available, flipping the normal
  green channel for glTF. Elsewhere it derives shallow relief and roughness from local
  luminance and assumes a dielectric. Painted shadows and lettering can read as dents.
  The cavity estimate does not account for neighbouring geometry.
- `models.py --ultra` gives the BGF meshes a third subdivision level, with a clamped
  three-segment bevel on closed solids. Open sheets and cards retain their boundaries.
  Shared 8K base colours and maps use relative URIs. When a colour-keyed texture is
  also used opaquely, the opaque material gets a copy flattened onto black.
  Reviewed prop copies keep their own topology, UVs, baked normals and metallic-roughness
  data. Only their colour atlases are enlarged. Run this after installing reviewed props.
- `blender_materials.py` builds an asset library for the shared textures. UVs drive
  both the normal map and height bump. The material folders determine the additional
  microrelief, cloth sheen, wood coating or metal anisotropy. Bump distances are in
  scene units and may need adjusting when importing at another scale.
- The original paint pass in `controls.py` supplied 491 drawings. The
  [rendered controls](#rendered-controls) now supersede those PNGs and SVGs. The system icons and repeating button rails
  have gold accents on enamel. The F1–F12 keys use paths from the Gothic menu face.
  The compass and two clock hands use 48 orientations each with fixed pivots.
  Window trim follows the original padded strips. Sliders in `gauges.py` use repeatable tracks and
  separate end pieces. The eight player colors have distinct fills and the small
  empty slider has a transparent channel. The dice have three projected faces,
  engraved edges and inset pips. The seventh face keeps the question mark.
  The deck keeps the original suit and rank order. Its corner lettering and the
  route numbers use paths from the Gothic menu face in `cards.py`. Keep the decoded originals
  in place when rebuilding. In `insignia.py`, the route and status icons, magnifier and
  question mark use each source frame’s alpha bounds to position the drawing.
  `manuscript.py` draws the open book with blank text areas, the page arrows,
  14 opening frames, the parchment tile and 12 roll frames. The animated book
  uses new German verse set in Gothic outlines. `joinery.py` draws the carved
  frames and window controls.
  The menu frames keep the centre transparent. The paint pass is still available for rebuilding the source
  drawings. `detail.py` gives installed Blender scenes priority.

### Rendered heraldry and work icons

Use the Blender link on a banner, city crest, hammer or pickaxe in the browser.
The 26 heraldic scenes pack their paint and use curved relief geometry with
a cast backing. They represent the visible face. The fine motifs are painted
and bump mapped. The nine mounts add a separate beveled board, gold edging
and inset stones. See [design sources and differences](heraldry.md).

The two work icons have fully modeled heads, handles, ferrules and grips.
Each bank shares a scene. Blender frames 1–24 correspond to sprite numbers 0–23.
The swing follows the angle of the haft measured in the original cells. The
loop in `work.webp` has an illustrative 70 ms frame duration.

For a full local rebuild use an empty staging path. The 17 reviewed paint
textures are in the dated archive. The original game cells supply placement.

```sh
work=$(mktemp -d .scratch/atelier-rebuild.XXXXXX)
for bank in _HAMMER _SPITZHACKE; do
  PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
    -P scripts/blender_sprites.py -- "$work/raw" "$bank" 8192
done
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_heraldry.py -- "$work/raw" 8192 archive/2026-12-15-atelier/paint/*.png
for folder in "$work"/raw/_*; do
  uv run scripts/rendered_ui.py "$work/raw" "$work/stage" "${folder##*/}"
done
```

Inspect the staged images at actual size. Archive each replaced file before
installing the staged `hd/` hierarchy. Use atomic replacement because some
older outputs are hard linked. Regenerate the browser index after installation.
`detail.py` downsamples the master if the 8× PNG is missing. Rebuild a missing
Blender master from the scene before running the generic master pass.

### Rendered controls

The following Blender 5.3.1 EEVEE steps cover 624 controls, icons and ground plans.
The 38 `Riss_*_C` colour maps are still exact vector traces of the
original data. The game checks RGB values in `d2_LoadBuildingGroundplan.c`
in guild-rebrew. Retain the colour maps alongside the rendered plans.

- `blender_dials.py` models the compass and two clock hands around their
  respective pivots. Their 48 poses use frame numbers 1–48. The script sets
  output dimensions per frame from the game cells. A saved scene opens with
  frame 1's aspect ratio. Use the script for correctly cropped sprite exports.
- `blender_dice.py` cuts hemispherical pip wells into beveled solids. The
  visible faces, three-pip diagonal and question-mark state follow the game.
- `blender_tokens.py` renders a single lens and a rotating question mark.
  `rendered_ui.py` positions the lens in 24 cells and fits the 25 token views.
- `blender_emblems.py` builds 61 controls and markers from beveled shapes,
  enamel, metal, wax and ribbon. It packs the menu font for raised lettering.
  `rendered_ui.py` crops each render to its alpha bounds and fits it to the
  decoded cell. Antialiasing can inset the tips of the narrowest arrows by
  two pixels at 8×.
- `blender_cast.py` builds 363 front-facing reliefs with the approved 8K paint
  packed into each scene. `blender_inlay.py` shapes the surfaces and adds
  details including twisted wire, stone settings, binding and corner plates.
  Grain affects both bump and roughness. Some shadows remain in the paint.
  These scenes are intended for the front camera.
- `cast_ui.py` checks dimensions against the old banks, fits the dice and
  generates the smaller PNGs. At the edges of repeating pieces, shading fades
  to the old colours over 3.5% of the short side so tiles join at each scale.

For a local rebuild, run from the project root in Bash. The first four
groups use the paint from before the first relief pass. The two new groups
use the paint from before the inlay pass. All six use the last installed
layout for matching edges. The font files under `hd/gfx/fonts/` must be present.

```sh
set -eu
work=$(mktemp -d .scratch/inlay-rebuild.XXXXXX)
old=archive/2026-12-15-casting/replaced
latest=archive/2026-12-15-inlay
paint=()
for group in plans paper rail wood trade event; do
  reference=$old
  case $group in trade|event) reference="$latest/replaced" ;; esac
  while read -r path; do
    paint+=("$reference/hd/ultra/masters/$path")
  done < "$latest/$group.txt"
done
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_cast.py -- "$work/panels" 8192 "${paint[@]}"
uv run scripts/cast_ui.py --reference "$latest/replaced" "$work/stage" "$work"/panels/*/*.png
mapfile -t symbols < <(cat "$latest/buttons.txt" "$latest/status.txt")
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_emblems.py -- "$work/icons" 8192 "${symbols[@]}"
uv run scripts/rendered_ui.py "$work/icons" "$work/stage" _SYSTEM_ICONS _AUSWAHL \
  _ANTIPP _PANEL_KARTE_SYMBOLS _INFOPANEL_SYMBOLE _SPIELERINFOS _INFOZEICHEN _SIEGEL
for step in dials dice; do
  PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
    -P "scripts/blender_$step.py" -- "$work/raw" 8192
done
uv run scripts/cast_ui.py --reference "$old" "$work/stage" "$work"/raw/*/*.png
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_tokens.py -- "$work/tokens" 8192
uv run scripts/rendered_ui.py "$work/tokens" "$work/stage" _LUPE _FRAGEZEICHEN
```

Inspect the staged results, archive the files they supersede and install by
atomic replacement. Keep the shared bank scenes with their frames. Rebuild
`reports/browser-index.json` after installation. The 8× cells remain the
reference for playback. The timing of the preview loops is illustrative.

### Interface miniatures and frames

The studio pass adds 368 cells. For 128 of them, `blender_goldsmith.py` and
`blender_miniatures.py` build geometry for the artwork, including all 43 room
signs, 22 activities and 17 council emblems. The clock and compass are faces
for the animated hands above. Lettering uses the Gothic menu font. Both
`_MISC` ratings in each pair share the full model. The shorter cell takes
the left part of the render using its exact share of the full cell width.

The other 240 cells use their earlier 8× images as paint for reliefs.
`blender_mounts.py` and `blender_inlay.py` add fittings and trim. Cursor shafts
follow the painted centreline. Thin overlays inherit the reference alpha
at each resolution so their openings stay clear. The 70 rails preserve
edge pixels. The two reserved cells `_EXTRA_SYMBOLS_0` and `_EXTRA_SYMBOLS_4`
retain the original red cross and black field.

Use Bash from the project root with the Gothic font installed in the project.
Use the archived images for input so the previous lighting is never applied twice.
Seven modeled cells in mixed banks use the same placement as the dice.

```sh
set -eu
work=$(mktemp -d .scratch/studio-rebuild.XXXXXX)
archive=archive/2026-12-15-studio
ref="$archive/replaced"
mapfile -t relief < <(cat "$archive"/{rails,panels,symbols,cursor}.txt |
  grep -Fvx -f "$archive/extra.txt" | sed "s@^@$ref/hd/ultra/@")
mapfile -t extra < "$archive/extra.txt"
mapfile -t models < <(cat "$archive"/{metal,work,rooms}.txt)
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_cast.py -- "$work/fixed" 8192 "${relief[@]}"
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_goldsmith.py -- "$work/fixed" 8192 "${extra[@]}"
uv run scripts/cast_ui.py --reference "$ref" "$work/stage" "$work"/fixed/*/*.png
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_goldsmith.py -- "$work/icons" 8192 "${models[@]}"
uv run scripts/rendered_ui.py "$work/icons" "$work/stage" _MISC _EXCHANGE \
  _PANEL_BUTTONS _RAUMICONS _KAMMERN _TAETIGKEIT
```

Check the 1,104 PNGs and 353 scenes before installing. Archive each replaced
file and replace it atomically. Use `blender` for the 368 paths in the master
inventory, then rebuild the browser index. Small symbols are interpretations
of the supplied art. Review them at the intended display size.

### Town and treasury

The 73 rows of `scripts/town.tsv` select HD models and two orthographic
camera angles in degrees for each building. The slot numbers follow
`original/Data/A_Geb.json` from `AGebConverter`. The camera estimates use
the silhouettes and colours in the decoded GEB and MAP cells. Each packed
scene opens on the street view. Set frame 2 for the high-angle map view.
`scripts/town.py` applies the dark ink and gold outline during placement.

This pass adds mesh relief from the UV textures on selected roofs, timber
and masonry, plus finer grain, bump and varying roughness in the materials.
The market, camps, mine, forest, chapel yards and gate use arrangements of
multiple game objects. The street views include modeled details such as
paving stones, grass and a hearth. The staging and camera angles are
interpretations. Some game models differ from the original icon art,
particularly the wells. The statue map cells use the corresponding modeled
monuments in place of the small original marks.

The 15 coins follow the currency entries in `original/Data/A_Obj.json`
from `AObjConverter`. Their dies use the archived 8× images and, for seven
worn designs, the small decoded originals. The flans have a closed back,
an uneven circumference, a raised rim, beads, and relief with varying
polish. The new ornament is interpretive. No inscription was transcribed.

Run from the project root with an unused work directory and the HD models
present. For a subset, pass the same canonical slot numbers after `8192`
and after `"$work/stage"` on the two town commands. The currency bank
selection in `rendered_ui.py` covers only these 15 coins.

```bash
work=.scratch/town-rebuild
ref=archive/2026-12-16-town/replaced/hd/ultra/gfx/GILDE_ADD_ON_ENGLISH
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_town.py -- "$work/town" 8192
uv run scripts/town.py "$work/town" "$work/stage"
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_mint.py -- "$ref" "$work/mint" 8192
uv run scripts/rendered_ui.py "$work/mint" "$work/stage" OBJ OBJ+64
```

The 83 building cells and 88 map cells share scenes across banks, including
the +64 splits. The placement script checks that each alias matches its
decoded counterpart byte for byte. Keep the five building crosses and the
cross at OBJ slot 75. Check the 558 staged PNGs against the existing
dimensions, review both views and open the 88 scenes before installation.
Archive the previous outputs, replace each file atomically, mark the 186
master rows as `blender`, then run `uv run scripts/browser_index.py`.

### Inventory, portraits and backgrounds

The inventory pass replaces 683 OBJ images. It also covers 142 character
portraits, seven screens and the tutorial map. The 833 images use 789
Blender scenes. The 44 repeated images share a scene and retain separate
paths at all three sizes. `collection.py` checks the original bytes and
the dimensions of each alias before linking it.

`scripts/collection.tsv` has one tab-separated row per independent scene,
without a header. Paths are relative to the graphics root's parent.
The second column selects the geometry and material treatment.

| Treatment | Scenes | Construction |
| --- | ---: | --- |
| `model` | 157 | Object number in column 3. `blender_workshop.py` and `blender_market.py` model the individual pieces, including book spines and clasps, cask staves, glassware, jewelry and furniture. |
| `prop` | 52 | HD model path, azimuth and elevation in columns 3–5. Uses the textured geometry, surface relief and material treatment from the town pass. |
| `mesh` | 67 | Fits a textured HD game model to its sprite. Columns 3–5 give the model path, azimuth and elevation. |
| `solid` | 365 | Columns 3–4 give the object number and recipe. Blender builds miniatures from individual parts or infers a closed volume from the sprite silhouette. |
| `portrait` | 140 | Convex painted relief with strokes running along the colour contours. A skin mask softens the brushwork. |
| `setting` | 8 | Screen number in column 3. `blender_backdrops.py` fits modeled ornaments over a shallow relief, including the desk coins, cabinet edging, bridge and cathedral window. |

The garden, building and vessel recipes delegate objects 4, 5, 86, 119,
128, 217, 219, 307 and 620 to `blender_hearth.py`. The fireplace and
brewing heater use individual stones and metalwork. The forge oven has
a curved roof, chased trim and separate vents. The still and receiver
use hollow glass profiles. The fires use emissive surfaces, curved flame
meshes and a warm point light. The inventory masters stay static. See the
[side-by-side renders](../reports/Gilde-Hearths.jpg).

The `workshop` recipe in `blender_artisan.py` delegates objects 40, 117,
118, 135, 137, 139, 156, 349, 353 and 519 to `blender_handtools.py`.
[Compare the ten designs](../reports/Gilde-Handtools.jpg). The smith’s
and carpenter’s hammers, paired chisels, clamp and plane sit on their
own display boards. The pins extend through the back of each board.
The clamp has helical threads. The plane has separate cheeks and a blade
opening. The anvil has a square hole through the heel and rests on a
banded block. The grindstone has an axle, crank, frame and trough.

The material nodes vary roughness and bump depth across forged metal,
polished edges, timber, rawhide and horn. The small source icons set
the pose and outline. Edge wear, concealed geometry, mounting hardware
and decoration are interpretations. The scenes are static.

The 641 inventory designs have free-standing scenes. The original icons
only show one view. Some rooms use open cutaways, and documents can have
painted insets. Sculpted objects can join overlapping shapes and carry
front colours onto their backs. The portrait and setting scenes retain
painted reliefs. These are icon scenes without rigs or collision geometry.
The quoted 8K size refers to the long edge of each final canvas.

Use an empty work directory with the HD models in `hd/resources/objects/`
and the OBJ scenes for coins 61 and 63 in `hd/ultra/`. For example, to regenerate a batch of
16 independent inventory designs, use the same rows for the render,
placement and scene checks. Repeated cells follow their canonical row
through `masters.sprite_scene`. Check both local and destination free
space before each batch. The inventory renderer pauses below 80 GiB
and resumes at 83 GiB to leave at least 75 GiB free.

```sh
work=.scratch/collection-rebuild
ref=archive/2026-12-16-collection/replaced
mkdir -p "$work"
awk -F '\t' '$2 == "mesh" || $2 == "solid" {print; if (++n == 16) exit}' \
  scripts/collection.tsv > "$work/batch.tsv"
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_inventory.py -- "$ref/hd/ultra" "$work/native" "$work/batch.tsv" 8192
uv run scripts/collection.py "$work/native" "$ref" "$work/stage" "$work/batch.tsv"
```

For other treatments, use `scripts/blender_collection.py` with arguments
`"$ref/hd/ultra" "$work/native" 8192 "$work/batch.tsv"` and select the
corresponding rows. The `prop` and `model` treatments use a square
canvas before fitting. The other treatments render directly to the master aspect
ratio. Staging derives both smaller PNGs from the master. For a batch of
`mesh` and `solid` rows, reopen the staged scenes and check the saved
camera, input specification, packed images, evaluated faces and spread
of the geometry along its principal axes.

```sh
PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 \
  -P scripts/blender_inventory_check.py -- "$work/stage/hd/ultra" "$work/batch.tsv"
```

Check the three image sizes, alpha bounds, aliases and side views before
installing. Review the comparison sheets. Keep the previous files in
`archive/<date>-<reason>/replaced/hd/` and atomically replace each live
path. The 833 master rows retain their `blender` treatment. Confirm the
browser index still points to every image and scene. The original inventory
evidence is in `archive/2026-12-16-solid/`. For rows in
`reports/Gilde-Solid.tsv` with batch names starting with `hearth-`,
the current side and rear renders are in
`archive/2026-12-16-hearth/candidates/<batch>/`. The nine selected
manifest rows are in `archive/2026-12-16-hearth/evidence/all.tsv`.
For the `bench-` batches use `archive/2026-12-20-bench-tools/`. The
`evidence/all.tsv` manifest lists the ten objects. The three batch
manifests split the work into hammers and hoe, joinery tools and comb,
and anvil and grindstone. The corresponding `candidates/<batch>/` folder
contains the front, side and rear renders and the editable Blender scenes.
The production renders used the installed Mesa llvmpipe software renderer
after earlier GPU context failures.

#### Firelight

[View the animated hearths](../reports/Gilde-Firelight/index.html).
The separate pack uses the original 8K Blender scenes in `hd/ultra/gfx/`
as inputs. Open fire, campfire, cooking fire, fireplace, brewing heater
and distillery have moving flame meshes. The forge has glowing coals.
The closed oven and glass receiver have no visible fire in the source
scenes and remain static.

`blender_fire_motion.py` adds travelling waves to the horizontal contours
of the flame meshes in `blender_hearth.py`. Shape keys keep each root
fixed. Sparks cool and disappear before they return to the wood. The
light, emission and charcoal shaders have keyed cycles. Blender plays
frames 1–48 at 24 fps. Frame 49 closes the cycle and is excluded from
the WebP. The curves are art-directed. They do not simulate combustion.

Use a new staging folder on the same filesystem as the final package.
The following commands run from the project root. Check available
space on the home and work filesystems first. The Blender steps check
headroom before each render. The pack builder checks before each design.
Run one scene at a time to limit memory use.

```sh
set -e
work=$(mktemp -d .scratch/firelight.XXXXXXXX)
for object in 4 620 86 119 5 217 307; do
  df -h "$HOME" .
  PATH=/usr/bin:/bin blender -b --factory-startup -t 5 --python-exit-code 1 \
    -P scripts/blender_fire_motion.py -- "$work/loops" 1024 "$object"
  PATH=/usr/bin:/bin blender -b --factory-startup -t 5 --python-exit-code 1 \
    -P scripts/blender_fire_check.py -- "$work/loops" "$object"
  uv run --no-sync python scripts/fire_gallery.py "$work/loops" "$work/Gilde-Firelight" "$object"
done
uv run --no-sync python scripts/fire_gallery.py "$work/loops" "$work/Gilde-Firelight" --finish
vnu "$work/Gilde-Firelight/index.html"
```

The check reopens each scene, compares keyed geometry, light and shader
state at the loop boundary, and renders frame 1 at 8K. The gallery builder
checks transparent margins and decodes each WebP frame, comparing its
visible pixels and timing against the render sequence. The standalone
ZIP includes the local Gothic font, viewer, seven scenes, loops, 8K
stills and preview posters. Archive existing reports before installing
a replacement. No changes to the game or static inventory ZIPs are needed.

#### Refresh the collection packages

After updating the live assets and `reports/Gilde-Collection.tsv`, stage
the six ZIPs that include this catalogue in a fresh directory.

```sh
uv run --offline --no-sync scripts/collection_packages.py .scratch/collection-zips \
  Collection Inventory-8K UI Rendered-UI Portraits-8K Settings-8K
```

The script checks asset paths against the existing ZIPs and the current
manifests. It reads assets from `hd/ultra/` and its `masters/` directory.
It reuses the additional UI previews in `archive/2026-12-16-collection/`.
Each staged ZIP is read back and checked against the SHA-256 of each
input. Keep the adjacent checksum lists as evidence. Archive the old ZIPs
under `replaced/reports/` before atomically replacing each verified file.
The script only writes to the staging directory.

### Individual 2D masters

Run `uv run scripts/masters.py` after the Ultra graphics and fonts. Every sprite
and bitmap has a PNG under `hd/ultra/masters/gfx/` with the original aspect ratio
and a long side of at least 8,192 pixels. Existing outputs are skipped. Archive
the corresponding master before changing a drawing and rebuilding. The 24 remaining sources
already at or above that size use hard links. Replace those files atomically.

The build renders 2,085 assets in Blender, draws 863 glyphs from CFF paths,
retains 667 blank or marker slots, and enlarges 187 raster sources with Lanczos filtering.
These cover 147 red crosses, two reserved cells and 38 colour maps used by
the ground-plan logic. Another 24 retain their existing resolution.
The 3,002 texture masters remain in `hd/ultra/resources/textures/`. Master dimensions
vary by sprite, so the 4× and 8× banks remain the layout references.

This is an offline art pack. Use the [motion companions](#motion-and-materials) to
preview animations. Existing Ultra images and models are skipped on rerun. Archive
affected files before rebuilding them. The library builder refuses to overwrite
an existing `Guild.blend`.

## Public art gallery

The [gallery](https://maci0.github.io/guild-hd/) is a separate static site.
Use `gallery/catalog.tsv` for the English titles and the explicit list of
306 procedural designs. The local asset browser and its comparison images
contain source material and must stay out of this site.

For every selected solid, `blender_gallery_check.py` builds the recipe with
no reference file. It checks the evaluated coordinates against the saved
Blender scene and the archived scene and master links. Images, libraries,
fonts and vertex colours disqualify a scene. The check also inspects the
seven motion scenes. The front view of a saved model uses the framing
of its inventory slot. Camera framing uses no game pixels in the render.

Start each new export in an empty directory. The following commands run
in Bash from the project root with the installed Blender, Mesa and project environment.
They use the same three typefaces and license texts as the Guild state
machine atlas. Pass `--fonts` to the final step if the built atlas fonts
are outside `~/Projects/guild-rebrew/tools/fsm-atlas/dist/fonts`.

```sh
work=$(mktemp -d .scratch/gallery-XXXXXXXX)
mkdir -p "$work/log" "$work/raw"
# Test the available space on the machine and at the destination before each batch.
check_gallery_space() {
  for folder in "$HOME" /tmp "$work"; do
    df -h "$folder"
    test "$(df -B1 --output=avail "$folder" | tail -1)" -ge 89120571392 || return 1
  done
}
uv run --no-sync python scripts/gallery_site.py "$work" --plan
gallery_blender() {
  PATH=/usr/bin:/bin VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json \
    LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
    blender -b --factory-startup -t 7 --python-exit-code 1 -P "$@"
}
check_gallery_space && gallery_blender scripts/blender_gallery_check.py -- "$work" > "$work/log/audit.log"
grep '^REJECT' "$work/log/audit.log"
check_gallery_space && gallery_blender scripts/blender_gallery.py -- "$work/raw" 21 117 218 307 238 16 5 353 > "$work/log/pilot.log"
check_gallery_space && gallery_blender scripts/blender_gallery.py -- "$work/raw" 663 > "$work/log/flute.log"
check_gallery_space && uv run --no-sync python scripts/gallery_assets.py "$work"
helpers=archive/2026-12-20-art-gallery/evidence/coverage
mkdir -p "$work/coverage/vector" "$work/site/type"
cp "$helpers"/{audit,arms,candidates,target,expanded,letters,vectors}.py "$work/coverage/"
export PYTHONPATH="$PWD/scripts"
check_gallery_space && uv run --no-sync python "$work/coverage/candidates.py"
check_gallery_space && gallery_blender "$work/coverage/target.py" > "$work/log/target.log"
check_gallery_space && gallery_blender "$work/coverage/arms.py" > "$work/log/arms.log"
for step in expanded letters vectors audit; do
  check_gallery_space || exit 1
  uv run --no-sync python "$work/coverage/$step.py" > "$work/log/$step.log" || exit 1
done
check_gallery_space && uv run --no-sync python scripts/gallery_status.py "$work"
check_gallery_space && uv run --no-sync python scripts/gallery_site.py "$work"
```

Eight selected pieces and the flute have new square gallery renders. The
saved flute had a vertex mismatch, so all three flute views come from its
new render. Other mismatches stop the site build. The exporter works in
batches of twelve and records each completed model in `records/`. An
interrupted export can resume in the same directory with unchanged inputs.
The front views measure up to 1,600 pixels. Side and back views use 224
or 560 pixels. The seven animations use 48 frames at 640 pixels.

The second list, `gallery/extra.tsv`, adds 143 more miniatures, 706 interface
images and 26 heraldic reliefs. The public files use numeric identifiers.
The supplemental audit allows packed lettering from the project, paint
from the project's vector banks and the 17 reviewed paintings in
`archive/2026-12-15-atelier/paint/`. Each heraldic scene must pack an exact
copy of its painting. Never substitute the historical comparison sheets.
The supplemental views use a 960 or 1,440 pixel maximum edge. The 491
vector alternatives are regenerated from the current drawing functions.
The three project marks use SVG directly. The 12 fonts are rebuilt from
the lettering recipes and checked against the installed font tables.

The [status page](https://maci0.github.io/guild-hd/status.html) reads a
snapshot. Refresh the catalogue, browser index and local build reports
before taking a new snapshot. The audit checks output presence and reads
FLAC and movie headers. The local `coverage/slots.tsv` maps each numbered
entry to a path. Keep the full ledger private. The site exports relative
catalogue identifiers as plain text. Missing texture references omit the
internal missing-file prefix. Only the names of individual objects and
buildings come from the decoded A_Obj and A_Geb tables. Keep the tables,
their local source paths and all game files outside the public tree.

Search by name, filename, five-digit slot or object number such as
`#134`. Select **Entire catalogue** for entries with completed artwork.
Slot numbers link to the status page. Published artwork links back to
its canonical slot, including when reached through a shared design.

Source-dependent artwork, recordings,
missing references and pending decoders get placeholders. This flag is
separate from technical review and missing outputs. Numbers apply to one
snapshot and can change when the catalogue changes.

The goldsmith's bench is work 3001. `gallery_assets.py "$work" --still` exports it
from `reports/Gilde-Goldsmith-8K.png` as a full-size WebP, a 1,600 pixel view and a
thumbnail. A full gallery build does this after the miniatures.

Only the files in the verified `site/` directory belong on the independent
`gh-pages` branch. The builder rejects unexpected files, symlinks and WebP
metadata, and writes a SHA-256 list outside the site. Check the rendered
page, search, downloads and deep links before publishing any update.

## Photoreal still

`scripts/photoreal/` builds a goldsmith's bench of about 1400 from Python alone and path-traces it in Cycles.
Geometry is original. The only outside images are CC0 texture maps from Poly Haven, pinned by URL and
MD5 in `textures/*.json`. No game file is read.

The workers are Sortie VMs with 4 vCPU. Uploads to them ran at 0.7 MB/s and their downloads at about 80 MB/s, so
each worker receives only the scripts (under 1 MB), fetches the maps itself and builds the scene. The scene needs
about 8 GB of memory while rendering. `farm.py bake` stops unless all workers report the same geometry digests.

```sh
cd scripts/photoreal
/usr/bin/blender -b --factory-startup -P stub.py -- ../../.scratch/photoreal/farm/stub.blend
./launch.sh $(seq -w 1 50)          # needs a clean clone of the repository, see CLONE in the script
./farm.py preview NAME --workers 1-5 --parts gold,cloth --region 0.46,0.65,0.63,0.82
./farm.py bake --samples 384 --workers 1-50
./farm.py final --workers 1-50      # sortie restart: the blender profile renders each worker's 24 tiles
./farm.py collect final --workers 1-50
./farm.py fill final --workers 1-50 # tiles of workers that never came up
```

- The picture is 1200 tiles of 192 x 144. Each frame of the baked scene is one tile: a longer lens from the
  same place, shifted. Blender clamps `sensor_width` at 1 mm without a warning, so cropping the sensor breaks
  grids of more than 36 columns. `tests/test_photoreal_tiles.py` checks every tile in Blender.
- Tiles hold noisy linear colour with albedo and normal. The whole picture is denoised at once on the CPU,
  which avoids seams. Blender's GPU denoiser left dashes and stripes on this host's Radeon.
- The denoise and finish of 7680 x 4320 pixels took 157 s and 8 GB in a rehearsal.
- `data/glass/caustics.py` traces the sun through the glass into a map. Run it again after moving the sun or a
  vessel. `data/cloth/settle_*.py` made the cloth meshes, and the coin poses in `data/gold/` rest on that velvet.
- `ntfy.sh` carries a new VM's address. It stopped answering after a launch of 50 at 12 in parallel, and two
  VMs never connected.
