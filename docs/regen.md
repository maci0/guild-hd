# Regeneration: model per category

The model for each `ai_regen`/`svg`/`font` catalog category (`docs/catalog.md`), why, and how
the output is checked. Research date 2026-12-02; licences as the projects state them. GPUs:
RX 7900 XTX (24 GB) and RX 6900 XT (16 GB), ROCm, PyTorch 2.13 from the `rocm7.1` wheel index.
Since the reboots of 2026-12-05 ~17:00 the 6900 XT is absent from `lspci`; Vulkan device 1 is
now the Ryzen iGPU, which loses the device on 4096 px ESRGAN jobs, so local ESRGAN uses device 0.

| category | tool | status | output |
|---|---|---|---|
| fonts (6 banks) | potrace + fontTools (`scripts/fonts.py`) | done | `hd/gfx/fonts/*.otf` |
| flat UI art (60) | vtracer, exact pixel-run fallback (`scripts/vectorize.py`) | done | `hd/**.svg` |
| speech (5520) | LavaSR v2, Apache-2.0 (`scripts/enhance_speech.py`) | done | `hd/sfx/**.flac` |
| sound effects (547), music (53) | AudioSR basic, MIT (`scripts/enhance_audio.py`), on the DGX Spark | done | `hd/sfx/**.flac`, `hd/msx/**.flac` |
| coarse props (651) | Qwen-Image-Edit-2511 + TRELLIS.2/Pixal3D (`scripts/props3d.py`), on the DGX Spark | reviewed 2026-12-08: 429 installed (340 good, 84 fair, 5 readmitted); 88 bad and 134 gate-rejected keep the subdivided model; the 88 rerun through `refine3d.py` (mesh-conditioned): 15 installed, the rest keep the subdivided model | `hd/resources/objects/**.glb` |
| unique-layout textures (732), painted 2D (148), foliage (97) | Qwen-Image-Edit-2511 layout-locked repaint + Real-ESRGAN x4 in ComfyUI (`scripts/repaint.py`), on spark2; SeedVR2 rejected | reviewed 2026-12-08: 618 installed (572 good, 46 fair); 73 review-rejected (10 of them now UniDAT2, one wood Lanczos plus x4plus detail, `archive/2026-12-08-rerun73`, `archive/2026-12-09-wood-detail`) and 286 gate-rejected keep ESRGAN HD; partial denoise not adopted | `hd/**.png` in place |
| intro/outro movies (5) | SeedVR2 3B int8 video (`scripts/video.py`), on the DGX Spark | done | `hd/Movie/*.mkv` |
| height + normal maps (1458 tiling textures) | derived from the HD colour (`scripts/pbr_maps.py`), local | done | `hd/**_height.png`, `_normal.png` |
| PBR maps, research use only (1458 tiling textures) | CHORD (`scripts/chord.py`), on the DGX Spark | done | `hd/**_chord_*.png` |
| subdivided HD models (2595 non-TRELLIS) | `models.py`: corner creases, opaque materials flattened onto black, CHORD maps embedded | rebuilt 2026-12-08, 0 failures; replaced models in `archive/2026-12-08-models-corners` | `hd/resources/**.glb` |
| skies (10) | kept as ESRGAN HD: horizontally tiling cloud bands, not panoramas | decided | |
| characters (162) + skins (353 + 113 missing parts), vegetation (80), effects (119), tiny (9) and missing (28) textures, animations | need authored rigs, skins, procedural vegetation or simulations; no automatic pass meets the bar | not scheduled | |

The local RX GPUs hung three times under ROCm (SeedVR2 on the 7900 XTX, AudioSR twice on the
6900 XT; kernel `GPU Hang`, ring reset) and the 7900 XTX drives the desktop, so generative jobs
run on a DGX Spark (GB10, 128 GB unified memory, CUDA 13, aarch64, PyTorch `cu130` wheels)
with a pinned ComfyUI 0.45.0 in `~/guild-hd-work/comfyui`.

## Fonts

Glyph index i is Windows-1252 code i; icon slots (17-20, 64, 91-95, 123, 128-170) stay
sprites. Outlines are traced from the 4x HD sprite alpha: every opaque pixel is ink, the dark
rim included (monochrome outlines). Dropping the rim class, as the first build did, cut strokes
where `_FONT`, `_FONT+2` and `_FONT+3` draw part of a letter in rim colour. Letter gap and space
width are visual defaults; the engine's spacing is not decoded.

## SVG

vtracer polygon mode, no speckle filter. Each SVG is rasterised back with CairoSVG at source
size and compared premultiplied; a trace with any pixel off by more than 64 is replaced by
exact pixel runs, because splines dropped single-pixel ground-plan markers and rounded 1-px
notches that a mean-error check missed. Result: 20 traced, 40 pixel runs, 0 wrong pixels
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
- **Fonts**: the old OTFs cut letters where the rim met the body; ink is now every opaque pixel.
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
