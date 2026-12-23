# Provenance ledger

Append only. A reversal is a new entry.

## 2026-12-01: source install and extraction method

- **What:** `original/` extracted from a GOG Gold 2.06 English install in a Wine prefix
  [local path redacted] (the only full data install found; other local copies hold only
  executables). Read-only use.
- **Why:** user asked for every asset, organised as the game sees it.
- **Evidence:** `resources/*.bin` are ZIP (`PK\x03\x04` at offset 0). The engine mounts each
  as a directory named after the lowercased archive stem:
  guild-rebrew `src/Develop/Units/vfs/vfs.c` `vfs_ScanArchive` and `vfs_MountPath`.
- **Decoders:** europa1400-community/europa1400-tools at `f394fca` (MIT), pinned in
  `pyproject.toml`, called per file by `scripts/extract.py`. Its batch CLI aborts on the
  first unknown file (`.bak` in animations.bin, OGR element type 127), so it is unused.
  `click<8.2` pinned: typer 0.9.4 fails to register options on click 8.5.1.
- **Who:** user request; method chosen in session.
- **Verified:** run log: 8 archives expanded (Groups 440, OBJECTS 3862, Scenes 160,
  Scripts 543, TEXTURES 3078, animations 2656, forms 384, textbin_english 127 entries);
  3739 sprite PNGs, 6080 WAV + 72 MP3, 3023 GLB, 498 JSON; 4 failures, all
  `Unknown OGR element type` (upstream parser gap, raw `.ogr` kept).

## 2026-12-01: one model missed, glob widened

- **What:** `extract.py` converted only `resources/objects`, skipping
  `resources/scenes/AddOn/Domizil/Kontor_test.bgf`. Glob widened to `resources/**`; that file
  converted with the same converter settings by a one-off call, not a full re-extract.
- **Verified:** `fd -e bgf original | wc -l` = 3024 = `fd -e glb original | wc -l`.

## 2026-12-01: texture colour key comes from the material, not the pixels

- **What:** HD textures cut out pure black only when used by a colour-keyed BGF material
  (161 of 3002 textures), not whenever they contain black (1609).
- **Why:** first test cut holes into an unkeyed wall texture (`dc_AO_Mauerw_Aa`).
- **Evidence:** GoldTL chunk table at file offset `0x27b66c`, entries `{u32 tag, handler, 0}`:
  tag `0x0b` -> `0x0044da90` `d3_ReadMatProperties`, bit 0 -> material `+0xc2`, the field
  `d3_ParseMatColorKeying` sets. BGF texture records end `0a <type> [26 <alpha>] 0b <props>`
  (`.scratch/probe/matprobe.py` over 400 BGFs). Keyed examples: Flowers, Kaefig, Brunnenkette.
- **Verified:** wall texture re-rendered opaque; grass texture `VG_nm_Gras_A_T03` cut out.

## 2026-12-01: near-black key tolerance for keyed textures

- **What:** keyed textures also drop pixels whose brightest channel is <= 24 (`KEY_TOLERANCE`).
- **Why:** foliage was painted over black; at 32x the near-black rim became a thick dark outline.
- **Verified:** side-by-side render of `VG_nm_Gras_A_T03` before and after.

## 2026-12-01: shipped data defects

- `resources/textures/_DYNAMIC/Boden/Erde_high_2.bmp` is truncated by 26 bytes in the shipped
  TEXTURES.bin (Pillow: "image file is truncated"); HD decodes it with the missing tail black.
- `Flowers4.bmp` is referenced by `Grab_Blumen.bgf`, absent from TEXTURES.bin.
- `h_AO_wood_Aa.bmp` exists twice (`_Addon/Holz`, `Matti/Holz`), byte-identical (sha256 prefix `1eaa4c0261ba`).

## 2026-12-01: models built by our own BGF -> glTF writer (scripts/bgf_gltf.py)

- **What:** `original/**.glb` and the HD prep come from `bgf_gltf.build_glb`, not
  europa1400-tools' `BgfGltfConverter`.
- **Why:** upstream drops faces whose texture index is past its footer name list
  (40194 of 468576 shipped faces in 95 models; index 255 plus 59 other indices) and wrote
  four models with no geometry (`_Addon/Domizil/Geheimkabinett/{BALKONWAND_GEHEIM_Ae,
  WAND_GEHEIM_Aa,WAND_GEHEIM_Ab}`, `_Addon/Schneiderei/DECKE_SCHNEIDEREI_F`). Those faces are
  now kept with material `untextured`.
- **Material order:** a first version ordered materials by texture record (record ids are 0..n-1
  in all models). That was wrong and is reversed: in `Granit_Stapel_Gross`/`_Klein` the upward
  faces use index 0, footer[0] `Granit_Oben` (top) but record[0] `Granit_Vorn`; over all models
  whose orders differ, footer order resolves 8510 of 8733 used indices to shipped textures,
  record order 8452 (`.scratch/probe/mapping_test.py`). Footer order kept.
- **Texture name fallbacks (observed naming, engine rule not recovered):** `<name>_s` summer set
  for seasonal names (`vg_nm_big_laub_a_t01` -> `..._t01_s`), and the `_<d>n_` variant digit
  (`st_tap_01b_1n_*` -> `st_tap_01b_0n_*`). Character part names (`bauer_hose`, `abt`, ...)
  are composited at runtime and stay untextured; listed in `reports/models-missing-textures.tsv`.
- **Verified:** tests/test_bgf_gltf.py; 3024/3024 originals rebuilt, 0 failures; F3D 3.4.1
  (Exhibit's engine) loads and renders a rebuilt original.

## 2026-12-01: HD models reference shared textures

- **What:** HD `.glb` files reference `hd/resources/textures/**.png` by relative URI instead of
  embedding them (~75 GB shared vs ~250 GB embedded; 10429 texture references over 3024 models).
- **Who:** user chose this after Exhibit failed to open HD models. Exhibit (Flatpak) lacks
  filesystem permission and VTK's glTF importer fails the whole model on a missing image
  (`vtkURILoader: Failed to open file`), so Exhibit needs
  `flatpak override --user --filesystem=~/Projects/guild-hd:ro io.github.nokse22.Exhibit`.

## 2026-12-01: HD model build and texture size, measured

- **Models:** `scripts/models.py --workers 8` built 3024/3024 HD models, 0 failures. 161 material
  slots lack a texture (`reports/models-missing-textures.tsv`): 117 in
  `_DYNAMIC/Low_Poly_Character` (runtime-composited character parts), the rest names absent from
  the shipped TEXTURES.bin (`flowers4`, `bd_hz_01..06`, `boden_schmiede_g01`, ...).
  Triangles grow 24x (`Baumstamm_01`: 176 -> 4224). Textured Blender and F3D renders of
  `_DYNAMIC/Gebaeude_Bauen/KIRCHE_KLEIN/bau_KKA_sockel_14` checked against the original.
- **Texture size:** first 267 HD textures average ~11 MB (2.9 GB), so ~33 GB for all 3002; the
  earlier ~75 GB figure assumed 25 MB each.
- **Run:** the image pass runs as `systemd-run --user --unit=guild-hd-upscale` (log
  `reports/upscale.log`) to outlive the session; it resumes on restart.

## 2026-12-01: HD models embed their textures (reverses "HD models reference shared textures")

- **What:** `models.py` link step stores each HD PNG as a buffer view inside the `.glb`
  (one copy per texture per model), not a relative URI.
- **Why:** Exhibit still failed on every HD model after the filesystem override. Its log
  (`~/.var/app/io.github.nokse22.Exhibit/data/log.txt`) shows the file arrives as
  `/run/user/1000/doc/<id>/KUGEL.glb`: double-click goes through Flatpak file forwarding, which
  exports only that file, so `../../textures/...` cannot resolve and VTK fails the scene.
  Reproduced with a lone copy in Exhibit's F3D: original `KUGEL.glb` renders, HD fails
  (`vtkURILoader: Failed to open file`).
- **Who:** user chose embedding (estimated +115 GB: ~11 MB per texture x 10429 references).
- **Verified:** lone copy of rebuilt HD `bau_KKA_sockel_14.glb` (13.9 MB) renders in Exhibit's F3D.
- **Run:** `guild-hd-models` user unit (`.scratch/after-upscale.sh`) waits for `guild-hd-upscale`,
  then deletes `hd/resources/objects` and rebuilds all models. These files no longer need the
  Exhibit filesystem override; it remains set.

## 2026-12-02: full HD run complete

- **Result:** `guild-hd-upscale` built 2735/2735 remaining images (3002/3002 textures, 3739/3739
  sprites, 87/87 UI bitmaps in `hd/`); `guild-hd-models` built 3024/3024 HD models, 0 failures,
  161 untextured slots (`reports/models-missing-textures.tsv`). `hd/` is 163 GB.
- **Verified:** every HD PNG decodes fully (`.scratch/probe/verify_png.py hd`: 0 bad); no HD `.glb`
  has an external image URI (`.scratch/probe/embedcheck.py`; 10 models carry only untextured
  slots); lone copies of `ob_PFAEHLE_UND_SCHNUR`, `bauVillaA_Saeule_vl_01` and `gb_RATSSITZ_0`
  (238 MB) render textured in Exhibit's F3D 3.4.1. pytest, ruff, black, mypy --strict pass.

## 2026-12-02: asset catalog

- **What:** `scripts/catalog.py` indexes all 24573 files of `original/` (24714 rows including 141
  missing-texture rows) into `reports/catalog.{sqlite,csv,md}` with a recommended action per asset.
- **Who:** user asked which assets to recreate, regenerate with other AI models, or make SVG,
  and for an index of everything.
- **Measurements checked:** sfx/speech WAVs are 22050 Hz mono 4-bit IMA ADPCM (293 of 300
  sampled with ffprobe); music 128 kbps MP3; movies 640x480 MPEG-1 (ffprobe). Six `_FONT`
  shapebanks (`shapebanks.json`).
- **Calibration:** rules revised three times against contact sheets and renders; see
  docs/catalog.md "Calibration". tests/test_catalog.py covers the WAV/MP3/MPEG-1 header parsers
  and rule order.

## 2026-12-02: ledger redaction for publication

- **What:** the source install's local path in the 2026-12-01 "source install" entry was
  replaced by "[local path redacted]".
- **Why:** user asked to publish the non-copyrighted parts on GitHub; the path describes a private
  directory layout. No other entry changed.

## 2026-12-02: regeneration pass, first categories

- **What:** fonts (`scripts/fonts.py`), SVG (`scripts/vectorize.py`), speech
  (`scripts/enhance_speech.py`), sound effects and music (`scripts/enhance_audio.py`, running).
  SeedVR2 evaluated and rejected for textures and painted UI.
- **Who:** user asked to regenerate with the best model per category.
- **Evidence and verification:** docs/regen.md; per-file checks in reports/vectorize.tsv,
  reports/speech.tsv, reports/audio-*.tsv. A SeedVR2 run hung the 7900 XTX (kernel log
  2026-12-02 13:00:09, amdgpu 0000:03:00.0 ring gfx_0.0.0 reset, plasmashell affected).

## 2026-12-02: generative jobs moved to the DGX Spark; props pipeline

- **What:** `scripts/props3d.py` and helpers regenerate the 651 coarse props on a DGX Spark
  (user: "Do what you can on maci@192.168.0.211"); AudioSR moved there after hanging the
  6900 XT twice (systemd journal guild-hd-audio 2026-12-02 13:02:16, status 134, `GPU Hang`).
- **Evidence:** docs/regen.md "Props"; reports/props3d.tsv per prop. Two grave mounds from the
  first prompt were rejected (fit 0.16, 0.17) and their subdivided models restored.
- **Incident:** a partial `models.py` run (2 models) overwrote reports/models-failures.tsv and
  reports/models-missing-textures.tsv. Failures restored from a copy; the missing-textures list
  was lost (the same names are in the catalog's texture_missing rows). models.py now appends.
- **Spark disk:** about 35 GB of model files under ~/guild-hd-work; the disk was 98% used
  beforehand; nothing outside ~/guild-hd-work changed. ~/.triton/cache there is root-owned,
  so ComfyUI runs with TRITON_CACHE_DIR=~/guild-hd-work/triton-cache.

## 2026-12-02: publication, model licences, Spark independence

- **Public repository:** https://github.com/maci0/guild-hd, created public at the user's request
  to "upload what can be uploaded without copyright infringement". It holds only scripts, tests
  and docs; `original/`, `hd/`, `reports/` and every game-derived file are gitignored.
- **Model licences:** the user chose no licence policy, so permissive weights are used:
  LavaSR (Apache-2.0), AudioSR (MIT), Qwen-Image-Edit-2511 (Apache-2.0), TRELLIS.2/Pixal3D (MIT),
  SeedVR2 (Apache-2.0, evaluated). Avoided: FLUX.1-dev (non-commercial) and Qwen-Image 2.1
  (reported research-only). Marigold (OpenRAIL++, use-based restrictions) is the PBR candidate,
  not yet run.
- **Spark independence:** user asked that the Spark run unattended while the local host
  restarts. Prop inputs still render locally: Blender has no official Linux ARM64 build
  (download.blender.org/release/Blender5.0 lists linux-x64 only) and the distro package would
  need a system install there. Generation, audio and result storage run on the Spark; the
  enabled user timer `guild-hd-props-sync.timer` (linger on) renders missing inputs and
  installs finished props after any local reboot.

## 2026-12-02: catalog overview and per-asset decisions published

- **What:** `catalog.py` now writes `docs/catalog-summary.md` (counts by kind and action, and by
  folder and tool) and `docs/catalog-decisions.tsv` (path, kind, action, tool, reason for all
  24714 rows) into the repository; measurements and hashes stay in local `reports/`.
- **Who:** user asked for the overview table and full decision list in the GitHub repo.
- **Why publishable:** both hold file paths and verdicts from our rules, no game content.
- **Verified:** regenerated from the current extraction; action counts match
  `reports/catalog.sqlite` (ai_regen 9221, keep_hd 4454, recreate 864, svg 60, font 1530, data 8585).

## 2026-12-03: outline and colour gate for regenerated props

- **What:** `scripts/prop_check.py` gate in `props3d.py install`; applied once to the 346
  props already installed (`reports/props3d.tsv` rewritten with precision, recall, colour columns).
- **Who:** user approved a hallucination check and re-checking installed props after spot
  checks showed invented parts (`ob_GROSSES_VORRATSFASS` lantern, `ub_URKUNDE_A` seal).
- **Evidence:** the edited input images held no invented parts (overlays of edit vs render), so
  they come from TRELLIS.2/Pixal3D. Overlays from the input camera also showed collapsed fits
  (p0323, p0148, p0174, p0257: recall 0.09 to 0.30) and rotated thin props (p0201, p0142).
- **Result:** 91 of 346 rejected; `models.py` rebuilt their subdivided models (91 built, 0
  failures); 255 remain. Rejected glbs are in `.scratch/props/rejected/<id>.glb`.
- **Verified:** tests/test_prop_check.py (offset with tone shift passes; invented part,
  collapsed fit and painted patch fail).

## 2026-12-03: Spark jobs as persistent services

- **What:** ComfyUI and the prop driver on the Spark run as enabled systemd user services
  (`guild-hd-comfyui.service`, `guild-hd-props.service`; linger on). An unreachable ComfyUI
  makes the driver exit for a restart rather than mark the prop failed.
- **Why:** the Spark rebooted at about 09:50 on 2026-12-03 (uptime 4:53 at 14:43) and the
  detached processes did not return; props stopped for about 5 hours at p0349. No output lost.
- **Verified:** both units active and enabled; p0350 finished under the service (241 s), 0 failed.

## 2026-12-04: first prop pass complete; rejects retried with new seeds

- **Result of pass 1:** all 651 props generated on the Spark, 0 failed; latest status per prop
  in reports/props3d.tsv: 450 installed, 201 rejected by the gates (subdivided model kept).
- **What:** `props3d.py remote --seed-offset N` adds N to every sampler seed (Qwen edit and the
  TRELLIS.2 template's KSamplers). The 201 rejects were requeued with offset 1
  (`.scratch/props/retry1.txt`); install gates them as before and the last report row wins.
- **Why:** invented parts come from the 3D step's random draw (2026-12-03 entry), so a new
  draw can pass where the first failed.

## 2026-12-04: movies restored with SeedVR2 on the Spark

- **What:** `scripts/video.py` (split, remote, assemble); `guild-hd-video.service` on the Spark;
  the local sync unit also runs `video.py assemble` (log reports/video.log).
- **Evidence:** docs/regen.md "Movies": in-graph slicing failed (`InvalidDataError` on the
  second slice, 237 frames for a 250-frame span), so segments are cut locally; JoWooD segments
  250+250+221 = 721 frames, the source's count (ffprobe -count_frames).
- **Licence:** SeedVR2 Apache-2.0; weights Comfy-Org/SeedVR2 `seedvr2_3b_int8_convrot`.

## 2026-12-04: first restored movie

- **Result:** hd/Movie/4head.mkv, 1280x960 H.264 at the source's 30 fps with the original MP2
  audio, 30.02 s (source 29.96 s); all 4 segments kept their frame counts (250, 250, 250, 150).
  A frame at 15 s compared by eye against Lanczos 2x: sharper wood, hand and book embossing,
  title lettering intact. The other four movies are running.

## 2026-12-04: Marigold V2 rejected for PBR normal maps

- **Evidence:** docs/regen.md "PBR maps": four test textures came back nearly flat (median tilt
  2.7-4.9 degrees). Model files stay on the Spark (~22 GB, `qwen_image_edit_2509_int8_convrot`
  and Marigold LoRAs/VAEs) until PBR is decided.

## 2026-12-04: derived height and normal maps for tiling textures

- **What:** `scripts/pbr_maps.py` writes `_height.png` and `_normal.png` beside each of the 1458
  tiling HD textures (catalog tool "PBR material generator").
- **Who:** user left the choice between this and researching an unreleased AI material model
  ("you decide"); chosen as deterministic, local and reviewable, after Marigold failed.
- **Evidence:** calibration in docs/regen.md; tests/test_pbr_maps.py (normal sign convention on a
  synthetic bump; a lighting ramp is not read as relief).

## 2026-12-05: props, movies and derived PBR maps finished

- **Props:** seed-offset retry of the 201 rejects finished (651/651 on the Spark, 0 failed).
  Final latest-row status in reports/props3d.tsv: 496 installed, 155 keep the subdivided model.
- **Movies:** all five in hd/Movie, each assembled only after every segment kept its frame count.
- **PBR:** reports/pbr_maps.log "1458 written of 1458"; 1458 `_normal.png` and `_height.png`.

## 2026-12-05: no AI material model adopted

- **Who:** user chose option 2 (research an AI material model), then left the decision ("you decide").
- **Decision:** keep the derived maps. Evidence in docs/regen.md "AI material models evaluated":
  CHORD is research-only copyleft and gated; StableMaterials and MatFuse condition on a global
  CLIP image embedding, so their maps would not align with the existing textures.

## 2026-12-05: CHORD adopted for PBR maps, research use only

- **Who:** user: "use CHORDS", "we are doing research here only"; accepts the licence on Hugging
  Face personally (account maci0).
- **What:** `scripts/chord.py` (prep, remote, install); `Comfy.run_many` for multi-output graphs.
  Reverses the same day's "no AI material model adopted" entry for CHORD only.
- **Licence:** Ubisoft Machine Learning License (Research-Only - Copyleft) for code and weights;
  the derived maps and outputs stay out of the public repository, like all game-derived files.

## 2026-12-05: ledger wording condensed

- **What:** wording of all earlier entries condensed on user request; no entry, date, number, path,
  decision or evidence removed or changed in meaning.
- **Who:** user asked to condense every .md file in the tree.

## 2026-12-05: stale statuses corrected during the condensation

- **What:** docs/regen.md table: sound effects/music, props (496 installed, 155 subdivided),
  movies, derived maps and CHORD maps set to done; README status lists the regenerated assets.
  Docstrings corrected to match code: `upscale.py` (near-black key, `KEY_TOLERANCE`),
  `vectorize.py` (polygon mode, `wrong_pixels` column), `enhance_audio.py` (music rows use the
  codec-artefact tool). AGENTS.md layout gained `video.py`, `pbr_maps.py`, `chord.py`,
  `prop_check.py`; `enhance_audio.py` no longer described as ROCm-only.
- **Evidence:** reports/chord.log "1458/1458 textures have CHORD maps"; 2026-12-05 completion entry.

## 2026-12-05: remaining work scheduled and started

- **Who:** user: "schedule the rest of the work and do it"; spark2 (192.168.0.212) taken into use.
- **Running:** repaint of 977 images on spark2 (`guild-hd-repaint.service`, ComfyUI 0.45.0 +
  Qwen-Image-Edit-2511 fp8mixed, Lightning LoRA); third prop draw on spark1 (`--seed-offset 2`,
  155 props); local sync timer installs both (repaint via ESRGAN on the RX 6900 XT, Vulkan device 1,
  OMP_NUM_THREADS=2 after a first run held 16 cores for 150 s).
- **Scheduled:** `guild-hd-models-rebuild.service` (enabled, one-shot) rebuilds the 2528 subdivided
  HD models once reports/repaint.tsv covers the manifest, keeping the 496 installed props, so
  models embed the repainted colour and CHORD normal/MR maps.
- **Decided:** skies keep ESRGAN (tiling cloud bands, not panoramas); foliage goes through the
  repaint with its HD alpha; characters, vegetation, effects, missing/tiny textures and animations
  are not automated (need authored rigs, skins or simulations).
- **Evidence:** docs/regen.md "Repaint" (gate calibration), CHORD normal convention measurement;
  tests/test_repaint.py, tests/test_chord_maps.py. A preview command first targeted `original/`
  for temporary files; it failed before writing and `original/` was verified unchanged (0 temp files).

## 2026-12-05: asset browser

- **Who:** user: "create a html page to browse all the asset and models etc"; "make sure the mpg in
  browser palyback works. or convert lossless to a format browser can play"; "theres proper
  previews missing for a lot of assets"; "need a sync button to show before and after asset at same
  angle/postition etc also".
- **What:** `browser/` (index.html, app.js, style.css; no build step) over
  `reports/browser-index.json` (`scripts/browser_index.py`): 24,714 catalog rows with repaint/props
  status, thumbnail and every existing original, HD and browser-copy path. Filters by kind, action,
  status, folder, text, "has HD output"; detail view puts the original beside each output; data
  files show as text (windows-1252, first 256 KB) or a 1 KB hex dump. `<model-viewer>` 4.4.0
  (Apache-2.0) loads from jsDelivr pinned with an SRI hash. "Sync views" (default on) copies camera
  orbit/target/FOV between 3D views, shares image zoom/pan (fractions of the frame width) and
  mirrors video play/pause/seek (followers muted).
- **Media** (`scripts/browser_media.py` -> `reports/browser/`, 3.0 GB): browsers decode neither
  MPEG-1, MP2 (originals: mpeg1video + mp2; HD mkv: h264 + mp2, `ffprobe`) nor IMA ADPCM (6,045 of
  6,080 original WAVs, `file`). Copies: original movies -> VP9 `-lossless 1` + FLAC MP4; HD mkv ->
  H.264 stream copy + FLAC MP4; WAV -> FLAC. ffmpeg's default MP2/ADPCM decoders output s16, which
  FLAC stores exactly. Thumbnails: 256 px EEVEE render of each original glb
  (`blender_render_input.py`, new optional PX argument; `props3d.run_blender` passes script args),
  `showwavespic` waveform per sound/music file, movie poster at 3 s. 12,237 ffmpeg jobs + 3,024
  renders, 0 failures (`reports/browser-media-failures.tsv`), 3 min 43 s after the movies.
- **Server:** `scripts/serve.ts` (Bun) replaces `python -m http.server`, which answers Range
  requests with 200 and no `Accept-Ranges`, so Chromium could not seek (seeks snapped to 0). Bun
  answers 206; paths resolving outside the project root get 403 (`..%2F` probes).
- **Verified:** `vnu` 0 errors/warnings (index.html; style.css with `--css`). Decoded-stream md5
  of all 10 movie copies equals the source for video and audio (`.scratch/verify_movies.sh`);
  tests/test_browser_media.py does the same for synthetic MPEG-1/MP2 and ADPCM inputs. Playwright
  Chromium: texture images and maps load; both glbs `loaded` and share one camera orbit after a
  mouse drag; a 6-step wheel zoom gives all 9 texture images the same transform; original WAV
  FLAC copy has a duration; HD video seek/play/pause followed within 0.04 s; 200 model thumbnails
  on one grid page, 0 broken images; 6 OTF fonts reach `loaded`.

## 2026-12-06: repaint, third prop draw and model rebuild finished

- **Who:** scheduled 2026-12-05 ("schedule the rest of the work and do it"); outcomes read on the
  user's "Status?".
- **Results:** repaint 977 of 977 judged: 691 installed, 286 rejected by the gate, which keep their
  ESRGAN HD (reports/repaint.tsv, latest row per path). Third prop draw: 512 of 651 props now ok
  (496 before), 139 rejected keep the subdivided original (reports/props3d.tsv). Model rebuild
  (`guild-hd-models-rebuild`, exited 0 at 05:44): "2512 models to build, 0 failed in prep",
  "built 2512, 0 failures, 156 material slots without a texture" (reports/models-rebuild.log); the
  512 installed props were kept.
- **Changed:** docs/regen.md status for the three rows.

## 2026-12-06: repaint install wrote black textures; restored and reinstalling

- **Who:** found while spot-checking rebuilt models after the user's "Continue".
- **Found:** `hd/resources/objects/VERWALTUNGSHAUS___.glb` rendered its half-timbered walls black.
  All 691 ESRGAN x4 upscales in `.scratch/repaint/up/` were RGB mean 0
  (`.scratch/probe/up_check.py`), while the repaints they came from were not (r0163: out mean
  109, up mean 0). `repaint.py install` ran `realesrgan-ncnn-vulkan -g 1`. Since the reboots of
  2026-12-05 16:57-17:02 the RX 6900 XT is absent from `lspci`, so Vulkan device 1 is the Ryzen
  iGPU (`vulkaninfo --summary`); it logs `vkQueueSubmit failed -4` (device lost), writes black and
  exits 0. Device 0 (RX 7900 XTX) gives the correct image (mean 109). The 2026-12-06 entry above
  counted these 691 as installed and the 2512 rebuilt models embedded them.
- **Fixed:** `upscale.check_upscale` raises unless an ESRGAN output shrunk back correlates
  >= 0.95 in luminance with its input (good outputs 0.994-0.999 on 6 repaints; black has no
  variance), or for flat inputs matches mean luminance within 4; `upscale.esrgan_pass` and
  `repaint.py install` call it. `repaint.py install --gpu` defaults to 0. tests/test_upscale.py.
- **Repair:** the 691 pre-repaint ESRGAN backups (`.scratch/repaint/esrgan/`, each checked
  present and not flat) were copied back over the black files (`.scratch/probe/restore_black.py`);
  the bad report moved to `.scratch/repaint/repaint.tsv.black-install`; `guild-hd-props-sync.timer`
  disabled (remote jobs done); transient unit `guild-hd-repaint-repair` re-gates and reinstalls all
  977 on device 0, then reruns `.scratch/after-repaint.sh` (model rebuild; old log moved to
  `.scratch/models-rebuild.black-textures.log`).

## 2026-12-06: repaint upscales move to the DGX Sparks

- **Who:** user: "you can run those models on the spark systems".
- **What:** `repaint.py remote` gains a second pass: Real-ESRGAN x4 of every repaint through
  ComfyUI (`UpscaleModelLoader` + `ImageUpscaleWithModel`, `RealESRGAN_x4plus.pth` from
  xinntao/Real-ESRGAN v0.1.0, BSD-3-Clause, sha256
  4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1 on both Sparks; ComfyUI loads
  it with `torch.load(weights_only=True)`). `repaint.py install` no longer runs ESRGAN: it pulls
  `--remote-up`, gates, runs `upscale.check_upscale` and installs. The HD model rebuild stays
  local (Blender on CPU; its output is ~115 GB).
- **Running:** spark2 `guild-hd-repaint` (ExecStart gains `--up repaint-up`) upscales from r0000;
  spark1 transient `guild-hd-upscale-b` upscales r0489-r0976; local `guild-hd-upscale-b-merge`
  copies spark1's results into `.scratch/repaint/up/` and spark2's `repaint-up/` when it ends;
  local `guild-hd-repaint-install` installs as upscales arrive, then runs `.scratch/after-repaint.sh`.
  The stopped local `guild-hd-repaint-repair` had installed r0000-r0053 with checked device-0
  upscales.
- **Evidence:** spark2 trial of r0163: 1024 -> 4096, passes `check_upscale`, mean 108.4 vs the
  repaint's 109; ~10.5 s per image at 96 % GPU on each Spark (repaint-remote.log, upscale-b.log).
  Re-gating reproduces the first install's verdicts: 323 of 323 ids equal
  (`.scratch/probe/verdicts.sh`). One stale local upscale (r0054, truncated when the first local
  run was stopped at 09:37) was rejected by `check_upscale` and removed.

## 2026-12-06: upscaler bake-off; Real-ESRGAN x4plus kept

- **Who:** user: "any better/newer models?", then "pick only the best ones".
- **Candidates** (web survey 2026-12-06; OpenModelDB pages): 4xNomosUniDAT2_box (DAT2,
  CC-BY-4.0, Google Drive .pth, 140340951 bytes, sha256
  1b37cf49eb189dc4f2d847fe6e7f06229b13218e2a1138e88b47527692098fb5) and 4xNomos2_hq_atd (ATD,
  CC-BY-4.0, GitHub release .safetensors, sha256
  0fc5d114b19d1fe3c444e27e87a742f3584fb9bef412339f0c71474e93df39a6), against Real-ESRGAN x4plus.
- **Run:** `.scratch/probe/bake.py` on spark2 ComfyUI, 12 repaints x 3 models; scored by
  `.scratch/probe/bake_score.py` (shrink-back PSNR, Laplacian std, `check_upscale`, 384 px centre
  crop sheets). Numbers and reading in docs/regen.md "Repaint". All 36 outputs pass
  `check_upscale`.
- **Decision:** keep x4plus (visual crop sheets r0026, r0149, r0163, r0975; 2.2-3.6x faster). The
  candidate weights and outputs were deleted from spark2.

## 2026-12-06: upscale check recalibrated for low-contrast images

- **Found:** `guild-hd-repaint-install` stopped twice on r0054 (`_PANEL_KARTE_BIG`, luminance std
  4.6); the second time with spark2's ComfyUI upscale. The upscale is correct (mean 195.4 -> 195.0,
  std ratio 0.92) but its shrink-back correlation is 0.944 < 0.95: at low contrast, the repaint's
  fine grid that x4plus removes dominates. The earlier entry's "truncated local upscale" for r0054
  was a misdiagnosis.
- **Changed:** `upscale.check_upscale` now requires mean shift <= 8 and std ratio 0.5-2 (input std
  >= 1), and correlation >= 0.90 only for input std >= 10. On 59 good x4plus upscales: mean shift
  <= 2.4, std ratio 0.92-1.05, correlation >= 0.97 for std >= 16. tests/test_upscale.py gains the
  r0054 case (failed before the change).
- **Verified:** `.scratch/probe/recheck_all.py`: 59 of 59 good upscales pass; a black output of
  each of the 977 repaints is rejected.

## 2026-12-06: regen.md statuses corrected, reinstall progress

- **Who:** user: "document all findings".
- **Found:** docs/regen.md named the stopped `guild-hd-repaint-repair` as the reinstall and
  `guild-hd-models-rebuild` (exited 0 at 05:44, the black-texture rebuild) as the pending rebuild;
  the coarse props row still said 496 installed after the third draw raised it to 512.
- **State at 11:47:** reports/repaint.tsv judges 481 of 977 ids: 195 installed, 286 rejected
  (the full rejected set; the other 496 wait for upscales). Upscales: spark2 296 of 489
  (r0000-r0488), spark1 385 of 488 (r0489-r0976). `remote` upscales every repaint, including the
  286 the gate rejects (~50 min at 10.5 s each). `lspci` at 11:47 still lists only the RX 7900
  XTX and the Radeon 610M.
- **Changed:** docs/regen.md: repaint, props and HD-model rows; the Repaint section records the
  upscale check and the wasted rejected-repaint upscales.

## 2026-12-07: reinstall and model rebuild finished; scan of all HD images

- **Who:** user: "Status?" / "status ?".
- **Finished 2026-12-06:** `guild-hd-repaint-install` ended 12:46: reports/repaint.tsv judges 977
  of 977, 691 ok, 286 rejected. `.scratch/after-repaint.sh` rebuilt the models:
  reports/models-rebuild.log "built 2512, 0 failures, 156 material slots without a texture",
  "models exit=0". `uv run scripts/browser_index.py` rerun 2026-12-07: output unchanged.
- **Verified:** `.scratch/probe/installed_check.py`: all 691 installed hd/ PNGs pass
  `upscale.check_upscale` against their repaint. `.scratch/probe/glb_dark.py 40 7` plus
  `VERWALTUNGSHAUS___.glb`: 166 base-colour images in 41 HD glbs, one near-black (below);
  VERWALTUNGSHAUS images mean 24-121.
- **Found:** `.scratch/probe/hd_vs_orig.py` (hd/ vs original/, both on black through the HD alpha,
  installed repaints skipped; flags HD mean or luminance std below 0.25x the original's) flags 42
  of 6137 (`.scratch/probe/hd_vs_orig.tsv`), all from the ESRGAN pass of 2026-12-01, before the
  6900 XT dropped out, so not the lost-device fault:
  - 22 font and symbol glyphs (`_FONT+3`, `_FONT+4`, `_EXTRA_SYMBOLS`): glyph RGB darkened, three
    tiny glyphs (`_FONT+3_45`, `_58`, `_61`, 1-5 px wide) black. The game fonts ship as OTF
    (`scripts/fonts.py`); these PNGs are the ESRGAN copies.
  - 3 dark effects lost to near black: `fx_stau_01a_1n_an1` (mean 11.7 -> 0.1, embedded in the
    cathedral `ub_LICHTKEGEL_*` glbs), `fx_dunk_01a_1n_dunkelheit` (8 -> 0.3), and one more in
    `Effekte/` with mean kept but contrast changed.
  - 2 dark stone floors darkened (`BD_BODN_08a_1N_ErdeInnenSteinchen` 24 -> 6,
    `sf_Boden_WH_KELLER_Russ_01` 14 -> 1.4).
  - 15 low-contrast textures (14 `_DYNAMIC` snow ground, 1 `Kritzelkratz`): mean kept, grain
    smoothed away.
  Not fixed yet. `lspci` on 2026-12-08 still lists only the RX 7900 XTX and the Radeon 610M.

## 2026-12-08: upscale.py runs its x4 passes on ComfyUI, with a per-image Lanczos fallback

- **Who:** user: "fix the 42 then continue on the spark systems. use the best models."
- **Why:** the 6900 XT is gone and the iGPU loses its Vulkan device on 4096 px jobs; the Sparks
  serve the same Real-ESRGAN x4plus weights through ComfyUI. One bad output used to abort the run.
- **Changed:** `scripts/upscale.py` (`--comfy`, `--model`, `--out`, `--paths`; an output failing
  `check_upscale` finishes with Lanczos from its last good pass and gets a row in
  `reports/upscale-fallback.tsv`), `scripts/comfy.py` (`upscale_graph`), `scripts/repaint.py`
  (its x4 step uses `upscale_graph`), README install lines, `.gitignore` (`archive/`).
- **Verified:** `tests/test_upscale.py`; gate green (black, ruff, mypy, pytest).

## 2026-12-08: the 42 darkened or flattened ESRGAN images rebuilt with a model per class

- **Who:** user: "fix the 42".
- **Evidence:** each of the 42 (`.scratch/probe/hd_vs_orig.tsv`) rerun on spark1 with
  RealESRGAN_x4plus, 4xNomosUniDAT2_box and 4xNomos2_hq_atd; crop sheets per class. x4plus failed
  `check_upscale` on 35 of 42. Chosen: UniDAT2 for 25 (glyphs, symbols, 3 effects), ATD for 16
  (dark and snow floors), x4plus for 1 (`archive/2026-12-08-fix42/choice.tsv`).
- **Changed:** 42 `hd/` PNGs; 63 models embedding them rebuilt (`rebuilt-models.tsv`). Old files
  and all candidates in `archive/2026-12-08-fix42/`.
- **Verified:** `hd_vs_orig.py` rerun 2026-12-08: 6210 checked, 8 flagged (was 42), all `_FONT+3`
  glyphs that are black strokes with gold highlights; side by side with the originals and the
  x4plus and ATD candidates they match (`archive/2026-12-08-fix42/glyph8_00.png`): the near-black means make
  the ratio test unstable. Browser index rebuilt.

## 2026-12-08: props review; 88 TRELLIS models reverted, 5 gate rejections readmitted

- **Who:** user: "look at all generated assets yourself and give a verdict again".
- **Evidence:** renders of all 651 props, original beside regenerated
  (`archive/2026-12-08-props3d-bad-verdict/all-verdicts.tsv`, one note per prop): 340 good,
  84 fair, 88 bad; of 139 gate rejections 134 right, 5 matching the original.
- **Changed:** 88 `hd/` glbs back to the subdivided original (`review-rejected` rows in
  `reports/props3d.tsv`; replaced files in `archive/2026-12-08-props3d-bad-verdict/replaced/`);
  5 TRELLIS models installed (`review-ok`; `archive/2026-12-08-props3d-readmit/`).
- **Verified:** `browser_index.latest_status` shows the new statuses.

## 2026-12-08: repaint review, two passes; 73 repaints back on ESRGAN

- **Who:** user: "some are good some not so good. some need to be generated again".
- **Evidence:** first pass on full images: 26 bad (`archive/2026-12-08-repaint-review/`). Second
  pass on original-beside-repaint sheets and centre crops of all 665 kept, plus the share of the
  original's pure-black pixels that are bright in the repaint (ESRGAN: about 0; 105 repaints over
  1% and three times their ESRGAN version, `evidence/black_specks.tsv`): 47 more bad, 33 more fair
  (`archive/2026-12-08-repaint-rereview/verdicts.tsv`, one note each). Final 572 good, 46 fair,
  73 bad.
- **Changed:** 73 `hd/` PNGs replaced by `.scratch/repaint/esrgan/` copies
  (`.scratch/review/revert_repaints.sh`), `review-rejected` rows in `reports/repaint.tsv`; the 44
  models of the first 26 rebuilt (`rebuilt-models.tsv`), the rest in the full model rebuild below.
- **Verified:** every reverted file is byte-identical to its ESRGAN copy; latest status
  `review-rejected` for all 73.

## 2026-12-08: fonts traced from every opaque pixel

- **Who:** found in the font review (user: "look at all generated assets").
- **Evidence:** OTF renders of all six banks: the rim-class drop cut strokes in `_FONT`,
  `_FONT+2`, `_FONT+3`.
- **Changed:** `scripts/fonts.py` (Otsu ink split removed), `tests/test_fonts.py`
  (`test_rim_is_part_of_the_outline`, fails on the old code); `hd/gfx/fonts/*.otf` rebuilt, old
  ones in `archive/2026-12-08-fonts-rim/`.
- **Verified:** renders show complete letters in all six banks; pytest.

## 2026-12-08: SVG, PBR map, movie and plain-ESRGAN reviews (no change)

- **Who:** user: "look at all generated assets yourself and give a verdict again".
- **Evidence:** SVG: 60 good (`archive/2026-12-08-svg-review/`). PBR: 24-texture sheets and tilt
  statistics of all 1458 normal maps (`archive/2026-12-08-pbr-review/`). Plain ESRGAN: 48 random
  originals rerun with UniDAT2 and ATD on spark2; both turn dither into coloured speckle
  (`archive/2026-12-08-upscaler-originals/`), x4plus stays. Movies: frame counts match.
- **Changed:** docs/regen.md review section only.

## 2026-12-08: model rebuild with corner creases and opaque materials flattened onto black

- **Who:** found in the HD model review (24 random models rendered beside their originals).
- **Evidence:** `ub_BODEN_RAEUBERLAGER_CHEFZELT` pentagon subdivided into an ellipse,
  `ub_BILD_C_SITZUNGSSAAL` into a pillow; `ob_FRIEDHOFSTOR` showed upscaler noise between its bars:
  its BGF draws `mt_AO_TorFriedhof_Aa` without the colour-key flag that 14 other BGFs set
  (`.scratch/review/bgf_tags.py`), 113 such materials in 82 BGFs (`opaque_keyed.tsv`).
  Properties bit 1 (`d3_ReadMatProperties`, field 0xc5) is not transparency: it is set on
  character skins; its meaning stays unknown.
- **Changed:** `scripts/blender_subdivide.py` (vertex creases where three creases meet or a crease
  turns past 35 degrees), `scripts/models.py` (`on_black`), `tests/test_models_link.py`. All 2595
  non-TRELLIS `hd/` glbs moved to `archive/2026-12-08-models-corners/replaced/` and rebuilt; the
  429 installed TRELLIS props untouched (`protected.txt`).
- **Verified:** 12 test models rendered original / old / new (`sheet_00.png`, `sheet2_00.png`):
  corners kept, gate black between bars, building, hedge and characters unchanged; pytest.

## 2026-12-08: refine3d check and install stages; first 32³ verdicts

- **Who:** user: "we also need a way to generater higher poly models based on existing models",
  "Things that are obviously ugly you should regenerate differently probably".
- **Evidence:** p0048 (barrel), p0033 (inkwell), p0157 (bookshelf) refined at 32³ on spark1,
  checked with the new stage (`.scratch/refine/gen32/check.tsv`, renders in `render/`): barrel
  good; inkwell passes the gate (precision 0.978, recall 0.999) with lumpy faces; bookshelf gated
  (recall 0.673), case skewed. The 64³ barrel run was cancelled on spark1; the 64³ inkwell is
  still running there.
- **Changed:** `scripts/refine3d.py` (`check`, `install`: gate-passed, reviewed ids only, replaced
  model archived, `reports/refine3d.tsv`), `tests/test_refine3d.py`, docs/regen.md, AGENTS.md.
  Nothing installed yet.
- **Verified:** pytest (install archives the replaced model; refuses a gate reject and moves
  nothing), ruff, black, mypy; the check stage run on the three results above.

## 2026-12-08: 11 reverted repaints moved from x4plus to UniDAT2 or ATD

- **Who:** user: "Things that are obviously ugly you should regenerate differently probably".
- **Evidence:** the 73 review-rejected repaints' originals upscaled on spark2 with x4plus and
  UniDAT2 (all 73) and ATD (13 candidates); sheets original / current HD / candidates, then
  centre crops (`archive/2026-12-08-rerun73/evidence/`, all candidates in `candidates/`). Fresh
  x4plus matched the current HD; it fell back to Lanczos on 6 (`fallback.tsv`). Partial-denoise
  pilot on 10 ids (`archive/2026-12-08-repaint-denoise-pilot/crop_00.png`): not adopted.
- **Changed:** 10 hd textures now UniDAT2, 1 ATD (`choice.tsv`); the replaced files and the 19
  models embedding them (`rebuilt-models.tsv`) in `archive/2026-12-08-rerun73/replaced/`;
  `scripts/repaint.py` `--denoise` and `scripts/qwen_edit.py` `denoise` (pilot only); docs/regen.md.
- **Verified:** models.py built 19, 0 failures; four rebuilt models rendered old beside new
  (`evidence/models_old_new.png`): the smoke pipe lost the invented grid, the rest unchanged.

## 2026-12-08: first refine3d install (p0048 barrel); refine batch over the 88 rejected props

- **Who:** user: "we also need a way to generater higher poly models based on existing models".
- **Evidence:** renders source beside refined bake and `check.tsv` scores for p0006, p0038,
  p0044, p0048 (`archive/2026-12-08-refine3d/evidence/`); verdicts in docs/regen.md.
- **Changed:** `hd/resources/objects/Accessoires/Kisten_usw/ob_GROSSES_VORRATSFASS.glb` is the
  refined barrel (`reports/refine3d.tsv`); the subdivided model it replaced is in
  `archive/2026-12-08-refine3d/replaced/`. The other 82 props are rendered (`refine3d.py render`,
  0 failures) and running on spark1 and spark2.
- **Verified:** gate pass (distance 0.022, precision 1.000, recall 0.999, colour 0.000) and the
  render: staves, hoops and lid kept, silhouette round.

## 2026-12-08: two-pass bake for refined props; 64³ verdict; two more barrels installed

- **Who:** user: "do all the open ones", "run all stuff on the sparks".
- **Evidence:** one-pass bakes left black wherever the refined surface lay beyond
  `RAY_FRACTION` of the source (inkwell neck, gravestone top, certificate frame); the far pass
  fills them (`archive/2026-12-08-refine3d/evidence/bake_two_pass.png`), and the gate's colour
  score fell to 0.000 on 7 of 8 (`check.one-pass.tsv` against the new `check.tsv`). 64³ inkwell:
  flat faces cleaner, sloped shoulder flattened, still worse than the source, over 2 h per
  stage (`inkwell_32_64.png`); 32³ stays.
- **Changed:** `scripts/blender_bake_hd.py` (`FAR_RAY_FRACTION` pass for missed texels);
  `ob_MEDIZINFAESSCHEN` and `ob_PULVERFASS` replaced by their refined versions (`barrels.png`,
  `reports/refine3d.tsv`, replaced models in `archive/2026-12-08-refine3d/replaced/`). Refine
  clients now run on the Sparks (`refine_runner.sh` in `~/guild-hd-work`); the Blender check stays
  local: Blender publishes no Linux ARM64 build.
- **Verified:** renders of all 8 re-baked results; ty, ruff, black, pytest.

## 2026-12-09: refine3d over all 88 review-rejected props; 14 installed

- **Who:** user: "we also need a way to generater higher poly models based on existing models",
  "do all the open ones", "run all stuff on the sparks".
- **Evidence:** all 88 refined at 32³ on spark1 and spark2 (`refine_runner.sh`, 0 failures),
  checked locally with the two-pass bake, each judged from source-beside-refined renders
  (`archive/2026-12-08-refine3d/evidence/batch*.png`, verdicts in `verdicts.tsv`, scores in
  `check.tsv`): 14 good, 27 fair, 40 bad, 7 effect meshes and editor helpers skipped. The gate
  passed 16 of the 40 bad. Tall posts: `TREPPENPFEILER_GEHEIM_Ad` raw output 4.7:1 against the
  source's 5.4:1, aligned at 77% of the height (`.scratch/refine/bbox.py` over source, raw and
  baked glbs).
- **Changed:** 14 `hd/` props replaced by their refined versions (`reports/refine3d.tsv`); the
  subdivided models they replaced in `archive/2026-12-08-refine3d/replaced/`; docs/regen.md.
- **Verified:** `reports/refine3d.tsv` and the archive both list 14 models; every installed id
  passed the gate.

## 2026-12-09: gunpowder barrel p0393 installed over the gate; p0262 stays out

- **Who:** user: "yes do the judgement" (on the two gated results that looked good).
- **Evidence:** zoomed source-beside-refined renders
  (`archive/2026-12-08-refine3d/evidence/judge_p0393_p0262.png`). p0393
  (`ob_SCHWARZPULVERLADUNG`, precision 0.943 against the 0.95 floor): rounder than the source,
  hoops, studs and painted mark kept. p0262 (smithy stump, precision 0.941): sides good, a dark
  band and a stepped ledge under the top ring.
- **Changed:** `refine3d.py install --allow-gated` admits reviewed ids with check status `gate`,
  never `fail` or missing; p0393 installed with it (`reports/refine3d.tsv`, replaced model in
  `archive/2026-12-08-refine3d/replaced/`); verdicts p0393 good, p0262 fair with the reason;
  docs/regen.md counts now 15 good, 26 fair.
- **Verified:** `tests/test_refine3d.py` (gated id installs with the flag, a failed id is refused);
  `reports/refine3d.tsv` lists 15 installed rows; ty, ruff, black, pytest.

## 2026-12-09: browser index refreshed; refine3d installs tagged `refined`

- **Who:** user: "and do the re-render" (after the texture swaps and the refine installs).
- **Evidence:** the old `reports/browser-index.json` predated the props review (47 props still
  `ok` that `reports/props3d.tsv` now lists `review-rejected`), and the index read status only from
  `repaint.tsv` and `props3d.tsv`, so the 15 refine3d installs would show `review-rejected` over a
  refined `hd/` model.
- **Changed:** `scripts/browser_index.py` `statuses()`: a `reports/refine3d.tsv` row `installed`
  tags its model `refined`, above the props verdict and below a repaint status; index rebuilt
  (1042 ok, 5 review-ok, 15 refined, 146 review-rejected, 420 rejected).
- **Verified:** `tests/test_browser_index.py` (refined overrides review-rejected, others keep
  theirs); status counts read from the rebuilt index; ty, ruff, black, pytest.

## 2026-12-09: re-render after the texture swaps and model installs

- **Who:** user: "and do the re-render".
- **Evidence:** `hd_vs_orig.py` over every `hd/` image: 6210 checked, 8 flagged, identical to the
  2026-12-08 run (the `_FONT+3` glyphs judged there), so the 11 UniDAT2/ATD swaps added no
  collapsed output. Blender renders (`scripts/blender_render_input.py`, framed on the original) of
  the 15 refine3d installs (original, replaced, installed) and the 19 rerun73 rebuilt models
  (original, installed): `archive/2026-12-08-refine3d/evidence/installed_check_0{0,1}.png`. Every
  installed model matches its review. `ob_NEBELRAD`'s streaked side panel is in the source: its
  UVs stretch the edge texels of `mt_ao_rusty_ai`
  (`archive/2026-12-08-rerun73/evidence/nebelrad_uv_streaks.png`).
- **Changed:** nothing beyond the browser index entry above.
- **Verified:** the renders and the probe log read in full.

## 2026-12-09: the 11 rerun73 texture swaps reviewed by eye; the ATD wood replaced

- **Who:** user: "look at it by eye".
- **Evidence:** sheets of original, replaced x4plus and installed texture, full and centre crop
  (`archive/2026-12-09-wood-detail/evidence/swaps11_0{0,1}.png`), verdicts in `verdicts.tsv`
  there: 7 good, 3 fair, each better than the x4plus it replaced. `hz_flch_22a_2n_hellmitastloch`
  (r0304, 64x64 source, ATD) bad: grain posterized into flat patches; the UniDAT2 candidate does
  the same, x4plus draws grey marble cracks, the earlier repaint white and blue paint
  (`orig_x4plus_unidat2_atd.png`). Lanczos alone is a blur; Lanczos plus the x4plus candidate's
  luminance detail above a 24 px Gaussian keeps the source colour, grain layout and knot
  (`orig_atd_lanczos_x4detail.png`).
- **Changed:** `hd/resources/textures/Holz/hz_flch_22a_2n_hellmitastloch.png` now the detail
  transfer (`archive/2026-12-09-wood-detail/wood_cand.py`, both candidates in `candidates/`); the
  ATD version in `replaced/`. No model rebuild: the only model using it, `ob_HOBEL`, is a props3d
  regeneration with its own texture. docs/regen.md.
- **Verified:** `hd_vs_orig.py` on the new texture: 0 fail; sheet read at full size and crop.

## 2026-12-09: wood texture rebuilt with wrapped edges; tiling checked on all 11 swaps

- **Who:** user: "fix all" (open item: tiling of the new wood texture).
- **Evidence:** `archive/2026-12-09-wood-detail/seam.py` (edge difference over neighbour step,
  both images box-resized to 64 px) on the first detail-transfer wood: y 3.8 against the source's
  0.94, because its Lanczos resize and blur did not wrap. Rebuilt from a wrap-padded source and a
  wrap-padded blur: x 5.68, y 0.92 against the source's 5.26, 0.94; 2x2 tiling sheet
  `evidence/tile2_orig_nowrap_wrap.png`. The other 10 swaps track their sources within 0.9 (all
  went through `upscale.py`, which wrap-pads).
- **Changed:** `hd/resources/textures/Holz/hz_flch_22a_2n_hellmitastloch.png` replaced by the
  wrapped version; the unwrapped one kept as `candidates/x4detail-nowrap.png`. `browser/index.html`
  declares an empty icon (the browser requested `/favicon.ico` and logged a 404);
  `.playwright-mcp/` (browser-test console logs) ignored.
- **Verified:** seam scores above; 2x2 sheet read; `vnu` on `browser/index.html`: no errors.

## 2026-12-09: refine3d `--stretch`: thin props span more voxels; pilot on spark1

- **Who:** user: "fix all" (open item: 40 bad and 26 fair refine results, tall posts the largest
  group), "stick to using just spark 1".
- **Evidence:** at uniform scale the stair post p0369 is 5.5 by 2.7 voxels thick at 32³ and came
  back a short straight bar. Stretching each short axis up to 4x (inputs and voxels, undone before
  alignment) gives a hollow shell with the curved profile
  (`archive/2026-12-09-refine3d-stretch/evidence/inputs_stretch_vs_uniform.png`). glTF axes of
  the raw output match the source's (p0369: source 4.28 x 22.88 x 2.03, output 0.215 x 1.001 x
  0.15, Y up), so the per-axis undo is applied in one frame. Pilot (`pilot_src_old_stretch.png`,
  scores old -> stretched): p0369 recall 0.764 -> 0.999, full height and curved profile; p0044 frame
  precision 0.936 -> 0.995, frame thickness right; p0165 curtain passes the gate but its top frays
  into spikes (bad).
- **Changed:** `refine3d.py render --stretch S` (inputs in `.scratch/refine/in<res>s<S>/`,
  per-axis scales in `<id>.norm.txt`), `check --inputs DIR` (undo via `unstretch()`);
  `blender_refine_input.py` per-axis scale; `blender_align.py` optional per-model prescale;
  `refine_runner.sh [IN [OUT]]`, ComfyUI outputs named `refine_<IN>_<id>_*` so a runner adopts only
  its own leftovers. The spark2 share of the pilot was stopped (PIDs 2351520, 2351525, queue
  interrupted); its finished p0165 was kept.
- **Verified:** `tests/test_refine3d.py` (`unstretch` for old one-scale and per-axis norm files);
  render, remote and check run end to end on 3 props; ty, ruff, black, pytest.

## 2026-12-14: ty 1.4.0

- **Who:** user: "Update uv ruff and ty everywhere".
- **Changed:** dev pin `ty==1.3.0` -> `ty==1.4.0`, `uv.lock` refreshed with
  `uv lock --upgrade-package ruff --upgrade-package ty`. ruff and uv have no pin here.
- **Verified:** `uv run ty check`, `uvx ruff@0.17.7 check`, `uvx black --check .`, `uv run pytest`
  (62 passed).

## 2026-12-15 — Ultra pack and reviewed stretch results

- Installed the 11 reviewed stretch passes from `.scratch/refine/gen32s4`: p0043,
  p0044, p0312 and p0368 through p0375. The source HD models are archived under
  `archive/2026-12-15-polish/replaced/hd/`. The same archive holds the gate results,
  verdicts, accepted IDs and the final nine comparisons. The deferred work on spark1
  stayed deferred. The install added rows to `reports/refine3d.tsv`.
- Added `hd/ultra/` from the reviewed HD tree and original BGF geometry. Blender 5.3.1
  rebuilt 2,569 base meshes with creases, a third subdivision and closed-solid bevels.
  The 455 reviewed custom meshes received 8K colour atlases. Their other binary views
  match the installed HD models byte for byte. Total triangles went from 32,400,003
  to 62,801,353. There are 9,678 textured material slots and 258 without an image.
- `detail.py` generated 8K colour textures and 8× UI copies with material-specific
  grain on selected folders. `controls.py` drew 21 system and button SVGs with matching
  PNGs. `fonts.py` added six gilded OTFs alongside the original outline fonts. Proof
  revisions are in the polish archive and the 2026-12-15 font-inset and font-counters
  archives. The original six OTFs remain unchanged.
- `surfaces.py` packed 1,458 CHORD sets and derived the other 1,544 from HD colour.
  CHORD's research-only terms still apply. `blender_materials.py` creates the material
  library with embedded swatches and relative image paths. Browser details expose
  the Ultra files on demand. See [the build notes](regen.md#ultra-pack).
- Evidence in `archive/2026-12-15-polish/` includes the image and model inventories,
  Blender comparisons and browser proofs. Checked representative renders visually.
  The bulk checks cover dimensions, links, triangle counts and material bindings.
  No in-game compatibility or performance test.

## 2026-12-15 Gothic lettering

- Rebuilt all six banks as CFF outlines and matching gold COLR faces. The first
  redraw discarded too much of the source's Gothic character. The second restores
  broken curves, split stems, angled pen strokes and the distinctive open 4.
  Both rounds replaced 12 OTFs and 633 text cells per tier. The earlier versions
  are in `archive/2026-12-15-lettering/replaced/hd/` and
  `archive/2026-12-15-gothic/replaced/hd/`, with comparisons alongside.
- Checked glyph metrics and ink bounds, reviewed the proof down to 14 px and loaded
  all 12 files in Chromium. `reports/Gilde-Gothic.zip` contains the fonts and comparison.

## 2026-12-15 Material bindings and motion

- Restored repeated footer slots and applied static substitutes to missing names.
  Rebuilt 150 HD and 150 Ultra models. Seven models in both tiers then received
  alpha-bearing plant textures. Backups and link tables are under
  `archive/2026-12-15-materials/` and `archive/2026-12-15-alpha/`. All 455 reviewed
  custom meshes were excluded. The Ultra audit now counts 62,801,353 triangles,
  9,892 textured material slots and 44 unassigned slots, each with source index 255.
  The substitute table lists 158 assignments across 102 models.
- Decoded 45,686 keys from 1,251 BAF files. Generated 1,147 textured GLB previews,
  1,147 Blender scenes and 104 unbound vertex caches. Verified key times and
  reconstructed positions against the BAF data. Reopened every scene in Blender
  5.3.1 and checked image links, subdivision and movement at five frames. The six
  stationary samples also have identical positions throughout their source clips.
  Chromium played, paused and resumed the walking sample. The motion archive
  `archive/2026-12-15-motion/` holds the reports, browser evidence and the replaced
  pilot scene. See [motion and materials](regen.md#motion-and-materials) for assumptions.

## 2026-12-15 Extended Gothic glyphs and individual 8K artwork

- Added Latin Extended-A, the remaining Windows-1252 symbols, new punctuation
  and game-specific icons to all 12 faces. Each now has 390 mapped characters.
  Replaced all 870 nonempty cells per tier, including seven preserved edge marks.
  `archive/2026-12-15-glyphs/replaced/hd/` contains the previous sprites and OTFs.
  The three coin designs were then differentiated at every resolution. The
  previous 54 coin images, 12 fonts and ZIP are in `archive/2026-12-15-mint/replaced/`.
  The current glyph chart, symbol codes, proof and browser capture are alongside.
- Added 3,826 individual sprite and UI masters. The 8K inventory including textures
  covers 6,828 files. Checked dimensions and PNG end markers across the set, verified
  PNG checksums for 2D masters through 8,192 pixels and decoded a sample in Chromium.
  The six banks include 660 intentionally empty cells. Painted assets use raster
  enlargement. See [the breakdown](regen.md#individual-2d-masters).
- Added keycaps, heading ornaments, corner details, menu frames, compass and clock
  hands. Refined the original 21 button and system drawings. Published 191 SVGs
  with 4×, 8× and individual 8K PNGs. Checked all 144 rotating frames for clipped
  edges, tested button joins and reviewed the gallery at UI size. The previous
  files are in `archive/2026-12-15-ui-gold/replaced/hd/`. Evidence includes
  `gallery.png`, `controls.png`, `master_browser.png` and `8k-masters.tsv`.
- `reports/Gilde-Gothic.zip` contains the 12 OTFs, symbol lookup and proof sheets.
  `reports/Gilde-UI.zip` contains the 191 SVGs and matching 8× PNGs. The large
  individual masters stay in the workspace. The browser loads them on demand.

## 2026-12-15 Sliders, borders and dice

- Redrew 80 slider pieces, 10 status bar pieces, 28 window border strips, six
  dropdown pieces and seven dice sprites. The engraved brass, inset enamel and
  ivory finishes are new interpretations. Used the source banks for dimensions,
  player colors, transparent padding and face values.
- Added 131 SVGs and rendered 393 replacement PNGs at 4×, 8× and individual 8K
  sizes. The 322 current drawings are in `reports/Gilde-UI.zip` with 8× previews.
  `reports/Gilde-Regalia-8K.zip` contains the latest 131 individual masters.
  The 6,828-row inventory now lists 1,938 enlarged 2D raster images.
- Verified dimensions and PNG checksums of the replacements, checked the alternating
  status fills, tested repeating rail edges, transparent offsets and dice values,
  and opened the five-pip die in Chromium at 8× and 8K. The composed previews are
  offline examples. The earlier PNGs, inventory and UI ZIP are in
  `archive/2026-12-15-regalia/replaced/`. The updated inventory, previews and
  browser capture are alongside that folder.

## 2026-12-15 Cards, heraldry and moving icons

- Redrew 25 playing cards, eight shields, 16 route markers, 24 magnifier
  frames, 25 turning question marks and 13 status and information icons.
  The court portraits, embroidery, enamel, engraving and card back are new
  interpretations. Rank and route lettering comes from the Gothic menu face.
  Used the source art for suit order, rank layout and moving icon bounds.
- Added 111 SVG files and rendered each at 4×, 8× and a long edge of 8,192
  pixels. Updated the browser index and the master inventory. Of 6,828
  masters, 433 now use SVG drawings and 1,827 use enlarged 2D raster images.
  Updated `reports/Gilde-UI.zip` and exported the new masters separately in
  `reports/Gilde-Illuminated-8K.zip`.
- Checked all 333 PNGs against their previous dimensions and verified PNG
  checksums. Compared alpha bounds at 8× against the original cells, inspected
  the complete deck, tested pip counts and both edge-on profiles, and opened
  the lady of hearts at 8× and 8K in Chromium. Game playback remains untested.
  The earlier images, UI ZIP and inventory are in
  `archive/2026-12-15-illuminated/replaced/`. The preview, prior artwork,
  full deck, browser captures and new inventory are alongside that folder.

## 2026-12-15 Manuscript, window trim and city arms

- Redrew 84 interface assets from the supplied sprite banks. These include the
  open book, two page buttons, 14 opening frames, one repeating parchment tile,
  12 moving rolls, 24 wooden frame pieces, 12 window controls and nine city
  emblems in both loose and mounted form. The carving, heraldic details,
  brasswork and illumination are new interpretations of the original artwork.
- Kept the open book clear for game text. The tiny text in the opening animation
  could not be transcribed reliably. The new German verse uses Gothic outlines.
  The composite previews add labels and example illustrations separately. The
  preview loops the 14 opening frames back in reverse and cycles the 12 rolls
  at an illustrative speed. Game timing and in-game layout are unverified.
- Added 84 SVGs, rendered 252 PNGs at 4×, 8× and 8K, and refreshed the browser
  index, master inventory and UI package. The UI package now includes 517
  drawings with 8× previews. The new `reports/Gilde-Armorial-8K.zip` contains
  84 individual 8K PNGs. Both packages include the motion preview.
- Checked all output dimensions, PNG integrity, SVG references, ZIP contents
  and the archived replacements. Tested frame joins, parchment repetition,
  pressed arrows, opening travel and crest placement. Verified the mounted
  Paris emblem at 8× and 8K in Chromium. The previous PNGs, inventory and UI
  package are under `archive/2026-12-15-armorial/replaced/`. The comparison,
  detail crop, original-size samples, motion preview and browser captures
  are alongside that directory.

## 2026-12-15 Rendered shields and work icons

- Replaced eight player banner drawings and 18 city crest drawings with
  Blender relief renders. Restored the 24 hammer frames and 24 pickaxe frames
  from two new, fully modeled and animated objects. Rendered 74 transparent
  8192 × 8192 stills with Blender 5.3.1 EEVEE. Fitted the visible bounds to
  each decoded sprite, then exported the individual master and 4× and 8×
  banks. The previous 222 PNGs and 26 SVGs, superseded generators, inventory
  and packages are in `archive/2026-12-15-atelier/replaced/`.
- Used the original sprite banks as design references for new painting.
  Enlarged the two paint atlases with RealESRGAN x4plus on spark1 and retained
  their opacity masks. Replaced the first Madrid candidate with a separate
  seven-star painting. Preserved the reviewed paint textures, source atlases
  and previews in the archive. The 8K dimension describes the output render.
  Its painted parts have less source resolution. Relief geometry and procedural
  material detail are rendered at output size.
- Collected [heraldry sources and comparisons](heraldry.md) for all nine cities.
  Retained the game's gold key on Zürich's shield and red upper field on Milan's.
  The studies are visual references. The artists' source sheets remain unknown.
- Reopened all 28 scenes, checked packed paint textures, mesh counts and
  animation travel, verified the 4× and 8× alpha bounds against all originals,
  and opened the griffin at 8× and 8K in Chromium. Verified the scene link,
  master dimensions and archive contents. Playback speed and integration in
  the original game remain untested. The scenes and comparison pack are
  `reports/Gilde-Rendered-UI.zip` and `reports/Gilde-Heraldry-References.zip`.
  The UI, Armorial and Illuminated packages have also been refreshed.
  The 48 work icon masters are in `reports/Gilde-Tools-8K.zip`.

## 2026-12-15 — Blender interface and ground plans

- Replaced all 491 drawn interface cells, seven further pieces from the
  tooltip, technology tree and parchment banks and the 38 visible building
  plans. Installed 536 masters with an 8,192-pixel long side and 536 cells
  each at 4× and 8×. The 348 new Blender scenes bring the interface to 376
  editable scenes and 610 rendered cells. The source game files are unchanged.
- Used Blender 5.3.1 EEVEE. The compass and clock hands have 48 poses each.
  The seven dice have recessed pips, with the third face’s diagonal corrected
  against the game. A single search lens is placed in 24 cells. The help
  token turns through 25 frames. These 200 cells use modeled parts. The
  other 336 use the previous master artwork as packed paint on relief meshes
  with material-specific grain, bump and roughness. The first relief trials
  for the lens and token were superseded before installation.
- Preserved the reference pixels at tile boundaries. The 38 ground-plan
  colour maps remain unlit and retain their SVG companions. The game reads
  their colours in guild-rebrew’s `d2_LoadBuildingGroundplan.c`. Existing
  scenes now take precedence when rebuilding a missing 8× image or tracing
  a fresh set of masks. See [rebuild instructions](regen.md#rendered-controls).
- Archived 1,608 prior PNGs, 491 Ultra drawings, 22 older SVG sidecars and
  previous reports and packages in `archive/2026-12-15-casting/replaced/`.
  That archive’s parent contains the cell list, contact sheets, scene checks,
  browser screenshot and inventory. Verified all three sizes, instrument
  pivots, tile-edge pixels, packed paint and scene links. The new silhouettes
  of the token, lens and dice match the decoded bounds at 4× and 8× using a
  50% alpha threshold. Inspected the third die in Chromium at 8× and 8K.
  In-game playback, timing and readability remain untested.
- Updated [the heraldry study](heraldry.md) and reference pack. The game
  manual and player editor identify the eight family arms. The Berners
  quartering matches cell 3, with no evidence of direct borrowing. The red
  band on Milan’s original shield fits the 1933 civic pattern better than
  the 1813 one. The earlier relief retains a speculative N. The second
  Zürich texture confirms the extra symbols in the game.
- Refreshed the browser index, master inventory, vector report, previews,
  UI and Rendered UI ZIPs and four 8K packages. Verified the five 8K
  packages including the unchanged Tools pack. Each rendered master occurs
  exactly once. All 376 scenes are present in the editable pack. All 48
  frames of the instrument preview decoded. The full test suite passed
  with 105 tests.

## 2026-12-15 — Blender inlay, seals and enamel controls

- Installed 424 scenes with 4×, 8× and 8K PNGs. Reworked 336 earlier
  reliefs and added 88 cells to the Blender set. The additions cover 34 event
  buttons, 15 trade emblems, 12 information panel symbols, ten map markers,
  eight arrows, seven selection controls and two seals.
- Modeled 61 icons and controls using `blender_emblems.py`, including the
  system buttons and player indicators from the earlier relief set. Packed
  the Gothic font where the design uses raised lettering. The other 363 use
  `blender_cast.py` and `blender_inlay.py` with relief, material grain,
  variable roughness and modeled details such as settings, wire and clasps.
  These preserve the underlying paint and some baked shadows.
  See [the rebuild steps](regen.md#rendered-controls).
- Archived 1,272 previous PNGs, 336 previous scenes, reports and replaced
  packages under `archive/2026-12-15-inlay/replaced/`. The parent holds the
  file lists, comparison, contact sheets and check logs. The final two
  tooltip renders supersede their initial reviews in the wood group.
  Repositioned their fittings to follow the original studs and centre jewel.
- Reopened all 424 scenes and checked the camera, render size, packed sources
  and finite mesh coordinates. Checked all three PNG sizes and verified exact
  edge pixels on 177 repeating pieces at each size. Four narrow arrows differ
  from the original scaled silhouette bounds by two pixels at half opacity.
  Layout dimensions are unchanged. Chromium loaded the section sign at 8× and
  8K, its scene link and all 12 font samples. No in-game test.
- Rebuilt the index, inventory, previews, both UI ZIPs and four 8K ZIPs.
  Verified archive integrity and membership including the unchanged Tools ZIP.
  The five packs contain all 698 rendered masters exactly once. The editable
  pack includes 464 scenes. All 108 tests passed, as did Ruff and ty on the
  changed rendering scripts and tests.

## 2026-12-15 — Interface miniatures and frames

- Installed 368 Blender-rendered cells at 4×, 8× and master resolution.
  The previous 1,104 PNGs, reports, previews and both replaced ZIPs are in
  `archive/2026-12-15-studio/replaced/`. The parent contains file lists,
  comparison sheets, Blender and browser checks, and package inventories.
  The final cutout, extra and work sheets supersede their earlier previews.
- Modeled 128 cells including all 43 room signs, 22 activities, 17 council
  symbols, exchange arrows, ratings, clock, compass, purse and book. Fifteen
  pairs of full and partial counters share scenes, with the shorter cells
  cropped on the right. The clock has Gothic Roman numerals. The smaller
  signs are interpretations of the decoded originals, with new ornament and
  some changes in silhouette. See [rebuild notes](regen.md#interface-miniatures-and-frames).
- Used 240 packed reliefs for the remaining cells, including all 48 cursors.
  Added separate modeled fittings and adjustments to roughness and depth.
  Verified original alpha on 43 fixed overlays and edge pixels on the 70
  trim pieces. Judged the smaller symbols at game size in
  [the layout sheet](../reports/Gilde-native.png). The compass, crown and
  lightning symbol have up to two pixels of variation in half-opacity bounds
  at 8×. No in-game test of controls, cursor hotspots or hand alignment.
- Reopened 353 new scenes, including rechecks of the revised symbols.
  All three sizes retain the previous layout dimensions. The 12 cells
  previously large enough to share masters keep their larger dimensions.
  Chromium decoded the compass at 8× and 8K, exposed its scene and loaded
  all 12 font samples. Ruff, ty and 110 tests passed.
- Updated the browser index, master inventory, previews, UI and editable
  ZIPs. The Frames and Miniatures packages add 158 and 210 masters. Verified
  each new ZIP and checked the combined membership of all seven 8K packs.
  Every one of the 1,066 rendered masters appears once. The editable ZIP
  includes 817 Blender scenes.

## 2026-12-16 — Town and treasury

- Installed 83 GEB building miniatures, 88 MAP cells and 15 OBJ coins in
  `hd/`, `hd/ultra/` and `hd/ultra/masters/`. The 558 previous PNGs and
  superseded reports and packages are under
  `archive/2026-12-16-town/replaced/`. The parent directory holds the asset
  and scene inventories, comparisons, review sheets, logs and build records.
  The extracted game files are unchanged.
- Used Blender 5.3.1 EEVEE at 8,192 × 8,192. Matched the supplied models to
  decoded cells with silhouette and colour comparisons, then adjusted views
  by eye. The 73 building scenes contain two keyed views each. The map finish
  adds a dark contour and gold edge at placement. Verified repeated slots
  against the decoded PNGs. Layouts of outdoor sites, model choices for
  the monuments, some well silhouettes and camera angles are interpretations.
  See the [scene and placement recipe](regen.md#town-and-treasury).
- Struck 15 closed coin meshes of 794,114 faces each from eight previous
  Ultra images and seven original dies. Added uneven edges, beaded borders,
  incisions, roughness and polish. Relief comes from image brightness.
  The borders and worn details are artistic reconstructions.
- Reopened all 88 scenes in Blender. Checked geometry, packed building
  textures, both camera poses and keyed materials. Verified all 186 masters
  and matched all three sets of dimensions. At 50% alpha, the largest
  bounding box changes after reduction were three pixels at 4× and four
  at 8×. Inspected the sheets and checked MAP_4 at 8× and 8K in Chromium,
  the GEB_4 scene link and all 12 font samples. In-game results remain
  untested. Ruff, ty and 113 tests passed.
- Updated the browser index, master inventory and gallery. The remaining
  raster report groups 1,020 cells by source hash, with 641 distinct
  objects, 140 portraits and eight backgrounds or maps after removing
  reserved cells, red crosses and ground-plan colour data from the count.
  Object names, where present, come from the decoded A_Obj table.
- Retained all 161 native 8K renders under `frames/` in the archive.
  Verified the installed files against the review tree and confirmed the
  previous files are separate. Checked the new Town, Town-8K, UI and
  Rendered-UI ZIPs. All 1,252 rendered masters occur exactly once across
  the eight 8K packages. The editable package contains 905 scenes.

## 2026-12-16 — Inventory, portraits and backgrounds

- Installed 683 OBJ images, 142 character portraits, seven screens and the
  tutorial map in the 4×, 8× and 8K banks. The 2,499 previous PNGs and the
  earlier reports and packages are in
  `archive/2026-12-16-collection/replaced/`. The review directory preserves
  rejected candidates. The source extraction is unchanged.
- Created 789 editable scenes with Blender 5.3.1 EEVEE. Of the 641 distinct
  inventory scenes, 157 are custom models, 52 use existing HD game geometry
  and 432 are painted reliefs. The 140 portrait scenes preserve the earlier
  painted faces on curved surfaces. The eight background scenes use shallow
  relief and modeled fittings. Repeated cells share a scene after comparison
  of the original bytes and dimensions. The decorations, camera angles and
  visible pen marks are interpretations of the small originals.
- Reworked the first pass after comparing silhouettes, including the herbal
  sprig, cord and tassels on the velvet cushion, the quill and the web.
  Reopened every scene, checked packed file images and measured the evaluated
  surfaces including curves and modifiers. The 789 scenes contain 92,325,320
  evaluated polygons in total. All 2,499 PNGs passed integrity and dimension
  checks. At 8×, the half-opacity bounds match the previous images for 604
  cells, differ by one pixel for 205 and by two pixels for 24.
- Updated `reports/8k-masters.tsv`, `reports/browser-index.json` and
  `reports/Gilde-remaining.tsv`. The 187 remaining raster entries are
  147 red crosses, two reserved cells and 38 ground-plan colour maps.
  [The collection catalogue](../reports/Gilde-Collection.tsv) lists
  methods, scene paths and placement measurements. See the
  [comparison](../reports/Gilde-comparison.jpg),
  [gallery](../reports/Gilde-preview.png) and
  [unscaled details](../reports/Gilde-details.png).
- Chromium decoded the first red talent book at 8× and 8K, showed its
  Blender link and loaded all 12 Gothic font samples. Ruff, ty and all 122
  tests passed. No in-game test.
- Verified the Collection, Inventory-8K, Portraits-8K, Settings-8K, UI
  and Rendered-UI ZIPs. All 2,085 rendered masters appear exactly once in
  the eleven 8K packs. The editable archive contains 1,694 scenes. Checked
  the installed paths against the staging tree and retained all 789 native
  renders under `archive/2026-12-16-collection/frames/`. The build records,
  review sheets and validation logs are under `evidence/`.

## 2026-12-16 · Free-standing inventory and project move

- Moved the complete project to `/data/maci/guild-hd` and kept the old path as
  a symlink. Verified contents with SHA-256, compared file metadata, checked
  hard-link groups and retained the source as `guild-hd.pre-move-20261216`.
- Replaced 432 painted inventory reliefs. Reframed 67 textured HD models and
  built 365 miniatures in Blender. The previous 209 free-standing scenes
  remain in place. All 641 independent designs now have 3D scenes. The 42
  repeat cells continue to share their canonical designs.
- Preserved the previous 432 scenes and 1,353 PNGs under
  `archive/2026-12-16-solid/replaced/hd/`. Kept candidate renders, side
  and back views, input lists, review sheets and checks under the same
  archive. The earlier ZIPs and comparison sheets remain historical snapshots.
- Reopened the selected 432 scenes and checked their camera settings, packed
  resources, finite geometry and evaluated face counts (23,631,131 faces
  total). Checked PNG integrity and dimensions at all three sizes and the
  8,192-pixel master edge. The maximum 8× alpha-bounds shift against the
  earlier paint was 6 pixels. Verified 451 browser mappings, 19
  aliases and all 1,785 installed files against staging.
- See the [inventory checks](../reports/Gilde-Solid.tsv) and
  [comparison sheet](../reports/Gilde-Solid.jpg). Unseen surfaces are
  interpretations. Some scenes use original illustrations or inferred
  volumes. Side and rear details can be simplified. No in-game test.

## 2026-12-16 · Inventory review and local ZIP refresh

- Built [the review page](../reports/Gilde-Solid.html) from the live
  collection table and the selected side and rear views in
  `archive/2026-12-16-solid/candidates/`. Each design links to its scene
  and master. Original names follow the game files. Chromium decoded
  2,160 images across the 36 pages. Checked mobile layout, search,
  filters, a repeated cell and the local Gothic font.
- Rebuilt the Collection, Inventory-8K, UI and Rendered-UI ZIPs with the
  current 451 inventory images. Rendered-UI also includes the 432
  replacement scenes. Added `solid.jpg` and `solid.tsv` to each of those
  four ZIPs. Refreshed the 833-row catalogue in all six packages that
  include it. Portrait and setting PNGs retained their previous checksums.
- `scripts/collection_packages.py` verified the SHA-256 digest and ZIP CRC
  of each entry. Compared member lists, sizes and CRCs against the prior
  packages before replacing each live ZIP. The previous packages remain in
  `archive/2026-12-16-solid-packages/replaced/reports/`. Per-member hashes,
  review scripts, screenshots and checks are in the adjacent `evidence/`
  directory. No game files changed during this pass.

## 2026-12-16 · Hearths and stills

- Compared the earlier miniatures with the decoded icons and archived
  paint. Rebuilt objects 4, 5, 86, 119, 128, 217, 219, 307 and 620 with
  `scripts/blender_hearth.py`. The nine scenes went from 86,402 to
  807,396 evaluated faces. The 432 rebuilt designs now total 24,352,125.
- Reopened all nine final scenes in Blender and checked geometry, cameras,
  packed resources and all three PNG sizes. Checked the side and back
  renders. Rejected two campfire renders for faint tips and, in one case,
  oversized logs. After revision, the visible bounds of all nine 8× PNGs
  matched the archived paint at alpha 128. The silhouettes and lighting
  are interpretations of small icons. The flames are static.
- Updated the [review page](../reports/Gilde-Solid.html), the collection
  and scene check tables, and the comparison sheets. The
  [hearth sheet](../reports/Gilde-Hearths.jpg) includes original, previous,
  current, side and rear views. The earlier nine scenes, 27 PNGs, reports
  and six ZIPs are preserved in `archive/2026-12-16-hearth/replaced/`.
  Selected files are under `candidates/` and checks under `evidence/`.
- Refreshed all six ZIPs that carry `collection.tsv`. Two initial builds
  flagged a change in file metadata. A second read of all sources and
  entries for those ZIPs found stable metadata and matching SHA-256
  hashes. All 7,585 entries passed checksum and ZIP CRC checks. The 59
  expected differences from the previous packages are the only changes.
  Per-entry hashes and logs are in `evidence/packages/`.
- Audited the installed collection across all eleven 8K packages. Each
  of the 2,085 masters appeared once. Checked all 1,694 scene paths and
  the 126 hard-link pairs for the 42 repeated inventory cells. Chromium
  decoded all five views of the 432 rebuilt designs. All 134 tests passed.

## 2026-12-19 · Firelight

- Added [seven animated hearth scenes](../reports/Gilde-Firelight/index.html)
  and a [standalone ZIP](../reports/Gilde-Firelight.zip). Objects 4, 620,
  86, 5, 217 and 307 have keyed flame meshes. The forge (119) uses
  pulsing coals. The outdoor scenes have subdivided, chipped stones.
  The closed oven and glass receiver have no visible fire. Their scenes
  remain static. These are optional animations for offline use.
- The seven Blender scenes total 867,422 evaluated faces. Reopened each
  scene, checked the loop boundary and rendered 48 frames at 24 fps and
  a separate 8,192 × 8,192 first frame. All 336 transparent WebP frames
  matched the 1,024 × 1,024 renders in visible pixels and timing. The
  silhouettes of the 8K stills and first frames overlap by at least 99.7%
  at alpha 128. See [regeneration notes](regen.md#firelight).
- The discrete GPU lost its context during the fireplace loop. Rendered
  that loop again from frame 1 on integrated graphics, which also produced
  the brewing heater loop. Two 8K jobs on integrated graphics failed,
  including a fireplace PNG with invalid transparency. Software rendering
  with Mesa llvmpipe completed those stills and both distillery outputs.
  The gallery builder now checks the first frame against each 8K still.
- Verified all 30 ZIP members by SHA-256 and CRC. Tested the local gallery
  in Chromium at mobile and desktop widths, including reduced motion and
  keyboard navigation. All 139 tests passed. The nine previous Blender
  files and 18 corresponding 8× and 8K images matched archived checksums.
  No game integration or in-game testing. Saved the selected frames,
  pilot, interrupted runs, checks and previous documentation under
  `archive/2026-12-19-fire-motion/`.

## 2026-12-20 · Workshop tools

- Rebuilt [ten workshop designs](../reports/Gilde-Handtools.jpg) in three
  Blender batches. Objects 40, 118, 135, 156 and 519 are the hoe and
  hammers. Objects 137, 139 and 349 are the hand plane, screw clamp and
  comb. Objects 117 and 353 are the anvil and grindstone. The workshop
  recipe now calls `scripts/blender_handtools.py` for these ten cells.
  Their combined evaluated face count rose from 27,591 to 297,900.
  The other 60 workshop builds retained their previous face counts and
  principal radius ratios within 0.1%.
- Side views exposed gaps between the tools and display boards. Added
  mounting pins, revised the bone hammer lashings and adjusted the anvil
  and its banded block. Shaders vary roughness and bump across the metal,
  wood, horn and rawhide. Rear surfaces, fittings and wear are inferred
  from small front views. The models are static and untested in game.
- Reopened each selected Blender scene and reviewed the front, side, back
  and native-resolution details. Installed ten scenes and 30 transparent
  PNGs. Each master measures 8,192 pixels on its long edge. At alpha 128
  the 8× bounds match the painted icons exactly, though the filled areas
  range from 61.9% to 137.9% of the painted areas. The masks of the 8×
  images and reduced 8K renders overlap by at least 99.95% by intersection
  over union. The [regeneration notes](regen.md#inventory-portraits-and-backgrounds)
  describe the three batches and their source manifests.
- Refreshed the collection and solid model tables, both comparison sheets
  and the [inventory gallery](../reports/Gilde-Solid.html). Chromium
  decoded all 2,160 views across 432 models. Checked desktop and mobile
  layouts, browser asset links and all 12 font loads. All 139 tests passed.
  All 126 hard-link pairs for the 42 repeated inventory cells are intact.
  The manifests, pilot renders, checks and replaced versions are
  recorded under `archive/2026-12-20-bench-tools/`.
- Rebuilt the Collection, Inventory-8K, UI, Rendered-UI, Settings-8K
  and Portraits-8K ZIPs. Recovered 3,028 complete entries from interrupted
  staging files. Read all 7,585 entries back and verified SHA-256 and CRC
  before installation. Exactly 64 entries changed. The only change in the
  portrait and settings packages is the shared collection table. Saved
  the member checksums and logs in `evidence/packages/`.
- Audited the installed packages. The eleven 8K archives cover each of
  the 2,085 Blender masters once. The Rendered-UI package includes all
  1,694 scene paths. The 683 inventory images are consistent across
  packages and share 641 independent scenes.

## 2026-12-20 · The Guild HD gallery

- Published the [gallery](https://maci0.github.io/guild-hd/) on the separate
  `gh-pages` branch. The first deployment, `a0e9e9b`, covered 306 original
  solid designs. The expanded deployment, `d47f477`, covers 1,184 works,
  [12 fonts](https://maci0.github.io/guild-hd/fonts.html) and a
  [catalogue snapshot](https://maci0.github.io/guild-hd/status.html).
  The public tree contains no local browser comparisons or source media.
  The three fonts used for navigation and text include their licences.
- Rebuilt 306 procedural designs for geometry checks. 305 matched.
  Rendered three fresh views of the mismatched flute and eight selected
  pieces. Other multi-view entries use the verified archived views.
  Seven also include animated fire. Audited 614 additional scenes.
  Excluded 14 picture-textured items and accepted 143 more inventory
  models and 706 interface views. Verified the packed paint in 26
  heraldic scenes against the 17 paintings in the atelier archive.
  Those scenes have eight banners and two versions of nine city arms.
  The three project marks complete the set. The web images are smaller
  than the working masters. No 8K master or Blender file was replaced.
- Exported 491 vector alternatives from the drawing recipes. 86 differ
  in bytes from their older versions. Used the current drawings. Checked
  the three project marks and vector alternatives for embedded images,
  scripts and external links. Built plain and gold editions of six hands
  and compared their font tables, excluding the timestamp-bearing head
  table. Each hand covers 390 characters including 45 inline symbols.
- Audited 77,570 paths including the expected empty source entry.
  Read headers for 6,120 FLACs and five movies. The 24,573 local files
  include decoded copies. The report adds 141 missing texture references.
  It flags 2,403 files for review or decoding, with no missing expected
  build outputs. The 15,397 numbered placeholders include 4,031 2D
  entries, 4,275 models and clips, 6,152 recordings, five films and
  934 data entries. They overlap the local availability counts.
  The report checks file presence and recorded decisions. In-game
  behaviour and the quality of all individual assets remain unverified.
- Checked the 3,505-file Git tree against its SHA-256 inventory. Chromium
  decoded all 2,981 WebPs and 494 artwork SVGs locally. Verified the
  deployed desktop and mobile pages, filters, pagination, downloads and
  12 font specimens. The 17 sampled live response bodies matched the
  release. HTML and CSS validation, JavaScript syntax, Ruff, ty and
  150 tests passed. The rebuild steps are in [regen.md](regen.md#public-art-gallery).
  Prior documentation, source snapshots, local mappings, audit evidence,
  checksums and browser captures are in `archive/2026-12-20-art-gallery/`.

## 2026-12-20 · Searchable gallery references

- Added the relative catalogue references for 24,714 entries to the
  [status page](https://maci0.github.io/guild-hd/status.html#slots).
  905 entries have names from the object and building tables. The other
  entries show names based on their filenames. Source identifiers appear
  as selectable text. No source file, decoded table or local path was added.
- Connected 1,181 gallery works to their canonical slots. The three
  project marks have no corresponding game entry. Shared slots point
  to the same artwork. The 15,397 recreation placeholders have no media
  links. Search accepts game names, filenames, references, reasons, object
  numbers and slot numbers.
- Published `53c2af6` to `gh-pages`. Compared all 3,505 staged files
  against the verified inventory and the previous deployment. Seven text
  files changed. The other 3,498 were unchanged. Checked that every
  reference matches the local ledger and that the previous status counts
  and artwork records were preserved. HTML, CSS, JavaScript syntax, Ruff,
  ty and all 159 tests passed.
- Verified the deployed site on narrow and desktop screens. Tested
  catalogue searches for Messer, #134, Amboss, a speech recording and
  the intro movie. Confirmed slot links and the return link from a public
  work. No requests for source media occurred. The 17 sampled response
  bodies matched the release. See `archive/2026-12-20-gallery-references/`
  for prior files, checksums and verification evidence.

## 2026-12-24 · The goldsmith's bench

- **Who:** user: "create the best most photorealistic rendering possible in blender",
  rendered on Sortie VMs with the blender profile.
- **Added:** `reports/Gilde-Goldsmith-8K.png`, a 7,680 × 4,320 16-bit still of a
  goldsmith's workshop about 1400, and a JPEG copy. `scripts/photoreal/` builds it.
  All geometry is new. Thirteen CC0 texture sets come from Poly Haven, pinned by URL
  and MD5. No game file is read. The scene has about 20 million triangles and
  375 million hair segments in the velvet and threads.
- **Rendered:** Cycles on the CPU, up to 384 samples with a 0.01 noise threshold,
  as 1,200 tiles on 47 VMs. The request was for 50. One VM's agent declined the SSH
  setup and two never connected. Their 72 tiles went to the other 47. The workers'
  own tiles took 57 minutes.
- **Fixed on the way:** Blender clamps `sensor_width` at 1 mm, which misframed
  40-column tiles by up to 452 pixels. A longer lens replaces the crop. The local
  Radeon left stripes in denoised images, so denoising runs on the CPU.
- **Verified:** the 47 VMs built identical geometry before the render, and the
  committed code gives the same digests. No tile has invalid pixels. Brightness
  steps at the tile borders lie within the range of all other pixel rows and
  columns. Reviewed the full frame and six full-size crops.
- **Gallery:** published as work 3001 with a full-size WebP. The gallery pages now
  pass `biome lint --error-on-warnings`. The one switched-off rule is
  `noDescendingSpecificity`, because the stylesheet groups its rules by page area.
  The asset counts on the status page are unchanged since 2026-12-20.
- Frozen sources, the job, digests, checksums and crops are in
  `archive/2026-12-24-photoreal/`.
