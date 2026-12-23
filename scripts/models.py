"""Rebuild every 3D model (original/resources/**.bgf) as a higher-poly HD .glb in hd/.

Usage: uv run scripts/models.py [--ultra] [--workers N] [--blender PATH] [--limit N]

Per model:
  1. prep   build an untextured glb straight from the BGF (bgf_gltf.py): one material
            per texture record, named after it, alphaMode from the colour-key flag.
  2. blender scripts/blender_subdivide.py: merge, crease edges sharper than 35
            degrees, Catmull-Clark level 2 (3 plus bevels with --ultra), export geometry and material names.
  3. link   embed hd/resources/textures/**/<texture>.png (bgf_gltf.resolve_texture)
            in the .glb, so it opens standalone (Flatpak viewers get only that file).
            Run after scripts/upscale.py; a model whose HD texture is missing fails
            and is retried on the next run.

Raw .baf vertex animations index the original vertices and do not apply to the
subdivided meshes. Existing outputs are skipped, so an interrupted run resumes.
Reports: reports/models-failures.tsv, reports/models-missing-textures.tsv.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from europa_1400_tools.construct.bgf import Bgf
from pygltflib import GLTF2, MASK, OPAQUE, BufferView, Image, NormalMaterialTexture, Texture, TextureInfo
from texture_substitutes import substitute

from bgf_gltf import ALPHA_CUTOFF, UNTEXTURED, build_glb, resolve_texture, slots

BLENDER_DUP_SUFFIX = re.compile(r"\.\d{3}$")  # Blender renames repeated material names to name.001
BLENDER_TIMEOUT_S = 3 * 3600  # one batch; a wedged Blender must fail the run, not hang it


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def texture_index(original: Path) -> dict[str, Path]:
    """Lowercase stem -> texture path relative to original/."""
    index: dict[str, Path] = {}
    for p in sorted((original / "resources/textures").rglob("*")):
        if p.is_file():  # the one duplicate stem (h_AO_wood_Aa) is byte-identical
            index.setdefault(p.stem.lower(), p.relative_to(original))
    return index


def prep(bgf_path: Path, out: Path) -> dict[str, bool]:
    """Write an untextured, material-named glb; return texture stem -> colour-keyed."""
    bgf = Bgf.from_file(bgf_path)
    keyed: dict[str, bool] = {}
    for slot in slots(bgf):
        keyed[slot.name] = keyed.get(slot.name, False) or slot.color_key
    build_glb(bgf, {}).save_binary(str(out))
    return keyed


def chord_maps(hd_tex: Path) -> tuple[bytes, bytes] | None:
    """(normal PNG, metallic-roughness PNG) for glTF from CHORD's maps beside hd_tex, if present.

    CHORD writes DirectX normals (green down; green correlates -0.50 to -0.55 with the OpenGL
    derived maps on shingles and rock, docs/regen.md): green is flipped for glTF. glTF reads
    roughness from green and metalness from blue of one image.
    """
    base = hd_tex.with_suffix("")
    paths = [base.with_name(f"{base.name}_chord_{m}.png") for m in ("normal", "roughness", "metalness")]
    if not all(p.exists() for p in paths):
        return None
    import io

    import numpy as np
    from PIL import Image as PilImage

    with PilImage.open(paths[0]) as n, PilImage.open(paths[1]) as r, PilImage.open(paths[2]) as m:
        normal = np.asarray(n.convert("RGB")).copy()
        rough, metal = np.asarray(r.convert("L")), np.asarray(m.convert("L"))
    normal[..., 1] = 255 - normal[..., 1]
    mr = np.dstack([np.zeros_like(rough), rough, metal])
    out = []
    for px in (normal, mr):
        buf = io.BytesIO()
        PilImage.fromarray(px, "RGB").save(buf, format="PNG")
        out.append(buf.getvalue())
    return out[0], out[1]


def on_black(png: bytes) -> bytes:
    """An RGBA PNG flattened onto black, as an opaque material shows it; other PNGs unchanged.

    A texture colour-keyed by one BGF is shared by materials of others that are not (113 in
    82 BGFs, e.g. ob_FRIEDHOFSTOR's mt_AO_TorFriedhof_Aa): the engine draws those opaque, so the
    BMP's pure-black key pixels show, not the upscaler's RGB under alpha 0.
    """
    import io

    from PIL import Image as PilImage

    with PilImage.open(io.BytesIO(png)) as im:
        if im.mode != "RGBA":
            return png
        flat = PilImage.new("RGB", im.size)
        flat.paste(im, mask=im.getchannel("A"))
    buf = io.BytesIO()
    flat.save(buf, format="PNG")
    return buf.getvalue()


def link(
    src: Path,
    dest: Path,
    keyed: dict[str, bool],
    textures: dict[str, Path],
    hd: Path,
    missing: list[tuple[Path, str]],
    *,
    shared: bool = False,
) -> None:
    """Embed HD textures as PNG buffer views and write dest atomically.

    Flatpak document-portal viewers see only the .glb, so textures live inside it.
    Raises if a resolved HD texture is not built yet.
    """
    gltf = GLTF2().load(str(src))
    gltf.images, gltf.textures = [], []
    blob = bytearray(gltf.binary_blob() or b"")
    references: dict[Path, int] = {}
    texture_of: dict[str, int] = {}  # one embedded copy per image per model

    def embed(key: str, png: bytes) -> int:
        if key not in texture_of:
            blob.extend(b"\0" * (-len(blob) % 4))
            gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=len(png)))
            blob.extend(png)
            gltf.images.append(Image(bufferView=len(gltf.bufferViews) - 1, mimeType="image/png", name=key))
            gltf.textures.append(Texture(source=len(gltf.images) - 1))
            texture_of[key] = len(gltf.textures) - 1
        return texture_of[key]

    for material in gltf.materials:
        stem = BLENDER_DUP_SUFFIX.sub("", material.name or UNTEXTURED).lower()
        material.doubleSided = True  # as bgf_gltf; per-material cull flag is not decoded yet
        material.alphaMode = MASK if keyed.get(stem) else OPAQUE
        material.alphaCutoff = ALPHA_CUTOFF if keyed.get(stem) else None
        if stem == UNTEXTURED:
            continue
        tex = resolve_texture(stem, textures) or substitute(stem, textures)
        if tex is None:
            missing.append((dest, stem))
            continue
        hd_tex = hd / tex.with_suffix(".png")
        if shared:
            from ultra import assign

            assign(gltf, material, hd_tex, dest, hd, references)
            continue
        # read_bytes raises FileNotFoundError until upscale.py has built the texture
        pbr = material.pbrMetallicRoughness
        png = hd_tex.read_bytes() if keyed.get(stem) else on_black(hd_tex.read_bytes())
        pbr.baseColorTexture = TextureInfo(index=embed(stem, png))
        maps = chord_maps(hd_tex)
        if maps is not None:
            material.normalTexture = NormalMaterialTexture(index=embed(f"{stem}_normal", maps[0]))
            pbr.metallicRoughnessTexture = TextureInfo(index=embed(f"{stem}_mr", maps[1]))
            pbr.metallicFactor = pbr.roughnessFactor = 1.0  # the texture carries the values
    gltf.buffers[0].byteLength = len(blob)
    gltf.set_binary_blob(bytes(blob))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")  # resume treats any existing dest as done
    gltf.save_binary(str(tmp))
    tmp.replace(dest)


def run_blender(blender: str, manifest: Path, log: Path) -> dict[str, str | None]:
    """Run one Blender batch; return input path -> None on success or the error text."""
    script = Path(__file__).with_name("blender_subdivide.py")
    # Blender's embedded Python derives its prefix from the first python3.x on PATH; a
    # venv or user-level (uv-managed) interpreter there costs it its stdlib.
    home = str(Path.home())
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH")}
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if not p.startswith(home))
    with log.open("w") as fh:
        subprocess.run(
            [blender, "-b", "--factory-startup", "-noaudio", "-P", str(script), "--", str(manifest)],
            stdout=fh,
            stderr=subprocess.STDOUT,
            timeout=BLENDER_TIMEOUT_S,
            env=env,
            check=False,  # a crashed batch shows up as files it never reported OK
        )
    results: dict[str, str | None] = {}
    for line in log.read_text(errors="replace").splitlines():
        parts = line.split("\t")
        if parts[0] == "OK":
            results[parts[1]] = None
        elif parts[0] == "FAIL":
            results[parts[1]] = parts[2] if len(parts) > 2 else "unknown"
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ultra", action="store_true", help="8K pack with shared images under hd/ultra")
    ap.add_argument("--blender", default="blender")
    ap.add_argument("--workers", type=int, default=8, help="parallel Blender processes (default 8)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N models (0 = all)")
    args = ap.parse_args()
    blender = shutil.which(args.blender)  # absolute, since run_blender trims PATH
    if blender is None:
        raise SystemExit(f"blender not found: {args.blender}")
    root = project_root()
    original, hd = root / "original", root / "hd"
    if args.ultra:
        from ultra import atlas, reviewed

        hd /= "ultra"
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(atlas, sorted(reviewed(root))))
    work = root / ".scratch" / ("ultra-work" if args.ultra else "models-work")
    (work / "prep").mkdir(parents=True, exist_ok=True)
    (work / "geo").mkdir(parents=True, exist_ok=True)

    textures = texture_index(original)
    failures: list[tuple[Path, str]] = []
    missing: list[tuple[Path, str]] = []
    jobs: list[tuple[Path, Path, Path, Path, dict[str, bool]]] = []  # bgf, prep, geo, dest, keyed
    bgfs = sorted((original / "resources").rglob("*.[bB][gG][fF]"))
    for i, bgf in enumerate(bgfs):
        rel = bgf.relative_to(original)
        dest = hd / rel.with_suffix(".glb")
        if dest.exists():
            continue
        p, g = work / "prep" / f"{i}.glb", work / "geo" / f"{i}.glb"
        try:
            keyed = prep(bgf, p)
        except Exception as exc:  # noqa: BLE001 - upstream BGF parser raises assorted types on unknown variants
            failures.append((rel, f"prep {type(exc).__name__}: {exc}"))
            continue
        jobs.append((bgf, p, g, dest, keyed))
        if args.limit and len(jobs) >= args.limit:
            break
    print(f"{len(jobs)} models to build, {len(failures)} failed in prep")

    chunks = [jobs[k :: args.workers] for k in range(args.workers)]
    manifests = []
    for k, chunk in enumerate(chunks):
        if chunk:
            m = work / f"manifest-{k}.json"
            m.write_text(json.dumps([[str(j[1]), str(j[2]), args.ultra] for j in chunk]))
            manifests.append((m, work / f"blender-{k}.log"))
    results: dict[str, str | None] = {}
    with ThreadPoolExecutor(max_workers=len(manifests) or 1) as pool:
        for r in pool.map(lambda ml: run_blender(blender, *ml), manifests):
            results.update(r)

    for bgf, p, g, dest, keyed in jobs:
        rel = bgf.relative_to(original)
        err = results.get(str(p), "blender did not report this file (crash?)")
        if err is not None:
            failures.append((rel, f"blender {err}"))
            continue
        try:
            link(g, dest, keyed, textures, hd, missing, shared=args.ultra)
        except Exception as exc:  # noqa: BLE001 - pygltflib on a malformed Blender export
            failures.append((rel, f"link {type(exc).__name__}: {exc}"))

    reports = root / "reports"
    if args.ultra:
        reports /= "ultra"
    reports.mkdir(parents=True, exist_ok=True)
    with (reports / "models-failures.tsv").open("a") as fh:
        for rel, err in failures:
            fh.write(f"{rel}\t{err}\n")
    with (reports / "models-missing-textures.tsv").open("a") as fh:
        for dest, stem in missing:
            fh.write(f"{dest.relative_to(hd)}\t{stem}\n")
    print(
        f"built {len(jobs) - sum(1 for j in jobs if results.get(str(j[1]), 'x') is not None)}, "
        f"{len(failures)} failures, {len(missing)} material slots without a texture"
    )


if __name__ == "__main__":
    main()
