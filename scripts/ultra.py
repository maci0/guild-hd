"""8K material and atlas handling for models.py --ultra. Keep the ultra/ directory together."""

import io
import os
from pathlib import Path
from urllib.parse import quote

from detail import enlarge
from PIL import Image as PILImage
from pygltflib import GLTF2, Image, NormalMaterialTexture, OcclusionTextureInfo, Texture, TextureInfo

from browser_index import latest_status
from models import project_root


def reviewed(root: Path) -> set[Path]:
    props = latest_status(root / "reports/props3d.tsv", 1, 2)
    refined = latest_status(root / "reports/refine3d.tsv", 1, 2)
    return {Path(k).with_suffix(".glb") for k, v in props.items() if v in ("ok", "review-ok")} | {
        Path(k) for k, v in refined.items() if v == "installed"
    }


def save(gltf: GLTF2, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    gltf.save_binary(str(part))
    part.replace(dest)


def atlas(rel: Path) -> None:
    """Reviewed meshes have their own UVs and baked PBR. Replace only the base colour in a copy."""
    hd = project_root() / "hd"
    dest = hd / "ultra" / rel
    if dest.exists():
        return
    gltf = GLTF2().load(str(hd / rel))
    tex = gltf.materials[0].pbrMetallicRoughness.baseColorTexture
    view = gltf.bufferViews[gltf.images[gltf.textures[tex.index].source].bufferView]
    blob = gltf.binary_blob()
    start = view.byteOffset or 0
    buf = io.BytesIO()
    with PILImage.open(io.BytesIO(blob[start : start + view.byteLength])) as im:
        enlarge(im, False).save(buf, format="PNG", compress_level=1)
    # pygltflib repacks views on export, discarding the old atlas.
    view.byteOffset = len(blob)
    view.byteLength = buf.tell()
    gltf.set_binary_blob(blob + buf.getvalue())
    save(gltf, dest)


def assign(gltf: GLTF2, material, colour: Path, dest: Path, ultra: Path, indices: dict[Path, int]) -> None:
    """Attach shared images using glTF URIs relative to the model."""
    path = colour.relative_to(ultra)

    def reference(path: Path) -> int:
        if path not in indices:
            if not path.is_file():
                raise FileNotFoundError(path)
            uri = quote(os.path.relpath(path, dest.parent))
            gltf.images.append(Image(uri=uri, name=path.stem))
            indices[path] = len(gltf.textures)
            gltf.textures.append(Texture(source=len(gltf.images) - 1))
        return indices[path]

    if material.alphaMode == "OPAQUE":
        # One image can appear both colour-keyed and opaque. Match models.on_black.
        with PILImage.open(colour) as im:
            if im.mode == "RGBA":
                colour = ultra / "opaque" / path
                if not colour.exists():
                    colour.parent.mkdir(parents=True, exist_ok=True)
                    flat = PILImage.new("RGB", im.size)
                    flat.paste(im, mask=im.getchannel("A"))
                    part = colour.with_suffix(".part")
                    flat.save(part, format="PNG", compress_level=1)
                    part.replace(colour)
    maps = ultra / "maps" / path
    pbr = material.pbrMetallicRoughness
    pbr.baseColorTexture = TextureInfo(index=reference(colour))
    material.normalTexture = NormalMaterialTexture(index=reference(maps.with_name(path.stem + "_normal.png")))
    orm = reference(maps.with_name(path.stem + "_orm.png"))
    pbr.metallicRoughnessTexture = TextureInfo(index=orm)
    pbr.metallicFactor = pbr.roughnessFactor = 1.0
    material.occlusionTexture = OcclusionTextureInfo(index=orm)
