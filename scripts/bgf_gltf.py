"""BGF model -> glTF 2.0 that keeps every face.

Face texture indices follow the footer name order that europa1400-tools
reconstructs (Bgf.footer.texture_names), not the texture record order: in
Granit_Stapel_*.bgf the upward faces use index 0, which is footer[0]
Granit_Oben ("top") but record[0] Granit_Vorn. Upstream's converter drops faces
whose index is past the footer list. Restore repeated slots before assigning
UNTEXTURED to index 255 (guild-rebrew d3_ReadFaceMaterialId.c) or invalid indices.
Colour-key flags come from the texture records, matched by name. Axis flip
(z negated) and winding (a, c, b) follow upstream.
"""

import base64
import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from europa_1400_tools.construct.bgf import Bgf
from PIL import Image as PilImage
from pygltflib import (
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    FLOAT,
    GLTF2,
    MASK,
    OPAQUE,
    SCALAR,
    UNSIGNED_INT,
    VEC2,
    VEC3,
    Accessor,
    Animation,
    AnimationChannel,
    AnimationChannelTarget,
    AnimationSampler,
    Attributes,
    Buffer,
    BufferView,
    Image,
    Material,
    Mesh,
    Node,
    PbrMetallicRoughness,
    Primitive,
    Scene,
    Texture,
    TextureInfo,
)

from materials import bgf_materials

UNTEXTURED = "untextured"
ALPHA_CUTOFF = 0.5
SUMMER_SUFFIX = "_s"  # seasonal sets ship as <name>_f/_s/_h/_w; summer is the default here

F32 = npt.NDArray[np.float32]
U32 = npt.NDArray[np.uint32]


@dataclass
class Slot:
    """One material slot: a footer texture name, or UNTEXTURED."""

    name: str  # lowercase texture stem, or UNTEXTURED
    color_key: bool


def slots(bgf: Bgf) -> list[Slot]:
    """Material slots in face-index order; a name is keyed if any record of it is."""
    keyed: dict[str, bool] = {}
    for m in bgf_materials(bgf):
        stem = Path(m.texture).stem.lower()
        keyed[stem] = keyed.get(stem, False) or m.color_key
    names = [Path(n).stem.lower() for n in bgf.footer.texture_names]
    # BgfFooter.get_texture_names uses a dict and loses repeated slots. Match each
    # NUL-terminated occurrence, longest first so a suffix cannot steal its index.
    if len(bgf.textures) > len(keyed):
        tokens = [re.escape(n.encode("latin1")) for n in sorted(keyed, key=len, reverse=True) if n]
        if tokens:
            pattern = b"(" + b"|".join(tokens) + b")\x00"
            ordered = [n.decode("latin1").lower() for n in re.findall(pattern, bgf.footer.footer_bytes, re.IGNORECASE)]
            if len(names) < len(ordered) <= len(bgf.textures) and set(names) <= set(ordered):
                names = ordered
    return [Slot(n, keyed.get(n, False)) for n in names]


def resolve_texture(stem: str, index: dict[str, Path]) -> Path | None:
    """Texture file for a BGF texture name.

    Exact stem first. The engine picks seasonal and variant sets at runtime
    (SelectTextureSet, body not recovered); observed fallbacks: the summer set
    <name>_s, then the same name with the digit before "n_" changed
    (st_tap_01b_1n_x -> st_tap_01b_0n_x). Character parts composited at runtime
    (bauer_hose, ...) have no static file and return None.
    """
    if stem in index:
        return index[stem]
    if stem + SUMMER_SUFFIX in index:
        return index[stem + SUMMER_SUFFIX]
    variant = re.search(r"_\d+n_", stem)
    if variant is None:
        return None
    pattern = re.compile(re.escape(stem[: variant.start()]) + r"_\d+n_" + re.escape(stem[variant.end() :]))
    candidates = sorted(s for s in index if pattern.fullmatch(s))
    return index[candidates[0]] if candidates else None


def png_data_uri(path: Path, color_key: bool) -> str:
    """Lossless PNG of a game texture; colour-keyed ones get alpha 0 on pure black, as the engine draws them."""
    with PilImage.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    image = (
        PilImage.fromarray(np.dstack([rgb, np.where(rgb.any(axis=2), 255, 0).astype(np.uint8)]), "RGBA")
        if color_key
        else PilImage.fromarray(rgb, "RGB")
    )
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def primitives(bgf: Bgf) -> dict[int, tuple[U32, F32, F32, F32, U32]]:
    """texture index -> (indices, positions, normals, uvs, source ids), vertices split per (vertex, uv)."""
    maps = bgf.mapping_object
    pos = np.array([[v.vertex1.x, v.vertex1.y, -v.vertex1.z] for v in maps.vertex_mappings], np.float32)
    nrm = np.array([[v.vertex2.x, v.vertex2.y, -v.vertex2.z] for v in maps.vertex_mappings], np.float32)
    groups: dict[int, tuple[list[int], list[int], list[tuple[float, float]], dict[tuple[int, float, float], int]]] = {}
    for poly in maps.polygons:
        idx, verts, uvs, seen = groups.setdefault(poly.texture_index, ([], [], [], {}))
        tm = poly.texture_mapping
        for v, (u, w) in (
            (poly.face.a, (tm.a.u, tm.a.v)),
            (poly.face.c, (tm.c.u, tm.c.v)),
            (poly.face.b, (tm.b.u, tm.b.v)),
        ):
            key = (v, u, w)
            if key not in seen:
                seen[key] = len(verts)
                verts.append(v)
                uvs.append((u, w))
            idx.append(seen[key])
    out = {}
    for tex, (idx, verts, uvs, _) in groups.items():
        v = np.array(verts, np.int64)
        out[tex] = (
            np.array(idx, np.uint32),
            pos[v],
            nrm[v],
            np.nan_to_num(np.array(uvs, np.float32)),
            v.astype(np.uint32),
        )
    return out


def build_glb(bgf: Bgf, uris: dict[str, str], *, motion: tuple[F32, F32, F32] | None = None) -> GLTF2:
    """glTF with one primitive per used material slot; uris maps texture stem -> image URI."""
    slot_list = slots(bgf)
    gltf = GLTF2(scenes=[Scene(nodes=[0])], scene=0, nodes=[Node(mesh=0, name=bgf.path.stem)])
    blob = bytearray()

    def add(data: npt.NDArray[np.generic], comp: int, kind: str, target: int | None, minmax: bool = False) -> int:
        while len(blob) % 4:
            blob.append(0)
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=data.nbytes, target=target))
        blob.extend(data.tobytes())
        acc = Accessor(bufferView=len(gltf.bufferViews) - 1, componentType=comp, count=len(data), type=kind)
        if minmax:
            acc.min, acc.max = data.min(axis=0).tolist(), data.max(axis=0).tolist()
        gltf.accessors.append(acc)
        return len(gltf.accessors) - 1

    mesh = Mesh(name=bgf.path.stem)
    for tex, (idx, pos, nrm, uv, ids) in sorted(primitives(bgf).items()):
        if motion is not None:
            _, points, normals = motion
            pos, nrm = points[0, ids], normals[0, ids]
        slot = slot_list[tex] if tex < len(slot_list) else Slot(UNTEXTURED, False)
        pbr = PbrMetallicRoughness(metallicFactor=0.0, roughnessFactor=1.0)
        material = Material(
            name=slot.name,
            doubleSided=True,
            alphaMode=MASK if slot.color_key else OPAQUE,
            alphaCutoff=ALPHA_CUTOFF if slot.color_key else None,
            pbrMetallicRoughness=pbr,
        )
        if slot.name in uris:
            gltf.images.append(Image(uri=uris[slot.name]))
            gltf.textures.append(Texture(source=len(gltf.images) - 1))
            pbr.baseColorTexture = TextureInfo(index=len(gltf.textures) - 1)
        gltf.materials.append(material)
        mesh.primitives.append(
            Primitive(
                indices=add(idx, UNSIGNED_INT, SCALAR, ELEMENT_ARRAY_BUFFER),
                attributes=Attributes(
                    POSITION=add(pos, FLOAT, VEC3, ARRAY_BUFFER, minmax=True),
                    NORMAL=add(nrm, FLOAT, VEC3, ARRAY_BUFFER),
                    TEXCOORD_0=add(uv, FLOAT, VEC2, ARRAY_BUFFER),
                ),
                material=len(gltf.materials) - 1,
            )
        )
        if motion is not None:
            # Keep UV-split duplicates attached to their original BAF vertices.
            mesh.primitives[-1].targets = [
                Attributes(
                    POSITION=add(xyz[ids] - pos, FLOAT, VEC3, ARRAY_BUFFER, True),
                    NORMAL=add(normal[ids] - nrm, FLOAT, VEC3, ARRAY_BUFFER),
                )
                for xyz, normal in zip(motion[1][1:], motion[2][1:], strict=True)
            ]
    if motion is not None:
        times = motion[0]
        weights = np.eye(len(times), dtype=np.float32)[:, 1:]
        sampler = AnimationSampler(
            input=add(times[:, None], FLOAT, SCALAR, None, True),
            output=add(weights.ravel(), FLOAT, SCALAR, None),
            interpolation="LINEAR",
        )
        channel = AnimationChannel(sampler=0, target=AnimationChannelTarget(node=0, path="weights"))
        gltf.animations = [Animation(samplers=[sampler], channels=[channel])]
    if not mesh.primitives:
        raise ValueError("model has no polygons")
    gltf.meshes.append(mesh)
    gltf.buffers.append(Buffer(byteLength=len(blob)))
    gltf.set_binary_blob(bytes(blob))
    return gltf
