"""Read Guild vertex animation streams and export glTF morph clips on compatible meshes."""

import csv
import itertools
import os
import struct
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import numpy as np
import numpy.typing as npt
from europa_1400_tools.construct.bgf import Bgf
from texture_substitutes import substitute

from bgf_gltf import F32, build_glb, resolve_texture, slots
from models import texture_index


def frames(data: bytes) -> tuple[list[int], npt.NDArray[np.float32]]:
    """guild-rebrew d3_LoadBinaryAnimStream.c reads chunk 0x30, then one 0x21 block per mesh and key."""
    if not data.startswith(b"BGF\0\x30"):
        raise ValueError("not a BAF stream")
    pos = 9

    def integer(tag: int, default: int | None = None) -> int:
        nonlocal pos
        if pos >= len(data) or data[pos] != tag:
            if default is not None:
                return default
            raise ValueError(f"expected token {tag:x} at {pos}")
        if pos + 5 > len(data):
            raise ValueError("truncated BAF integer")
        value = struct.unpack_from("<I", data, pos + 1)[0]
        pos += 5
        return value

    if integer(1) > 0xABCD0001:
        raise ValueError("unsupported BAF version")
    count = integer(0x23)
    if data[pos : pos + 2] == b"\x33\x01":
        pos += 2
    if data[pos : pos + 2] != b"\x24\x00":
        raise ValueError("expected vertex animation")
    pos += 2
    tracks = integer(0x37, 0)
    meshes = integer(0x36, 1)
    if not meshes or tracks > len(data):
        raise ValueError("invalid BAF track counts")
    vertices = integer(0x34, 0)
    integer(0x29, 0)
    integer(0x2A, count - 1)
    keys, samples = [], []
    for _ in range(count):
        parts = []
        key = -1
        for _ in range(meshes):
            tick = integer(0x18)
            if key != -1 and tick != key:
                raise ValueError("inconsistent key time")
            key = tick
            size = integer(0x19)
            if data[pos : pos + 1] != b"\x21" or not size:
                raise ValueError("missing vertex data")
            parts.append(np.frombuffer(data, "<f4", size * 3, pos + 1).reshape(-1, 3))
            pos += 1 + size * 12
            if data[pos : pos + 1] != b"\x28":
                raise ValueError("unterminated vertex block")
            pos += 1
        if not parts or vertices and sum(map(len, parts)) != vertices:
            raise ValueError("inconsistent vertex count")
        keys.append(key)
        samples.append(np.concatenate(parts))
        if data[pos : pos + 1] == b"\x31":
            pos += 25
        for _ in range(tracks):
            if data[pos : pos + 1] == b"\x38":
                pos = data.index(b"\0", pos + 1) + 1
            for token in (0x39, 0x3A):
                if pos < len(data) and data[pos] == token:
                    pos += 13
    if data[pos : pos + 1] == b"\x32":
        pos += 25
    if data[pos : pos + 1] != b"\x2f" or not samples:
        raise ValueError("missing end of animation")
    xyz = np.stack(samples)
    if not np.isfinite(xyz).all() or any(a >= b for a, b in itertools.pairwise(keys)):
        raise ValueError("invalid frame values or key order")
    xyz[..., 2] *= -1  # Match bgf_gltf.primitives.
    return keys, xyz


@lru_cache(maxsize=128)
def mesh(path: Path):
    bgf = Bgf.from_file(path)
    geo = bgf.mapping_object
    pts = np.array([[v.vertex1.x, v.vertex1.y, -v.vertex1.z] for v in geo.vertex_mappings], dtype=np.float32)
    faces = np.array([(p.face.a, p.face.c, p.face.b) for p in geo.polygons], dtype=np.int32).T
    return bgf, pts, faces


def fits(points: F32, base: F32, faces: npt.NDArray[np.int32]) -> bool:
    """Reject coincident vertex counts with a different edge layout."""
    if len(base) != points.shape[1] or not faces.size:
        return False
    a, b = faces.ravel(), np.roll(faces, 1, axis=0).ravel()
    lengths = np.linalg.norm(base[a] - base[b], axis=1)
    sample = points[[0, len(points) // 2, -1]]
    posed = np.linalg.norm(sample[:, a] - sample[:, b], axis=2)
    if not lengths.any() or not posed.any(axis=1).all():
        return False
    # Compare shape independent of scale (children share adult animation sets).
    error = np.linalg.norm(posed / posed.mean(axis=1, keepdims=True) - lengths / lengths.mean(), axis=1)
    return bool(np.max(error) < 0.5 * np.linalg.norm(lengths / lengths.mean()))


def vertex_normals(points: F32, faces: npt.NDArray[np.int32]) -> F32:
    a, b, c = faces
    normals = np.zeros_like(points)
    cross = np.cross(points[:, b] - points[:, a], points[:, c] - points[:, a])
    for side in faces:
        np.add.at(normals.swapaxes(0, 1), side, cross.swapaxes(0, 1))
    length = np.linalg.norm(normals, axis=2, keepdims=True)
    normals[length[..., 0] == 0] = (0, 1, 0)
    return normals / np.where(length > 0, length, 1)


def candidates(rel: Path, objects: list[Path]):
    group, rig = rel.parts[2:4]
    if "character" in group.lower():
        return [
            p
            for p in objects
            if p.stem.lower().split("_")[-1] == rig.lower()
            and ("low" in group.lower()) == ("low" in p.parent.name.lower())
        ]
    tokens = [s for s in rel.stem.lower().split("_") if len(s) >= 5]
    if group == "Buch":
        tokens = ["buch"]
    return [p for p in objects if any(t in p.stem.lower() for t in tokens)]


def generate(root: Path) -> None:
    src, hd = root / "original", root / "hd"
    textures = texture_index(src)
    objects = sorted((src / "resources/objects").rglob("*.[bB][gG][fF]"))
    (root / "reports").mkdir(exist_ok=True)
    with (root / "reports/animations.tsv").open("w", newline="") as f:
        report = csv.writer(f, delimiter="\t", lineterminator="\n")
        report.writerow(["clip", "keys", "vertices", "mesh", "output"])
        for path in sorted((src / "resources/animations").rglob("*.[bB][aA][fF]")):
            rel = path.relative_to(src)
            keys, xyz = frames(path.read_bytes())
            out = hd / rel.with_suffix(".glb")
            out.parent.mkdir(parents=True, exist_ok=True)
            model = ""
            for p in candidates(rel, objects):
                bgf, base, faces = mesh(p)
                if not fits(xyz, base, faces):
                    continue
                model = p.relative_to(src).as_posix()
                if out.exists():
                    break
                uris = {}
                for slot in slots(bgf):
                    tex = resolve_texture(slot.name, textures) or substitute(slot.name, textures)
                    if tex:
                        image = hd / tex.with_suffix(".png")
                        if not image.is_file():
                            raise FileNotFoundError(image)
                        uris[slot.name] = quote(os.path.relpath(image, out.parent))
                # shortcut: preview at 30 ticks/s until per-action engine speeds are available.
                times = (np.asarray(keys, dtype=np.float32) - keys[0]) / 30
                glb = build_glb(bgf, uris, motion=(times, xyz, vertex_normals(xyz, faces)))
                glb.save_binary(str(out.with_suffix(".part")))
                out.with_suffix(".part").replace(out)
                break
            else:
                out = out.with_suffix(".npz")
                if not out.exists():
                    with out.with_suffix(".part").open("wb") as cache:
                        np.savez_compressed(cache, keys=keys, positions=xyz)
                    out.with_suffix(".part").replace(out)
            report.writerow([rel, len(keys), xyz.shape[1], model, out.relative_to(root)])
            f.flush()


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[1])
