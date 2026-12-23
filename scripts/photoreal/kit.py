"""Pinned CC0 texture maps and the few helpers every part shares. Runs inside Blender."""

import hashlib
import json
import os
import ssl
import tempfile
import urllib.request
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
CACHE = Path("/srv/farm/textures") if Path("/srv/farm").is_dir() else HERE.parents[1] / ".scratch/photoreal/textures"


def maps(name: str, resolution: str = "2k") -> dict[str, Path]:
    """Files for a Poly Haven texture pinned by `farm.py pin`: Diffuse, Rough, nor_gl, Displacement, ..."""
    pinned = json.loads((HERE / "textures" / f"{name}.json").read_text())
    files = {}
    for kind, sizes in pinned.items():
        if resolution not in sizes:
            continue
        url, digest = sizes[resolution]["url"], sizes[resolution]["md5"]
        path = CACHE / url.rsplit("/", 1)[1]
        if not path.exists():
            fetch(url, digest, path)
        files[kind] = path
    if not files:
        raise ValueError(f"{name} is not pinned at {resolution}")
    return files


def fetch(url: str, digest: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile="/etc/ssl/certs/ca-certificates.crt")
    request = urllib.request.Request(url, headers={"User-Agent": "asset-fetch/1.0"})
    with urllib.request.urlopen(request, timeout=120, context=context) as response:
        data = response.read()
    if hashlib.md5(data).hexdigest() != digest:
        raise ValueError(f"{url} does not match its pinned checksum")
    handle, partial = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(handle, "wb") as stream:
        stream.write(data)
    os.replace(partial, path)


def image(path: Path, data: bool = False) -> bpy.types.Image:
    """Load once. `data` marks roughness, normal and height maps as linear."""
    loaded = bpy.data.images.load(str(path), check_existing=True)
    loaded.colorspace_settings.name = "Non-Color" if data else "sRGB"
    return loaded


def principled(name: str, **inputs) -> tuple[bpy.types.Material, bpy.types.Node]:
    """A new material and its Principled BSDF. Keywords name inputs, with underscores for spaces."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    for key, value in inputs.items():
        shader.inputs[key.replace("_", " ")].default_value = value
    return material, shader


def pbr(name: str, texture: str, size: float, resolution: str = "2k", bump: float = 0.002, uv: bool = False):
    """A Principled material from a pinned texture. `size` is the width in metres of one repeat.

    Maps are box-projected in object space, or read from the active UV map (already in metres) with `uv`.
    `bump` is the height in metres of the displacement map. Returns (material, shader, mapping node) for
    further work: photoreal surfaces need wear, dirt and variation on top of the tiling maps.
    """
    material, shader = principled(name)
    tree = material.node_tree
    link = tree.links.new
    files = maps(texture, resolution)
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    mapping = tree.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1 / size,) * 3
    link(coordinates.outputs["UV" if uv else "Object"], mapping.inputs["Vector"])

    def sample(kind: str, data: bool):
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = image(files[kind], data)
        if not uv:
            node.projection, node.projection_blend = "BOX", 0.2
        link(mapping.outputs["Vector"], node.inputs["Vector"])
        return node.outputs["Color"]

    link(sample("Diffuse", False), shader.inputs["Base Color"])
    link(sample("Rough", True), shader.inputs["Roughness"])
    relief = tree.nodes.new("ShaderNodeBump")
    relief.inputs["Distance"].default_value = bump
    link(sample("Displacement", True), relief.inputs["Height"])
    link(relief.outputs["Normal"], shader.inputs["Normal"])
    return material, shader, mapping


def add(collection: bpy.types.Collection, name: str, data) -> bpy.types.Object:
    """Link a new object holding `data` to the part's collection."""
    item = bpy.data.objects.new(name, data)
    collection.objects.link(item)
    return item
