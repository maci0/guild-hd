from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pygltflib import MASK, OPAQUE

from bgf_gltf import UNTEXTURED, build_glb, resolve_texture, slots

TAGS_PLAIN = bytes.fromhex("0a000b00" + "0c000d000e00")
TAGS_KEYED = bytes.fromhex("0a000b01" + "0c000d000e00")


def vec(x: float, y: float, z: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


def uvw(u: float, v: float) -> SimpleNamespace:
    return SimpleNamespace(u=u, v=v)


def poly(a: int, b: int, c: int, tex: int) -> SimpleNamespace:
    tm = SimpleNamespace(a=uvw(0, 0), b=uvw(1, 0), c=uvw(0, 1))
    return SimpleNamespace(face=SimpleNamespace(a=a, b=b, c=c), texture_mapping=tm, texture_index=tex)


def fake_bgf() -> SimpleNamespace:
    """Records [Leaves (keyed), Bark], footer [Bark, Leaves], plus a face with index 255."""
    textures = [
        SimpleNamespace(name="Leaves.bmp", skip_until_28=SimpleNamespace(skipped=TAGS_KEYED)),
        SimpleNamespace(name="Bark.BMP", skip_until_28=SimpleNamespace(skipped=TAGS_PLAIN)),
    ]
    verts = [SimpleNamespace(vertex1=vec(i, 0, i + 1), vertex2=vec(0, 1, 0)) for i in range(4)]
    polys = [poly(0, 1, 2, 1), poly(1, 2, 3, 0), poly(0, 2, 3, 255)]
    return SimpleNamespace(
        path=Path("tree.bgf"),
        textures=textures,
        footer=SimpleNamespace(texture_names=["Bark.BMP", "Leaves.bmp"]),
        mapping_object=SimpleNamespace(vertex_mappings=verts, polygons=polys),
    )


def test_materials_follow_footer_order_and_keep_every_face() -> None:
    gltf = build_glb(fake_bgf(), {"bark": "bark.png"})  # ty: ignore[invalid-argument-type]
    assert [m.name for m in gltf.materials] == ["bark", "leaves", UNTEXTURED]
    assert [m.alphaMode for m in gltf.materials] == [OPAQUE, MASK, OPAQUE]  # key flag matched by name
    prims = gltf.meshes[0].primitives
    counts: list[int] = []
    textured: list[bool] = []
    for prim in prims:
        assert prim.indices is not None and prim.material is not None
        count = gltf.accessors[prim.indices].count
        pbr = gltf.materials[prim.material].pbrMetallicRoughness
        assert count is not None and pbr is not None
        counts.append(count)
        textured.append(pbr.baseColorTexture is not None)
    assert sum(counts) == 9  # 3 faces, none dropped
    assert textured == [True, False, False]


def test_axis_flip_and_winding() -> None:
    gltf = build_glb(fake_bgf(), {})  # ty: ignore[invalid-argument-type]
    blob = gltf.binary_blob()
    prim = gltf.meshes[0].primitives[1]  # texture index 1: face (0, 1, 2) written a, c, b
    position_index = prim.attributes.POSITION
    assert position_index is not None
    pos_acc = gltf.accessors[position_index]
    view = gltf.bufferViews[pos_acc.bufferView]
    pos = np.frombuffer(blob, np.float32, pos_acc.count * 3, view.byteOffset).reshape(-1, 3)
    assert pos[:, 0].tolist() == [0.0, 2.0, 1.0]  # vertices 0, 2, 1
    assert pos[:, 2].tolist() == [-1.0, -3.0, -2.0]  # z negated


def test_resolve_texture_fallbacks() -> None:
    index = {
        "bark": Path("a/bark.bmp"),
        "laub_t01_s": Path("v/laub_t01_s.bmp"),
        "laub_t01_w": Path("v/laub_t01_w.bmp"),
        "st_tap_01b_0n_blau": Path("s/st_tap_01b_0n_blau.bmp"),
    }
    assert resolve_texture("bark", index) == Path("a/bark.bmp")
    assert resolve_texture("laub_t01", index) == Path("v/laub_t01_s.bmp")
    assert resolve_texture("st_tap_01b_1n_blau", index) == Path("s/st_tap_01b_0n_blau.bmp")
    assert resolve_texture("bauer_hose", index) is None


def test_repeated_footer_slot_keeps_indices() -> None:
    bgf = fake_bgf()
    bgf.textures.append(bgf.textures[1])
    bgf.footer.footer_bytes = b"Bark\x00Bark\x00Leaves\x00"
    ordered = slots(bgf)  # ty: ignore[invalid-argument-type]
    assert [s.name for s in ordered] == ["bark", "bark", "leaves"]
    assert [s.color_key for s in ordered] == [False, False, True]


def test_motion_respects_uv_splits_and_winding() -> None:
    xyz = np.zeros((2, 4, 3), dtype=np.float32)
    xyz[1, :, 0] = [0, 1, 2, 3]
    times = np.array([0, 1], dtype=np.float32)
    gltf = build_glb(fake_bgf(), {}, motion=(times, xyz, xyz))  # ty: ignore[invalid-argument-type]
    assert gltf.animations[0].channels[0].target.path == "weights"
    for prim, expected in zip(gltf.meshes[0].primitives, [[1, 3, 2], [0, 2, 1], [0, 3, 2]], strict=True):
        assert prim.targets and prim.targets[0].POSITION is not None
        acc = gltf.accessors[prim.targets[0].POSITION]
        view = gltf.bufferViews[acc.bufferView]
        delta = np.frombuffer(gltf.binary_blob(), np.float32, 9, view.byteOffset).reshape(-1, 3)
        assert delta[:, 0].tolist() == expected
