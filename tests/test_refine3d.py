from pathlib import Path

import numpy as np
import pytest

from refine3d import NODE_SHAPE, TILE_COLS, VIEWS, refine_graph, stage_install, tile_voxels, unstretch


def test_tile_layout_matches_the_voxel_node() -> None:
    res = 32
    vox = np.zeros((res, res, res), np.uint8)
    vox[11, 3, 29] = 1  # slice 11: tile row 1, tile column 3
    img = tile_voxels(vox, res)
    assert img.shape == (res * -(-res // TILE_COLS), res * TILE_COLS)
    assert np.argwhere(img).tolist() == [[1 * res + 3, 3 * res + 29]]
    assert img.max() == 255


def test_refine_graph_rewires_the_shape_stage() -> None:
    template: dict[str, dict[str, object]] = {
        "15": {"class_type": "CLIPVisionLoader", "inputs": {}},
        NODE_SHAPE: {"class_type": "Trellis2ShapeStage", "inputs": {"positive": ["314", 0], "voxel": ["119", 0]}},
        "186": {"class_type": "DecimateMesh", "inputs": {"target_face_count": 700000}},
        "322": {"class_type": "Save3DAdvanced", "inputs": {"filename_prefix": "3d/ComfyUI"}},
    }
    uploads = {name: f"{name}.png" for name in (*VIEWS, "vox")}
    g = refine_graph(template, uploads, 64, "refine_p0001")
    assert g[NODE_SHAPE]["inputs"] == {"positive": ["views", 0], "negative": ["views", 1], "voxel": ["voxel", 0]}
    assert g["voxel"]["inputs"] == {"image": ["in_vox", 0], "resolution": "64"}
    assert g["322"]["inputs"] == {"filename_prefix": "3d/refine_p0001"}
    for node in g.values():
        inputs = node["inputs"]
        assert isinstance(inputs, dict)
        for link in inputs.values():
            if isinstance(link, list):
                src, _ = link
                assert src in g
    assert template["186"]["inputs"] == {"target_face_count": 700000}  # template untouched


def _install_tree(root: Path) -> Path:
    (root / ".scratch/props").mkdir(parents=True)
    (root / "reports").mkdir()
    (root / ".scratch/props/manifest.tsv").write_text("p1\tresources/objects/a.bgf\np2\tresources/objects/b.bgf\n")
    for name in ("a", "b"):
        (root / f"hd/resources/objects/{name}.glb").parent.mkdir(parents=True, exist_ok=True)
        (root / f"hd/resources/objects/{name}.glb").write_bytes(b"subdivided " + name.encode())
    gen = root / "gen"
    (gen / "baked").mkdir(parents=True)
    (gen / "baked/p1.glb").write_bytes(b"refined a")
    (gen / "baked/p2.glb").write_bytes(b"refined b")
    (gen / "check.tsv").write_text(
        "p1\tpass\t0.02\t1.000\t0.999\t0.000\np2\tgate\t0.04\t1.000\t0.673\t0.006\np3\tfail\n"
    )
    return gen


def test_install_archives_the_replaced_model(tmp_path: Path) -> None:
    gen = _install_tree(tmp_path)
    (tmp_path / "ids.txt").write_text("p1\n")
    stage_install(tmp_path, gen, tmp_path / "ids.txt", tmp_path / "archive/x", False)
    assert (tmp_path / "hd/resources/objects/a.glb").read_bytes() == b"refined a"
    assert (tmp_path / "archive/x/replaced/hd/resources/objects/a.glb").read_bytes() == b"subdivided a"
    assert (tmp_path / "reports/refine3d.tsv").read_text().splitlines()[1].split("\t")[:3] == [
        "p1",
        "resources/objects/a.glb",
        "installed",
    ]


def test_install_refuses_a_gate_reject(tmp_path: Path) -> None:
    gen = _install_tree(tmp_path)
    (tmp_path / "ids.txt").write_text("p1 p2\n")
    with pytest.raises(SystemExit, match="p2"):
        stage_install(tmp_path, gen, tmp_path / "ids.txt", tmp_path / "archive/x", False)
    assert (tmp_path / "hd/resources/objects/a.glb").read_bytes() == b"subdivided a"  # nothing moved


def test_install_allow_gated_takes_a_gate_reject_but_never_a_failure(tmp_path: Path) -> None:
    gen = _install_tree(tmp_path)
    (tmp_path / "ids.txt").write_text("p2 p3\n")
    with pytest.raises(SystemExit, match="p3"):
        stage_install(tmp_path, gen, tmp_path / "ids.txt", tmp_path / "archive/x", True)
    (tmp_path / "ids.txt").write_text("p2\n")
    stage_install(tmp_path, gen, tmp_path / "ids.txt", tmp_path / "archive/x", True)
    assert (tmp_path / "hd/resources/objects/b.glb").read_bytes() == b"refined b"
    assert (tmp_path / "archive/x/replaced/hd/resources/objects/b.glb").read_bytes() == b"subdivided b"


def test_unstretch_scales_each_axis_back_to_the_uniform_scale() -> None:
    assert unstretch("-15.2,-68.0,38.1\t0.041520") == ""  # norm.txt from before --stretch
    assert unstretch("0,0,0\t0.0415,0.0415,0.0415") == ""
    assert unstretch("0,0,0\t0.166,0.083,0.0415") == "0.250000,0.500000,1.000000"
