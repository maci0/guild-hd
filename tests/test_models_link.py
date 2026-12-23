import io
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image
from pygltflib import GLTF2, Buffer, Material, PbrMetallicRoughness

from models import link

HIDDEN = (200, 40, 160)  # upscaler noise under alpha 0


def keyed_texture(hd: Path) -> Path:
    rel = Path("resources/textures/gate.bmp")
    px = np.zeros((4, 4, 4), np.uint8)
    px[..., :3] = HIDDEN
    px[:2] = (90, 90, 90, 255)  # top half: visible bars; bottom half: keyed out
    (hd / rel.parent).mkdir(parents=True)
    Image.fromarray(px, "RGBA").save(hd / rel.with_suffix(".png"))
    return rel


def linked_texture(tmp_path: Path, color_key: bool) -> tuple[str, npt.NDArray[np.uint8]]:
    hd = tmp_path / "hd"
    rel = keyed_texture(hd)
    src, dest = tmp_path / "in.glb", tmp_path / "out.glb"
    gltf = GLTF2(
        materials=[Material(name="gate", pbrMetallicRoughness=PbrMetallicRoughness())], buffers=[Buffer(byteLength=0)]
    )
    gltf.set_binary_blob(b"")
    gltf.save_binary(str(src))
    link(src, dest, {"gate": color_key}, {"gate": rel}, hd, [])
    out = GLTF2().load(str(dest))
    view = out.bufferViews[out.images[0].bufferView]
    png = out.binary_blob()[view.byteOffset : view.byteOffset + view.byteLength]
    return out.materials[0].alphaMode, np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def test_opaque_material_shows_black_under_the_key(tmp_path: Path) -> None:
    # ob_FRIEDHOFSTOR draws mt_AO_TorFriedhof_Aa without the colour-key flag that 14 other
    # models set; the engine then shows the BMP's pure-black key pixels, not the hidden RGB
    mode, px = linked_texture(tmp_path, color_key=False)
    assert mode == "OPAQUE"
    assert tuple(px[3, 0]) == (0, 0, 0, 255)
    assert tuple(px[0, 0]) == (90, 90, 90, 255)


def test_keyed_material_keeps_alpha(tmp_path: Path) -> None:
    mode, px = linked_texture(tmp_path, color_key=True)
    assert mode == "MASK"
    assert px[3, 0, 3] == 0


def test_material_substitutes_cover_cutouts_and_segmented_costumes() -> None:
    from texture_substitutes import substitute

    index = {name: Path(name + ".bmp") for name in ("blumen_blau_128", "stoff3", "bauerin_body_frau")}
    assert substitute("flowers4", index) == index["blumen_blau_128"]
    assert substitute("bauer_torso", index) == index["stoff3"]
    assert substitute("baeuerin", index) == index["bauerin_body_frau"]
    assert substitute("unknown", index) is None
