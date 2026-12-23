import csv
from pathlib import Path

import masters
import pytest
import town
from PIL import Image


def test_town_scenes_cover_both_banks() -> None:
    with Path(town.__file__).with_name("town.tsv").open() as f:
        slots = [int(row["slot"]) for row in csv.DictReader(f, delimiter="\t")]
    bank = list(town.cells())
    assert len({(name, i) for name, i, _ in bank}) == len(bank) == 171
    assert len(slots) == len(set(slots)) == 73
    assert {s for _, _, s in bank} == set(slots)
    for name, i, slot in bank:
        assert masters.sprite_scene(town.cell(name, i)) == town.cell("GEB", slot).with_suffix(".blend")
    assert masters.sprite_scene(town.cell("MAP", 68)).name == "GEB_4.blend"
    assert masters.sprite_scene(town.cell("GEB", 68)).name == "GEB+64_4.blend"
    assert masters.sprite_scene(town.cell("MAP", 64)).name == "GEB_58.blend"
    assert masters.sprite_scene(town.cell("GEB", 87)).name == "GEB_29.blend"
    assert masters.sprite_scene(town.cell("MAP", 71)).name == "GEB+64_7.blend"


def test_ink_preserves_transparency_and_adds_two_contours() -> None:
    frame = Image.new("RGBA", (512, 512))
    frame.paste("#ffffff", (160, 160, 352, 352))
    image = town.atlas(frame)
    assert image.getpixel((4, 256))[3] == 0
    assert image.getpixel((110, 256)) == (233, 199, 132, 255)
    assert image.getpixel((144, 256)) == (32, 22, 14, 255)
    assert image.getpixel((225, 256)) == (255, 226, 164, 255)


def test_town_rejects_noncanonical_slot(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No independent scene"):
        town.stage(tmp_path, tmp_path, {87})
