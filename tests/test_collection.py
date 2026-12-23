from pathlib import Path

import collection
import masters
import pytest
from collection_manifest import specification
from PIL import Image
from rendered_ui import GFX


def cell(stem: str) -> Path:
    return GFX / stem.rsplit("_", 1)[0] / (stem + ".png")


def test_collection_coverage() -> None:
    specs = Path(collection.__file__).with_suffix(".tsv").read_text().splitlines()
    rows = [specification(s) for s in specs]
    canonical = {p for p, _, _ in rows}
    assert len(canonical) == len(rows) == 789
    assert {masters.sprite_scene(p) for p in canonical} == {p.with_suffix(".blend") for p in canonical}
    aliases = {cell(s) for s in masters.SHARED_CELLS}
    assert len(aliases | canonical) == 833
    assert sum(p.stem.startswith("OBJ") for p in aliases | canonical) == 683
    assert sum(p.stem.startswith("_CHARACTER_ICONS") for p in aliases | canonical) == 142
    inventory = [(p, style) for p, style, _ in rows if p.stem.startswith("OBJ")]
    assert len(inventory) == 641
    assert all(style in {"prop", "mesh", "model", "solid"} for _, style in inventory)
    assert sum(style in {"mesh", "solid"} for _, style in inventory) == 432
    for p in aliases:
        assert masters.sprite_scene(p).with_suffix(".png") in canonical
    for p, style, params in rows:
        if style in {"model", "solid"}:
            bank = int(p.parent.name.partition("+")[2] or 0)
            assert int(params[0]) == bank + int(p.stem.rsplit("_", 1)[1])


@pytest.mark.parametrize(
    "row",
    [
        "gfx/OBJ/OBJ_1.png\tsolid\t1\tunknown",
        "gfx/OBJ/OBJ_1.png\tsolid\t2\troom",
        "gfx/OBJ+64/OBJ+64_1.png\tsolid\t1\tbuilding",
        "gfx/OBJ/OBJ_1.png\tmesh\t../bad.glb\t-22\t30",
        "gfx/OBJ/OBJ_1.png\tmesh\tmodel.glb\t42\t91",
        "gfx/../test.png\twood",
        "/gfx/test.png\twood",
        "gfx/test.png\tunknown",
        "gfx/test.png\tprop\t../test.glb\t33\t44",
        "gfx/test.png\tprop\ttest.glb\t1\tnan",
        "gfx/test.png\tmodel",
        "gfx/test.png\tportrait\t12",
    ],
)
def test_invalid_scene_specification(row: str) -> None:
    with pytest.raises(ValueError):
        specification(row)


@pytest.mark.parametrize("treatment", ["painted", "solid\t365\tsculpt", "mesh\tfurniture.glb\t-33\t16"])
def test_stage_preserves_sizes_and_shares_only_equal_cells(
    treatment: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(collection, "project_root", lambda: tmp_path)
    p = cell("OBJ+320_45")
    alias = cell("OBJ+732_1")
    assert masters.sprite_scene(alias) == p.with_suffix(".blend")
    assert masters.sprite_scene(cell("_CHARACTER_ICONS+64_48")) == cell("_CHARACTER_ICONS+128_6").with_suffix(".blend")
    raw, ref, out = [tmp_path / name for name in ("raw", "ref", "out")]
    sizes = {"hd": (64, 4), "hd/ultra": (128, 8), "hd/ultra/masters": (8192, 512)}

    def write(path: Path, size: tuple[int, int], color: str = "red"):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGBA", size, color).save(path)

    for path in (p, alias):
        write(tmp_path / "original" / path, (16, 1))
        for root, size in sizes.items():
            write(ref / root / path, size)
    write(raw / p, (8192, 512))
    scene = p.with_suffix(".blend")
    (raw / scene).write_bytes(b"packed")
    collection.stage(raw, ref, out, f"{p}\t{treatment}")
    for root, size in sizes.items():
        assert masters.dimensions(out / root / p) == size
        assert (out / root / p).samefile(out / root / alias)
    assert (out / "hd/ultra" / scene).read_bytes() == b"packed"
    assert not (out / "hd/ultra" / alias.with_suffix(".blend")).exists()
    with pytest.raises(FileExistsError):
        collection.stage(raw, ref, out, f"{p}\t{treatment}")
    with pytest.raises(ValueError, match="No independent scene"):
        collection.stage(raw, ref, out, f"{alias}\tpainted")
    write(tmp_path / "original" / alias, (16, 1), "blue")
    with pytest.raises(ValueError, match="Distinct original"):
        collection.stage(raw, ref, tmp_path / "rejected", f"{p}\t{treatment}")
