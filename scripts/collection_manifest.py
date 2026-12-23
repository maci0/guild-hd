"""Read the same tab-separated scene specifications inside and outside Blender."""

from pathlib import Path

RELIEFS = {"wood", "weave", "metal", "parchment", "painted", "jewel", "portrait"}


INVENTORY_RECIPES = frozenset(
    {"room", "building", "garden", "desk", "vessel", "figures", "textiles", "workshop", "sculpt"}
)


def specification(row: str) -> tuple[Path, str, list[str]]:
    name, style, *parameters = row.split("\t")
    path = Path(name)
    if path.parts[:1] != ("gfx",) or ".." in path.parts or path.suffix != ".png":
        raise ValueError(f"Invalid image path {name}")
    if style in {"prop", "mesh"}:
        model, azimuth, elevation = parameters
        glb = Path(model)
        if glb.is_absolute() or ".." in glb.parts or glb.suffix != ".glb":
            raise ValueError(f"Invalid model path {model}")
        if not (-360 <= float(azimuth) <= 360 and -90 <= float(elevation) <= 90):
            raise ValueError(f"Invalid camera angles {row}")
    elif style == "solid":
        if len(parameters) != 2 or parameters[1] not in INVENTORY_RECIPES:
            raise ValueError(f"Invalid solid recipe {row}")
        # OBJ+N banks continue the object index at N. See masters.sprite_scene.
        bank, _, offset = path.parent.name.partition("+")
        stem, _, cell = path.stem.rpartition("_")
        if (
            bank != "OBJ"
            or stem != path.parent.name
            or not cell.isdecimal()
            or not (offset or "0").isdecimal()
            or parameters[0] != str(int(offset or "0") + int(cell))
        ):
            raise ValueError(f"Wrong inventory slot {row}")
    elif style in {"model", "setting"}:
        if len(parameters) != 1 or not parameters[0].isdigit():
            raise ValueError(f"Missing slot number {row}")
    elif style not in RELIEFS or parameters:
        raise ValueError(f"Unknown scene specification {row}")
    return path, style, parameters
