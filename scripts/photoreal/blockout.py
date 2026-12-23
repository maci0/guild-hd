"""Grey boxes for parts that a preview leaves out, so light and composition stay readable."""

import bpy
from kit import add, principled
from layout import BOXES


def build(collection: bpy.types.Collection, part: str) -> None:
    material, _ = principled(f"Blockout {part}", Base_Color=(0.42, 0.38, 0.33, 1), Roughness=0.8)
    boxes = list(BOXES[part])
    if part == "room":
        # The left wall around the window opening, and the wall behind the camera.
        boxes += [
            (-1.60, -2.4, 0, -1.35, 0.40, 2.6),
            (-1.60, 1.80, 0, -1.35, 3.0, 2.6),
            (-1.60, 0.40, 0, -1.35, 1.80, 0.95),
            (-1.60, 0.40, 2.20, -1.35, 1.80, 2.6),
            (-1.60, -2.6, 0, 2.0, -2.4, 2.6),
        ]
    for x0, y0, z0, x1, y1, z1 in boxes:
        corners = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        mesh = bpy.data.meshes.new(f"Blockout {part}")
        mesh.from_pydata(
            corners, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        )
        mesh.materials.append(material)
        add(collection, mesh.name, mesh)
