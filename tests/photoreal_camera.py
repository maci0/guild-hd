"""Run by test_photoreal_tiles.py inside Blender: every tile must frame exactly its part of the picture."""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/photoreal"))
sys.dont_write_bytecode = True
import look
import tiles

for region in ((0, 0, 1, 1), (0.84, 0.35, 1.0, 0.51), (0.62, 0.10, 0.90, 0.65)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    look.render_settings()
    camera = look.camera({}).data
    camera.shift_x, camera.shift_y = 0.03, -0.02
    lens, fstop = camera.lens, camera.dof.aperture_fstop
    job = {"width": 7680, "height": 4320, "columns": 40, "rows": 30, "region": region}
    tiles.prepare(job, "/tmp/unused/")
    x0, y0, x1, y1 = region
    # A region's width and centre count. The picture keeps its aspect.
    y0, y1 = (y0 + y1 - (x1 - x0)) / 2, (y0 + y1 + (x1 - x0)) / 2
    grid = tiles.boxes(7680, 4320, 40, 30)
    worst = 0.0
    for frame, tile in enumerate(tiles.order(len(grid)), start=1):
        scene.frame_set(frame)
        corners = [(c.x / -c.z, c.y / -c.z) for c in camera.view_frame(scene=scene)]
        left, top, right, bottom = grid[tile]
        # Tangents of the view angles in the untiled hero frame, 36 mm wide with a 16:9 aspect.
        u = [((x0 + p / 7680 * (x1 - x0)) - 0.5 + 0.03) * 36 / lens for p in (left, right)]
        v = [((0.5 - (y0 + p / 4320 * (y1 - y0))) * 9 / 16 - 0.02) * 36 / lens for p in (top, bottom)]
        got = (
            min(c[0] for c in corners),
            max(c[0] for c in corners),
            max(c[1] for c in corners),
            min(c[1] for c in corners),
        )
        worst = max(worst, *(abs(a - b) for a, b in zip(got, (*u, *v), strict=True)))
    pixel = 36 / lens * (x1 - x0) / 7680
    aperture = (camera.lens / camera.dof.aperture_fstop) / (lens / fstop)
    print(f"TILES {region} worst error {worst / pixel:.4f} px, aperture ratio {aperture:.6f}")
    if (
        worst > 0.02 * pixel
        or abs(aperture - camera.lens / lens / (camera.dof.aperture_fstop / fstop)) > 1e-6
        or abs(aperture - 1) > 1e-5
    ):
        raise SystemExit("tiles do not frame the picture")
