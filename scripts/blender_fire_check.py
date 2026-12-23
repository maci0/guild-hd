"""Audit reopened fire animation keyframes and render the companion stills at full size."""

import itertools
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_inventory import draw, geometry, headroom
from fire_motion import FPS, FRAMES, HEARTHS


def snapshot(scene):
    graph = bpy.context.evaluated_depsgraph_get()
    points = []
    for ob in scene.objects:
        if ob.name.startswith("Flame"):
            mesh = ob.evaluated_get(graph).data
            coords = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get("co", coords)
            points.append(coords)
        elif ob.name.startswith("Turning") and ob.active_material and ob.active_material.name == "Glow":
            points.append(np.asarray(ob.matrix_world).ravel())
    light = scene.objects["Firelight"]
    points.append(np.array([*light.location, light.data.energy]))
    for name in ("Flame", "Glow", "Ember"):
        material = bpy.data.materials.get(name)
        if material:
            for node in material.node_tree.nodes:
                for socket in node.inputs:
                    if not socket.is_linked and socket.enabled and socket.type in {"VALUE", "VECTOR"}:
                        # The offset feeding the charcoal sine is angular. Compare it on the unit circle.
                        if (
                            node.type == "MATH"
                            and node.operation == "MULTIPLY_ADD"
                            and socket == node.inputs[2]
                            and any(
                                link.to_node.type == "MATH" and link.to_node.operation == "SINE"
                                for link in node.outputs[0].links
                            )
                        ):
                            a = socket.default_value
                            points.append(np.array([np.cos(a), np.sin(a)]))
                        else:
                            points.append(np.atleast_1d(socket.default_value))
    return np.concatenate(points)


def check(root, number):
    headroom(root)
    path = root / f"{number}.blend"
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    scene = bpy.context.scene
    if (scene.frame_start, scene.frame_end, scene.render.fps, scene.render.fps_base) != (1, FRAMES, FPS, 1):
        raise ValueError(f"Timing mismatch for {path}")
    if (scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage) != (8192, 8192, 100):
        raise ValueError(f"Wrong canvas for {path}")
    if not scene.camera or not scene.render.film_transparent or scene["inventory_spec"].split("\t")[2] != str(number):
        raise ValueError(f"Missing camera, transparency or source for {path}")
    if any(image.source == "FILE" and not image.packed_file for image in bpy.data.images):
        raise ValueError(f"Missing images in {path}")
    if bpy.data.libraries or any(action.frame_range[1] > FRAMES + 1 for action in bpy.data.actions):
        raise ValueError(f"Unexpected dependency or keys in {path}")
    values = []
    for f in range(1, FRAMES + 2):
        scene.frame_set(f)
        values.append(snapshot(scene))
        if f in (1, FRAMES // 2, FRAMES + 1):
            _, faces, _ = geometry(scene)
            if faces != scene["evaluated_faces"]:
                raise ValueError(f"Topology changed at {f}")
    if not np.isfinite(values).all() or not np.allclose(values[0], values[-1], atol=2e-6):
        raise ValueError(f"Loop discontinuity in {path}")
    if any(np.allclose(before, after) for before, after in itertools.pairwise(values)):
        raise ValueError(f"Static frame in {path}")
    print(
        "CHECKED", number, scene["evaluated_faces"], len(values[0]), np.max(np.abs(values[0] - values[-1])), flush=True
    )
    scene.frame_set(1)
    poster = root / "stills" / f"{number}.png"
    if poster.exists():
        raise FileExistsError(poster)
    draw(scene, poster)


if __name__ == "__main__":
    folder, *ids = sys.argv[sys.argv.index("--") + 1 :]
    for i in map(int, ids):
        if i not in HEARTHS:
            raise ValueError(i)
        check(Path(folder).resolve(), i)
