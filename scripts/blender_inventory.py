"""Build free-standing inventory scenes, their fitted masters and two independent views.
Run in Blender from the repository root with -- INPUT OUTPUT MANIFEST LONG_EDGE.
"""

import math
import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_collection import prop
from blender_sprites import stage
from collection_manifest import specification


def geometry(scene):
    graph = bpy.context.evaluated_depsgraph_get()
    points = []
    faces = 0
    for ob in scene.objects:
        if ob.type not in {"MESH", "CURVE", "FONT"} or ob.hide_render:
            continue
        ev = ob.evaluated_get(graph)
        mesh = ev.to_mesh()
        xyz = np.empty(3 * len(mesh.vertices), np.float32)
        mesh.vertices.foreach_get("co", xyz)
        matrix = np.array(ev.matrix_world)
        points.append(xyz.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        faces += len(mesh.polygons)
        ev.to_mesh_clear()
    cloud = np.concatenate(points)
    if not np.isfinite(cloud).all() or not faces:
        raise ValueError("Empty or non-finite geometry")
    radii = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(cloud.T)), 0))
    if radii[0] < radii[-1] * 0.004:
        raise ValueError("Planar geometry")
    return cloud, faces, float(radii[0] / radii[-1])


def bounds(path):
    # Use the decoded cell, not a previously fitted frame, for placement.
    im = bpy.data.images.load(str(Path("original") / path))
    w, h = im.size
    data = np.empty(4 * w * h, np.float32)
    im.pixels.foreach_get(data)
    bpy.data.images.remove(im)
    y, x = np.where(data.reshape(h, w, 4)[:, :, 3] > 0.01)
    return w, h, np.array((x.min() / w, y.min() / h)), np.array(((x.max() + 1) / w, (y.max() + 1) / h))


def position(scene, points, rotation, size, low, high):
    """Set an orthographic gate to fit the cell without distorting the actual mesh."""
    camera = scene.camera
    camera.rotation_euler = rotation.to_euler()
    cloud = points @ np.asarray(rotation)
    centre = (cloud.min(0) + cloud.max(0)) * 0.5
    span = np.ptp(cloud, axis=0)
    gate = span[:2] / (high - low)
    centre[:2] += (0.5 - (low + high) / 2) * gate
    centre[2] += max(6, span[2] + 1)
    camera.location = rotation @ Vector(centre)
    camera.data.ortho_scale = max(gate)
    camera.data.sensor_fit = "AUTO"
    render = scene.render
    render.resolution_x, render.resolution_y = size
    pitch = gate / size
    render.pixel_aspect_x, render.pixel_aspect_y = pitch / min(pitch)


def headroom(output):
    # Check both Blender's local working filesystem and the frame destination.
    # Leave extra room for the current frame, compression, metadata and caches.
    for directory in {Path.cwd(), Path.home(), output}:
        if not directory.is_dir():
            continue
        free = shutil.disk_usage(directory).free
        if free < 80 * 2**30:
            print("WAIT disk", directory, free, flush=True)
            while shutil.disk_usage(directory).free < 83 * 2**30:
                time.sleep(10)
        print("SPACE", directory, shutil.disk_usage(directory).free, flush=True)


def draw(scene, dest):
    headroom(dest.parent)
    dest.parent.mkdir(exist_ok=True, parents=True)
    scene.render.filepath = str(dest)
    bpy.ops.render.render(write_still=True)
    if max(scene.render.resolution_x, scene.render.resolution_y) <= 224:
        # A lost graphics context can still return FINISHED and write a blank PNG.
        # Stop before saving a scene or rendering its master with that context.
        image = bpy.data.images.load(str(dest), check_existing=False)
        try:
            pixels = np.empty(len(image.pixels), np.float32)
            image.pixels.foreach_get(pixels)
            if np.count_nonzero(pixels[3::4] > 0.5) <= 5:
                raise RuntimeError(f"Empty inventory check view at {dest}")
        finally:
            bpy.data.images.remove(image)


def build(ref, root, spec, edge):
    path, kind, args = specification(spec)
    frame = root / path
    saved = frame.with_suffix(".blend")
    if frame.exists() or saved.exists():
        raise FileExistsError(path)
    headroom(root)
    scene = stage(edge)
    scene.eevee.taa_render_samples = 2
    scene.world.color = (0.59, 0.59, 0.61)
    scene.render.image_settings.compression = 20
    for light in bpy.data.lights:
        light.color = [0.6 + 0.4 * k for k in light.color]
    if kind in {"prop", "mesh"}:
        prop(scene, *args)
        axis = "Z"
    elif kind == "solid":
        from blender_solid import make

        make(int(args[0]), args[1], ref / path)
        axis = "Y"
    else:
        raise ValueError(spec)
    bpy.context.view_layer.update()
    cam = scene.camera
    rotation = cam.rotation_euler.to_matrix()
    cam.animation_data_clear()
    cam.data.animation_data_clear()
    if kind == "mesh" and path.stem in {"OBJ+128_53", "OBJ+512_14"}:
        from blender_solid import support

        support(scene, path, geometry(scene)[0])
        bpy.context.view_layer.update()
    cloud, count, ratio = geometry(scene)
    scene["inventory_source"] = str(path)
    scene["inventory_spec"] = spec
    scene["evaluated_faces"] = count
    scene["principal_radius_ratio"] = ratio
    # Separate views use an isotropic camera, independent of the sprite crop.
    for name, angle in [("side", 90), ("back", 180)]:
        view = Matrix.Rotation(math.radians(angle), 3, axis) @ rotation
        extent = np.ptp(cloud @ np.asarray(view), axis=0)[:2]
        fraction = 0.92 * extent / max(extent)
        position(scene, cloud, view, (224, 224), 0.5 - fraction / 2, 0.5 + fraction / 2)
        draw(scene, root / name / path)
    w, h, low, high = bounds(path)
    size = (round(edge * w / max(w, h)), round(edge * h / max(w, h)))
    position(scene, cloud, rotation, size, low, high)
    scene.render.filepath = "//frames/" + path.name
    frame.parent.mkdir(parents=True, exist_ok=True)
    headroom(root)
    bpy.ops.wm.save_as_mainfile(filepath=str(saved), compress=True)
    draw(scene, frame)
    print("READY", path, count, ratio, flush=True)


if __name__ == "__main__":
    src, out, manifest, res = sys.argv[sys.argv.index("--") + 1 :]
    folder = Path(out).resolve()
    headroom(folder.parent)
    failures = []
    folder.mkdir(parents=True, exist_ok=True)
    for row in Path(manifest).read_text().splitlines():
        try:
            build(Path(src).resolve(), folder, row, int(res))
        except (ValueError, RuntimeError, OSError, KeyError, ArithmeticError):
            import traceback

            traceback.print_exc()
            print("REJECT", row, flush=True)
            failures.append(row)
            headroom(folder)
    if failures:
        raise RuntimeError(f"{len(failures)} rejected inventory scenes")
