"""Make standalone animated companions from the seven lit, packed inventory scenes."""

import sys
from math import cos, sin, tau
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_inventory import geometry, headroom, position
from fire_motion import FPS, FRAMES, HEARTHS, heat, phase, spark, waves

KEYS = range(1, FRAMES + 2)


def key(target, prop, frame, value):
    setattr(target, prop, value)
    target.keyframe_insert(data_path=prop, frame=frame)


def flame(ob, index):
    basis = ob.shape_key_add(name="Rest")
    vertices = np.array([tuple(p.co) for p in basis.data])
    for freq, quadrant, points in waves(vertices, index):
        shape = ob.shape_key_add(name=f"Updraught {freq} {'sin' if quadrant else 'cos'}", from_mix=False)
        shape.slider_min = -1
        shape.data.foreach_set("co", np.asarray(points, dtype=np.float32).ravel())
        for frame in KEYS:
            t = freq * phase(frame)
            key(shape, "value", frame, sin(t) if quadrant else cos(t))


def tongue_shader(number):
    tree = bpy.data.materials["Flame"].node_tree
    nodes = tree.nodes
    ramp = nodes["Color Ramp"].color_ramp
    ramp.elements[0].color = (1, 0.85, 0.34, 1)
    ramp.elements[1].color = (1, 0.48, 0.046, 0.94)
    ramp.elements[2].color = (1, 0.102, 0.006, 0.51)
    ramp.elements[3].position = 1.19
    ramp.elements[3].color = (0.94, 0.033, 0.001, 0.0)
    # A closed path in noise space keeps the wisps changing even when a tip turns.
    noise = nodes["Noise Texture"]
    noise.noise_dimensions = "4D"
    offset = nodes.new("ShaderNodeVectorMath")
    offset.operation = "ADD"
    offset.location = (-1080, -260)
    tree.links.new(nodes["Texture Coordinate"].outputs["Generated"], offset.inputs[0])
    tree.links.new(offset.outputs[0], noise.inputs["Vector"])
    for f in KEYS:
        t = phase(f)
        key(offset.inputs[1], "default_value", f, (0.025 * sin(t), 0.09 * cos(3 * t), 0))
        key(noise.inputs["W"], "default_value", f, 0.33 * sin(3 * t))
        key(nodes["Emission"].inputs[1], "default_value", f, 1.92 * heat(f, number) ** 0.6)


def coals(name, number):
    # Object random offsets the pulse so neighbouring charcoal fragments brighten in succession.
    tree = bpy.data.materials[name].node_tree
    emission = tree.nodes["Principled BSDF"].inputs["Emission Strength"]
    base = emission.default_value
    rnd = tree.nodes.new("ShaderNodeObjectInfo")
    rnd.location = (-1060, -600)

    def mathnode(op, x, source):
        node = tree.nodes.new("ShaderNodeMath")
        node.operation = op
        node.location = (x, -650)
        tree.links.new(source, node.inputs[0])
        return node

    shift = mathnode("MULTIPLY_ADD", -810, rnd.outputs["Random"])
    shift.inputs[1].default_value = tau
    wave = mathnode("SINE", -570, shift.outputs[0])
    power = mathnode("MULTIPLY_ADD", -330, wave.outputs[0])
    power.inputs[1].default_value = base * 0.52
    tree.links.new(power.outputs[0], emission)
    for f in KEYS:
        key(shift.inputs[2], "default_value", f, tau * (f - 1) / FRAMES * (2 if name == "Glow" else 1))
        key(power.inputs[2], "default_value", f, base * heat(f, number))


def detail(scene):
    """Layer fine chips over the large hand-set stone silhouettes and score the billets."""
    stones = [ob for ob in scene.objects if ob.name.startswith("Weathered stone")]
    if stones:
        chips = bpy.data.textures.new("Fractured edges", type="CLOUDS")
        chips.noise_scale = 0.039
        chips.noise_depth = 2
        chips.noise_basis = "VORONOI_F2_F1"
        for stone in stones:
            for face in stone.data.polygons:
                face.use_smooth = True
            rounding = stone.modifiers.new("Weathering", "SUBSURF")
            rounding.levels = rounding.render_levels = 2
            bevel = stone.modifiers.new("Mineral chips", "DISPLACE")
            bevel.texture = chips
            bevel.texture_coords = "LOCAL"
            bevel.strength = 0.012
            bevel.mid_level = 0.32
        for name in ("Basalt", "Granite"):
            nodes = bpy.data.materials[name].node_tree.nodes
            nodes["Bump"].inputs["Strength"].default_value = 0.42
            nodes["Bump"].inputs["Distance"].default_value = 0.009
    if not any(ob.name.startswith("Split billet") for ob in scene.objects):
        return
    tree = bpy.data.materials["Bark"].node_tree
    nodes = tree.nodes
    noise = nodes["Noise Texture"]
    noise.inputs["Distortion"].default_value = 0.24
    fine = nodes.new("ShaderNodeTexNoise")
    fine.location = (-780, -320)
    tree.links.new(noise.inputs["Vector"].links[0].from_socket, fine.inputs["Vector"])
    fine.inputs["Scale"].default_value = 182
    fine.inputs["Detail"].default_value = 4
    fine.inputs["Distortion"].default_value = 0.32
    ridge = nodes.new("ShaderNodeValToRGB")
    ridge.location = (-480, -400)
    tree.links.new(fine.outputs[0], ridge.inputs[0])
    stops = ridge.color_ramp.elements
    stops[0].position = 0.33
    stops[0].color = (0.012, 0.009, 0.007, 1)
    stops[1].position = 0.61
    stops[1].color = (1, 0.82, 0.67, 1)
    mix = nodes.new("ShaderNodeMixRGB")
    mix.location = (-120, 390)
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 0.83
    tree.links.new(nodes["Color Ramp"].outputs[0], mix.inputs[1])
    tree.links.new(ridge.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], nodes["Principled BSDF"].inputs["Base Color"])
    bump = nodes["Bump"]
    bump.inputs["Strength"].default_value = 0.62
    bump.inputs["Distance"].default_value = 0.004
    tree.links.new(ridge.outputs[0], bump.inputs["Height"])


def animate(scene, number):
    scene.frame_start = 1
    scene.frame_end = FRAMES
    scene.render.fps = FPS
    scene.render.fps_base = 1
    scene.render.filepath = f"//frames/{number}/####"
    scene["motion"] = "Firelight"
    flames = sorted((o for o in scene.objects if o.name.startswith("Flame")), key=lambda o: o.name)
    sparks = [
        o
        for o in scene.objects
        if o.name.startswith("Turning") and o.active_material and o.active_material.name == "Glow" and o.scale.x < 0.005
    ]
    if len(flames) != (0 if number == 119 else 18) or len(sparks) != (28 if number in (4, 620) else 0):
        raise ValueError(f"Unexpected fire geometry for {number}")
    for j, ob in enumerate(flames):
        flame(ob, j)
    if flames:
        tongue_shader(number)
    for j, ob in enumerate(sparks):
        origin = ob.location.copy()
        size = ob.scale.copy()
        for frame in KEYS:
            delta, bright = spark(frame, j)
            key(ob, "location", frame, origin + Vector(delta))
            key(ob, "scale", frame, size * bright)
    for name in ["Ember", "Glow"]:
        coals(name, number)
    light = scene.objects["Firelight"]
    power = light.data.energy
    origin = light.location.copy()
    for frame in KEYS:
        t = phase(frame)
        key(light.data, "energy", frame, power * 1.3 * heat(frame, number))
        key(light, "location", frame, origin + Vector((0.044 * sin(2 * t), 0.041 * cos(3 * t), 0.018 * sin(4 * t))))
    scene.frame_set(1)
    rotation = scene.camera.rotation_euler.to_matrix()
    _, faces, _ = geometry(scene)
    if faces != scene["evaluated_faces"]:
        raise ValueError("Topology changed")
    detail(scene)
    bpy.context.view_layer.update()
    points, faces, ratio = geometry(scene)
    scene["evaluated_faces"] = faces
    scene["principal_radius_ratio"] = ratio
    # Keep one fixed, square-pixel gate throughout. Include every moving mesh at every frame.
    extent = [points]
    for frame in range(2, FRAMES + 1):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        for ob in flames + sparks:
            ev = ob.evaluated_get(graph)
            extent.append(np.array([ev.matrix_world @ Vector(p) for p in ev.bound_box]))
    cloud = np.concatenate(extent)
    span = np.ptp(cloud @ np.asarray(rotation), axis=0)[:2]
    size = span / max(span) * 0.90
    position(scene, cloud, rotation, (8192, 8192), 0.5 - size / 2, 0.5 + size / 2)
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.frame_set(1)
    print("ANIMATED", number, len(flames), len(sparks), faces, flush=True)


def run(dest, number, edge):
    headroom(dest.parent)
    dest.mkdir(parents=True, exist_ok=True)
    source = Path("hd/ultra/gfx/GILDE_ADD_ON_ENGLISH") / f"{slot(number)}/{slot(number)}_{number % 64}.blend"
    saved = dest / f"{number}.blend"
    if saved.exists():
        raise FileExistsError(saved)
    bpy.ops.wm.open_mainfile(filepath=str(source.resolve()), load_ui=False)
    scene = bpy.context.scene
    if scene["inventory_spec"].split("\t")[2] != str(number):
        raise ValueError(source)
    animate(scene, number)
    headroom(dest)
    bpy.ops.wm.save_as_mainfile(filepath=str(saved), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(saved), load_ui=False)
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = edge
    scene.render.filepath = str(dest / "frames" / str(number) / "####")
    scene.render.use_persistent_data = True

    def guard(*args):
        headroom(dest)

    bpy.app.handlers.render_pre.append(guard)
    try:
        bpy.ops.render.render(animation=True)
    finally:
        bpy.app.handlers.render_pre.remove(guard)


def slot(number):
    # Inventory object banks follow collection_manifest.specification.
    return "OBJ" if number < 64 else f"OBJ+{number // 64 * 64}"


if __name__ == "__main__":
    folder, size, *ids = sys.argv[sys.argv.index("--") + 1 :]
    for item in map(int, ids):
        if item not in HEARTHS:
            raise ValueError(item)
        run(Path(folder).resolve(), item, int(size))
