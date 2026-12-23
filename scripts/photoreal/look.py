"""Camera, daylight and exposure. Parts supply geometry and their own emitters (fire, candle)."""

import math

import bpy
from layout import CAMERA
from mathutils import Vector

# Direction the sunlight travels: through the window opening onto the bench.
SUN = Vector((1.35, -1.02, -0.74)).normalized()
VIEW = {"view_transform": "AgX", "look": "AgX - Medium High Contrast", "exposure": 1.15}
# Sun in W/m2, sky as a factor on the physical sky, fill in W: a second, shaded window behind the camera.
# Haze is hearth smoke, the scattering per metre of the room's air.
LIGHT = {"sun": 14.0, "sky": 0.6, "fill": 16.0, "haze": 0.012}


def camera(settings: dict) -> bpy.types.Object:
    """`settings` overrides CAMERA. A new target drops the hero's lens shift."""
    values: dict = {**CAMERA, **({"shift": 0.0} if "target" in settings else {}), **settings}
    data = bpy.data.cameras.new("Camera")
    item = bpy.data.objects.new("Camera", data)
    bpy.context.scene.collection.objects.link(item)
    location, target = Vector(values["location"]), Vector(values["target"])
    item.location = location
    item.rotation_euler = (target - location).to_track_quat("-Z", "Y").to_euler()
    data.lens, data.sensor_width, data.sensor_fit = values["lens"], 36.0, "HORIZONTAL"
    data.shift_y = values["shift"]
    data.clip_start, data.clip_end = 0.01, 2000
    data.dof.use_dof = values["fstop"] > 0
    if data.dof.use_dof:
        data.dof.aperture_fstop = values["fstop"]
        data.dof.aperture_blades = 9
        focus = target if "focus" not in settings and "target" in settings else Vector(values["focus"])
        # Cycles focuses on a plane, so measure along the view axis.
        data.dof.focus_distance = (focus - location).dot((target - location).normalized())
    bpy.context.scene.camera = item
    return item


def daylight(settings: dict) -> None:
    """`settings` overrides LIGHT."""
    values = {**LIGHT, **settings}
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Winter sky")
    scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    background = next(n for n in tree.nodes if n.type == "BACKGROUND")
    sky = tree.nodes.new("ShaderNodeTexSky")
    kinds = [item.identifier for item in sky.bl_rna.properties["sky_type"].enum_items]
    sky.sky_type = "MULTIPLE_SCATTERING" if "MULTIPLE_SCATTERING" in kinds else kinds[0]
    sky.sun_disc = False
    sky.sun_elevation = math.asin(-SUN.z)
    sky.sun_rotation = math.atan2(-SUN.x, -SUN.y)
    tree.links.new(sky.outputs["Color"], background.inputs["Color"])
    background.inputs["Strength"].default_value = values["sky"]
    light = bpy.data.lights.new("Sun", "SUN")
    light.energy, light.angle, light.color = values["sun"], math.radians(0.53), (1.0, 0.86, 0.70)
    sun = bpy.data.objects.new("Sun", light)
    sun.rotation_euler = SUN.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun)
    portal = bpy.data.lights.new("Window portal", "AREA")
    portal.shape, portal.size, portal.size_y = "RECTANGLE", 1.25, 1.40
    portal.cycles.is_portal = True
    item = bpy.data.objects.new("Window portal", portal)
    # Local X spans the height (z) and local Y the width (y); the light faces into the room, +X.
    item.location, item.rotation_euler = (-1.62, 1.10, 1.575), (0, math.radians(-90), 0)
    scene.collection.objects.link(item)
    # Hidden from the camera only: metal and glass in the scene should reflect a second window.
    soft = bpy.data.lights.new("Second window", "AREA")
    soft.shape, soft.size, soft.size_y = "RECTANGLE", 0.9, 1.2
    soft.energy, soft.color = values["fill"], (0.78, 0.89, 1.0)
    item = bpy.data.objects.new("Second window", soft)
    item.location = (0.95, -2.3, 1.65)
    item.rotation_euler = (Vector((0.0, 0.2, 0.7)) - item.location).to_track_quat("-Z", "Y").to_euler()
    item.visible_camera = False
    scene.collection.objects.link(item)

    if values["haze"] > 0:
        haze(values["haze"])


def haze(density: float) -> None:
    corners = [(x, y, z) for x in (-1.345, 1.74) for y in (-2.39, 2.99) for z in (0.01, 2.44)]
    mesh = bpy.data.meshes.new("Haze")
    mesh.from_pydata(corners, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    material = bpy.data.materials.new("Haze")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    scatter = tree.nodes.new("ShaderNodeVolumeScatter")
    scatter.inputs["Density"].default_value = density
    scatter.inputs["Anisotropy"].default_value = 0.45
    scatter.inputs["Color"].default_value = (0.96, 0.95, 0.93, 1)
    tree.links.new(scatter.outputs["Volume"], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
    mesh.materials.append(material)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("Haze", mesh))


def render_settings() -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    cycles = scene.cycles
    cycles.device = "CPU"
    cycles.use_adaptive_sampling, cycles.adaptive_threshold = True, 0.01
    cycles.use_light_tree = True
    cycles.max_bounces, cycles.diffuse_bounces, cycles.glossy_bounces = 16, 8, 8
    cycles.transmission_bounces, cycles.transparent_max_bounces, cycles.volume_bounces = 16, 24, 1
    cycles.caustics_reflective = cycles.caustics_refractive = True
    cycles.blur_glossy, cycles.sample_clamp_indirect = 0.5, 8.0
    for key, value in VIEW.items():
        setattr(scene.view_settings, key, value)
