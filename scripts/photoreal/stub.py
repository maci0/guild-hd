"""Write a one-sample scene, so a fresh worker proves the Sortie blender profile before the real scene exists."""

import sys

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 1
scene.render.resolution_x = scene.render.resolution_y = 64
bpy.ops.mesh.primitive_cube_add()
bpy.ops.object.light_add(type="POINT", location=(3, -3, 3))
bpy.ops.object.camera_add(location=(0, -6, 0), rotation=(1.5708, 0, 0))
scene.camera = bpy.context.object
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1], compress=True)
