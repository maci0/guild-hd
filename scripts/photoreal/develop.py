"""Denoise a stitched picture with its albedo and normal guides, add the lens and film, write a 16-bit PNG.

    blender -b --factory-startup --python-exit-code 1 -P develop.py -- DIR OUT.png
DIR holds color.exr, albedo.exr and normal.exr.
"""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from look import VIEW

directory, target = (Path(p).resolve() for p in sys.argv[sys.argv.index("--") + 1 :])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(camera)
scene.camera = camera
tree = bpy.data.node_groups.new("Develop", "CompositorNodeTree")
scene.compositing_node_group = tree
denoise = tree.nodes.new("CompositorNodeDenoise")
for name, socket in (("color", "Image"), ("albedo", "Albedo"), ("normal", "Normal")):
    node = tree.nodes.new("CompositorNodeImage")
    node.image = bpy.data.images.load(str(directory / f"{name}.exr"))
    node.image.colorspace_settings.name = "Linear Rec.709" if name == "color" else "Non-Color"
    tree.links.new(node.outputs["Image"], denoise.inputs[socket])
    scene.render.resolution_x, scene.render.resolution_y = node.image.size
width, height = scene.render.resolution_x, scene.render.resolution_y

# A coated lens wide open to the window: faint bloom around the brightest areas.
glare = tree.nodes.new("CompositorNodeGlare")
glare.inputs["Type"].default_value = "Bloom"
glare.inputs["Quality"].default_value = "High"
glare.inputs["Threshold"].default_value = 1.5
glare.inputs["Strength"].default_value = 0.12
glare.inputs["Size"].default_value = 0.6
tree.links.new(denoise.outputs["Image"], glare.inputs["Image"])

# Vignette (cos^4 of the 33.5 mm lens, half corrected) and grain, one multiplier in scene light.
y, x = np.mgrid[0:height, 0:width].astype(np.float32)
radius = ((x / width - 0.5) ** 2 + ((y / height - 0.5) * height / width) ** 2) * (36.0 / 33.5) ** 2
grain = np.random.default_rng(1400).normal(0, 0.022, (height, width)).astype(np.float32)
# Average neighbours: film grain is larger than a pixel at this size.
grain = (grain + np.roll(grain, 1, 0) + np.roll(grain, 1, 1) + np.roll(grain, (1, 1), (0, 1))) / 2
film = np.ones((height, width, 4), np.float32)
film[..., :3] = ((1 + radius) ** -1.0 * (1 + grain))[..., None]
sheet = bpy.data.images.new("Film", width, height, float_buffer=True, is_data=True)
sheet.pixels.foreach_set(film.ravel())
layer = tree.nodes.new("CompositorNodeImage")
layer.image = sheet
mix = tree.nodes.new("ShaderNodeMix")
mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
mix.inputs["Factor"].default_value = 1.0
colours = [socket for socket in mix.inputs if socket.type == "RGBA"]
tree.links.new(glare.outputs["Image"], colours[0])
tree.links.new(layer.outputs["Image"], colours[1])
tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
output = tree.nodes.new("NodeGroupOutput")
tree.links.new(next(socket for socket in mix.outputs if socket.type == "RGBA"), output.inputs[0])
for key, value in VIEW.items():
    setattr(scene.view_settings, key, value)
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "16"
# This host's GPU leaves dashes and stripes in the denoised picture.
scene.render.compositor_device = scene.render.compositor_denoise_device = "CPU"
scene.render.filepath = str(target)
bpy.ops.render.render(write_still=True)
