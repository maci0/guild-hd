"""Turn a still into one frame per tile, so numbered frame ranges split a picture between workers.

Each frame is a longer lens, shifted, from the same place. The f-number grows with the focal length, which
keeps the aperture's diameter, so perspective and focus blur match the whole picture. Frames count from 1; `order` scatters them, which mixes cheap and
expensive areas in every contiguous range. Cycles filters inside each pixel, so tiles need no overlap.
"""

import math


def order(count: int) -> list[int]:
    """Frame index -> tile index, a golden-ratio stride through the grid."""
    stride = max(1, round(count * 0.618))
    while math.gcd(stride, count) != 1:
        stride += 1
    return [i * stride % count for i in range(count)]


def boxes(width: int, height: int, columns: int, rows: int) -> list[tuple[int, int, int, int]]:
    """Tile rectangles (x0, y0, x1, y1), y down, row by row and all of one size."""
    if width % columns or height % rows:
        raise ValueError(f"{width}x{height} does not divide into {columns}x{rows} tiles")
    w, h = width // columns, height // rows
    return [(x * w, y * h, (x + 1) * w, (y + 1) * h) for y in range(rows) for x in range(columns)]


def crop(shift: tuple[float, float], centre: tuple[float, float], scale: float) -> tuple[float, float]:
    """Camera shift for a sensor cropped to `scale` around `centre`, an offset in frame widths, up positive."""
    return (shift[0] + centre[0]) / scale, (shift[1] + centre[1]) / scale


def prepare(job: dict, out: str) -> None:
    """Animate the scene camera over the job's tiles and route the passes to numbered EXR files in `out`."""
    import bpy

    scene = bpy.context.scene
    animated = [item.name for item in bpy.data.objects if item.animation_data and item.animation_data.action]
    if animated:
        raise SystemExit(f"tiles: a part left object animation behind: {animated[:10]}")
    width, height = job["width"], job["height"]
    grid = boxes(width, height, job["columns"], job["rows"])
    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = grid[0][2], grid[0][3], 100
    render.use_persistent_data = True
    render.use_motion_blur = render.use_border = False
    camera = scene.camera.data
    shift = camera.shift_x, camera.shift_y
    # A region is a detail of the hero frame: fractions x0, y0, x1, y1 of its width and height, y down.
    # Its width and centre count; the output keeps the job's aspect, which is the hero frame's.
    x0, y0, x1, y1 = job.get("region", (0, 0, 1, 1))
    shift = crop(shift, ((x0 + x1) / 2 - 0.5, (0.5 - (y0 + y1) / 2) * height / width), x1 - x0)
    scale = 1 / job["columns"]
    # Cropping the sensor instead would be simpler, but Blender silently clamps its width at 1 mm.
    camera.lens /= scale * (x1 - x0)
    camera.dof.aperture_fstop /= scale * (x1 - x0)
    for frame, tile in enumerate(order(len(grid)), start=1):
        left, top, right, bottom = grid[tile]
        centre = ((left + right) / 2 / width - 0.5, (height / 2 - (top + bottom) / 2) / width)
        camera.shift_x, camera.shift_y = crop(shift, centre, scale)
        camera.keyframe_insert("shift_x", frame=frame)
        camera.keyframe_insert("shift_y", frame=frame)
    for layer in camera.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for key in curve.keyframe_points:
                        key.interpolation = "CONSTANT"
    scene.cycles.use_animated_seed = True
    scene.frame_start, scene.frame_end = 1, len(grid)
    passes(scene, out)


def passes(scene, out: str) -> None:
    """Write noisy linear colour and the denoiser's guides. Assembly denoises the whole picture at once."""
    import bpy

    layer = scene.view_layers[0]
    scene.cycles.use_denoising = False
    layer.cycles.denoising_store_passes = True
    tree = bpy.data.node_groups.new("Farm", "CompositorNodeTree")
    scene.compositing_node_group = tree
    source = tree.nodes.new("CompositorNodeRLayers")
    output = tree.nodes.new("CompositorNodeOutputFile")
    output.directory, output.file_name = out, "tile-######"
    output.format.media_type = "MULTI_LAYER_IMAGE"
    output.format.file_format = "OPEN_EXR_MULTILAYER"
    output.format.color_depth, output.format.exr_codec = "16", "ZIP"
    for name, socket, kind in (
        ("color", "Image", "RGBA"),
        ("albedo", "Denoising Albedo", "RGBA"),
        ("normal", "Denoising Normal", "VECTOR"),
    ):
        output.file_output_items.new(kind, name)
        tree.links.new(source.outputs[socket], output.inputs[name])
    scene.render.use_compositing = True
