"""Trace the sun through the vessels of parts/glass.py onto the bench and store the light as sun.exr.

    blender -b --factory-startup -P data/glass/caustics.py

A pixel holds the irradiance on the bench divided by that of the open sun. Wood, wax and parchment that the sun
meets before any glass are left out, since Cycles shadows them itself.
"""

import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.dont_write_bytecode = True

from look import SUN
from parts import glass

SPACING = 0.00052  # metres between rays on the bench
PIXEL = 0.00125
VESSELS = {
    "Flask": (glass.FOREST, glass.OIL),
    "Beaker": (glass.BLUISH, glass.WINE),
    "Phial": (glass.SMALL, None),
    "Hourglass lower bulb": (glass.PALE, None),
    "Hourglass upper bulb": (glass.PALE, None),
}
LIQUIDS = {"Flask oil": glass.OIL, "Beaker wine": glass.WINE}
OPAQUE, SKIN, TOP = 0, 1, 2


def read(values, key, shape, kind=np.float32):
    out = np.empty(math.prod(shape), kind)
    values.foreach_get(key, out)
    return out.reshape(shape)


def gather(collection):
    """Triangles of the whole group, with the medium on both sides of each."""
    points, normals, wet, faces, owner, media, base = [], [], [], [], [], [], 0
    for item in collection.objects:
        if "seeds" in item.name or "falling" in item.name:
            continue
        mesh = item.data
        mesh.calc_loop_triangles()
        count = len(mesh.vertices)
        points.append(read(mesh.vertices, "co", (count, 3)))
        normals.append(read(mesh.vertex_normals, "vector", (count, 3)))
        kind, tint, liquid, index = OPAQUE, (1, 1, 1), (1, 1, 1), 1.0
        if item.name in VESSELS:
            kind, (tint, filling) = SKIN, VESSELS[item.name]
            liquid, index = filling or (liquid, index)
        elif item.name in LIQUIDS:
            kind, (liquid, index) = TOP, LIQUIDS[item.name]
        wet.append(
            read(mesh.attributes["wet"].data, "value", (count,)) if kind == SKIN else np.zeros(count, np.float32)
        )
        triangles = read(mesh.loop_triangles, "vertices", (len(mesh.loop_triangles), 3), np.int32)
        faces.append(triangles + base)
        owner.append(np.full(len(triangles), len(media)))
        media.append((kind, *(-100 * np.log(tint)), *(-100 * np.log(liquid)), index))
        base += count
    return (
        *(np.concatenate(a).astype(float) for a in (points, normals, wet)),
        np.concatenate(faces),
        np.concatenate(owner),
        np.array(media),
    )


def trace(starts, direction, group, rng):
    """Follow rays until they leave the group. Returns landing points on the bench, RGB weights, and which rays
    met glass before anything opaque."""
    points, normals, wet, faces, owner, media = group
    tree = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
    origin, heading = starts.copy(), direction.copy()
    weight, touched, alive = np.ones((len(starts), 3)), np.zeros(len(starts), bool), np.arange(len(starts))
    for _ in range(26):
        hits = [tree.ray_cast(o, d, 3.0) for o, d in zip(origin[alive].tolist(), heading[alive].tolist(), strict=True)]
        hit = np.array([h[2] is not None for h in hits])
        alive, hits = alive[hit], [h for h in hits if h[2] is not None]
        if not len(alive):
            break
        face, length = np.array([h[2] for h in hits]), np.array([h[3] for h in hits])
        place, d = origin[alive] + heading[alive] * length[:, None], heading[alive]
        medium = media[owner[face]]
        a, b, c = (points[faces[face, k]] for k in range(3))
        flat = np.cross(b - a, c - a)
        area = np.einsum("ij,ij->i", flat, flat)
        v = np.einsum("ij,ij->i", np.cross(c - a, place - a) * -1, flat) / area
        w = np.einsum("ij,ij->i", np.cross(b - a, place - a), flat) / area
        share = np.stack([1 - v - w, v, w], axis=1)
        n = np.einsum("ik,ikj->ij", share, normals[faces[face]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        soaked = np.einsum("ik,ik->i", share, wet[faces[face]]) > 0
        front = np.einsum("ij,ij->i", flat, d) < 0
        skin, top = medium[:, 0] == SKIN, medium[:, 0] == TOP
        # Absorption along the segment just crossed.
        in_glass = skin & ~front
        in_liquid = (skin & front & soaked) | (top & ~front)
        loss = medium[:, 1:4] * in_glass[:, None] + medium[:, 4:7] * in_liquid[:, None]
        weight[alive] *= np.exp(-loss * length[:, None])
        # Refract or reflect by chance, in proportion to Fresnel's law.
        beyond = np.where(skin, np.where(soaked, glass.GLASS / medium[:, 7], glass.GLASS), medium[:, 7])
        eta = np.where(front, 1 / beyond, beyond)
        n = np.where(front[:, None], n, -n)
        cos_in = np.clip(-np.einsum("ij,ij->i", n, d), 1e-4, 1)
        sin2 = eta**2 * (1 - cos_in**2)
        cos_out = np.sqrt(np.clip(1 - sin2, 0, 1))
        rs = (eta * cos_in - cos_out) / (eta * cos_in + cos_out)
        rp = (cos_in - eta * cos_out) / (cos_in + eta * cos_out)
        reflect = rng.random(len(alive)) < np.where(sin2 >= 1, 1.0, (rs**2 + rp**2) / 2)
        bent = eta[:, None] * d + (eta * cos_in - cos_out)[:, None] * n
        d = np.where(reflect[:, None], d + 2 * cos_in[:, None] * n, bent)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        origin[alive], heading[alive] = place + d * 5e-6, d
        clear = skin | top
        touched[alive[clear]] = True
        weight[alive[~clear]] = 0
        alive = alive[clear & (weight[alive].max(axis=1) > 0.003)]
    else:
        weight[alive] = 0
    down = heading[:, 2] < -1e-3
    weight[~down] = 0
    fall = np.where(down, (glass.BENCH - origin[:, 2]) / np.where(down, heading[:, 2], -1), 0)
    return origin + heading * fall[:, None], weight, touched


def deposit(points, weights, size, shape):
    x0, y0, *_ = glass.SUNLIT
    cells = np.floor((points[:, :2] - (x0, y0)) / size).astype(int)
    inside = (cells >= 0).all(axis=1) & (cells < (shape[1], shape[0])).all(axis=1)
    flat = cells[inside, 1] * shape[1] + cells[inside, 0]
    return np.stack(
        [np.bincount(flat, weights[inside, k], shape[0] * shape[1]).reshape(shape) for k in range(3)], axis=2
    )


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    collection = bpy.data.collections.new("glass")
    bpy.context.scene.collection.children.link(collection)
    glass.CAUSTICS = False
    glass.build(collection)
    group = gather(collection)
    rng = np.random.default_rng(3)
    x0, y0, x1, y1 = glass.SUNLIT
    # Only light that crosses the group's bounds can change.
    points, sun = group[0], np.array(SUN)
    shade = points + sun * ((glass.BENCH - points[:, 2]) / sun[2])[:, None]
    low, high = shade[:, :2].min(axis=0) - 0.004, shade[:, :2].max(axis=0) + 0.004
    grid = np.stack(np.meshgrid(*(np.arange(a, b, SPACING) for a, b in zip(low, high, strict=True))), axis=-1).reshape(
        -1, 2
    )
    grid += rng.random(grid.shape) * SPACING
    landing = np.column_stack([grid, np.full(len(grid), glass.BENCH)])
    across = np.cross(sun, (0, 0, 1))
    across /= np.linalg.norm(across)
    disc, turn = math.radians(0.265) * np.sqrt(rng.random(len(grid))), 2 * math.pi * rng.random(len(grid))
    direction = sun + across * (disc * np.cos(turn))[:, None] + np.cross(across, sun) * (disc * np.sin(turn))[:, None]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    end, weight, touched = trace(landing - direction * 0.95, direction, group, rng)
    shape = (round((y1 - y0) / PIXEL), round((x1 - x0) / PIXEL))
    share = (SPACING / PIXEL) ** 2
    change = deposit(end[touched], weight[touched], PIXEL, shape) - deposit(
        landing[touched], np.ones((touched.sum(), 3)), PIXEL, shape
    )
    light = 1 + change * share
    kernel = np.array([1, 3, 4, 3, 1]) / 12
    for axis in (0, 1):
        light = np.apply_along_axis(lambda line: np.convolve(np.pad(line, 2, "edge"), kernel, "valid"), axis, light)
    light = np.clip(light, 0, None)
    light[[0, -1]] = light[:, [0, -1]] = 1
    print(f"rays {len(grid)}, through glass {touched.sum()}, mean {light.mean(axis=(0, 1))}, peak {light.max():.2f}")

    picture = bpy.data.images.new("sun", shape[1], shape[0], float_buffer=True, is_data=True)
    picture.pixels.foreach_set(np.dstack([light, np.ones(shape)]).astype(np.float32).ravel())
    settings = bpy.context.scene.render.image_settings
    settings.file_format, settings.color_mode, settings.color_depth, settings.exr_codec = (
        "OPEN_EXR",
        "RGB",
        "16",
        "DWAA",
    )
    picture.save_render(str(HERE / "sun.exr"))


if __name__ == "__main__":
    main()
