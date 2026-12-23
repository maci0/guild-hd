"""Dimensional fittings for the supplied full-screen artwork."""

import math
from pathlib import Path

import bpy
import numpy as np
from blender_inlay import boss, metal, rose, rule, wires
from blender_sprites import bar


def desk():
    for i, (x, y, angle) in enumerate(
        [(654, 428, -15), (654, 382, 9), (680, 376, 33), (642, 351, -21), (659, 331, 19)]
    ):
        # Reuse the closed, struck mesh and its material from the currency pass.
        asset = Path("hd/ultra/gfx/GILDE_ADD_ON_ENGLISH/OBJ") / f"OBJ_{61 if i % 2 else 63}.blend"
        with bpy.data.libraries.load(str(asset.resolve()), link=False) as (data, loaded):
            loaded.meshes = list(data.meshes)
        (mesh,) = loaded.meshes
        coin = bpy.data.objects.new("Florin", mesh)
        bpy.context.collection.objects.link(coin)
        coin.location = ((x - 353.5) / 353.5, (265 - y) / 353.5, 0.026 + i * 0.007)
        coin.scale = (0.065, 0.057, 0.053)
        coin.rotation_euler = (0.16, 0.04, math.radians(angle))
    # Follow the quill shaft with two threads of fine gold.
    for offset in [-0.002, 0.002]:
        t = np.linspace(0, 1, 120)
        x = 12 + 38 * t + 73 * t * t
        y = 184 + 245 * t
        wires(
            "Quill",
            "Gold",
            [np.stack([(x - 353.5) / 353.5 + offset, (265 - y) / 353.5, np.full_like(t, 0.028)], axis=1)],
            0.0012,
        )


def cabinet():
    for l, t, r, b in [
        (14, 25, 345, 344),
        (355, 25, 693, 151),
        (355, 178, 693, 297),
        (14, 370, 678, 489),
        (14, 497, 571, 522),
    ]:
        x, y = (l + r) / 707 - 1, (530 - t - b) / 707
        w, h = (r - l) / 707, (b - t) / 707
        for k, mat, thick in [(0, "Bronze", 0.0045), (0.002, "Gold", 0.0013)]:
            wires("Inlaid edge", mat, [rule(x, y, 0.026 + k, w - k, h - k, 0.014)], thick, True)
        if h < 0.06:
            continue
        for s in (-1, 1):
            for j in (-1, 1):
                boss(x + s * (w - 0.012), y + j * (h - 0.012), 0.028, 0.013, "Gold")


def title(i):
    cx, cy, w, h = {2: (346, 54, 133, 32), 3: (346, 54, 136, 34), 5: (354, 70, 131, 32), 6: (366, 40, 118, 28)}[i]
    x, y = (cx - 353.5) / 353.5, (265 - cy) / 353.5
    for s in (-1, 1):
        t = np.linspace(-1, 1, 121)
        for offset, r, mat in [(0, 0.0024, "Bronze"), (0.002, 0.0013, "Gold")]:
            pts = np.stack(
                [x + t * w / 353.5, y + s * (h / 353.5 + offset) - 0.016 * t * t, t * 0 + 0.028 + offset], axis=1
            )
            wires("Gilt edge", mat, [pts], r)
        cx2 = x + s * (w - 11) / 353.5
        rose(cx2, y, 0.033, 0.031, 8)
        boss(cx2, y, 0.036, 0.011, "Garnet")
        for j in (-1, 1):
            t = np.linspace(0, math.pi, 64)
            path = np.stack([cx2 + 0.006 * np.sin(t), y + j * (0.028 + 0.033 * t / math.pi), t * 0 + 0.032], axis=1)
            wires("Flourish", "Gold", [path], 0.0013)


def map_bridge():
    # Individual timbers on the original crossing. The river and markers stay in place.
    for j in range(-6, 7):
        x, y = (314 + 0.58 * j * 2.42 - 265) / 265, (265 - 235 + 0.815 * j * 2.42) / 265
        ob = bar("Plank", metal("Bronze"), (x, y, 0.026), (0.058, 0.0086, 0.006), 0.001)
        ob.rotation_euler.z = -0.617
        for s in (-1, 1):
            boss(x + s * 0.019, y - s * 0.013, 0.03, 0.0029, "Gold", 4)


def cathedral():
    for s in (-1, 1):
        centre = s * 0.287
        path = [(centre, -0.66, 0.025), (centre, 0.235, 0.025)]
        for mat, r in [("Oxide", 0.009), ("Bronze", 0.004)]:
            wires("Leading", mat, [path], r)
        for y in (-0.628, -0.423, -0.208, 0.025, 0.238):
            boss(centre, y, 0.034, 0.017, "Gold")
        t = np.linspace(0, 1, 120)
        wires(
            "Lancet",
            "Bronze",
            [
                np.stack(
                    [s * 0.287 * np.cos(t * math.pi / 2), 0.235 + 0.418 * np.sin(t * math.pi / 2), t * 0 + 0.031],
                    axis=1,
                )
            ],
            0.004,
        )


def fittings(i):
    if i == 0:
        map_bridge()
    elif i == 1:
        cathedral()
    elif i == 4:
        cabinet()
    elif i == 7:
        desk()
    else:
        title(i)
