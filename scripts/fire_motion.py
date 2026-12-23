"""Periodic motion for the Y-up hearth miniatures. One cycle excludes its duplicate endpoint."""

from math import cos, sin, tau

import numpy as np

FPS = 24
FRAMES = 48
HEARTHS = {
    4: "Open fire",
    620: "Campfire",
    86: "Cooking fire",
    119: "Forge",
    5: "Fireplace",
    217: "Brewing heater",
    307: "Distillery",
}


def phase(frame):
    return tau * ((frame - 1) % FRAMES) / FRAMES


def waves(vertices, index):
    """Pairs of orthogonal shape keys carry a travelling wave up each closed contour."""
    rings = np.asarray(vertices, dtype=float).reshape(42, 22, 3)
    centre = rings.mean(axis=1, keepdims=True)
    h = centre[-1, 0, 1]
    if not np.isfinite(rings).all() or h <= 0 or not np.all(np.diff(centre[:, 0, 1]) > 0):
        raise ValueError("Invalid flame contours")
    t = centre[:, :, 1] / h
    radial = rings - centre
    # The slow draught is shared by the entire fire. Smaller eddies travel independently.
    for freq, length, strength, delay in (
        (2, 4.2, 0.066, 0.2 * sin(index)),
        (4 + index % 3, 8.7, 0.055, index * 2.4),
        (7 + index % 2, 13.4, 0.025, index * 1.5),
    ):
        for quadrant in (0, 1):
            angle = delay - length * t + quadrant * tau / 4
            displacement = radial * (strength * 2.4 * t * np.cos(angle))[:, :, None]
            displacement[:, :, 0] += h * strength * t**1.35 * np.sin(angle)
            displacement[:, :, 2] += h * strength * t**1.5 * np.cos(angle) * 0.66
            displacement[:, :, 1] = h * strength * t**1.55 * sin(delay + quadrant * tau / 4)
            yield freq, quadrant, (rings + displacement).reshape(-1, 3)


def spark(frame, index):
    """A spark drifts upward, cools and disappears before returning to the bed."""
    age = (((frame - 1) % FRAMES) * (1 + index % 2) / FRAMES + index * 0.61803399) % 1
    a = tau * age + index * 2.4
    size = min(1.0, age * 7, (1 - age) * 4) ** 2
    if age < 0.048 or age > 0.952:
        size = 0
    return (0.14 * age * sin(a), 0.94 * age**0.85 - 0.32, 0.11 * age * cos(a)), size


def heat(frame, number):
    t = phase(frame)
    return 1 + 0.17 * sin(2 * t + number) + 0.12 * sin(5 * t + 1.3) + 0.075 * cos(8 * t + number)
