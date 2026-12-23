"""The oak bench, a stool by the hearth, and the loaded cupboard on the back wall.

The bench top is simulated: each board is cut from its own log, so annual rings, pores and medullary rays are
sampled where the sawn surface meets them, and marks of use go on top. The result is written as image maps
beside the downloaded textures, and the coarse part of the relief moves into the mesh.

Mesh heights use only + - * / and sqrt, which give the same bits on every CPU. Other functions feed the images.
"""

import hashlib
import math
import os
import struct
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import bpy
import kit
import numpy as np
from layout import BENCH
from mathutils import Matrix, Vector

LEFT, RIGHT = -1.05, 1.05
F = np.float32
MM = 0.001


def rng(*key) -> np.random.Generator:
    return np.random.default_rng([1400, *(zlib.crc32(str(k).encode()) for k in key)])


# ---------------------------------------------------------------- noise


@cache
def lattice(key: str) -> np.ndarray:
    return rng("lattice", key).random((1024, 256), F) * 2 - 1


@cache
def shifts(key: str) -> np.ndarray:
    return rng("shifts", key).random((2, 1024), F) * 256


def spline(position: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    cell = np.floor(position)
    t = (position - cell).astype(F)
    u = 1 - t
    weights = [u * u * u / 6, (3 * t * t * t - 6 * t * t + 4) / 6, (3 * u * u * u - 6 * u * u + 4) / 6, t * t * t / 6]
    return cell.astype(np.int64), weights


def noise(key: str, x: np.ndarray, y: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Smooth noise, about -1 to 1, on the raster `y` (rows) by `x` (columns), with features of sx by sy metres."""
    table = lattice(key)
    ix, wx = spline(x / sx + 40.37)
    iy, wy = spline(y / sy + 40.73)
    low, high = int(iy.min()), int(iy.max()) + 4
    rows = table[np.arange(low, high) & 1023]
    lines = sum(rows[:, (ix + k) & 255] * wx[k] for k in range(4))
    return 2.2 * sum(lines[iy + k - low] * wy[k][:, None] for k in range(4))


def fibres(key: str, x: np.ndarray, across: np.ndarray, length: float, width: float) -> np.ndarray:
    """Noise drawn out along the grain. Rows are shifted at random, so cells never line up across the grain."""
    table, shift = lattice(key).ravel(), shifts(key)[0]
    c = across * F(1 / width) + F(4096.5)
    i = c.astype(np.int32)
    f = c - i
    along = (x * (1 / length) + 512).astype(F)
    total = np.zeros_like(c)
    for k, weight in ((0, 1 - f), (1, f)):
        row = (i + k) & 1023
        p = along + shift[row]
        j = p.astype(np.int32)
        g = p - j
        g = g * g * (3 - 2 * g)
        j &= 255
        total += weight * (table[row * 256 + j] * (1 - g) + table[row * 256 + ((j + 1) & 255)] * g)
    return total


def step(low: float, high: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- boards


@dataclass(frozen=True)
class Knot:
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class Check:
    """A drying crack that follows the grain from x0 to x1, widest at `wide`."""

    x0: float
    x1: float
    y: float
    width: float
    wide: float


@dataclass(frozen=True)
class Board:
    name: str
    y0: float
    y1: float
    drops: tuple[float, float]  # height of the front and back faces that carry the map
    radii: tuple[float, float]  # wear radius of the two top edges
    texel: float
    stride: int  # texels per mesh cell
    pith: tuple[float, float]  # centre of the log from the middle of the top face: across, up
    tilt: tuple[float, float]
    ring: float
    tone: tuple[float, float, float]
    knots: tuple[Knot, ...] = ()
    checks: tuple[Check, ...] = ()
    x0: float = LEFT
    x1: float = RIGHT
    marked: bool = True

    @property
    def flat(self) -> float:
        return self.drops[0] - self.radii[0] + math.pi / 2 * self.radii[0]

    @property
    def length(self) -> float:
        """Arc length of the mapped section: up the front, over the top, down the back."""
        a, b = self.radii
        return self.flat + (self.y1 - self.y0 - a - b) + math.pi / 2 * b + self.drops[1] - b

    @property
    def size(self) -> tuple[int, int]:
        """Rows and columns: whole mesh cells plus one texel."""
        rows, columns = self.length / self.texel, (self.x1 - self.x0) / self.texel
        return int(rows // self.stride) * self.stride + 1, int(columns // self.stride) * self.stride + 1

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        rows, columns = self.size
        s = (np.arange(rows) + 0.5) * (self.length / rows)
        return self.x0 + (np.arange(columns) + 0.5) * ((self.x1 - self.x0) / columns), s

    def section(self, s: np.ndarray) -> np.ndarray:
        """Rows of (y, z, normal y, normal z) at arc length s, with z = 0 on the top face."""
        a, b = self.radii
        end = self.flat + self.y1 - self.y0 - a - b
        out = np.empty((len(s), 4))
        for i, value in enumerate(s.tolist()):
            if value < self.drops[0] - a:
                out[i] = self.y0, value - self.drops[0], -1, 0
            elif value < self.flat:
                t = (value - self.drops[0] + a) / a
                out[i] = self.y0 + a - a * math.cos(t), a * math.sin(t) - a, -math.cos(t), math.sin(t)
            elif value < end:
                out[i] = self.y0 + a + value - self.flat, 0, 0, 1
            elif value < end + math.pi / 2 * b:
                t = (value - end) / b
                out[i] = self.y1 - b + b * math.sin(t), b * math.cos(t) - b, math.sin(t), math.cos(t)
            else:
                out[i] = self.y1, -b - (value - end - math.pi / 2 * b), 1, 0
        return out

    def across(self, s: np.ndarray) -> np.ndarray:
        """Bench y on the top face, continued by arc length around both edges."""
        return s - self.flat + self.y0 + self.radii[0]


TOP = (
    Board(
        "front", -0.380, -0.142, (0.060, 0.024), (0.013, 0.0028), 0.30 * MM, 6, (0.052, -0.072), (0.010, 0.022), 1.9 * MM, (1.0, 0.96, 0.90),
        (Knot(-0.345, -0.318, 0.0105), Knot(0.735, -0.300, 0.0065), Knot(0.30, -0.22, 0.013)),
        (Check(-0.325, -0.02, -0.3175, 1.1 * MM, 0.15), Check(-1.06, -0.70, -0.285, 1.6 * MM, 0.0), Check(0.80, 1.06, -0.262, 1.4 * MM, 1.0)),
    ),
    Board(
        "second", -0.142, 0.070, (0.024, 0.024), (0.0026, 0.0024), 0.25 * MM, 8, (-0.215, -0.030), (0.03, -0.018), 1.45 * MM, (0.80, 0.70, 0.60),
        (Knot(-0.098, 0.022, 0.0055),),
        (Check(-1.06, -0.78, -0.02, 1.2 * MM, 0.0), Check(0.52, 1.06, -0.055, 1.8 * MM, 1.0)),
    ),
    Board(
        "third", 0.070, 0.294, (0.024, 0.024), (0.0024, 0.0030), 0.30 * MM, 7, (0.006, -0.098), (-0.02, 0.034), 2.5 * MM, (1.10, 1.08, 1.00),
        (Knot(0.175, 0.172, 0.0125), Knot(-0.70, 0.22, 0.016)),
        (Check(0.19, 0.46, 0.1735, 1.0 * MM, 0.1), Check(0.74, 1.06, 0.20, 1.5 * MM, 1.0), Check(-1.06, -0.86, 0.13, 1.3 * MM, 0.0)),
    ),
    Board(
        "back", 0.294, 0.480, (0.024, 0.060), (0.0028, 0.009), 0.45 * MM, 7, (0.13, -0.085), (0.01, -0.03), 2.1 * MM, (0.86, 0.80, 0.74),
        (Knot(0.42, 0.36, 0.010),),
        (Check(-1.06, -0.62, 0.40, 1.8 * MM, 0.0), Check(0.86, 1.06, 0.37, 1.2 * MM, 1.0)),
    ),
)  # fmt: skip

LATEWOOD, EARLYWOOD = (0.170, 0.087, 0.033), (0.345, 0.208, 0.090)
DIRT, SCRUBBED, DUST = (0.042, 0.024, 0.013), (0.41, 0.280, 0.155), (0.30, 0.25, 0.185)


@cache
def rings(name: str, width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radius of each year's start, its share of earlywood, and its tone. Bad decades leave narrow rings."""
    generator = rng("rings", name)
    count = int(0.6 / width)
    years, decades = generator.random(count), generator.random(count // 9 + 2)
    slow = np.interp(np.arange(count) / 9, np.arange(len(decades)), decades)
    radii = np.cumsum(width * (0.45 + 0.6 * years + 0.55 * slow))
    return radii, (0.26 + 0.26 * generator.random(count)).astype(F), (0.74 + 0.52 * generator.random(count)).astype(F)


class Chunk:
    """Some columns of a board's maps while they are being painted."""

    thread: np.ndarray  # the fine grain that soaks up stains, set by `use`

    def __init__(self, board: Board, x: np.ndarray, s: np.ndarray):
        self.board, self.x, self.v = board, x.astype(F), board.across(s).astype(F)
        section = board.section(s).astype(F)
        self.y, self.z = section[:, 0] - F((board.y0 + board.y1) / 2), section[:, 1]
        shape = (len(s), len(x))
        self.colour = np.empty((3, *shape), F)
        self.rough = np.full(shape, 0.64, F)
        self.relief = np.zeros(shape, F)  # goes to the mesh, bit-exact arithmetic only
        self.fine = np.zeros(shape, F)  # goes to the height map
        self.grain()

    def noise(self, key: str, sx: float, sy: float) -> np.ndarray:
        return noise(f"{self.board.name}-{key}", self.x, self.v, sx, sy)

    def tint(self, mask: np.ndarray, colour: tuple, area=(slice(None), slice(None))) -> None:
        for channel, value in zip(self.colour, colour, strict=True):
            view = channel[area]
            view += (value - view) * mask

    def shade(self, factor: np.ndarray, area=(slice(None), slice(None))) -> None:
        for channel in self.colour:
            channel[area] *= factor

    def window(self, x: float, y: float, rx: float, ry: float):
        """The part of the chunk within rx, ry of a point: its slices and the offsets from the point, or None."""
        i0, i1 = np.searchsorted(self.x, (x - rx, x + rx))
        j0, j1 = np.searchsorted(self.v, (y - ry, y + ry))
        if i0 >= i1 or j0 >= j1:
            return None
        return (slice(j0, j1), slice(i0, i1)), self.x[None, i0:i1] - F(x), self.v[j0:j1, None] - F(y)

    def grain(self) -> None:
        board, x = self.board, self.x
        key = board.name
        # Fibres are laid out by arc length and rings by position, so the grain wraps over the edges.
        middle = F((board.y0 + board.y1) / 2)
        rest = self.v[:, None] - middle
        across = rest + 0.0045 * self.noise("drift", 0.42, 0.2) + 0.0008 * self.noise("wave", 0.075, 0.03)
        swell = np.zeros_like(across)
        inside = []
        self.heart = np.zeros_like(across)  # knots stay dark and hard
        for knot in board.knots:
            # Streamlines around a cylinder: the grain parts at a branch and closes behind it.
            ky, r2 = F(knot.y) - middle, F(knot.radius**2)
            dx, dy = (x[None, :] - F(knot.x)) / F(1.8), across - ky
            d2 = dx * dx + dy * dy
            across = ky + dy * (1 - r2 / np.maximum(d2, r2))
            lift = 1 / (1 + d2 / (r2 * 6))
            swell += F(knot.radius * 0.8) * lift * lift
            near = self.window(knot.x, knot.y, knot.radius * 2.6, knot.radius * 1.8)
            if near:
                inside.append((knot, near[0]))
        self.across = across
        zero = np.zeros(1, F)
        pith_y = F(board.pith[0]) + F(board.tilt[0]) * x + 0.008 * noise(key + "py", x, zero, 0.5, 1)[0]
        pith_z = F(board.pith[1]) + F(board.tilt[1]) * x + 0.006 * noise(key + "pz", x, zero, 0.4, 1)[0]
        ry, rz = self.y[:, None] + (across - rest) - pith_y, self.z[:, None] - pith_z
        radius = np.sqrt(ry * ry + rz * rz)
        radius += swell + 0.00016 * self.noise("jitter", 0.03, 0.004)
        starts, shares, tones = rings(key, board.ring)
        year = np.interp(radius.ravel(), starts, np.arange(len(starts))).reshape(radius.shape).astype(F)
        index = year.astype(np.int32)
        phase = year - index
        early = np.clip(1 - phase / shares[index], 0, 1)
        early = np.minimum(early * (2 - early), phase * F(9))
        # Large pores crowd the first part of each year's growth and show as short dark troughs.
        pores = step(0.0, 0.22, fibres(key + "pores", x, across, 0.0085, 0.00029) - 0.66 + 0.62 * early)
        pores = np.maximum(pores, 0.7 * step(0.0, 0.15, fibres(key + "late", x, across, 0.004, 0.00026) - 0.74))
        rays = self.rays(ry, rz, radius)
        flat = np.abs(ry) / radius
        self.flecks = rays * step(0.72, 0.93, flat)
        lines = rays * (1 - step(0.55, 0.9, flat))
        streak = fibres(key + "streak", x, across, 0.09, 0.0011) + 0.8 * fibres(key + "hair", x, across, 0.03, 0.00042)
        band = fibres(key + "band", x, across, 0.7, 0.0045) + 0.9 * fibres(key + "belt", x, across, 1.3, 0.017)
        tone = tones[index] * (1 + 0.13 * streak + 0.26 * band) * (1 + 0.13 * self.noise("cloud", 0.16, 0.05))
        for channel, late, spring, own in zip(self.colour, LATEWOOD, EARLYWOOD, board.tone, strict=True):
            channel[:] = (late + (spring - late) * early) * tone * own
        self.tint(0.27 * self.flecks, (0.46, 0.32, 0.18))
        self.tint(0.45 * lines, (0.085, 0.047, 0.023))
        self.pores = pores
        self.rough -= 0.10 * self.flecks - 0.05 * early
        self.fine -= pores * F(0.09 * MM) - self.flecks * F(0.015 * MM) - streak * F(0.006 * MM)
        self.relief -= early * F(0.085 * MM) * (1 + 0.6 * self.noise("scour", 0.2, 0.07))
        for knot, area in inside:
            self.knot(knot, area)

    def rays(self, ry: np.ndarray, rz: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """Medullary rays: thin radial sheets, a few centimetres tall along the grain."""
        table, shift = lattice(self.board.name + "rays").ravel(), shifts(self.board.name + "rays")
        sheet = np.arctan2(ry, rz) * F(0.14 / (0.75 * MM)) + 4096
        sheet += 0.55 * self.noise("raywave", 0.018, 0.005) + 0.25 * self.noise("raywave2", 0.005, 0.0015)
        row = sheet.astype(np.int32)
        part = sheet - row
        row &= 1023
        px, pr = self.x * F(1 / 0.020) + shift[0][row], radius * F(1 / 0.011) + shift[1][row]
        ix, ir = px.astype(np.int32), pr.astype(np.int32)
        gx, gr = px - ix, pr - ir
        corner = [table[((ir + a) & 1023) * 256 + ((ix + b) & 255)] for a in (0, 1) for b in (0, 1)]
        body = (corner[0] * (1 - gx) + corner[1] * gx) * (1 - gr) + (corner[2] * (1 - gx) + corner[3] * gx) * gr
        return step(0.02, 0.16, body - 0.10) * step(0.0, 0.14, part) * step(0.0, 0.14, 0.52 - part)

    def knot(self, knot: Knot, area) -> None:
        dx, dy = (self.x[None, area[1]] - F(knot.x)) / F(1.25), self.v[area[0], None] - F(knot.y)
        d = np.sqrt(dx * dx + dy * dy) / F(knot.radius)
        d = d + 0.10 * noise("knot-edge", self.x[area[1]], self.v[area[0]], 0.006, 0.005)
        core = step(0.0, 0.12, 1.0 - d)
        ring = d * F(knot.radius / (0.85 * MM))
        ring = ring - np.floor(ring)
        self.tint(core, (0.105, 0.052, 0.024), area)
        self.shade(1 - core * 0.45 * ring, area)
        bark = 0.55 + 0.6 * noise("knot-bark", self.x[area[1]], self.v[area[0]], 0.007, 0.004)
        self.tint(np.clip(bark, 0, 0.9) * step(0.0, 0.14, 0.15 - np.abs(d - 1.02)), (0.026, 0.014, 0.008), area)
        cracks = np.zeros_like(d)
        for u in rng("knot", knot.x).random((2 + int(knot.radius > 0.008), 3)).tolist():
            angle, reach, side = u[0] * math.pi, 0.55 + 0.5 * u[1], u[2] - 0.5
            ca, sa = F(math.cos(angle)), F(math.sin(angle))
            offset = np.abs(dx * sa - dy * ca + F(0.10 * knot.radius) * bark + F(0.5 * side * knot.radius))
            offset += step(0.0, -0.5 * knot.radius, dx * ca + dy * sa - F(0.4 * side * knot.radius)) * MM
            cracks = np.maximum(cracks, step(0.0, 0.25 * MM, F(0.5 * MM) * (reach - d) - offset + F(0.1 * MM)))
        self.tint(0.9 * cracks, (0.012, 0.008, 0.006), area)
        self.fine[area] -= cracks * F(0.08 * MM)
        self.rough[area] += 0.3 * cracks
        self.relief[area] += core * F(0.25 * MM)
        self.pores[area] *= 1 - core
        self.heart[area] = np.maximum(self.heart[area], core)
        self.rough[area] += 0.08 * core


def pack(chunk: Chunk) -> np.ndarray:
    out = np.empty((*chunk.rough.shape, 4), np.uint8)
    for i, channel in enumerate(chunk.colour):
        out[..., i] = SRGB[(np.clip(channel, 0, 1) * 4095 + 0.5).astype(np.int16)]
    out[..., 3] = np.clip(chunk.rough, 0.05, 1) * 255 + 0.5
    return out


def srgb_table() -> np.ndarray:
    value = np.arange(4096) / 4095
    return (np.where(value <= 0.0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - 0.055) * 255 + 0.5).astype(
        np.uint8
    )


SRGB = srgb_table()


# ---------------------------------------------------------------- use


@cache
def cuts() -> list[tuple]:
    """Knife and graver slips: x, y, angle, length, width, depth, bow, darkness."""
    generator = rng("cuts")
    out = []
    # Work happens in front of the sitter, so slips gather in patches and share a direction.
    patches = [
        (-0.44, -0.315, 0.11, 0.030, 0.95, 26),
        (-0.16, -0.315, 0.09, 0.030, 0.6, 30),
        (-0.09, -0.06, 0.05, 0.10, 1.2, 34),
    ]
    patches += [(0.12, 0.26, 0.12, 0.08, 0.35, 26), (0.68, -0.20, 0.07, 0.14, 0.8, 34), (0.30, -0.2, 0.2, 0.1, 0.7, 24)]
    patches += [(-0.8, 0.0, 0.2, 0.25, 0.4, 26), (0.0, 0.05, 0.9, 0.36, 0.6, 90)]
    for x, y, sx, sy, angle, count in patches:
        for _ in range(count):
            u = generator.random(9).tolist()
            strong = u[5] ** 3
            out.append(
                (
                    x + sx * (u[0] + u[1] - 1) * 1.6,
                    y + sy * (u[2] + u[3] - 1) * 1.6,
                    angle + (u[4] - 0.5) * (0.5 if u[6] < 0.75 else 3.0),
                    0.012 + 0.075 * u[7] ** 2,
                    (0.17 + 0.30 * strong) * MM,
                    (0.07 + 0.42 * strong) * MM,
                    (u[8] - 0.5) * 1.6,
                    u[6],
                )
            )
    for _ in range(420):  # hairline scratches everywhere
        u = generator.random(6).tolist()
        out.append(
            (
                -1.05 + 2.1 * u[0],
                -0.39 + 0.87 * u[1],
                (u[2] - 0.5) * 3.1,
                0.02 + 0.16 * u[3] ** 2,
                0.14 * MM,
                0.035 * MM,
                (u[4] - 0.5) * 1.2,
                u[5] * 0.7,
            )
        )
    return out


@cache
def dents() -> list[tuple]:
    """Hammer blows and dropped things: x, y, radius, depth, crescent offset x and y (0 for a round pit)."""
    generator = rng("dents")
    out = []
    for i in range(210):
        u = generator.random(8).tolist()
        if i < 150:  # around the stake at the right end
            x, y = 0.76 + 0.30 * (u[0] + u[1] - 1), -0.06 + 0.42 * (u[2] + u[3] - 1)
        else:
            x, y = -1.0 + 1.9 * u[0], -0.37 + 0.8 * u[2]
        size = (3 + 8 * u[4] ** 1.6) * MM
        depth = (0.10 + 0.42 * u[5] ** 2) * MM
        if u[6] < 0.45:
            turn = u[7] * 6.283
            out.append((x, y, 11 * MM, depth * 1.2, 2.2 * MM * math.cos(turn), 2.2 * MM * math.sin(turn)))
        else:
            out.append((x, y, size, depth, 0.0, 0.0))
    for _ in range(130):  # punch and scriber pricks
        u = generator.random(4).tolist()
        out.append((0.70 + 0.4 * (u[0] + u[1] - 1), -0.16 + 0.5 * (u[2] + u[3] - 1), 0.75 * MM, 0.30 * MM, 0.0, 0.0))
    return out


# x, y, half length along the grain, half width, char 0..1
BURNS = (
    (-0.088, -0.262, 0.015, 0.0065, 1.0), (-0.520, -0.334, 0.011, 0.005, 0.8), (0.215, 0.315, 0.021, 0.019, 0.75), (0.655, 0.02, 0.017, 0.008, 1.0),
    (0.640, -0.325, 0.010, 0.009, 0.55), (-0.77, 0.10, 0.02, 0.009, 0.9), (0.10, 0.20, 0.008, 0.005, 0.6), (-0.585, -0.295, 0.006, 0.004, 0.5),
)  # fmt: skip
# x, y, radius, strength
INK = (
    (-0.300, 0.100, 0.034, 1.0), (-0.262, 0.128, 0.017, 0.9), (-0.118, 0.092, 0.0105, 0.85), (-0.112, -0.118, 0.0065, 0.9), (-0.096, 0.108, 0.0034, 0.9),
    (-0.405, -0.296, 0.0075, 0.75), (-0.392, -0.309, 0.0024, 0.85), (-0.60, -0.330, 0.004, 0.7),
)  # fmt: skip
# x, y, radius, half width, darkness (negative: bleached)
RINGS = (
    (-0.092, 0.150, 0.031, 1.3 * MM, 0.6), (-0.075, 0.172, 0.031, 1.0 * MM, 0.35), (0.12, 0.33, 0.038, 1.6 * MM, 0.5), (0.655, 0.27, 0.042, 1.8 * MM, -0.2),
    (-0.235, -0.302, 0.027, 1.2 * MM, 0.42), (-0.03, 0.30, 0.044, 1.5 * MM, 0.4), (-0.83, -0.05, 0.036, 1.5 * MM, 0.5),
)  # fmt: skip
# x, y, half length, half width, strength
GREASE = (
    (0.62, 0.36, 0.055, 0.035, 0.7), (-0.47, -0.350, 0.085, 0.022, 0.55), (-0.10, -0.200, 0.05, 0.018, 0.5), (0.70, -0.34, 0.06, 0.025, 0.6),
    (0.15, 0.24, 0.035, 0.022, 0.45), (-0.27, -0.345, 0.035, 0.012, 0.45), (-0.07, 0.05, 0.022, 0.03, 0.4),
)  # fmt: skip
# Splinters broken out of the front arris: x, y, half length, half width, depth
CHIPS = (
    (-0.415, -0.383, 0.021, 0.0065, 2.0 * MM),
    (-0.232, -0.386, 0.012, 0.0050, 1.5 * MM),
    (-0.075, -0.381, 0.026, 0.0060, 1.8 * MM),
    (0.655, -0.384, 0.017, 0.0070, 2.2 * MM),
    (0.790, -0.382, 0.030, 0.0060, 1.9 * MM),
    (-0.720, -0.385, 0.024, 0.0070, 2.1 * MM),
)
# Oak pegs that hold the top to the battens below it.
PEGS = tuple(
    (x, y) for x in (-0.905, -0.492, 0.903) for y in (-0.309, -0.195, -0.090, 0.018, 0.118, 0.245, 0.338, 0.436)
)
# Later repairs: wrought nails, which stain oak black.
NAILS = ((-0.186, -0.352), (-0.112, -0.024), (0.668, 0.088), (0.628, -0.348), (0.05, 0.318), (-0.655, -0.342))


def use(c: Chunk) -> None:
    """Shape, wear, stains and marks on top of the grain."""
    board, x, v = c.board, c.x, c.v[:, None]
    # The sawn boards were trued with a cambered plane, which leaves shallow troughs along the grain.
    lane = (c.y[:, None] + F(0.018) * (x[None, :] + 1.1) + 0.005 * c.noise("lane", 0.5, 0.3)) * F(1 / 0.037)
    lane = lane - np.floor(lane) - F(0.5)
    wear = np.clip(0.62 + 0.55 * c.noise("wear", 0.33, 0.12), 0.05, 1)
    c.relief += (
        lane * lane * F(0.62 * MM) * (1.1 - wear)
        + F(0.30 * MM) * c.noise("low", 0.36, 0.11)
        + F(0.10 * MM) * c.noise("mid", 0.05, 0.028)
    )
    middle = F((board.y0 + board.y1) / 2)
    edge0, edge1 = np.abs(v - F(board.y0)), np.abs(v - F(board.y1))
    front, back = board.y0 < -0.37, board.y1 > 0.47
    rim = np.clip(1 - np.minimum(edge0, edge1) / F(0.012), 0, 1)
    c.relief -= rim * rim * F(0.5 * MM) * (1 + c.noise("rim", 0.03, 0.03))
    if front:
        # Two centuries of forearms, and file and saw nicks where work was steadied on the edge.
        lip = np.clip(1 - np.abs(v + F(0.386)) / F(0.034), 0, 1)
        lip = lip * lip * (3 - 2 * lip)
        worn = 1.2 + 1.1 * c.noise("lip", 0.17, 0.5) + 0.5 * c.noise("lip2", 0.032, 0.03)
        c.relief -= lip * F(1.5 * MM) * np.maximum(worn, 0)
        for x0, y0, long, wide, deep in CHIPS:
            near = c.window(x0, y0, long * 1.8, wide * 1.8)
            if near:
                area, dx, dy = near
                split = F(0.55) * noise("split", c.x[area[1]], c.v[area[0]], 0.014, 0.0011)
                q = dx * dx * F(1 / long**2) + dy * dy * F(1 / wide**2) + split
                bite = np.minimum(np.clip(1 - q, 0, 1) * F(1.8), 1)
                c.relief[area] -= bite * F(deep) * (1 + split)
                c.tint(0.35 * bite, (0.30, 0.175, 0.088), area)
        for i, u in enumerate(rng("nicks").random((26, 4)).tolist()):
            at = 0.70 + 0.075 * (u[0] * 2 - 1) if i < 15 else -0.95 + 1.0 * u[0]
            groove = np.clip(
                1 - np.abs(x[None, :] - F(at) - F(0.3 * (u[3] - 0.5)) * (v + F(0.38))) / F((0.35 + 1.0 * u[1]) * MM),
                0,
                1,
            )
            reach = np.clip(1 - np.abs(v + F(0.386)) / F(0.010 + 0.012 * u[2]), 0, 1)
            nick = groove * reach
            c.relief -= nick * F((0.4 + 1.1 * u[1]) * MM)
            c.tint(0.55 * nick, DIRT)
    # Skin oil and sleeves polish the front; sand and lye leave the middle dry and pale; the back stays grimy.
    polish = 0.75 * step(0.135, 0.015, v + 0.385) * (0.75 + 0.45 * c.noise("sleeve", 0.24, 0.3)) + 0.3 * step(
        -0.3, 0.6, c.noise("rub", 0.2, 0.09)
    )
    polish = np.clip(polish, 0, 1)
    dry = np.clip(
        0.34 * step(-0.20, 0.7, c.noise("dry", 0.24, 0.075) + 0.35 * c.noise("dry2", 0.05, 0.012)) * (1 - polish), 0, 1
    )
    dry *= 1 - 0.85 * c.heart
    c.tint(dry, SCRUBBED)
    c.shade(1 - 0.20 * polish)
    c.rough += 0.12 * dry - 0.15 * polish + 0.22 * c.pores
    thread = fibres(board.name + "soak", x, c.across, 0.045, 0.0021) + 0.7 * fibres(
        board.name + "soak2", x, c.across, 0.014, 0.0006
    )
    c.thread = thread
    # Broad old stains: oil and beer that soaked in along the grain and dried darker at the rim.
    stain = step(0.20, 0.50, c.noise("spill", 0.19, 0.075) + 0.35 * c.noise("spill2", 0.045, 0.016) + 0.16 * thread)
    stain = 0.75 * stain + 0.9 * stain * (1 - stain)
    for channel, loss in zip(c.colour, (0.38, 0.46, 0.53), strict=True):
        channel *= 1 - loss * stain
    c.rough -= 0.06 * stain
    grime = (
        c.noise("grime", 0.13, 0.05)
        + 0.6 * c.noise("grime2", 0.022, 0.009)
        + 0.4 * c.noise("grime3", 0.006, 0.003)
        + 0.55 * thread
    )
    grime = 0.6 * step(0.35, 1.25, grime + 0.5 * step(0.30, 0.47, v))
    joint = np.minimum(edge0 if not front else F(9), edge1 if not back else F(9))
    grime = np.maximum(grime, 0.8 * step(0.009, 0.0004, joint + 0.0022 * c.noise("creep", 0.018, 0.02)))
    if not (front and back):
        side = np.clip(-c.z[:, None] / F(0.0022), 0, 1) * ((v < middle) * (not front) + (v > middle) * (not back))
        c.relief -= (
            side
            * F(0.55 * MM)
            * (
                1.1
                + noise(board.name + "gap", x, np.zeros(1), 0.28, 1)[0]
                + 0.3 * noise(board.name + "gap2", x, np.zeros(1), 0.02, 1)[0]
            )
        )
    face = step(-0.006, -0.03, c.z[:, None])
    c.relief += face * F(0.45 * MM) * (c.noise("hewn", 0.075, 0.026) + 0.4 * c.noise("hewn2", 0.02, 0.012))
    grime = np.clip(np.maximum(grime, 0.45 * face + 0.25 * face * c.noise("face", 0.09, 0.02)), 0, 1)
    c.tint(0.72 * grime, DIRT)
    c.rough += 0.10 * grime
    c.tint(0.90 * c.pores, DIRT)
    if board.marked:
        marks(c)
    for check in board.checks:
        crack(c, check)
    # Dust settles where no sleeve reaches.
    dust = 0.30 * step(0.20, 0.47, v) + 0.10 + 0.20 * step(0.0, 1.0, c.noise("dust", 0.07, 0.05))
    dust = dust * (1 - 0.8 * polish) * step(-0.004, 0.0, c.z[:, None])
    c.tint(0.26 * np.clip(dust * (1 + 0.6 * c.noise("dust2", 0.004, 0.003)), 0, 1), DUST)
    c.rough += 0.14 * dust


def marks(c: Chunk) -> None:
    for x, y, long, wide, strength in GREASE:
        near = c.window(x, y, long * 1.6, wide * 1.6)
        if near:
            area, dx, dy = near
            d = np.sqrt((dx / long) ** 2 + (dy / wide) ** 2) + 0.35 * noise(
                "grease", c.x[area[1]], c.v[area[0]], 0.025, 0.006
            )
            mask = strength * step(1.25, 0.55, d)
            c.shade(1 - 0.5 * mask, area)
            c.rough[area] -= 0.14 * mask
    for x, y, radius, half, strength in RINGS:
        near = c.window(x, y, radius * 1.3, radius * 1.3)
        if near:
            area, dx, dy = near
            wobble = noise("ring", c.x[area[1]], c.v[area[0]], 0.02, 0.02)
            d = np.abs(np.sqrt(dx * dx + dy * dy) - radius + 0.0006 * wobble)
            mask = step(half, 0.35 * half, d) * np.clip(
                0.45 + 1.3 * noise("ringgap", c.x[area[1]], c.v[area[0]], 0.028, 0.022), 0, 1
            )
            mask += 0.18 * step(radius, radius * 0.7, np.sqrt(dx * dx + dy * dy))
            c.tint(abs(strength) * mask, (0.045, 0.030, 0.021) if strength > 0 else (0.42, 0.34, 0.25), area)
    for x, y, radius, strength in INK:
        ink(c, x, y, radius, strength)
    generator = rng("spatter")
    for _ in range(46):  # flicked off a quill
        u = generator.random(4).tolist()
        reach, turn = 0.02 + 0.30 * u[0] ** 1.7, 0.6 + 2.2 * (u[1] - 0.5)
        ink(
            c,
            -0.30 + reach * math.sin(turn),
            0.10 - reach * 0.55 * math.cos(turn),
            (0.35 + 1.5 * u[2] ** 4) * MM,
            0.55 + 0.45 * u[3],
        )
    for x, y in NAILS:
        near = c.window(x, y, 0.045, 0.012)
        if near:
            area, dx, dy = near
            d = np.sqrt((dx / 0.028) ** 2 + (dy / 0.0075) ** 2) + 0.55 * c.thread[area]
            c.tint(0.85 * step(1.05, 0.35, d), (0.016, 0.015, 0.017), area)
    for x, y in PEGS:
        peg(c, x, y)
    for x, y, radius, depth, ox, oy in dents():
        near = c.window(x, y, radius * 1.25, radius * 1.25)
        if near:
            area, dx, dy = near
            q = (dx * dx + dy * dy) * F(1 / radius**2)
            bowl = np.clip(1 - q, 0, 1)
            if ox or oy:  # the hammer face landed on its edge
                other = np.sqrt((dx - F(ox)) * (dx - F(ox)) + (dy - F(oy)) * (dy - F(oy))) - F(radius)
                bowl = np.clip(other * F(1 / (2.2 * MM)), 0, 1) * np.clip(bowl * 8, 0, 1)
                bowl = bowl * bowl
            else:
                bowl = bowl * bowl if radius > MM else bowl
            c.relief[area] -= bowl * F(depth)
            c.shade(1 - (0.22 if radius > MM else 0.75) * bowl, area)
            c.rough[area] -= 0.08 * bowl
    for x, y, angle, length, width, depth, bow, age in cuts():
        near = c.window(x, y, length * 0.55 + 0.002, length * 0.55 + 0.002)
        if near is None:
            continue
        area, dx, dy = near
        ca, sa = F(math.cos(angle)), F(math.sin(angle))
        a, b = dx * ca + dy * sa, dy * ca - dx * sa
        b = np.abs(b - F(bow) * a * a)
        taper = np.clip(1 - 4 * a * a * F(1 / length**2), 0, 1)
        width = max(width, 0.8 * c.board.texel)
        groove = np.clip(1.25 - b * F(1 / width), 0, 1) * np.minimum(taper * 2, 1)
        lip = np.clip(1 - np.abs(b * F(1 / width) - F(1.9)), 0, 1) * taper
        c.relief[area] += lip * F(depth * 0.12) - groove * taper * F(depth)
        strong = min(1.0, 0.22 + depth / (0.30 * MM))
        c.tint(groove * strong * 0.8, DIRT if age < 0.94 else (0.42, 0.29, 0.165), area)
    for x, y, long, wide, char in BURNS:
        burn(c, x, y, long, wide, char)


def ink(c: Chunk, x: float, y: float, radius: float, strength: float) -> None:
    near = c.window(x, y, radius * 2.4 + MM, radius * 1.7 + MM)
    if near is None:
        return
    area, dx, dy = near
    d = np.sqrt((dx / 1.12) ** 2 + dy**2) / radius
    # Iron gall ink runs along the pores and dries darkest at its rim.
    size = min(0.006, radius)
    d = d + 0.20 * noise("ink", c.x[area[1]], c.v[area[0]], size, size)
    d = d + min(1, radius / 0.004) * 0.30 * fibres("inkrun", c.x[area[1]], c.across[area], 0.012, 0.0006)
    mask = step(1.10, 0.92, d) * strength
    c.tint(0.45 * strength * step(1.5, 0.95, d), (0.085, 0.055, 0.035), area)
    c.tint(mask * (0.84 + 0.13 * step(0.55, 0.95, d)), (0.010, 0.010, 0.014), area)
    c.rough[area] += mask * 0.06


def burn(c: Chunk, x: float, y: float, long: float, wide: float, char: float) -> None:
    near = c.window(x, y, long * 2.6, wide * 3.0)
    if near is None:
        return
    area, dx, dy = near
    bx, by = c.x[area[1]], c.v[area[0]]
    d = np.sqrt((dx / long) ** 2 + (dy / (wide * np.clip(1.05 - 0.45 * dx / long, 0.4, 1.6))) ** 2)
    d = (
        d
        + 0.34 * noise("burn", bx, by, 0.008, 0.005)
        + 0.16 * noise("burn2", bx, by, 0.0024, 0.0014)
        + 0.16 * c.thread[area]
    )
    c.tint(0.55 * step(2.4, 1.0, d) ** 2, (0.085, 0.038, 0.015), area)
    c.tint(0.80 * step(1.35, 1.0, d), (0.034, 0.016, 0.008), area)
    core = char * step(1.05, 0.86, d)
    crack = np.minimum(np.abs(noise("char", bx, by, 0.0035, 0.0018)), np.abs(noise("char2", bx, by, 0.0020, 0.0040)))
    c.tint(core, (0.011, 0.010, 0.0095), area)
    c.tint(0.35 * core * step(0.55, 0.1, d), (0.075, 0.070, 0.066), area)
    c.rough[area] += core * 0.25
    c.fine[area] -= core * step(0.12, 0.0, crack) * F(0.16 * MM)
    hollow = np.clip(1 - (dx * dx * F(1 / long**2) + dy * dy * F(1 / wide**2)), 0, 1)
    c.relief[area] -= hollow * F(char * 0.7 * MM)


def peg(c: Chunk, x: float, y: float) -> None:
    generator = rng("peg", x, y)
    u = generator.random(6).tolist()
    radius = 8.6 * MM + 1.0 * MM * u[0]
    near = c.window(x, y, radius * 1.3, radius * 1.3)
    if near is None:
        return
    area, dx, dy = near
    bx, by = c.x[area[1]], c.v[area[0]]
    # Whittled, not turned: a circle with flats.
    flats = [np.abs(dx * F(math.cos(t + u[1])) + dy * F(math.sin(t + u[1]))) for t in (0.0, 0.79, 1.57, 2.36)]
    d = np.maximum(np.maximum.reduce(flats) * F(1.035), np.sqrt(dx * dx + dy * dy)) * F(1 / radius)
    d = d + F(0.025) * noise("pegedge", bx, by, 0.006, 0.006)
    top = np.clip((1 - d) * F(12), 0, 1)
    turn = u[2] * 6.283
    a, b = dx * math.cos(turn) + dy * math.sin(turn), dy * math.cos(turn) - dx * math.sin(turn)
    ring = np.sqrt((a - 0.045) ** 2 + b**2) / (1.7 * MM)
    ring = ring - np.floor(ring)
    ray = np.abs((np.arctan2(b, 0.045 - a) * 60) % 1 - 0.5)
    face = (
        0.78
        + 0.35 * ring
        + 0.18 * step(0.12, 0.02, ray)
        - 0.5 * step(0.15, 0.4, noise("pegpore", bx, by, 0.0006, 0.0006)) * (ring < 0.4)
    )
    for channel, value in zip(c.colour, (0.118, 0.066, 0.031), strict=True):
        view = channel[area]
        view += (value * face - view) * top
    wedge = step(0.8 * MM, 0.5 * MM, np.abs(a - 0.3 * MM + 0.05 * b)) * (d < 0.97)
    c.tint(0.8 * wedge, (0.21, 0.125, 0.06), area)
    split = np.abs(np.abs(a - 0.3 * MM + 0.05 * b) - 0.75 * MM) < 0.2 * MM
    gap = np.maximum(
        step(0.045, 0.0, np.abs(d - 1.03) - 0.02 - 0.03 * noise("peggap", bx, by, 0.008, 0.008)),
        0.8 * split * (d < 0.97),
    )
    c.tint(0.92 * gap, (0.013, 0.010, 0.008), area)
    c.pores[area] *= 1 - top
    c.fine[area] -= gap * F(0.22 * MM)
    c.relief[area] += top * F((0.15 + 0.35 * u[3]) * MM) + top * dx * F((u[4] - 0.5) * 0.04)
    c.rough[area] += top * 0.14


def crack(c: Chunk, check: Check) -> None:
    i0, i1 = np.searchsorted(c.x, (check.x0, check.x1))
    rows = np.nonzero(np.abs(c.v - check.y) < 0.035)[0]
    if i0 >= i1 or not len(rows):
        return
    area = (slice(rows[0], rows[-1] + 1), slice(i0, i1))
    x = c.x[i0:i1]
    along = (x - F(check.x0)) * F(1 / (check.x1 - check.x0))
    rise, fall = along / max(check.wide, 0.001), (1 - along) / max(1 - check.wide, 0.001)
    width = np.clip(np.minimum(rise, fall), 0, 1)
    width = np.sqrt(width) * F(check.width) * (1 + 0.35 * noise("crackwidth", x, np.zeros(1), 0.012, 1)[0])
    line = c.across[area] - F(check.y - (c.board.y0 + c.board.y1) / 2)
    line = (
        line
        + F(1.0 * MM) * noise("crackpath", x, np.zeros(1), 0.035, 1)[0]
        + F(0.25 * MM) * noise("crackpath2", x, np.zeros(1), 0.004, 1)[0]
    )
    line = np.abs(line)
    half = np.maximum(width / 2, F(0.05 * MM))
    gap = np.clip((half - line) * F(1 / c.board.texel) + F(0.5), 0, 1) * np.clip(width * F(1 / (0.15 * MM)), 0, 1)
    shoulder = np.clip(1 - line * F(1 / (3 * MM)), 0, 1)
    c.relief[area] -= shoulder * shoulder * width * F(0.25)
    c.tint(0.55 * step(1.8 * MM, 0.0, line - half) * np.minimum(width / MM, 1), DIRT, area)
    c.tint(gap, (0.010, 0.008, 0.006), area)
    c.fine[area] -= gap * F(0.30 * MM)
    c.rough[area] += gap * 0.3


# ---------------------------------------------------------------- maps and mesh

PAD = 8
RANGE = 1.4 * MM  # height map span
VERSION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]


def settle(c: Chunk) -> None:
    """Dirt collects in whatever lies below its surroundings, and hands polish what stands proud."""
    height = c.relief + c.fine
    reach = max(2, round(0.8 * MM / c.board.texel))
    padded = np.pad(height, reach, mode="edge")
    rows, columns = height.shape
    around = np.zeros_like(height)
    for j, i in ((0, 1), (2, 1), (1, 0), (1, 2), (0, 0), (2, 2), (0, 2), (2, 0)):
        around += padded[j * reach : j * reach + rows, i * reach : i * reach + columns]
    offset = height - around / 8
    c.tint(0.50 * np.clip(-offset / (0.16 * MM) - 0.05, 0, 1), DIRT)
    proud = np.clip(offset / (0.10 * MM), 0, 1)
    c.shade(1 + 0.12 * proud)
    c.rough -= 0.06 * proud


def png(path: Path, pixels: np.ndarray) -> None:
    """8-bit RGBA or 16-bit grey, first row at the bottom."""
    rows, columns = pixels.shape[:2]
    depth, kind = (8, 6) if pixels.ndim == 3 else (16, 0)
    data = pixels[::-1].astype(">u2" if depth == 16 else np.uint8).reshape(rows, -1).view(np.uint8)
    lines = np.zeros((rows, data.shape[1] + 1), np.uint8)
    lines[:, 1:] = data
    blocks = [b"\x89PNG\r\n\x1a\n"]
    header = struct.pack(">IIBBBBB", columns, rows, depth, kind, 0, 0, 0)
    for tag, body in ((b"IHDR", header), (b"IDAT", zlib.compress(lines.tobytes(), 1)), (b"IEND", b"")):
        blocks += [struct.pack(">I", len(body)), tag, body, struct.pack(">I", zlib.crc32(tag + body))]
    partial = path.with_name(f"{path.name}.{os.getpid()}")
    partial.write_bytes(b"".join(blocks))
    os.replace(partial, path)


def coarse(relief: np.ndarray, stride: int) -> np.ndarray:
    """Mesh heights: the relief around every stride-th texel."""
    reach = stride // 3
    padded = np.pad(relief, reach, mode="edge")
    rows, columns = relief.shape
    total = sum(
        padded[j : j + rows, i : i + columns][::stride, ::stride]
        for j in (0, reach, 2 * reach)
        for i in (0, reach, 2 * reach)
    )
    return np.asarray(total) * F(1 / 9)


def spread(heights: np.ndarray, stride: int, rows: slice, columns: int) -> np.ndarray:
    """Mesh heights interpolated back to texels, for some rows."""

    def split(count: np.ndarray, limit: int):
        cell = np.minimum(count // stride, limit - 2)
        return cell, ((count - cell * stride) / stride).astype(F)

    j, fj = split(np.arange(rows.start, rows.stop), heights.shape[0])
    i, fi = split(np.arange(columns), heights.shape[1])
    lines = heights[:, i] * (1 - fi) + heights[:, i + 1] * fi
    return lines[j] * (1 - fj[:, None]) + lines[j + 1] * fj[:, None]


def paint(board: Board) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Colour with roughness in alpha, height map, and mesh heights in metres."""
    x, s = board.axes()
    rows, columns = board.size
    colour = np.empty((rows, columns, 4), np.uint8)
    relief, fine = np.empty((rows, columns), F), np.empty((rows, columns), F)

    def band(first: int) -> None:
        last = min(first + 256, columns)
        low, high = max(first - PAD, 0), min(last + PAD, columns)
        chunk = Chunk(board, x[low:high], s)
        use(chunk)
        settle(chunk)
        inner = slice(first - low, last - low)
        colour[:, first:last] = pack(chunk)[:, inner]
        relief[:, first:last], fine[:, first:last] = chunk.relief[:, inner], chunk.fine[:, inner]

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        list(pool.map(band, range(0, columns, 256)))
    heights = coarse(relief, board.stride)
    level = np.empty((rows, columns), np.uint16)
    for first in range(0, rows, 256):
        part = slice(first, min(first + 256, rows))
        rest = relief[part] + fine[part] - spread(heights, board.stride, part, columns)
        level[part] = np.clip(rest / RANGE + 0.5, 0, 1) * 65535 + 0.5
    for tables in (lattice, shifts):  # 1 MB per noise, and the next board has its own
        tables.cache_clear()
    return colour, level, heights


def painted(name: str, boards: tuple[Board, ...]) -> tuple[Path, Path, list[np.ndarray]]:
    """Maps for boards stacked in one picture, kept on disk so that a rebuild on the same machine is quick."""
    stem = f"bench-{name}-{VERSION}"
    files = [kit.CACHE / f"{stem}-{kind}" for kind in ("colour.png", "height.png", "mesh.npz")]
    if not all(f.exists() for f in files):
        kit.CACHE.mkdir(parents=True, exist_ok=True)
        colours, levels, heights = zip(*(paint(board) for board in boards), strict=True)
        png(files[0], np.concatenate(colours))
        png(files[1], np.concatenate(levels))
        partial = kit.CACHE / f"{stem}-{os.getpid()}.npz"
        np.savez(partial, *heights)
        os.replace(partial, files[2])
    with np.load(files[2]) as stored:
        return files[0], files[1], [stored[key] for key in stored.files]


def oak(name: str, colour: Path, height: Path, gain: float = 1.0) -> bpy.types.Material:
    """The painted maps plus fibre detail finer than a texel."""
    material, shader = kit.principled(name, Specular_IOR_Level=0.18)
    tree = material.node_tree
    link, new = tree.links.new, tree.nodes.new
    picture, relief = new("ShaderNodeTexImage"), new("ShaderNodeTexImage")
    picture.image, relief.image = kit.image(colour), kit.image(height, data=True)
    picture.image.alpha_mode = "CHANNEL_PACKED"
    picture.extension = relief.extension = "EXTEND"
    relief.interpolation = "Cubic"
    place, stretch, fibre = new("ShaderNodeTexCoord"), new("ShaderNodeMapping"), new("ShaderNodeTexNoise")
    stretch.inputs["Scale"].default_value = (130, 3600, 3600)
    fibre.inputs["Scale"].default_value, fibre.inputs["Detail"].default_value = 1.0, 1.0
    link(place.outputs["Object"], stretch.inputs["Vector"])
    link(stretch.outputs["Vector"], fibre.inputs["Vector"])
    vary = new("ShaderNodeMapRange")
    vary.inputs["To Min"].default_value, vary.inputs["To Max"].default_value = 0.72 * gain, 1.28 * gain
    link(fibre.outputs["Fac"], vary.inputs["Value"])
    tone = new("ShaderNodeVectorMath")
    tone.operation = "SCALE"
    link(picture.outputs["Color"], tone.inputs["Vector"])
    link(vary.outputs["Result"], tone.inputs["Scale"])
    link(tone.outputs["Vector"], shader.inputs["Base Color"])
    link(picture.outputs["Alpha"], shader.inputs["Roughness"])
    small, large = new("ShaderNodeBump"), new("ShaderNodeBump")
    small.inputs["Distance"].default_value, large.inputs["Distance"].default_value = 0.012 * MM, RANGE
    link(fibre.outputs["Fac"], small.inputs["Height"])
    link(relief.outputs["Color"], large.inputs["Height"])
    link(small.outputs["Normal"], large.inputs["Normal"])
    link(large.outputs["Normal"], shader.inputs["Normal"])
    return material


def surface(
    name: str, points: np.ndarray, quads: np.ndarray, uv: np.ndarray, extra: Sequence[tuple[list[int], int]] = ()
) -> bpy.types.Mesh:
    """A smooth mesh from arrays. `uv` belongs to vertices; `extra` adds (polygon, material index), flat shaded."""
    mesh = bpy.data.meshes.new(name)
    corners = np.concatenate([quads.ravel(), *[np.asarray(p) for p, _ in extra]]).astype(np.int32)
    sizes = np.concatenate([np.full(len(quads), 4), [len(p) for p, _ in extra]]).astype(np.int32)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", points.astype(F).ravel())
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", corners)
    mesh.polygons.add(len(sizes))
    mesh.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    mesh.polygons.foreach_set(
        "material_index", np.concatenate([np.zeros(len(quads)), [m for _, m in extra]]).astype(np.int32)
    )
    mesh.update(calc_edges=True)
    mesh.polygons.foreach_set("use_smooth", np.arange(len(sizes)) < len(quads))
    layer = mesh.uv_layers.new(name="UVMap")
    layer.uv.foreach_set("vector", uv[corners].astype(F).ravel())
    return mesh


def grid(rows: int, columns: int) -> np.ndarray:
    corner = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).ravel()
    return np.stack([corner, corner + 1, corner + columns + 1, corner + columns], 1)


ENDS = 7 * MM  # wear radius of the sawn ends


def top(collection: bpy.types.Collection) -> dict[str, tuple[Board, np.ndarray]]:
    """The four boards. Returns their mesh heights for things that lie on them."""
    heights = {}
    caps = end_grain(placed=True)
    for board in TOP:
        colour, height, (relief,) = painted(board.name, (board,))
        rows, columns = relief.shape
        x, s = board.axes()
        x, s = x[:: board.stride], s[:: board.stride]
        flat = np.abs(board.section(s)[:, 3] - 1) < 1e-9
        relief = relief - F(relief[flat].astype(np.float64).mean())
        heights[board.name] = (board, relief)
        inset = np.clip(ENDS - np.minimum(x - x[0], x[-1] - x), 0, ENDS)
        out = relief - (ENDS - np.sqrt(ENDS**2 - inset**2))
        section = board.section(s)
        points = np.empty((rows, columns, 3))
        points[..., 0] = x
        points[..., 1] = section[:, 0, None] + section[:, 2, None] * out
        points[..., 2] = BENCH + section[:, 1, None] + section[:, 3, None] * out
        # Sides without a map run down to the underside.
        floor = BENCH - max(board.drops)
        shape = board.size
        u = (np.arange(columns) * board.stride + 0.5) / shape[1]
        v = (np.arange(rows) * board.stride + 0.5) / shape[0]
        uv = np.stack(np.broadcast_arrays(u, v[:, None]), -1).reshape(-1, 2)
        below = points[[0, -1]].copy()
        below[..., 2] = floor
        points = np.concatenate([below[:1], points, below[1:]]).reshape(-1, 3)
        uv = np.concatenate([uv[:columns], uv, uv[-columns:]])
        faces = grid(rows + 2, columns)
        under = np.arange(columns - 1)
        last = (rows + 1) * columns
        faces = np.concatenate([faces, np.stack([last + under, last + under + 1, under + 1, under], 1)])
        rims = [[r * columns for r in range(rows + 2)][::-1], [r * columns + columns - 1 for r in range(rows + 2)]]
        mesh = surface(f"Bench board {board.name}", points, faces, uv, [(rims[0], 1), (rims[1], 1)])
        mesh.materials.append(oak(f"Bench oak {board.name}", colour, height))
        mesh.materials.append(caps)
        kit.add(collection, mesh.name, mesh)
    return heights


@cache
def end_picture() -> tuple[Path, float, float]:
    """Rings and rays of the four logs, seen on their sawn ends at x = 1.05. Returns the file and its size in metres."""
    texel = 0.5 * MM
    across = np.arange(-0.385, 0.485, texel).astype(F)
    up = np.arange(-0.064, 0.004, texel).astype(F)
    colour, rough = np.empty((3, len(up), len(across)), F), np.full((len(up), len(across)), 0.75, F)
    for board in TOP:
        i0, i1 = np.searchsorted(across, (board.y0 if board.y0 > -0.37 else -1, board.y1 if board.y1 < 0.47 else 1))
        y = across[i0:i1]
        wave = 0.0045 * noise(f"{board.name}-drift", np.full(1, RIGHT), y, 0.42, 0.2)[:, 0]
        ry = y - (board.y0 + board.y1) / 2 + wave - board.pith[0] - board.tilt[0]
        rz = up[:, None] - board.pith[1] - board.tilt[1]
        radius = np.sqrt(ry**2 + rz**2)
        starts, shares, tones = rings(board.name, board.ring)
        year = np.interp(radius.ravel(), starts, np.arange(len(starts))).reshape(radius.shape)
        index = year.astype(int)
        early = np.clip(1 - (year - index) / shares[index], 0, 1)
        ray = np.abs((np.arctan2(ry, rz) * 110 + 0.3 * noise("endray", y, up, 0.01, 0.01)) % 1 - 0.5)
        tone = (
            tones[index]
            * (1 + 0.2 * noise("endcloud", y, up, 0.03, 0.02))
            * (1 - 0.45 * early)
            * (1 + 0.25 * step(0.09, 0.02, ray))
        )
        for channel, value in zip(colour, (0.095, 0.054, 0.027), strict=True):
            channel[:, i0:i1] = value * tone
    pixels = np.empty((*rough.shape, 4), np.uint8)
    for i in range(3):
        pixels[..., i] = SRGB[(np.clip(colour[i], 0, 1) * 4095).astype(int)]
    pixels[..., 3] = 190
    path = kit.CACHE / f"bench-ends-{VERSION}.png"
    if not path.exists():
        kit.CACHE.mkdir(parents=True, exist_ok=True)
        png(path, pixels)
    return path, len(across) * texel, len(up) * texel


def end_grain(placed: bool) -> bpy.types.Material:
    """Sawn ends. `placed` puts the picture where the bench is; otherwise the UV map does."""
    path, wide, tall = end_picture()
    material, shader = kit.principled("Bench end grain", Roughness=0.72)
    tree = material.node_tree
    picture = tree.nodes.new("ShaderNodeTexImage")
    picture.image = kit.image(path)
    picture.image.alpha_mode = "CHANNEL_PACKED"
    tree.links.new(picture.outputs["Color"], shader.inputs["Base Color"])
    if not placed:
        return material
    place = tree.nodes.new("ShaderNodeNewGeometry")
    split, join = tree.nodes.new("ShaderNodeSeparateXYZ"), tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(place.outputs["Position"], split.inputs["Vector"])
    for axis, target, low, size in (("Y", "X", -0.385, wide), ("Z", "Y", BENCH - 0.064, tall)):
        scale = tree.nodes.new("ShaderNodeMapRange")
        scale.inputs["From Min"].default_value, scale.inputs["From Max"].default_value = float(low), float(low + size)
        tree.links.new(split.outputs[axis], scale.inputs["Value"])
        tree.links.new(scale.outputs["Result"], join.inputs[target])
    tree.links.new(join.outputs["Vector"], picture.inputs["Vector"])
    return material


# ---------------------------------------------------------------- joinery, pots and other solid things

STOCK_WIDTH, STOCK_LENGTH = 0.36, 2.4
STOCK = tuple(
    Board(
        f"stock{i}",
        0.0,
        STOCK_WIDTH,
        (0.002, 0.002),
        (0.002, 0.002),
        0.8 * MM,
        5,
        pith,
        tilt,
        ring,
        (tone, tone * 0.96, tone * 0.90),
        knots,
        (),
        0.0,
        STOCK_LENGTH,
        False,
    )
    for i, (pith, tilt, ring, tone, knots) in enumerate(
        (
            ((0.02, -0.08), (0.01, 0.02), 2.2 * MM, 0.80, (Knot(0.55, 0.12, 0.014), Knot(1.62, 0.25, 0.011))),
            ((-0.26, -0.03), (0.02, -0.02), 1.6 * MM, 0.72, (Knot(1.1, 0.2, 0.007),)),
            ((0.17, -0.10), (-0.02, 0.03), 2.6 * MM, 0.86, (Knot(0.9, 0.09, 0.016), Knot(2.0, 0.28, 0.009))),
        )
    )
)


class Solid:
    """Collects parts of several materials into one mesh."""

    def __init__(self, name: str, materials: list[bpy.types.Material]):
        self.name, self.materials = name, materials
        self.sawn = next((i for i, m in enumerate(materials) if m.name.startswith("Bench end grain")), 0)
        self.points: list[tuple] = []
        self.faces: list[tuple] = []
        self.uvs: list[tuple] = []
        self.kinds: list[int] = []
        self.flat: list[bool] = []

    def face(self, corners: tuple, uvs: tuple, material: int, flat: bool = False) -> None:
        self.faces.append(corners)
        self.uvs += uvs
        self.kinds.append(material)
        self.flat.append(flat)

    def rings(
        self, sections: list[list[Vector]], material: int, uv=None, ends: bool = True, closed: bool = True
    ) -> int:
        """Skin a stack of equal sections. `uv(ring, step, face)` maps corners. Returns the first point's index."""
        first, count = len(self.points), len(sections[0])
        for section in sections:
            self.points += [tuple(p) for p in section]
        uv = uv or (lambda ring, step, _: (step / count, ring / max(1, len(sections) - 1)))
        for j in range(len(sections) - 1):
            for i in range(count if closed else count - 1):
                k = (i + 1) % count
                a, b = first + j * count, first + (j + 1) * count
                self.face(
                    (a + i, a + k, b + k, b + i),
                    (uv(j, i, i), uv(j, i + 1, i), uv(j + 1, i + 1, i), uv(j + 1, i, i)),
                    material,
                )
        if ends:
            last = first + (len(sections) - 1) * count
            for ring, order in ((0, range(count - 1, -1, -1)), (len(sections) - 1, range(count))):
                start = first if ring == 0 else last
                self.face(tuple(start + i for i in order), tuple(uv(ring, i, i) for i in order), material, True)
        return first

    def beam(
        self,
        key: str,
        start,
        end,
        width: float,
        depth: float,
        up=(0, 0, 1),
        bevel: float = 0.004,
        bend: float = 0.0015,
        taper: float = 1.0,
        material: int = 0,
    ) -> None:
        """A sawn or hewn oak member from start to end. `depth` is measured along `up`, `width` across it."""
        generator = rng("beam", key)
        start, end = Vector(start), Vector(end)
        axis = (end - start).normalized()
        side = axis.cross(Vector(up)).normalized()
        rise = side.cross(axis)
        length = (end - start).length
        edge = min(bevel / length, 0.2)
        stations = [0.0, *np.linspace(edge, 1 - edge, max(2, int(length / 0.07))).tolist(), 1.0]
        drift = [np.interp(stations, np.linspace(0, 1, n), generator.random(n) - 0.5).tolist() for n in (5, 4)]
        sections = []
        for j, t in enumerate(stations):
            scale = 1 + (taper - 1) * t
            inset = 0.7 * bevel if t in (0.0, 1.0) else 0.0
            centre = start + axis * (length * t) + (side * drift[0][j] + rise * drift[1][j]) * (2 * bend)
            w, d = width / 2 * scale - inset, depth / 2 * scale - inset
            b = bevel * (0.8 + 0.6 * float(generator.random()))
            section = []
            # Three points round each corner, in the order left, top, right, bottom.
            for sw, sd in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
                here = [(sw * w, sd * (d - b)), (sw * (w - 0.3 * b), sd * (d - 0.3 * b)), (sw * (w - b), sd * d)]
                section += here[::-1] if sw * sd > 0 else here
            sections.append([centre + side * a + rise * c for a, c in section])
        piece, u0 = int(generator.integers(3)), float(generator.random()) * max(0.01, STOCK_LENGTH - length - 0.05)
        widths = (depth, width, depth, width)
        lanes = [0.01 + float(generator.random()) * max(0.0, STOCK_WIDTH - w - 0.02) for w in widths]
        marks = np.cumsum([0] + [0.1, 0.1, 0.8] * 4)

        def uv(ring: int, step: int, face: int) -> tuple[float, float]:
            # Steps 0..1 round a corner; the third step crosses a face. Corners go to the face after them.
            side_index = face // 3
            part = (float(marks[step]) - side_index) * widths[side_index]
            return (u0 + length * stations[ring]) / STOCK_LENGTH, (piece + (lanes[side_index] + part) / STOCK_WIDTH) / 3

        first = self.rings(sections, material, uv, ends=False)
        _, wide, tall = end_picture()
        shift = 0.15 + 0.7 * float(generator.random())
        for ring, order in ((0, range(11, -1, -1)), (len(sections) - 1, range(12))):  # sawn ends
            offsets = [sections[ring][i] - (start if ring == 0 else end) for i in order]
            spots = tuple((shift + o.dot(side) / wide, 0.5 + 0.7 * o.dot(rise) / tall) for o in offsets)
            self.face(tuple(first + ring * 12 + i for i in order), spots, self.sawn, True)

    def turned(
        self,
        key: str,
        base,
        profile: list[tuple[float, float]],
        material: int,
        steps: int = 40,
        wobble: float = 0.004,
        lean: Matrix | None = None,
        squash: float = 1.0,
    ) -> None:
        """Turn (radius, height) pairs about a vertical axis at `base`, slightly out of true."""
        generator = rng("turned", key)
        phase, amount = generator.random(3) * 6.283, generator.random(3) * wobble
        base = Vector(base)
        sections = []
        for radius, height in profile:
            section = []
            for i in range(steps):
                a = 2 * math.pi * i / steps
                r = max(radius, 0.0002) * (
                    1 + sum(float(amount[k]) * math.sin((k + 2) * a + float(phase[k]) + height * 9) for k in range(3))
                )
                p = Vector((r * math.cos(a), r * math.sin(a) * squash, height))
                section.append(base + (lean @ p if lean else p))
            sections.append(section)
        self.rings(sections, material)

    def tube(self, points: list, radius, material: int, steps: int = 10, flat: float = 1.0) -> None:
        """A tube through points; `radius` is a number or a function of 0..1, `flat` squeezes the section."""
        points = [Vector(p) for p in points]
        sections = []
        side = None
        for j, p in enumerate(points):
            along = (points[min(j + 1, len(points) - 1)] - points[max(j - 1, 0)]).normalized()
            guess = side if side else (Vector((0, 0, 1)) if abs(along.z) < 0.9 else Vector((1, 0, 0)))
            side = (guess - along * guess.dot(along)).normalized()
            other = along.cross(side)
            r = radius(j / (len(points) - 1)) if callable(radius) else radius
            sections.append(
                [
                    p
                    + side * (r * math.cos(2 * math.pi * i / steps))
                    + other * (r * flat * math.sin(2 * math.pi * i / steps))
                    for i in range(steps)
                ]
            )
        self.rings(sections, material)

    def finish(self, collection: bpy.types.Collection) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(self.name)
        mesh.from_pydata(self.points, [], self.faces)
        mesh.polygons.foreach_set("material_index", self.kinds)
        mesh.polygons.foreach_set("use_smooth", [not f for f in self.flat])
        layer = mesh.uv_layers.new(name="UVMap")
        layer.uv.foreach_set("vector", np.asarray(self.uvs, F).ravel())
        for material in self.materials:
            mesh.materials.append(material)
        return kit.add(collection, self.name, mesh)


def curve(points: list, count: int) -> list[Vector]:
    """A smooth line through points (Catmull-Rom)."""
    points = [Vector(p) for p in points]
    points = [2 * points[0] - points[1], *points, 2 * points[-1] - points[-2]]
    out = []
    for n in range(count):
        t = n / (count - 1) * (len(points) - 3)
        i = min(int(t), len(points) - 4)
        t -= i
        a, b, c, d = points[i : i + 4]
        out.append(
            0.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t)
        )
    return out


def stock_oak() -> bpy.types.Material:
    colour, height, _ = painted("stock", STOCK)
    return oak("Old oak", colour, height, 0.85)


def varied(
    name: str, colour: tuple, other: tuple, scale: float, rough: tuple[float, float], bump: float = 0.0, **inputs
) -> bpy.types.Material:
    """Two colours and two roughnesses mixed by noise, with optional relief in metres."""
    material, shader = kit.principled(name, **inputs)
    tree = material.node_tree
    link, new = tree.links.new, tree.nodes.new
    place, patches = new("ShaderNodeTexCoord"), new("ShaderNodeTexNoise")
    (
        patches.inputs["Scale"].default_value,
        patches.inputs["Detail"].default_value,
        patches.inputs["Roughness"].default_value,
    ) = (scale, 5, 0.65)
    link(place.outputs["Object"], patches.inputs["Vector"])
    ramp = new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.36, 0.64
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*colour, 1), (*other, 1)
    link(patches.outputs["Fac"], ramp.inputs["Fac"])
    link(ramp.outputs["Color"], shader.inputs["Base Color"])
    span = new("ShaderNodeMapRange")
    span.inputs["From Min"].default_value, span.inputs["From Max"].default_value = 0.3, 0.7
    span.inputs["To Min"].default_value, span.inputs["To Max"].default_value = rough
    link(patches.outputs["Fac"], span.inputs["Value"])
    link(span.outputs["Result"], shader.inputs["Roughness"])
    if bump:
        relief = new("ShaderNodeBump")
        relief.inputs["Distance"].default_value = bump
        link(patches.outputs["Fac"], relief.inputs["Height"])
        link(relief.outputs["Normal"], shader.inputs["Normal"])
    return material


IRON: dict[str, Any] = {
    "colour": (0.055, 0.050, 0.046),
    "other": (0.105, 0.070, 0.048),
    "scale": 60,
    "rough": (0.42, 0.75),
    "bump": 0.0008,
    "Metallic": 0.55,
}


def legs(collection: bpy.types.Collection, wood: bpy.types.Material, ends: bpy.types.Material) -> None:
    """Two trestles: foot, post, head and braces, tied by a wedged stretcher."""
    frame = Solid("Bench trestles", [wood, ends])
    for side in (-1, 1):
        x = 0.90 * side
        frame.beam(f"foot{side}", (x, -0.31, 0.043), (x, 0.41, 0.043), 0.085, 0.085, bevel=0.007)
        frame.beam(f"head{side}", (x, -0.345, 0.705), (x, 0.445, 0.705), 0.080, 0.070, bevel=0.006)
        frame.beam(f"post{side}", (x, 0.05, 0.075), (x, 0.05, 0.680), 0.215, 0.052, up=(1, 0, 0), bevel=0.006)
        for way in (-1, 1):
            frame.beam(
                f"brace{side}{way}",
                (x, 0.05 + 0.09 * way, 0.40),
                (x, 0.05 + 0.30 * way, 0.685),
                0.048,
                0.055,
                up=(1, 0, 0),
                bevel=0.005,
            )
            frame.beam(
                f"pin{side}{way}",
                (x - 0.034, 0.05 + 0.06 * way, 0.055),
                (x + 0.050, 0.05 + 0.06 * way, 0.055),
                0.013,
                0.013,
                bevel=0.003,
            )
        frame.beam(
            f"wedge{side}",
            (x + 0.045 * side, 0.05, 0.235),
            (x + 0.047 * side, 0.05, 0.415),
            0.030,
            0.020,
            up=(1, 0, 0),
            bevel=0.003,
            taper=1.35,
        )
    frame.beam("stretcher", (-1.0, 0.05, 0.325), (1.0, 0.05, 0.325), 0.036, 0.110, bevel=0.006, bend=0.003)
    frame.beam("batten", (-0.492, -0.335, 0.707), (-0.492, 0.435, 0.707), 0.085, 0.064, bevel=0.007)
    frame.finish(collection)


def stool(collection: bpy.types.Collection, wood: bpy.types.Material, ends: bpy.types.Material) -> None:
    """A three-legged stool: a thick seat hollowed by use, with whittled legs wedged through it."""
    centre, height, radius = Vector((0.47, 2.27, 0.0)), 0.500, 0.170
    generator = rng("stool")
    seat = Solid("Stool", [wood, ends])
    phase = (generator.random(4) * 6.283).tolist()
    profile = [
        (0.80, -0.044),
        (0.93, -0.043),
        (0.985, -0.034),
        (1.0, -0.020),
        (0.995, -0.008),
        (0.965, -0.001),
        (0.92, 0.0),
    ]
    profile += [(r, -0.011 * (1 - (r / 0.92) ** 2)) for r in (0.8, 0.64, 0.46, 0.28, 0.1, 0.001)]
    sections = []
    for reach, z in profile:
        ring = []
        for i in range(72):
            a = 2 * math.pi * i / 72
            r = (
                radius
                * reach
                * (
                    1
                    + 0.018 * math.sin(2 * a + phase[0])
                    + 0.010 * math.sin(3 * a + phase[1])
                    + 0.006 * math.sin(7 * a + phase[2])
                )
            )
            ring.append(
                centre
                + Vector((r * math.cos(a), r * math.sin(a), height + z + 0.0012 * reach * math.sin(4 * a + phase[3])))
            )
        sections.append(ring)

    def uv(ring: int, step: int, _: int) -> tuple[float, float]:
        p = sections[ring][step % 72] - centre
        return (1.45 + p.x + 0.3 * (p.z - height)) / STOCK_LENGTH, (STOCK_WIDTH / 2 + p.y) / STOCK_WIDTH / 3

    seat.rings(sections, 0, uv)
    for i in range(3):
        a = 0.5 + 2 * math.pi * i / 3
        out = Vector((math.cos(a), math.sin(a), 0))
        head, foot = centre + out * 0.105 + Vector((0, 0, height - 0.004)), centre + out * 0.205
        seat.beam(f"stool-leg{i}", foot, head, 0.040, 0.038, up=out, bevel=0.011, bend=0.002, taper=0.74)
    seat.finish(collection)


# ---------------------------------------------------------------- the cupboard


def old_pewter() -> bpy.types.Material:
    """Dull grey metal, clouded by oxide and scored by knives."""
    material = varied("Old pewter", (0.32, 0.31, 0.29), (0.50, 0.488, 0.46), 24, (0.54, 0.35), 0.0004, Metallic=0.94)
    tree = material.node_tree
    link, new = tree.links.new, tree.nodes.new
    place, stretch, web = new("ShaderNodeTexCoord"), new("ShaderNodeMapping"), new("ShaderNodeTexVoronoi")
    stretch.inputs["Rotation"].default_value, stretch.inputs["Scale"].default_value = (0.0, 0.7, 0.0), (22, 60, 190)
    web.feature = "DISTANCE_TO_EDGE"
    line, relief = new("ShaderNodeMapRange"), new("ShaderNodeBump")
    line.inputs["From Max"].default_value = 0.035
    relief.inputs["Distance"].default_value = 0.0001
    link(place.outputs["Object"], stretch.inputs["Vector"])
    link(stretch.outputs["Vector"], web.inputs["Vector"])
    link(web.outputs["Distance"], line.inputs["Value"])
    link(line.outputs["Result"], relief.inputs["Height"])
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    link(shader.inputs["Normal"].links[0].from_socket, relief.inputs["Normal"])
    link(relief.outputs["Normal"], shader.inputs["Normal"])
    return material


def cupboard(collection: bpy.types.Collection, wood: bpy.types.Material, ends: bpy.types.Material) -> None:
    iron = varied("Wrought iron", **IRON)
    case = Solid("Cupboard", [wood, iron, ends])
    x0, x1, y0, y1 = -1.13, 0.08, 2.58, 2.98
    generator = rng("case")
    for x in (x0 + 0.032, x1 - 0.032):
        for y in (y0 + 0.032, y1 - 0.032):
            case.beam(f"stile{x:.2f}{y:.2f}", (x, y, 0.0), (x, y, 1.90), 0.064, 0.064, up=(0, 1, 0), bevel=0.006)
        for i in range(2):
            y = y0 + 0.13 + 0.17 * i
            case.beam(f"side{x:.2f}{i}", (x, y, 0.10), (x, y, 1.88), 0.168, 0.018, up=(1, 0, 0), bevel=0.003)
    for i in range(6):  # back boards
        x = x0 + 0.115 + i * 0.196
        case.beam(f"back{i}", (x, y1 - 0.03, 0.08), (x, y1 - 0.03, 1.88), 0.192, 0.016, up=(0, 1, 0), bevel=0.004)
    for name, z, depth in (
        ("sill", 0.10, 0.075),
        ("waist", 0.765, 0.060),
        ("shelf1", 1.145, 0.030),
        ("shelf2", 1.475, 0.030),
        ("lintel", 1.86, 0.075),
    ):
        case.beam(
            f"{name}-front",
            (x0 + 0.05, y0 + 0.024, z),
            (x1 - 0.05, y0 + 0.024, z),
            0.040,
            depth,
            bevel=0.005,
            bend=0.002,
        )
        for i in range(2):
            y = y0 + 0.13 + 0.175 * i
            case.beam(
                f"{name}{i}",
                (x0 + 0.03, y, z + depth / 2 - 0.013),
                (x1 - 0.03, y, z + depth / 2 - 0.013),
                0.172,
                0.024,
                bevel=0.003,
                bend=0.002,
            )
    case.beam("cornice", (x0 - 0.03, y0 + 0.01, 1.915), (x1 + 0.03, y0 + 0.01, 1.915), 0.085, 0.045, bevel=0.013)
    case.beam("roof", (x0 - 0.01, y0 + 0.23, 1.915), (x1 + 0.01, y0 + 0.23, 1.915), 0.36, 0.024, bevel=0.004)
    middle = (x0 + x1) / 2
    case.beam("muntin", (middle, y0 + 0.03, 0.12), (middle, y0 + 0.03, 0.75), 0.055, 0.050, up=(0, 1, 0), bevel=0.005)
    for side in (-1, 1):  # doors of two boards on long strap hinges; the right one stands ajar
        width = 0.500
        hinge = Vector((middle + side * 0.535, y0 + 0.004, 0))
        turn = Matrix.Rotation(math.radians(17.0) if side > 0 else math.radians(-1.0), 4, "Z")
        for i in range(2):
            a = hinge + turn @ Vector((-side * (0.125 + 0.250 * i), 0, 0.147))
            case.beam(
                f"door{side}{i}", a, a + Vector((0, 0, 0.580)), 0.246, 0.026, up=turn @ Vector((0, 1, 0)), bevel=0.004
            )
        for z in (0.245, 0.625):
            points = [hinge + turn @ Vector((-side * s, -0.016, z)) for s in (-0.03, 0.05, 0.15, 0.25, 0.34, 0.40)]
            case.tube(points, lambda t: 0.021 - 0.010 * t, 1, 8, 0.16)
            tip = points[-1]
            for lobe in (-0.9, 0.0, 0.9):  # split and curled end
                bend = Vector((-side * math.cos(lobe), 0, math.sin(lobe)))
                case.tube(
                    [tip, tip + turn @ (bend * 0.022), tip + turn @ (bend * 0.040 + Vector((0, 0, 0.012 * lobe)))],
                    lambda t: 0.010 - 0.006 * t,
                    1,
                    8,
                    0.3,
                )
            for s in (0.03, 0.13, 0.23, 0.33):
                case.turned(
                    f"rivet{side}{z}{s}",
                    hinge + turn @ Vector((-side * s, -0.019, z)),
                    [(0.0075, 0.0), (0.006, 0.003), (0.001, 0.005)],
                    1,
                    8,
                    lean=Matrix.Rotation(math.radians(90), 3, "X"),
                )
        ring = hinge + turn @ Vector((-side * (width - 0.055), -0.020, 0.45))
        loop = [
            ring + turn @ Vector((0.026 * math.sin(a), -0.004 - 0.004 * math.cos(a), 0.026 * math.cos(a) - 0.026))
            for a in np.linspace(0, 6.283, 20).tolist()
        ]
        case.tube(loop, 0.0035, 1, 8)
        case.turned(
            f"rose{side}",
            ring + Vector((0, 0.004, 0)),
            [(0.024, 0.0), (0.021, 0.003), (0.006, 0.006), (0.005, 0.012), (0.001, 0.013)],
            1,
            16,
            lean=Matrix.Rotation(math.radians(90), 3, "X"),
        )
    case.finish(collection)
    load(collection, iron, generator)


def load(collection: bpy.types.Collection, iron: bpy.types.Material, generator: np.random.Generator) -> None:
    pewter = old_pewter()
    grey = varied("Salt-grey stoneware", (0.40, 0.33, 0.25), (0.47, 0.30, 0.17), 9, (0.35, 0.6), 0.0005)
    red = varied("Lead-glazed redware", (0.235, 0.075, 0.028), (0.33, 0.135, 0.040), 14, (0.10, 0.28), 0.0006)
    dark = varied("Smoked greyware", (0.050, 0.046, 0.043), (0.115, 0.105, 0.095), 12, (0.45, 0.7), 0.0006)
    green = varied("Copper-green glaze", (0.045, 0.095, 0.030), (0.13, 0.155, 0.045), 16, (0.10, 0.25), 0.0006)
    maple = varied("Turned maple", (0.30, 0.165, 0.070), (0.38, 0.23, 0.11), 20, (0.35, 0.55), 0.0002)
    calf = varied("Calf binding", (0.125, 0.045, 0.020), (0.200, 0.085, 0.036), 30, (0.35, 0.65), 0.0006)
    tawed = varied("Alum-tawed binding", (0.42, 0.33, 0.21), (0.52, 0.43, 0.30), 22, (0.55, 0.8), 0.0005)
    crimson = varied("Dyed binding", (0.150, 0.018, 0.014), (0.215, 0.035, 0.022), 26, (0.4, 0.65), 0.0005)
    leaves = varied("Parchment edges", (0.40, 0.32, 0.20), (0.55, 0.46, 0.32), 120, (0.7, 0.9), 0.0008)
    linen = varied("Linen", (0.52, 0.47, 0.38), (0.62, 0.57, 0.48), 18, (0.85, 0.95), 0.0010, Sheen_Weight=0.15)
    skin = varied("Onion skin", (0.36, 0.135, 0.038), (0.50, 0.24, 0.080), 45, (0.25, 0.5), 0.0004)
    straw = varied("Straw", (0.30, 0.215, 0.095), (0.42, 0.32, 0.16), 70, (0.6, 0.85), 0.0010)
    herb = varied("Dried herbs", (0.075, 0.085, 0.034), (0.150, 0.140, 0.062), 50, (0.75, 0.95), 0.0010)
    brass = varied("Brass", (0.60, 0.40, 0.14), (0.74, 0.53, 0.22), 40, (0.22, 0.45), 0.0002, Metallic=1.0)
    materials = [
        pewter,
        grey,
        red,
        dark,
        green,
        maple,
        calf,
        tawed,
        crimson,
        leaves,
        linen,
        skin,
        straw,
        herb,
        brass,
        iron,
    ]
    names = [
        "pewter",
        "grey",
        "red",
        "dark",
        "green",
        "maple",
        "calf",
        "tawed",
        "crimson",
        "leaves",
        "linen",
        "skin",
        "straw",
        "herb",
        "brass",
        "iron",
    ]
    kind = {name: i for i, name in enumerate(names)}
    goods = Solid("Cupboard load", materials)
    low, mid, high = 0.795, 1.160, 1.490

    def plate(x: float, y: float, z: float, radius: float, lean: float, yaw: float = 0.0) -> None:
        """A cast and hammered plate on edge: flat well, short bouge, broad flat rim with a cast bead."""
        front = [(0.002, 0.0), (0.15, 0.0), (0.30, 0.0), (0.44, 0.0), (0.55, 0.0), (0.60, 0.003), (0.635, 0.018)]
        front += [
            (0.67, 0.046),
            (0.695, 0.060),
            (0.72, 0.066),
            (0.78, 0.069),
            (0.85, 0.072),
            (0.92, 0.076),
            (0.95, 0.079),
        ]
        rest = [
            (0.962, 0.089),
            (0.985, 0.091),
            (1.0, 0.080),
            (0.992, 0.064),
            (0.72, 0.052),
            (0.60, -0.014),
            (0.002, -0.014),
        ]
        marks = rng("plate", x, z)
        u = marks.random((9, 4)).tolist()
        bend = (marks.random(3) * 6.283).tolist()
        turn = Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(math.radians(90) - lean, 3, "X")
        centre = Vector((x, y, z + radius * math.cos(lean)))
        sections = []
        for reach, height in (front + rest)[::-1]:
            ring = []
            for i in range(72):
                a = 2 * math.pi * i / 72
                r = radius * reach * (1 + 0.007 * math.sin(2 * a + bend[0]) + 0.004 * math.sin(5 * a + bend[1]))
                px, py = r * math.cos(a), r * math.sin(a)
                warp = 0.010 * radius * reach * reach * (math.sin(2 * a + bend[1]) + 0.6 * math.sin(3 * a + bend[2]))
                for d in u:
                    dx, dy = px - radius * 0.95 * (2 * d[0] - 1), py - radius * 0.95 * (2 * d[1] - 1)
                    size = 0.009 + 0.018 * d[2]
                    warp -= (d[3] - 0.25) * 0.0028 / (1 + (dx * dx + dy * dy) / size**2) ** 2
                ring.append(centre + turn @ Vector((px, py, height * radius + warp)))
            sections.append(ring)
        goods.rings(sections, kind["pewter"])

    def jug(
        key: str,
        x: float,
        y: float,
        z: float,
        tall: float,
        wide: float,
        material: str,
        handle: float,
        lid: bool = False,
        neck: float = 0.52,
    ) -> None:
        shape = [
            (0.62, 0.0),
            (0.70, 0.01),
            (0.66, 0.05),
            (0.80, 0.16),
            (0.97, 0.30),
            (1.0, 0.40),
            (0.93, 0.52),
            (0.74, 0.64),
            (neck, 0.74),
            (neck * 0.94, 0.84),
            (neck * 1.02, 0.94),
            (neck * 1.12, 0.985),
            (neck * 1.08, 1.0),
        ]
        inner = [(neck * 0.94, 0.985), (neck * 0.82, 0.84), (0.6, 0.62), (0.8, 0.4), (0.01, 0.06)]
        if lid:
            inner = [
                (neck * 1.14, 1.005),
                (neck * 1.10, 1.03),
                (neck * 0.75, 1.075),
                (0.14, 1.10),
                (0.10, 1.13),
                (0.15, 1.155),
                (0.01, 1.175),
            ]
        goods.turned(key, (x, y, z), [(r * wide / 2, h * tall) for r, h in shape + inner], kind[material], 40, 0.006)
        c, s = math.cos(handle), math.sin(handle)
        path = [(neck * 0.92, 0.93), (neck + 0.42, 0.95), (1.32, 0.80), (1.36, 0.60), (1.18, 0.45), (0.93, 0.40)]
        goods.tube(
            curve([(x + r * wide / 2 * c, y + r * wide / 2 * s, z + h * tall) for r, h in path], 18),
            lambda t: wide * (0.062 - 0.018 * t),
            kind[material],
            10,
            0.6,
        )

    def book(
        key: str,
        x: float,
        y: float,
        z: float,
        size: tuple[float, float, float],
        yaw: float,
        material: str,
        upright: bool,
        lean: float = 0.0,
    ) -> None:
        """Lying flat, or upright with the spine to the room."""
        tall, deep, thick = size
        turn = Matrix.Rotation(yaw, 3, "Z")
        if upright:
            turn = turn @ Matrix.Rotation(lean, 3, "Y")
            axes = (Vector((0, 0, 1)), Vector((0, 1, 0)), Vector((1, 0, 0)))
        else:
            axes = (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
        origin = Vector((x, y, z))

        def at(a: float, b: float, c: float) -> Vector:
            return origin + turn @ (axes[0] * a + axes[1] * b + axes[2] * c)

        def slab(
            a0: float, a1: float, b0: float, b1: float, c0: float, c1: float, r: float, m: str, round_back: float = 0.0
        ) -> None:
            sections = []
            for a, inset in ((a0, r), (a0 + r, 0), (a1 - r, 0), (a1, r)):
                ring = [(b1 - inset, c0 + inset), (b1 - inset, c1 - inset)]
                for q in np.linspace(0, math.pi, 9).tolist():
                    ring.append(
                        (b0 + inset - round_back * math.sin(q), (c0 + c1) / 2 + ((c1 - c0) / 2 - inset) * math.cos(q))
                    )
                sections.append([at(a, b, c) for b, c in ring])
            goods.rings(sections, kind[m])

        board = 0.007
        slab(0.004, tall - 0.004, 0.006, deep - 0.006, board * 0.6, thick - board * 0.6, 0.002, "leaves", 0.0)
        for c0, c1 in ((0, board), (thick - board, thick)):
            slab(0, tall, 0.0, deep, c0, c1, 0.0025, material)
        spine = [
            (b, c)
            for b, c in [
                (0.006 - 0.011 * math.sin(q), thick / 2 - (thick / 2) * math.cos(q))
                for q in np.linspace(0.05, math.pi - 0.05, 10).tolist()
            ]
        ]
        ring = spine + [(b + 0.003, c) for b, c in spine[::-1]]
        goods.rings([[at(a, b, c) for b, c in ring] for a in (0.001, tall - 0.001)], kind[material])
        for a in (0.16, 0.39, 0.62, 0.85):  # raised bands
            goods.tube([at(tall * a, b - 0.001, c) for b, c in spine], 0.0028, kind[material], 6)
        for a in (0.25, 0.75):
            goods.tube(
                [
                    at(tall * a, deep - 0.012, thick + 0.001),
                    at(tall * a, deep + 0.003, thick * 0.5),
                    at(tall * a, deep - 0.012, -0.001),
                ],
                0.0045,
                kind["brass"],
                6,
                0.4,
            )

    # Bottom shelf: vessels in use.
    jug("flagon1", -0.995, 2.79, low, 0.262, 0.150, "pewter", -0.6, True)
    jug("flagon2", -0.868, 2.69, low, 0.200, 0.122, "pewter", 0.5, True)
    jug("jug-red", -0.598, 2.73, low, 0.225, 0.172, "red", 2.6, neck=0.60)
    jug("jug-grey", -0.470, 2.83, low, 0.285, 0.114, "grey", -0.4, neck=0.46)
    jug("jug-green", -0.232, 2.68, low, 0.168, 0.142, "green", 0.2, neck=0.62)
    jug("jug-dark", -0.095, 2.82, low, 0.245, 0.195, "dark", 2.9, neck=0.66)
    # Middle shelf: plates on edge, books, a bowl.
    plate(-0.930, 2.905, mid, 0.144, 0.15, 0.05)
    plate(-0.790, 2.805, mid, 0.099, 0.44, 0.16)
    plate(-0.470, 2.890, mid, 0.124, 0.26, -0.14)
    jug("beaker", -1.020, 2.66, mid, 0.108, 0.076, "pewter", 0.0, neck=0.8)
    jug("small-grey", -0.625, 2.70, mid, 0.150, 0.085, "grey", 2.4, neck=0.5)
    goods.turned(
        "bowl",
        (-0.375, 2.74, mid),
        [
            (0.045, 0.0),
            (0.048, 0.006),
            (0.070, 0.022),
            (0.092, 0.050),
            (0.102, 0.078),
            (0.100, 0.080),
            (0.090, 0.052),
            (0.066, 0.026),
            (0.001, 0.014),
        ],
        kind["maple"],
        48,
        0.008,
    )
    x = -0.225
    for i, (tall, thick, material, lean) in enumerate(
        (
            (0.255, 0.052, "calf", 0.0),
            (0.225, 0.040, "tawed", 0.0),
            (0.262, 0.060, "crimson", 0.02),
            (0.215, 0.036, "calf", 0.13),
        )
    ):
        book(f"book{i}", x, 2.66 + 0.012 * i, mid, (tall, 0.18, thick), 0.0, material, True, lean)
        x += thick + 0.004 + (0.022 if i == 2 else 0)
    # Top shelf: linen, boxes, more plates.
    for i in range(6):
        fold(
            goods,
            kind["linen"],
            f"linen{i}",
            (-0.965 + 0.006 * (i % 3), 2.76, high + 0.002 + i * 0.0235),
            0.27 - 0.006 * (i % 2),
            0.235,
            0.024,
        )
    casket(goods, kind, (-0.690, 2.70, high), (0.225, 0.150, 0.120), "calf", 0.10)
    goods.turned(
        "bentwood",
        (-0.440, 2.77, high),
        [(0.082, 0.0), (0.082, 0.090), (0.086, 0.091), (0.086, 0.122), (0.080, 0.126), (0.001, 0.127)],
        kind["maple"],
        44,
        0.012,
        squash=0.72,
    )
    plate(-0.260, 2.880, high, 0.113, 0.33, 0.20)
    book("book-flat", -0.150, 2.70, high, (0.21, 0.155, 0.045), 0.25, "calf", False)
    book("book-flat2", -0.135, 2.71, high + 0.046, (0.185, 0.14, 0.036), 0.05, "crimson", False)
    onions(goods, kind, generator)
    goods.finish(collection)


def fold(goods: Solid, material: int, key: str, base, width: float, deep: float, thick: float) -> None:
    """One folded cloth: a soft slab whose front shows the rounded fold."""
    generator = rng("fold", key)
    phase = (generator.random(4) * 6.283).tolist()
    base = Vector(base)
    sections = []
    for i in range(15):
        t = i / 14
        x = (t - 0.5) * width
        swell = min(1.0, (min(t, 1 - t) * 14 + 0.45))
        ring = []
        for k in range(20):
            a = 2 * math.pi * k / 20
            c, s = math.cos(a), math.sin(a)
            y = (abs(c) ** 0.35) * (1 if c > 0 else -1) * deep / 2
            z = (abs(s) ** 0.7) * (1 if s > 0 else -1) * thick / 2 * swell
            y += 0.004 * math.sin(3 * t * 6.283 + phase[0]) + 0.003 * math.sin(9 * t + phase[1])
            z += 0.0018 * math.sin(2 * t * 6.283 + phase[2] + y * 30)
            ring.append(base + Vector((x, y, z + thick / 2)))
        sections.append(ring)
    goods.rings(sections, material)


def casket(goods: Solid, kind: dict, base, size, material: str, yaw: float) -> None:
    """A leather-covered box with a domed lid, iron straps and a lock plate."""
    wide, deep, tall = size
    turn, base = Matrix.Rotation(yaw, 3, "Z"), Vector(base)

    def shell(grow: float, x0: float, x1: float, m: int) -> None:
        ring = [(-deep / 2 - grow, 0.0), (-deep / 2 - grow, tall * 0.62)]
        ring += [
            (-math.cos(a) * (deep / 2 + grow), tall * 0.62 + math.sin(a) * (tall * 0.38 + grow))
            for a in np.linspace(0.15, math.pi - 0.15, 12).tolist()
        ]
        ring += [(deep / 2 + grow, tall * 0.62), (deep / 2 + grow, 0.0)]
        inset = min(0.003, (x1 - x0) / 4)
        rows = [(x0, 0.985), (x0 + inset, 1.0), (x1 - inset, 1.0), (x1, 0.985)]
        goods.rings([[base + turn @ Vector((x, y * s, z * s)) for y, z in ring[::-1]] for x, s in rows], m)

    shell(0.0, -wide / 2, wide / 2, kind[material])
    for x in (-0.40, -0.02, 0.36):
        shell(0.0022, x * wide, x * wide + 0.016, kind["iron"])
    goods.turned(
        "lock",
        base + turn @ Vector((0.0, -deep / 2 - 0.004, tall * 0.5)),
        [(0.022, 0.0), (0.020, 0.003), (0.001, 0.0035)],
        kind["brass"],
        20,
        lean=turn @ Matrix.Rotation(math.radians(90), 3, "X"),
    )


def onions(goods: Solid, kind: dict, generator: np.random.Generator) -> None:
    """A plait of onions and a bunch of herbs, hung from nails in the front rails."""
    top = Vector((-1.045, 2.545, 1.80))
    goods.tube([top + Vector((0.004 * math.sin(i), 0.0, -0.028 * i)) for i in range(22)], 0.010, kind["straw"], 8)
    for i in range(23):
        u = generator.random(5).tolist()
        z, turn = 1.70 - 0.0225 * i - 0.01 * u[0], i * 2.4 + u[1]
        radius = 0.027 + 0.010 * u[2]
        at = Vector((top.x + 0.036 * math.cos(turn), top.y - 0.012 - 0.026 * abs(math.sin(turn)), z))
        lean = Matrix.Rotation(turn, 3, "Z") @ Matrix.Rotation(0.5 + 0.5 * u[3], 3, "Y")
        shape = [
            (0.12, -0.86),
            (0.45, -0.80),
            (0.85, -0.48),
            (1.0, 0.0),
            (0.88, 0.42),
            (0.52, 0.74),
            (0.22, 0.95),
            (0.10, 1.25),
            (0.05, 1.5),
        ]
        goods.turned(f"onion{i}", at, [(r * radius, h * radius * 0.92) for r, h in shape], kind["skin"], 20, 0.02, lean)
    root = Vector((-0.02, 2.548, 1.80))
    for i in range(70):
        u = generator.random(5).tolist()
        turn, flare = u[0] * 6.283, 0.05 * u[1] ** 0.5
        drop = 0.24 + 0.14 * u[2]
        tip = root + Vector((flare * math.cos(turn), -0.012 + 0.35 * flare * math.sin(turn), -drop))
        knee = root + Vector((flare * 0.3 * math.cos(turn), -0.012 + 0.1 * flare * math.sin(turn), -drop * 0.45))
        goods.tube(
            curve([root + Vector((0.004 * math.cos(turn), -0.01, 0)), knee, tip], 7),
            lambda t, w=0.0012 + 0.0045 * u[3]: 0.0010 + w * max(0.0, t - 0.35),
            kind["herb"],
            5,
            0.5,
        )
    goods.tube(
        [
            root + Vector((0.008 * math.cos(a), -0.011 + 0.008 * math.sin(a), -0.06))
            for a in np.linspace(0, 6.283, 12).tolist()
        ],
        0.003,
        kind["straw"],
        6,
    )


# ---------------------------------------------------------------- loose things on the top


class Ground:
    """Height of the finished top at any point."""

    def __init__(self, heights: dict[str, tuple[Board, np.ndarray]]):
        self.heights = heights

    def __call__(self, x: float, y: float) -> float:
        for board, relief in self.heights.values():
            if y <= board.y1 or board is TOP[-1]:
                row = (y - board.y0 - board.radii[0] + board.flat) / board.length * relief.shape[0]
                column = (x - LEFT) / (RIGHT - LEFT) * relief.shape[1]
                return BENCH + float(
                    relief[min(max(int(row), 0), relief.shape[0] - 1), min(max(int(column), 0), relief.shape[1] - 1)]
                )
        raise ValueError((x, y))


def scatter(
    name: str,
    template: tuple[np.ndarray, list],
    places: np.ndarray,
    sizes: np.ndarray,
    tilt: float,
    material: bpy.types.Material,
) -> bpy.types.Mesh:
    """Many small copies of a template joined in one mesh. `sizes` holds a scale per copy and axis."""
    shape, faces = template
    generator = rng("scatter", name)
    count = len(places)
    turn, lean, roll = (
        generator.random(count) * 6.283,
        (generator.random(count) - 0.5) * tilt,
        (generator.random(count) - 0.5) * tilt,
    )
    points = shape[None] * sizes[:, None]
    points = points * (1 + 0.5 * (generator.random(points.shape) - 0.5))
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    y, z = y * np.cos(lean)[:, None] - z * np.sin(lean)[:, None], y * np.sin(lean)[:, None] + z * np.cos(lean)[:, None]
    x, z = x * np.cos(roll)[:, None] + z * np.sin(roll)[:, None], z * np.cos(roll)[:, None] - x * np.sin(roll)[:, None]
    x, y = x * np.cos(turn)[:, None] - y * np.sin(turn)[:, None], x * np.sin(turn)[:, None] + y * np.cos(turn)[:, None]
    z = z - z.min(1, keepdims=True)
    points = (np.stack([x, y, z], -1) + places[:, None]).reshape(-1, 3)
    size = len(shape)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], [tuple(k + i * size for k in face) for i in range(count) for face in faces])
    mesh.materials.append(material)
    return mesh


CHIP = (  # a curled shaving
    np.array([(a, b, 0.9 * a * a) for a in (-0.5, -0.25, 0.0, 0.25, 0.5) for b in (-0.5, 0.5)]),
    [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(4)],
)
GRAIN = (
    np.array([(0.5, 0, 0), (0, 0.5, 0), (-0.5, 0, 0), (0, -0.5, 0), (0, 0, 0.5), (0, 0, -0.4)]),
    [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)],
)


def litter(collection: bpy.types.Collection, ground: Ground) -> None:
    gold, _ = kit.principled("Gold filings", Base_Color=(1.0, 0.70, 0.29, 1), Metallic=1.0, Roughness=0.24)
    silver, _ = kit.principled("Silver filings", Base_Color=(0.90, 0.87, 0.81, 1), Metallic=1.0, Roughness=0.28)
    steel, _ = kit.principled("Iron filings", Base_Color=(0.16, 0.14, 0.13, 1), Metallic=0.8, Roughness=0.45)
    crumb, _ = kit.principled("Wood crumbs", Base_Color=(0.30, 0.19, 0.10, 1), Roughness=0.85)
    grit, _ = kit.principled("Ash and grit", Base_Color=(0.14, 0.125, 0.11, 1), Roughness=0.9)

    def patch(key: str, spots: tuple) -> np.ndarray:
        """Points around (x, y, spread x, spread y, count), pulled partly into the joints."""
        generator = rng("patch", key)
        out = []
        for x, y, sx, sy, count in spots:
            for u in generator.random((count, 5)).tolist():
                px, py = x + sx * (u[0] + u[1] - 1) * 1.7, y + sy * (u[2] + u[3] - 1) * 1.7
                near = min((b.y1 for b in TOP[:3]), key=lambda j: abs(j - py))
                if abs(near - py) < 0.012 and u[4] < 0.8:
                    py = near + (u[4] - 0.4) * 0.003
                if -1.03 < px < 1.03 and -0.366 < py < 0.47:
                    out.append((px, py, ground(px, py) - 0.00005))
        return np.array(out)

    def spans(key: str, count: int, low: tuple, high: tuple, power: float = 2.5) -> np.ndarray:
        generator = rng("spans", key)
        grow = generator.random((count, 1)) ** power
        return (
            (np.array(low) + (np.array(high) - np.array(low)) * grow) * (0.7 + 0.6 * generator.random((count, 3))) * MM
        )

    work = ((0.665, -0.08, 0.05, 0.16, 700), (0.70, -0.325, 0.08, 0.035, 420), (0.90, 0.0, 0.14, 0.30, 300))
    for name, template, spots, low, high, tilt, material in (
        (
            "Gold filings",
            CHIP,
            (*work, (-0.09, -0.02, 0.035, 0.12, 260), (0.12, 0.17, 0.12, 0.05, 160)),
            (0.18, 0.08, 0.10),
            (1.3, 0.28, 0.5),
            1.2,
            gold,
        ),
        (
            "Silver filings",
            CHIP,
            ((0.68, -0.18, 0.06, 0.16, 420), (0.45, 0.25, 0.2, 0.12, 220)),
            (0.18, 0.08, 0.10),
            (1.0, 0.25, 0.4),
            1.2,
            silver,
        ),
        ("Iron filings", GRAIN, ((0.78, -0.1, 0.16, 0.24, 900),), (0.12, 0.10, 0.10), (0.7, 0.3, 0.3), 1.0, steel),
        (
            "Wood crumbs",
            GRAIN,
            ((0.0, 0.05, 1.0, 0.42, 1500), (-0.30, -0.32, 0.3, 0.04, 260)),
            (0.25, 0.12, 0.10),
            (2.8, 0.5, 0.4),
            0.5,
            crumb,
        ),
        (
            "Ash and grit",
            GRAIN,
            ((0.0, 0.08, 1.0, 0.42, 1800), (0.62, 0.36, 0.1, 0.08, 200)),
            (0.12, 0.12, 0.10),
            (0.9, 0.7, 0.5),
            1.0,
            grit,
        ),
    ):
        places = patch(name, spots)
        kit.add(collection, name, scatter(name, template, places, spans(name, len(places), low, high), tilt, material))

    wax, shader = kit.principled(
        "Beeswax", Base_Color=(0.66, 0.49, 0.25, 1), Roughness=0.42, Subsurface_Weight=0.7, Subsurface_Scale=0.004
    )
    shader.inputs["Subsurface Radius"].default_value = (1.0, 0.55, 0.22)
    head = varied("Nail heads", (0.030, 0.027, 0.025), (0.075, 0.050, 0.034), 300, (0.5, 0.8), 0.0004, Metallic=0.35)
    dirt = varied("Joint dirt", (0.012, 0.009, 0.007), (0.034, 0.024, 0.016), 400, (0.8, 0.95), 0.0008)
    fluff = varied("Linen thread", (0.42, 0.36, 0.27), (0.55, 0.49, 0.38), 200, (0.8, 0.95))
    small = Solid("Wax, nails and thread", [wax, head, dirt, fluff])
    generator = rng("drips")
    # Wax lands hot, spreads thin and runs together; x, y, radius and height in millimetres.
    pools = [(0.597, 0.338, 8.5, 0.95), (0.606, 0.329, 5.5, 0.8), (0.588, 0.346, 4.6, 0.7), (0.571, 0.366, 5.5, 0.75)]
    pools += [(-0.082, -0.338, 6.0, 0.7), (-0.0755, -0.3345, 4.2, 0.6), (-0.090, -0.3415, 3.2, 0.5)]
    pools += [(0.661, -0.055, 4.2, 0.6), (0.02, 0.243, 4.6, 0.6)]
    drips = list(pools)
    for x, y, radius, tall in pools:  # splashes
        for u in generator.random((4, 3)).tolist():
            reach = radius * MM * (1.35 + 1.6 * u[1] ** 2)
            drips.append(
                (x + reach * math.cos(6.283 * u[0]), y + reach * math.sin(6.283 * u[0]), 0.5 + 0.9 * u[2], 0.4)
            )
    outline = ((1.0, -0.4), (1.0, 0.10), (0.975, 0.32), (0.93, 0.56), (0.85, 0.80), (0.70, 0.95), (0.50, 1.0))
    outline += ((0.30, 0.92), (0.12, 0.88), (0.01, 0.88))
    for x, y, radius, tall in drips:
        phase = (generator.random(4) * 6.283).tolist()
        long = 1 + 0.25 * float(generator.random())
        sections = []
        for reach, z in outline:
            ring = []
            for i in range(36):
                a = 2 * math.pi * i / 36
                lobes = 0.13 * math.sin(2 * a + phase[0]) + 0.11 * math.sin(3 * a + phase[1])
                lobes += 0.07 * math.sin(5 * a + phase[2]) + 0.04 * math.sin(8 * a + phase[3])
                r = radius * MM * reach * (1 + lobes * reach)
                px, py = x + r * long * math.cos(a), y + r * math.sin(a)
                ring.append(Vector((px, py, ground(px, py) + z * tall * MM)))
            sections.append(ring)
        small.rings(sections, 0)
    for x, y in NAILS:
        u = generator.random(12).tolist()
        base = ground(x, y)
        rim = [
            Vector(
                (
                    x + (4.3 + 1.3 * u[i]) * MM * math.cos(i * 0.898 + 0.3 * u[i + 4]),
                    y + (4.3 + 1.3 * u[i]) * MM * math.sin(i * 0.898 + 0.3 * u[i + 4]),
                    base,
                )
            )
            for i in range(7)
        ]
        peak = Vector((x + (u[7] - 0.5) * 2 * MM, y + (u[8] - 0.5) * 2 * MM, base + 1.25 * MM))
        rows = [[p + Vector((0, 0, dz * MM)) for p in rim] for dz in (-1.0, 0.18)]
        rows += [
            [p.lerp(peak, k) + Vector((0, 0, dz * MM)) for p in rim]
            for k, dz in ((0.12, 0.30), (0.70, 0.16), (0.93, 0.0))
        ]
        first = len(small.faces)
        small.rings(rows, 1)
        small.flat[first:] = [True] * (len(small.faces) - first)
    for board in TOP[:3]:  # packed dirt in the joints
        xs = np.linspace(LEFT + 0.01, RIGHT - 0.01, 260)
        depth = 2.6 * MM + 1.2 * MM * noise("joint", xs.astype(F), np.array([board.y1], F), 0.03, 1)[0]
        strip = [
            [Vector((x, board.y1 + dy * MM, BENCH - d - (0 if dy == 0 else -0.3 * MM))) for dy in (-4, -1, 0, 1, 4)]
            for x, d in zip(xs.tolist(), depth.tolist(), strict=True)
        ]
        small.rings(strip, 2, ends=False, closed=False)
    for x, y, turn, long in (
        (-0.118, -0.300, 0.5, 0.034),
        (0.625, -0.265, 2.2, 0.045),
        (0.16, 0.275, 1.1, 0.03),
        (-0.47, -0.332, 2.8, 0.022),
    ):
        points = []
        bend = float(generator.random()) * 2 + 1
        for i in range(26):
            a = turn + bend * math.sin(i * 0.21) + 0.5 * math.sin(i * 0.5)
            px, py = (
                (points[-1][0] + long / 26 * math.cos(a), points[-1][1] + long / 26 * math.sin(a)) if points else (x, y)
            )
            points.append((px, py, ground(px, py) + 0.0002 + 0.0006 * abs(math.sin(i * 0.33))))
        small.tube(points, 0.00016, 3, 5)
    small.finish(collection)


def build(collection: bpy.types.Collection) -> None:
    heights = top(collection)
    litter(collection, Ground(heights))
    wood, ends = stock_oak(), end_grain(placed=False)
    legs(collection, wood, ends)
    stool(collection, wood, ends)
    cupboard(collection, wood, ends)
