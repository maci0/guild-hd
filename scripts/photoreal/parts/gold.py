"""The hero: a silver-gilt chalice of about 1400 and a spill of struck coins on the velvet.

Shapes are computed in millimetres around each piece's own axis, Z up. Relief down to about 0.15 mm is real
geometry; engraving on the foot and handling marks on the cup are maps drawn here at build time.
Vertex attributes `wear` (gilding rubbed through to silver) and `dirt` (dark residue) drive the shader.
"""

import json
import math
from itertools import pairwise
from pathlib import Path

import bpy
import numpy as np
from kit import add, principled
from mathutils import Matrix, Quaternion, Vector

TAU = 2 * math.pi
SEXTANT = TAU / 6
MM = 0.001
DATA = Path(__file__).resolve().parents[1] / "data/gold"

CHALICE = (0.10, 0.02, 0.805)
TURN = math.radians(-90 + 9)  # the crucifix lobe faces the camera, a little off square


# Arrays and noise


def smooth(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def waves(seed, scale, *coordinates):
    """Smooth noise with unit deviation: a few plane waves of about `scale` length."""
    rng = np.random.default_rng(seed)
    total = 0
    for _ in range(10):
        direction = rng.normal(size=len(coordinates))
        direction *= rng.uniform(0.6, 1.5) * TAU / scale / np.linalg.norm(direction)
        total = total + np.sin(sum(c * d for c, d in zip(coordinates, direction, strict=True)) + rng.uniform(0, TAU))
    return total / math.sqrt(5)


def sheet(seed, scale, x, y):
    """`waves` over the grid spanned by the axes x and y, as two matrix products."""
    rng = np.random.default_rng(seed)
    kx, ky, start = np.empty(10), np.empty(10), np.empty(10)
    for k in range(10):
        direction = rng.normal(size=2)
        kx[k], ky[k] = direction * rng.uniform(0.6, 1.5) * TAU / scale / np.linalg.norm(direction)
        start[k] = rng.uniform(0, TAU)
    across, up = np.outer(kx, x) + start[:, None], np.outer(y, ky)
    return (np.cos(up) @ np.sin(across) + np.sin(up) @ np.cos(across)) / math.sqrt(5)


def blur(values, radius, wrap=False):
    """Two box passes of `radius` samples along both axes."""
    if radius < 1:
        return values
    for _ in range(2):
        for axis in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (radius + 1, radius)
            total = np.cumsum(np.pad(values, pad, mode="wrap" if wrap and axis else "edge"), axis=axis)
            size = 2 * radius + 1
            values = (
                np.take(total, range(size, total.shape[axis]), axis)
                - np.take(total, range(total.shape[axis] - size), axis)
            ) / size
    return values


def facets(seed, x, y, pitch, around=None):
    """Height of overlapping hammer flats, 0 in the middle of a blow to about 1 where blows meet.

    `around` is the length after which x wraps."""
    columns = max(3, round((around or np.ptp(x) + 4 * pitch) / pitch))
    step = (around or columns * pitch) / columns
    u, v = x / step, y / pitch
    rows = int(np.ceil(np.ptp(v))) + 5
    base = np.floor(v.min()) - 2
    jitter = np.random.default_rng(seed).uniform(-0.38, 0.38, (rows, columns, 2))
    i, j = np.floor(u), np.floor(v)
    total = 0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            row = (j + dj - base).astype(int)
            shift = jitter[row, (i + di).astype(int) % columns]
            distance = (i + di + 0.5 + shift[..., 0] + 0.5 * (row % 2) - u) ** 2 + (
                j + dj + 0.5 + shift[..., 1] - v
            ) ** 2
            total = total + np.exp(-14 * distance)
    return -np.log(total + 1e-9) / 14 * 2


def spline(points, count):
    """Natural cubic spline through `points`, resampled at equal arc length."""
    points = np.asarray(points, float)
    knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    h = np.diff(knots)
    n = len(points)
    system, right = np.eye(n), np.zeros_like(points)
    for i in range(1, n - 1):
        system[i, i - 1 : i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        right[i] = 6 * ((points[i + 1] - points[i]) / h[i] - (points[i] - points[i - 1]) / h[i - 1])
    bend = np.linalg.solve(system, right)

    def at(t):
        i = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, n - 2)
        a, b, w = (knots[i + 1] - t)[:, None], (t - knots[i])[:, None], h[i][:, None]
        return (
            (bend[i] * a**3 + bend[i + 1] * b**3) / (6 * w)
            + (points[i] / w - bend[i] * w / 6) * a
            + (points[i + 1] / w - bend[i + 1] * w / 6) * b
        )

    dense = np.linspace(0, knots[-1], 4000)
    return resample(at(dense), count)


def resample(path, count, closed=False):
    path = np.vstack([path, path[:1]]) if closed else path
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    at = np.linspace(0, length[-1], count + closed)[: count or None]
    return np.stack([np.interp(at, length, path[:, k]) for k in range(path.shape[1])], 1)


def fillet(points, radius=0.3, steps=3):
    """Round the corners of an open profile and add rows that keep the flats flat."""
    points = np.asarray(points, float)
    out = [points[0]]
    for before, corner, after in zip(points, points[1:], points[2:], strict=False):
        back, forward = before - corner, after - corner
        a, b = np.linalg.norm(back), np.linalg.norm(forward)
        cut = min(radius, 0.42 * a, 0.42 * b)
        start, end = corner + back / a * cut, corner + forward / b * cut
        out += [corner + back / a * min(cut * 1.35, 0.49 * a)]
        out += [start * (1 - t) ** 2 + corner * 2 * t * (1 - t) + end * t * t for t in np.linspace(0, 1, steps + 1)]
        out += [corner + forward / b * min(cut * 1.35, 0.49 * b)]
    return np.array([*out, points[-1]])


# Meshes


def normals(p, wrap=False):
    du = np.roll(p, -1, 1) - np.roll(p, 1, 1) if wrap else np.gradient(p, axis=1)
    n = np.cross(du, np.gradient(p, axis=0))
    return n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-12)


def curvature(p, wrap=False):
    """Signed curvature in 1/mm, positive on ridges."""
    n = normals(p, wrap)
    total = 0
    for axis in (0, 1):
        a, b = np.roll(p, 1, axis) - p, np.roll(p, -1, axis) - p
        la, lb = np.linalg.norm(a, axis=2) + 1e-6, np.linalg.norm(b, axis=2) + 1e-6
        k = -2 * ((a * n).sum(2) / la + (b * n).sum(2) / lb) / (la + lb)
        if axis == 0:
            k[0] = k[-1] = 0
        elif not wrap:
            k[:, 0] = k[:, -1] = 0
        total = total + k
    return total


class Shape:
    """Collects grids and trimmed plates into one mesh."""

    def __init__(self):
        self.points, self.wear, self.dirt, self.faces, self.uvs = [], [], [], [], []
        self.count = 0

    def put(self, points, faces, wear=0.0, dirt=0.0, uv=None):
        points = np.asarray(points, float).reshape(-1, 3)
        self.points.append(points)
        for store, values in ((self.wear, wear), (self.dirt, dirt)):
            store.append(np.broadcast_to(np.asarray(values, float).reshape(-1), len(points)))
        self.faces += [f + self.count for f in faces if len(f)]
        if uv is not None:
            self.uvs.append(uv.reshape(-1, 2))
        self.count += len(points)

    def grid(self, points, wrap=False, wear=None, dirt=None, uv=None, edge=(0.8, 2.6)):
        """A surface whose columns run counterclockwise and rows upward. Convex edges wear and hollows
        collect dirt unless given. `uv` holds the left and right corners of every face column."""
        rows, columns = points.shape[:2]
        if wear is None or dirt is None:
            k = curvature(points, wrap)
            wear = smooth(*edge, blur(k, 1, wrap)) if wear is None else wear
            dirt = smooth(0.4, 2.2, -blur(k, 1, wrap)) if dirt is None else dirt
        i, j = np.meshgrid(np.arange(rows - 1), np.arange(columns if wrap else columns - 1), indexing="ij")
        k = (j + 1) % columns
        faces = np.stack([i * columns + j, i * columns + k, (i + 1) * columns + k, (i + 1) * columns + j], -1).reshape(
            -1, 4
        )
        if uv is not None:
            left, right = uv
            uv = np.stack([left[:-1], right[:-1], right[1:], left[1:]], 2)
        self.put(points, [faces], wear, dirt, uv)

    def plate(self, sdf, front, back, wear=0.0, dirt=0.0):
        """The part of a grid where `sdf` is negative, cut exactly along its zero line, with walls to `back`."""
        rows, columns = sdf.shape
        index = np.arange(rows * columns).reshape(rows, columns)
        a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
        s = sdf.reshape(-1)
        quads = np.stack([a, b, c, d], -1).reshape(-1, 4)
        inside = (s[quads] < 0).sum(1)
        partial = quads[(inside > 0) & (inside < 4)]
        quads = quads[inside == 4]
        halves = np.vstack([partial[:, [0, 1, 2]], partial[:, [0, 2, 3]]])
        within = s[halves] < 0
        count = within.sum(1)
        triangles, cuts, fours, rims = [halves[count == 3]], [], [], []
        for k in range(3):
            order = [k, (k + 1) % 3, (k + 2) % 3]
            one = halves[(count == 1) & within[:, k]][:, order]
            cuts.append((one[:, [0, 1]], one[:, [0, 2]], one, None))
            two = halves[(count == 2) & ~within[:, k]][:, order]
            cuts.append((two[:, [0, 1]], two[:, [2, 0]], None, two))
        pairs: np.ndarray = np.sort(np.vstack([np.vstack([first, second]) for first, second, *_ in cuts]), axis=1)
        unique, inverse = np.unique(pairs[:, 0] * len(s) + pairs[:, 1], return_inverse=True)
        low, high = unique // len(s), unique % len(s)
        t = np.clip(s[low] / (s[low] - s[high] + 1e-15), 0.06, 0.94)[:, None]

        def spread(values):
            values = np.broadcast_to(
                values, (rows, columns, values.shape[2]) if np.ndim(values) == 3 else (rows, columns)
            ).reshape(rows * columns, -1)
            return values, values[low] * (1 - t) + values[high] * t

        cursor, offset = 0, len(s)
        for first, second, one, two in cuts:
            size = len(first)
            e, f = inverse[cursor : cursor + size] + offset, inverse[cursor + size : cursor + 2 * size] + offset
            cursor += 2 * size
            if one is not None:
                triangles.append(np.stack([one[:, 0], e, f], 1))
                rims.append(np.stack([e, f], 1))
            else:
                fours.append(np.stack([e, two[:, 1], two[:, 2], f], 1))
                rims.append(np.stack([f, e], 1))
        quads, triangles, rims = np.vstack([quads, *fours]), np.vstack(triangles), np.vstack(rims)
        everything = [np.vstack(spread(v)) for v in (front, np.asarray(wear), np.asarray(dirt))]
        used = np.unique(np.r_[quads.reshape(-1), triangles.reshape(-1)])
        remap = np.zeros(len(everything[0]), int)
        remap[used] = np.arange(len(used))
        self.put(everything[0][used], [remap[quads], remap[triangles]], everything[1][used], everything[2][used])
        top, bottom = spread(front)[1], spread(back)[1]
        n = len(top)
        rims = rims - offset
        walls = np.stack([rims[:, 0], rims[:, 0] + n, rims[:, 1] + n, rims[:, 1]], 1)
        self.put(np.vstack([top, bottom]), [walls], 0.0, np.r_[np.full(n, 0.25), np.full(n, 0.8)])

    def mesh(self, name, materials):
        mesh = bpy.data.meshes.new(name)
        points = np.vstack(self.points) * MM
        loops = np.concatenate([f.reshape(-1) for f in self.faces])
        sizes = np.concatenate([np.full(len(f), f.shape[1]) for f in self.faces])
        mesh.vertices.add(len(points))
        mesh.vertices.foreach_set("co", points.astype(np.float32).reshape(-1))
        mesh.loops.add(len(loops))
        mesh.loops.foreach_set("vertex_index", loops.astype(np.int32))
        mesh.polygons.add(len(sizes))
        mesh.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int32))
        for key in ("wear", "dirt"):
            values = np.clip(np.concatenate(getattr(self, key)), 0, 1).astype(np.float32)
            mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", values)
        if self.uvs:
            mesh.uv_layers.new(name="UVMap").uv.foreach_set(
                "vector", np.vstack(self.uvs).astype(np.float32).reshape(-1)
            )
        mesh.update(calc_edges=True)
        mesh.shade_smooth()
        for material in materials if isinstance(materials, list) else [materials]:
            mesh.materials.append(material)
        return mesh


# Flat drawing: signed distances in millimetres, negative inside


def polyline(X, Y, points, closed=False):
    """Distance to a polyline, and the position along it from 0 to 1."""
    points = np.asarray(points, float)
    points = np.vstack([points, points[:1]]) if closed else points
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    best, along = np.full(X.shape, 1e9), np.zeros(X.shape)
    for k, (a, b) in enumerate(pairwise(points)):
        d = b - a
        t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / (d @ d + 1e-12), 0, 1)
        distance = np.hypot(X - a[0] - t * d[0], Y - a[1] - t * d[1])
        nearer = distance < best
        best = np.where(nearer, distance, best)
        along = np.where(nearer, (length[k] + t * (length[k + 1] - length[k])) / (length[-1] + 1e-12), along)
    return best, along


def polygon(X, Y, points):
    points = np.asarray(points, float)
    inside = np.zeros(X.shape, bool)
    for a, b in zip(points, np.roll(points, -1, 0), strict=True):
        crosses = (a[1] > Y) != (b[1] > Y)
        inside ^= crosses & (X < (b[0] - a[0]) * (Y - a[1]) / (b[1] - a[1] + 1e-15) + a[0])
    return np.where(inside, -1, 1) * polyline(X, Y, points, True)[0]


def curve(points, rounds=3):
    """Chaikin smoothing that keeps the ends."""
    points = np.asarray(points, float)
    for _ in range(rounds):
        a, b = points[:-1], points[1:]
        points = np.vstack(
            [points[:1], np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], 1).reshape(-1, 2)[1:-1], points[-1:]]
        )
    return points


def foil(X, Y, lobes, offset, radius, angle=0.0):
    """A pierced quatrefoil, trefoil, ..."""
    shape = np.hypot(X, Y) - offset * 0.8
    for k in range(lobes):
        a = angle + TAU * k / lobes
        shape = np.minimum(shape, np.hypot(X - offset * math.cos(a), Y - offset * math.sin(a)) - radius)
    return shape


def lancet(X, Y, half, bottom, spring):
    """A pointed window: jambs from `bottom` to `spring`, then an equilateral arch."""
    arch = np.maximum(np.hypot(X + half, Y - spring), np.hypot(X - half, Y - spring)) - 2 * half
    return np.maximum(np.where(Y < spring, np.abs(X) - half, arch), bottom - Y)


def lily(X, Y, size):
    """A fleur-de-lis standing on y=0, `size` tall."""
    x, y = np.abs(X) / size, Y / size
    petal = np.maximum(np.hypot(x + 0.23, y - 0.62) - 0.385, 0.22 - y)
    side = polyline(x, y, curve([(0.05, 0.30), (0.12, 0.56), (0.30, 0.72), (0.42, 0.56), (0.36, 0.42)]))
    side = side[0] - np.interp(side[1], [0, 0.45, 0.8, 1], [0.045, 0.085, 0.07, 0.03])
    stem = np.maximum(x - 0.055 - 0.16 * smooth(0.22, 0.0, y), np.maximum(-y, y - 0.4))
    band = np.maximum(x - 0.17, np.abs(y - 0.30) - 0.045)
    return np.minimum.reduce([petal, side, stem, band]) * size


def rounded(sdf, radius):
    """How far a rounded edge of that radius lies below the face."""
    inset = np.clip(radius + sdf, 0, radius)
    return radius - np.sqrt(np.maximum(radius**2 - inset**2, 0))


class Canvas:
    """Engraving (`cut`, mm deep), modelled relief (mm) and a residue mask over a flat panel."""

    def __init__(self, x0, x1, y0, y1, step):
        self.x0, self.y0, self.step = x0, y0, step
        self.shape = round((y1 - y0) / step) + 1, round((x1 - x0) / step) + 1
        x, y = x0 + step * np.arange(self.shape[1]), y0 + step * np.arange(self.shape[0])
        self.X, self.Y = np.meshgrid(x, y)
        self.cut, self.relief = np.zeros(self.shape), np.zeros(self.shape)

    def noise(self, seed, scale):
        return sheet(seed, scale, self.X[0], self.Y[:, 0])

    def window(self, points, reach):
        low, high = np.min(points, 0) - reach, np.max(points, 0) + reach
        c0, r0 = max(0, int((low[0] - self.x0) / self.step)), max(0, int((low[1] - self.y0) / self.step))
        c1, r1 = int((high[0] - self.x0) / self.step) + 2, int((high[1] - self.y0) / self.step) + 2
        return slice(r0, max(r0, r1)), slice(c0, max(c0, c1))

    def engrave(self, points, width=0.3, depth=0.12, taper=True, seed=0):
        """A graver line: V-shaped, swelling in the middle, with a slight burr along both edges."""
        points = resample(np.asarray(points, float), max(2, len(points)))
        for piece in range(0, len(points) - 1, 12):
            run = points[piece : piece + 13]
            box = self.window(run, 2 * width)
            if not self.cut[box].size:
                continue
            distance, along = polyline(self.X[box], self.Y[box], run)
            along = (piece + along * (len(run) - 1)) / (len(points) - 1)
            swell = 0.35 + 0.65 * np.sin(math.pi * np.clip(along, 0.02, 0.98)) ** 0.5 if taper else 1.0
            self.groove(box, distance, width * swell, depth * swell)

    def groove(self, box, distance, width, depth):
        cut = depth * np.clip(1 - 2 * distance / width, 0, 1) - 0.012 * np.exp(
            -(((distance - 0.62 * width) / 0.07) ** 2)
        )
        self.cut[box] = np.where(np.abs(cut) > np.abs(self.cut[box]), cut, self.cut[box])

    def sample(self, values, x, y):
        """Bilinear."""
        c = np.clip((x - self.x0) / self.step, 0, self.shape[1] - 1.001)
        r = np.clip((y - self.y0) / self.step, 0, self.shape[0] - 1.001)
        i, j = r.astype(int), c.astype(int)
        r, c = r - i, c - j
        return (values[i, j] * (1 - c) + values[i, j + 1] * c) * (1 - r) + (
            values[i + 1, j] * (1 - c) + values[i + 1, j + 1] * c
        ) * r


# Outlines around the axis: radius at angle phi, moved outward by d


def nearest(phi):
    """Angle from the axis of the nearest lobe, which is also the middle of a stem face."""
    return (phi + SEXTANT / 2) % SEXTANT - SEXTANT / 2


LOBE_OFFSET, LOBE_RADIUS = 43.0, 29.0


def lobed(phi, d):
    local = nearest(phi)
    return LOBE_OFFSET * np.cos(local) + np.sqrt((LOBE_RADIUS + d) ** 2 - (LOBE_OFFSET * np.sin(local)) ** 2)


def hexagonal(inner):
    def outline(phi, d):
        local = nearest(phi)
        return (inner + d) / np.cos(local) * (1 - 0.022 * np.exp(-((math.pi / 6 - np.abs(local)) / 0.045)))

    return outline


def ring(shape, profile, outline, columns, seed, wobble=0.05, **masks):
    """Sweep a profile of (outward, z) points around the axis."""
    profile = np.asarray(profile, float)
    phi = TAU * np.arange(columns) / columns
    radius = outline(phi[None], profile[:, :1]) + np.zeros((len(profile), columns))
    x, y = radius * np.cos(phi), radius * np.sin(phi)
    lift = wobble * waves(seed, 25, x, y) + 0.25 * wobble * waves(seed + 1, 3, x, y)
    push = 1 + (wobble * waves(seed + 2, 25, x, y) + 0.25 * wobble * waves(seed + 3, 3, x, y)) / radius
    shape.grid(np.stack([x * push, y * push, profile[:, 1:] + lift], 2), True, **masks)


def rope(shape, path, radius, pitch, sides=10, seed=0):
    """Two twisted strands soldered along a closed path."""
    path = resample(path, int(np.linalg.norm(np.diff(path, axis=0, append=path[:1]), axis=1).sum() / 0.3), True)
    path = path + 0.04 * np.stack([waves(seed + k, 9, *path.T) for k in range(3)], 1)
    tangent = np.roll(path, -1, 0) - np.roll(path, 1, 0)
    step = np.linalg.norm(np.roll(path, -1, 0) - path, axis=1)
    length = np.r_[0, np.cumsum(step)[:-1]]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    out = np.cross(tangent, (0, 0, 1.0))
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    up = np.cross(out, tangent)
    turns = math.pi * round(step.sum() / pitch)
    alpha = TAU * np.arange(sides + 1) / sides
    phase = turns * length / step.sum()
    strand = np.abs(np.cos(alpha[:, None] - phase[None]))
    reach = radius * np.maximum(strand, 0.5 + 0.1 * strand)
    points = (
        path[None]
        + (reach * np.cos(alpha)[:, None])[..., None] * out[None]
        + (reach * np.sin(alpha)[:, None])[..., None] * up[None]
    )
    shape.grid(points, True, wear=smooth(0.93, 1.0, strand) * 0.8, dirt=smooth(0.75, 0.5, strand))


def loop(outline, d, z, count=1440):
    phi = TAU * np.arange(count) / count
    radius = outline(phi, d)
    return np.stack([radius * np.cos(phi), radius * np.sin(phi), np.full(count, float(z))], 1)


# The foot


NECK = 9.5  # half width of the hexagon where the foot meets the stem
FOOT_TOP = 56.0


def foot_profile():
    """(spread, z) down the foot: spread 1 is the lobed outline, 0 the hexagonal neck."""
    t = np.linspace(0, 1, 2000)[:, None]
    p = np.array([(1, 13.0), (0.62, 16.5), (0.13, 23.0), (0.0, FOOT_TOP)])
    return resample((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t * t * (1 - t) * p[2] + t**3 * p[3], 2000)


SPREAD, HEIGHT = foot_profile().T
AXIS = NECK + SPREAD * (LOBE_OFFSET + LOBE_RADIUS + 0.4 - NECK)
ARC = np.r_[0, np.cumsum(np.hypot(np.diff(AXIS), np.diff(HEIGHT)))]  # panel y: distance from the edge along a lobe axis


def panel_point(x, y):
    """Lobe-local 3D point, lobe axis along +X, for panel coordinates on the outer part of the foot."""
    across = np.interp(y, ARC, AXIS)
    phi, radius = np.arctan2(x, across), np.hypot(x, across)
    inner = NECK / np.cos(phi)
    spread = np.clip((radius - inner) / (lobed(phi, 0.4) - inner), 0, 1)
    return np.stack([across, x, np.interp(-spread, -SPREAD, HEIGHT)], -1)


def leaf(center, angle, size, seed):
    """Outline and veins of an ivy leaf growing towards `angle` from a notch at its stalk."""
    rng = np.random.default_rng(seed)
    tips = np.radians([-128, -60, 0, 60, 128]) + rng.uniform(-0.10, 0.10, 5)
    reach = np.array([0.88, 1.02, 1.28, 1.02, 0.88]) * rng.uniform(0.94, 1.06, 5)
    theta = np.linspace(-math.pi, math.pi, 120, endpoint=False)
    base = 0.66 - 0.34 * np.exp(-(((np.abs(theta) - math.pi) / 0.30) ** 2))
    radius = base
    for tip, r in zip(tips, reach, strict=True):
        radius = np.maximum(radius, base + (r - 0.66) * np.clip(1 - np.abs(theta - tip) / 0.56, 0, 1) ** 0.8)
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    outline = np.stack([radius * np.cos(theta), radius * np.sin(theta)], 1) * size @ turn.T + center
    root = np.array([-0.30, 0.0])
    veins = [
        np.array([root, (r * 0.80 * math.cos(a), r * 0.80 * math.sin(a))]) * size @ turn.T + center
        for a, r in zip(tips, reach, strict=True)
    ]
    return outline, veins


def grow(canvas, ground, center, angle, size, seed):
    """Chase one leaf up from behind, then engrave it. Clears the hatched ground under it."""
    center = np.asarray(center, float)
    outline, veins = leaf(center, angle, size, seed)
    box = canvas.window(outline, 1.5)
    shape = polygon(canvas.X[box], canvas.Y[box], outline)
    canvas.relief[box] = np.maximum(canvas.relief[box], 0.17 * size * smooth(0.15, -0.42 * size, shape) - 0.28)
    ground[box] = np.minimum(ground[box], shape - 0.2)
    canvas.cut[box] = np.where(shape < 0, 0, canvas.cut[box])
    canvas.engrave(np.vstack([outline, outline[:1]]), 0.42, 0.17, False)
    for vein in veins:
        canvas.engrave(vein, 0.30, 0.12)


def scroll(canvas, ground, seed):
    """Two ivy tendrils from one root, each curling round a large leaf, and a third branch up the neck."""
    rng = np.random.default_rng(seed)
    stems, leaves = [], []
    for side in (-1, 1):
        t = np.linspace(0, 1, 70)
        angle = math.radians(-105) + side * math.radians(300) * t
        radius = 8.4 * (1 - 0.40 * t**1.6)
        center = np.array([side * 9.6, 18.4 + rng.uniform(-0.5, 0.5)])
        spiral = center + np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1)
        stems.append(
            np.vstack(
                [
                    curve([(0, 4.6), (side * 3.0, 6.2), spiral[0]]),
                    spiral,
                    curve([spiral[-1], center + (side * -1.8, -4.2), center + (0, -1.5)]),
                ]
            )
        )
        leaves.append((center + (0, 0.8), math.radians(90 + side * rng.uniform(5, 25)), 4.3))
        for at, size in ((15, 2.7), (29, 3.2), (43, 3.5)):
            out = (spiral[at] - center) / np.linalg.norm(spiral[at] - center)
            along = side * np.array([-out[1], out[0]])
            tip = spiral[at] + out * 1.4 + along * 1.0
            stems.append(curve([spiral[at] - along * 1.5, spiral[at] + along * 0.3, tip]))
            leaves.append((tip + out * 0.9, math.atan2(*(out + 0.5 * along)[::-1]), size))
    stems.append(curve([(0, 4.6), (0.7, 13), (-0.6, 22), (0.6, 30), (0, 37), (0, 50)]))
    leaves += [((0.1, 37.0), math.pi / 2, 5.4), ((0, 50.5), math.pi / 2, 3.9)]
    for stem in stems:
        path = resample(stem, 60)
        box = canvas.window(path, 1.8)
        distance = polyline(canvas.X[box], canvas.Y[box], path)[0]
        canvas.relief[box] += 0.45 * smooth(0.85, 0.0, distance)
        ground[box] = np.minimum(ground[box], distance - 0.75)
        canvas.groove(box, np.abs(distance - 0.62), 0.34, 0.15)
    for k, (center, angle, size) in enumerate(leaves):
        grow(canvas, ground, center, angle, size, seed + k)


def foot_canvas(kind, seed):
    """Relief and engraving of one lobe. Panel x runs across the lobe, y from the edge up to the stem."""
    canvas = Canvas(-32, 32, -1, 83, 0.08)
    X, Y = canvas.X, canvas.Y
    middle = LOBE_RADIUS + 0.4
    side = (np.interp(Y, ARC, AXIS) * math.tan(math.pi / 6) - np.abs(X)) * math.cos(math.pi / 6)
    inset = np.where(Y < middle, np.minimum(middle - np.hypot(X, Y - middle), side), side)
    inset = inset + 0.05 * canvas.noise(seed, 14)
    everywhere = (slice(None), slice(None))
    neck = Y > 66
    for at, width, depth in ((2.5, 0.48, 0.18), (3.35, 0.28, 0.11)):
        canvas.groove(everywhere, np.where(neck, 9, np.abs(inset - at)), width, depth)
    canvas.engrave([(-3.5, 66.0), (3.5, 66.0)], 0.4, 0.14, False)
    canvas.relief -= 0.28 * smooth(3.0, 3.9, inset) * smooth(66, 65, Y)  # the sunk panel inside the frame
    ground = inset - 4.0
    ground = np.minimum(ground, 64.5 - Y)
    if kind == "scroll":
        scroll(canvas, ground, seed)
    else:
        # A sunk medallion behind the applied crucifix or shield, with engraved rays or rosettes outside it.
        center = np.array([0.0, 26.0])
        radius = 17.0 if kind == "crucifix" else 13.5
        distance = np.hypot(X - center[0], Y - center[1])
        cusped = foil(X - center[0], Y - center[1], 8, radius * 0.74, radius * 0.30, math.pi / 8)
        canvas.groove(everywhere, np.abs(cusped), 0.48, 0.18)
        canvas.groove(everywhere, np.abs(cusped + 0.8), 0.22, 0.08)
        ground = np.minimum(ground, np.maximum(cusped - 0.4, -99))
        inner = cusped + 1.1
        if kind == "crucifix":
            theta = np.arctan2(Y - center[1] - 3, X - center[0])
            ray = np.abs((theta * 48 / TAU) % 1 - 0.5) * TAU / 48 * distance
            canvas.groove(everywhere, np.where((inner < 0) & (distance > 3), ray, 9), 0.2, 0.07)
        grow(canvas, ground, (0, 51.0), math.pi / 2, 4.4, seed + 1)
        for leg in (-1, 1):
            stalk = curve([(leg * 1.0, 45.0), (leg * 3.5, 43.5), (leg * 6.0, 45.0)])
            canvas.engrave(stalk, 0.4, 0.15)
            grow(canvas, ground, (leg * 7.6, 46.2), math.radians(90 - leg * 48), 3.4, seed + 2 + leg)
    for angle in (math.radians(43), math.radians(-46)):
        across = X * math.cos(angle) + Y * math.sin(angle) + 0.12 * canvas.noise(seed + 7, 9)
        hatch = np.abs((across / 0.62) % 1 - 0.5) * 0.62
        canvas.groove(
            everywhere, np.where(ground > 0, hatch, 9), 0.17, 0.06 * smooth(-1.6, 0.6, canvas.noise(seed + 8, 7))
        )
    rng = np.random.default_rng(seed + 9)
    for _ in range(4):  # knocks
        x, y, r = rng.uniform(-20, 20), rng.uniform(2, 50), rng.uniform(0.6, 1.8)
        canvas.relief -= rng.uniform(0.02, 0.07) * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / r**2)
    return canvas


KINDS = ("crucifix", "shield", "scroll", "scroll", "scroll", "scroll")


def packed(canvas, seed):
    """The canvas as image channels: engraving height, residue in the cuts, rubbed gilding on the relief."""
    patches = 0.75 + 0.35 * canvas.noise(seed, 6)
    dirt = smooth(0.015, 0.09, blur(canvas.cut, 1)) * patches + 0.25 * smooth(0.02, 0.05, blur(canvas.cut, 6)) * patches
    wear = 0.7 * smooth(0.25, 0.75, canvas.relief - blur(canvas.relief, 18))
    return np.clip(np.stack([0.75 - 2.5 * canvas.cut, dirt, wear, np.ones(canvas.shape)], 2), 0, 1).astype(np.float32)


def picture(name, pixels):
    """A linear image kept inside the .blend."""
    image = bpy.data.images.new(name, pixels.shape[1], pixels.shape[0])
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(pixels.reshape(-1))
    image.pack()
    return image


def foot(parts, gilt):
    atlas, reliefs = None, []
    for k, kind in enumerate(KINDS):
        canvas = foot_canvas(kind, 100 + 20 * k)
        height, width = canvas.shape
        if atlas is None:
            atlas = np.empty((2 * height, 3 * width, 4), np.float32)
        row, column = divmod(k, 3)
        atlas[row * height : (row + 1) * height, column * width : (column + 1) * width] = packed(canvas, 300 + k)
        reliefs.append(blur(canvas.relief, 1))
    image = picture("Foot engraving", atlas)
    del atlas

    rows, columns = 180, 960
    at = np.linspace(0, 1, rows) ** 0.93 * (len(SPREAD) - 1)
    spread, z, arc = (np.interp(at, np.arange(len(SPREAD)), v)[:, None] for v in (SPREAD, HEIGHT, ARC))
    phi = TAU * np.arange(columns) / columns + SEXTANT / 2  # face columns start on a valley

    def panel(angle):
        """Radius and panel coordinates for angles measured from a lobe axis."""
        edge = lobed(angle, 0.4)
        radius = NECK / np.cos(angle) * (1 - spread) + edge * spread
        return radius, radius * np.sin(angle), arc + spread * (LOBE_OFFSET + LOBE_RADIUS + 0.4 - np.cos(angle) * edge)

    per = columns // 6
    left = TAU * (np.arange(columns) % per) / columns - SEXTANT / 2
    lobe = (np.arange(columns) // per + 1) % 6
    uv = []
    for angle in (left, left + TAU / columns):
        _, x, y = panel(angle[None])
        u = (lobe % 3 + ((x - canvas.x0) / 0.08 + 0.5) / width) / 3
        v = (lobe // 3 + ((y - canvas.y0) / 0.08 + 0.5) / height) / 2
        uv.append(np.stack([u, v], 2))
    radius, x, y = panel(left[None])
    points = np.stack([radius * np.cos(phi), radius * np.sin(phi), z + 0 * phi], 2)
    relief = np.zeros((rows, columns))
    for k, lobe_relief in enumerate(reliefs):
        mine = np.where(lobe == k)[0]
        relief[:, mine] = canvas.sample(lobe_relief, x[:, mine], y[:, mine])
    # Both lobes must agree on the shared valley.
    valley = np.abs(np.abs(left) - SEXTANT / 2) < 1e-9
    relief[:, valley] = np.minimum(relief[:, valley], 0)
    n = normals(points, True)
    hammer = 0.022 * facets(31, phi * 45, arc + 0 * phi, 5.2, TAU * 45)
    sag = 0.12 * waves(32, 34, points[..., 0], points[..., 1])
    points += n * (relief + hammer + sag)[..., None]
    k = blur(curvature(points, True), 2, True)
    shape = Shape()
    shape.grid(points, True, wear=smooth(0.22, 0.9, k), dirt=smooth(0.25, 1.2, -k), uv=uv)
    add_to(parts, "Foot", shape, gilt("Gilt, engraved", image))


def frame(k, tilt=0.0):
    """Rotation from lobe-local to chalice space for lobe `k`."""
    a = SEXTANT * k + tilt
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def applied(shape, k, center, X, Y, sdf, height, foot_gap=-0.4, wear=0.0, dirt=0.0):
    """Solder a relief cut along `sdf` onto the foot of lobe `k`."""
    base = panel_point(X, Y + center) @ frame(k).T
    n = normals(base)
    shape.plate(sdf, base + n * height[..., None], base + n * foot_gap, wear, dirt)


def crucifix(shape):
    """A small cast crucifix, soldered to the front lobe with its head towards the stem."""
    X, Y = np.meshgrid(np.arange(-9.6, 9.61, 0.13), np.arange(-13.5, 12.01, 0.13))
    ends = [
        foil(X - x, Y - y, 3, 0.95, 0.85, a)
        for x, y, a in ((-7.6, 3.4, math.pi), (7.6, 3.4, 0), (0, 10.2, math.pi / 2), (0, -11.6, -math.pi / 2))
    ]
    beam = np.minimum(
        np.maximum(np.abs(X) - 1.05, np.abs(Y + 0.7) - 11.2), np.maximum(np.abs(Y - 3.4) - 1.0, np.abs(X) - 7.6)
    )
    cross = np.minimum.reduce([beam, *ends])
    grain = 0.03 * np.sin(X * 9 + 1.5 * waves(5, 6, X, Y)) * (np.abs(X) < 1.05)
    height = 0.75 - rounded(cross, 0.28) + grain

    def limb(points, radii, lift=0.0):
        distance, along = polyline(X, Y, points)
        radius = np.interp(along, np.linspace(0, 1, len(radii)), radii)
        return 0.7 + lift + np.sqrt(np.maximum(radius**2 - distance**2, 0)) * 1.15, distance - radius

    body = [
        limb([(-0.95, 2.5), (-3.8, 3.2), (-7.1, 4.3)], [0.62, 0.50, 0.32]),
        limb([(0.95, 2.5), (3.8, 3.1), (7.1, 4.2)], [0.62, 0.50, 0.32]),
        limb([(0.0, 2.6), (0.15, 0.3), (0.35, -2.2)], [1.30, 1.18, 0.98], 0.1),
        limb([(0.75, -2.4), (1.1, -5.4), (0.45, -9.3)], [0.88, 0.62, 0.40], 0.15),
        limb([(-0.05, -2.4), (0.35, -5.5), (0.15, -9.0)], [0.85, 0.60, 0.40], 0.0),
        limb([(0.15, -9.0), (0.05, -10.2)], [0.42, 0.32], 0.1),
        limb([(0.5, 4.35), (0.62, 4.9)], [0.80, 0.84], 0.55),
    ]
    cloth, cloth_edge = limb([(-0.55, -2.35), (1.35, -2.85)], [1.05, 1.0], 0.22)
    body.append((cloth + 0.09 * np.sin(6.5 * Y + 2 * X), cloth_edge))
    hair, hair_edge = limb([(-0.1, 4.0), (0.05, 5.1), (1.15, 5.0)], [0.5, 0.6, 0.45], 0.45)
    body.append((hair + 0.06 * np.sin(11 * X + 6 * Y), hair_edge))
    halo = np.hypot(X - 0.55, Y - 4.75)
    height = np.maximum(height, np.where(halo < 1.9, 1.0 + 0.1 * np.cos(halo * 9), 0))
    cross = np.minimum(cross, halo - 1.9)
    crown = np.where((halo > 0.7) & (halo < 1.0), 0.05 * np.sin(np.arctan2(Y - 4.75, X - 0.55) * 14), 0)
    for lift, edge in body:
        height = np.maximum(height, np.where(edge < 0, lift + crown, 0))
        cross = np.minimum(cross, edge)
    height -= 0.10 * np.exp(-(((X - 0.1) / 0.16) ** 2)) * ((Y < 1.6) & (Y > -1.2))  # breastbone
    for y in (0.9, 0.35, -0.2):
        height -= 0.05 * np.exp(-(((Y - y + 0.22 * np.abs(X - 0.1)) / 0.12) ** 2)) * (np.abs(X - 0.1) < 1.0)  # ribs
    height = blur(height, 1)
    hollow = height - blur(height, 5)
    applied(shape, 0, 26.0, X, Y, cross, height, wear=smooth(0.12, 0.45, hollow), dirt=smooth(-0.06, -0.4, hollow))


def shield(shape, enamel, k):
    """An applied shield of arms: a gilt bend between two roses on red enamel."""
    X, Y = np.meshgrid(np.arange(-7.5, 7.51, 0.15), np.arange(-8.5, 7.51, 0.15))
    Y = -Y[::-1]  # the shield hangs with its point to the edge of the foot
    outline = np.maximum(
        np.where(Y > 0.5, np.abs(X) - 6.1, np.maximum(np.hypot(X + 5.0, Y - 0.5), np.hypot(X - 5.0, Y - 0.5)) - 11.1),
        Y - 6.6,
    )
    bend = np.abs((X + Y - 0.4) * math.sqrt(0.5)) - 1.25
    roses = [foil(X - x, Y - y, 5, 0.85, 0.62, math.pi / 2) for x, y in ((2.9, 3.3), (-2.4, -2.6))]
    metal = np.maximum(np.minimum.reduce([bend, *roses, -(outline + 0.95)]), outline)
    applied(
        shape, k, 26.0, X, Y, metal, 1.0 - rounded(outline, 0.35) - 0.5 * rounded(metal, 0.12), wear=0.35, dirt=0.05
    )
    applied(
        enamel,
        k,
        26.0,
        X,
        Y,
        outline + 0.5,
        0.86 + 0.012 * waves(41, 2.5, X, Y) - 0.05 * smooth(-0.7, 0.0, -metal),
        0.0,
    )


def gallery(shape):
    """The upright wall of the foot, sawn through with a row of quatrefoils."""
    valley = lobed(np.array(SEXTANT / 2 - 1e-9), 0.0)
    reach = math.atan2(valley * 0.5, valley * math.cos(math.pi / 6) - LOBE_OFFSET)
    length, height = 2 * reach * LOBE_RADIUS, 8.4
    columns, rows = int(length / 0.24), int(height / 0.24)
    S, Z = np.meshgrid(np.linspace(-length / 2, length / 2, columns), np.linspace(0, height, rows))
    count = 11
    pitch = (length - 1.6) / count
    for k in range(6):
        rng = np.random.default_rng(60 + k)
        holes = np.full(S.shape, 9.0)
        for j in range(count):
            x, z = S - (j - (count - 1) / 2) * pitch - rng.uniform(-0.12, 0.12), Z - height / 2 - rng.uniform(-0.1, 0.1)
            spread, size, turn = (
                1.42 * rng.uniform(0.96, 1.04),
                1.22 * rng.uniform(0.94, 1.04),
                rng.uniform(-0.05, 0.05),
            )
            holes = np.minimum(holes, foil(x, z, 4, spread, size, math.pi / 4 + turn))
            for up in (-1, 1):
                dagger = foil(S - (j - count / 2) * pitch, (Z - height / 2) * up - 2.75, 3, 0.42, 0.40, -math.pi / 2)
                holes = np.minimum(holes, np.where(j > 0, dagger, 9))
        holes += 0.05 * waves(70 + k, 2.2, S, Z)
        angle = S / LOBE_RADIUS
        bump = 0.05 * waves(80 + k, 11, S, Z)

        def wall(d, angle=angle, k=k):
            r = LOBE_RADIUS + d
            return np.stack([LOBE_OFFSET + r * np.cos(angle), r * np.sin(angle), Z + 2.2], 2) @ frame(k).T

        shape.plate(
            -holes,
            wall(bump - rounded(-holes, 0.22)),
            wall(-1.0),
            wear=0.5 * smooth(-0.35, -0.1, -holes),
            dirt=0.5 * smooth(1.2, 0.0, Z) + 0.5 * smooth(height - 1.2, height, Z),
        )


# Stem, knop and calyx


def window_face(shape, k, inner, z0, height, design, seed):
    """One face of the stem with blind tracery sunk into it."""
    half = inner * math.tan(math.pi / 6)
    X, Y = np.meshgrid(np.linspace(-half, half, int(2 * half / 0.145)), np.linspace(0, height, int(height / 0.145)))
    rng = np.random.default_rng(seed)
    x, y = X - rng.uniform(-0.08, 0.08), Y - rng.uniform(-0.08, 0.08)
    if design == "windows":
        arch = lancet(x, y, 3.55, 1.0, height - 7.1)
        lights = np.minimum(
            *[
                np.minimum(
                    lancet(x - s * 1.72, y, 1.25, 1.5, height - 8.6),
                    foil(x - s * 1.72, y - height + 8.3, 3, 0.66, 0.74, math.pi / 2),
                )
                for s in (-1, 1)
            ]
        )
        rose = foil(x, y - (height - 4.75), 4, 0.98, 0.84, 0.0)
        holes = np.maximum(np.minimum(lights, rose), arch + 0.35)
        spandrel = np.minimum(*[foil(x - s * 3.3, y - height + 1.7, 3, 0.45, 0.45, math.pi / 2) for s in (-1, 1)])
        holes = np.minimum(holes, spandrel)
    else:
        arch = foil(x, y - height / 2, 4, 2.15, 1.95, 0.0)
        holes = np.minimum(np.maximum(foil(x, y - height / 2, 4, 1.55, 1.25, math.pi / 4), arch + 0.5), 9)
        for s in (-1, 1):
            for t in (-1, 1):
                holes = np.minimum(holes, foil(x - s * 3.0, y - height / 2 - t * 3.7, 3, 0.55, 0.5, -t * math.pi / 2))
    holes = holes + 0.03 * waves(seed + 1, 2.0, X, Y)
    sink = 0.35 * smooth(0.06, -0.10, arch) + 0.85 * smooth(0.07, -0.12, holes)
    out = inner - sink + 0.03 * waves(seed + 2, 5, X, Y)
    shape.grid(
        np.stack([out, X, Y + z0], 2) @ frame(k).T,
        wear=smooth(0.02, 0.35, blur(sink, 3) - sink) * 0.7,
        dirt=smooth(0.12, 0.9, sink),
    )


def buttress(shape, k, inner, z0, height):
    """A stepped corner shaft ending in a small gable."""
    corner = inner / math.cos(math.pi / 6)
    phi = TAU * np.arange(24) / 24 + TAU / 48
    square = 1 / np.maximum(np.abs(np.cos(phi)), np.abs(np.sin(phi)))
    square = np.minimum(square, 1.28)
    profile = fillet(
        [
            (1.15, 0),
            (1.15, height * 0.32),
            (0.92, height * 0.38),
            (0.92, height * 0.72),
            (1.2, height * 0.74),
            (1.1, height * 0.79),
            (0.55, height * 0.93),
            (0.45, height * 0.95),
            (0.4, height * 0.985),
            (0.02, height),
        ],
        0.14,
        3,
    )
    radius = profile[:, :1] * square
    local = np.stack([corner - 0.35 + radius * np.cos(phi), radius * np.sin(phi), profile[:, 1:] + z0 + 0 * phi], 2)
    shape.grid(local @ frame(k, SEXTANT / 2).T, True)


def stem(parts, metal):
    shape = Shape()
    hexed = 360
    steps = [
        (-3.0, -0.6),
        (0.5, -0.2),
        (1.9, 0.6),
        (2.3, 1.2),
        (2.3, 1.9),
        (1.4, 2.4),
        (1.0, 3.0),
        (1.5, 3.6),
        (1.5, 4.2),
        (0.4, 4.6),
        (-3.0, 4.6),
    ]
    ring(shape, fillet([(d, FOOT_TOP - 0.6 + h) for d, h in steps], 0.25), hexagonal(8.9), hexed, 200)
    ring(shape, fillet([(d, 78.6 - h) for d, h in steps][::-1], 0.25), hexagonal(8.9), hexed, 204)
    ring(shape, fillet([(d, 103.4 + h) for d, h in steps], 0.25), hexagonal(8.7), hexed, 208)
    top = [
        (-3.0, 119.2),
        (0.5, 119.4),
        (1.4, 120.2),
        (1.4, 120.9),
        (0.5, 121.5),
        (0.6, 122.2),
        (2.6, 123.2),
        (3.2, 124.2),
        (3.0, 125.4),
        (-3.0, 125.6),
    ]
    ring(shape, fillet(top, 0.25), hexagonal(8.7), hexed, 212)
    for inner, z in ((10.95, FOOT_TOP + 4.15), (10.6, 119.3)):
        rope(shape, loop(hexagonal(inner - 0.3), 0, z), 0.42, 1.5, seed=int(z))
    for k in range(6):
        window_face(shape, k, 8.8, 60.0, 14.6, "windows", 220 + 3 * k)
        window_face(shape, k, 8.6, 107.4, 12.2, "rose", 250 + 3 * k)
        buttress(shape, k, 8.8, 59.9, 14.4)
        buttress(shape, k, 8.6, 107.3, 12.0)
    add_to(parts, "Stem", shape, metal)


KNOP_Z, KNOP_R, KNOP_H = 91.0, 19.6, 13.8


def knop(parts, metal, enamel):
    canvas = Canvas(-1, KNOP_R * TAU + 1, -23, 23, 0.11)
    X, Y = canvas.X, canvas.Y
    latitude = Y / 17.0  # radians, close to equal arc length along the meridian
    phi = X / KNOP_R
    width = np.cos(np.clip(latitude, -1.25, 1.25)) ** 0.8 * KNOP_R
    boss = nearest(phi) * width
    petal = nearest(phi + SEXTANT / 2) * width
    up = np.abs(Y)
    # A pointed petal between two bosses above and below the girdle, with a sunk tracery light in each.
    shape = np.maximum(np.hypot(np.abs(petal) + 9.0, up - 9.2) - 13.8, 1.0 - up)
    relief = 1.15 * smooth(0.25, -1.9, shape) - 0.35 * smooth(0.9, 0.1, np.abs(shape - 0.45))
    sunk = [
        foil(petal, up - 7.0, 4, 1.35, 1.15, math.pi / 4),
        np.maximum(np.hypot(np.abs(petal) + 3.2, up - 13.6) - 4.3, 10.6 - up),
    ]
    sunk += [np.maximum(np.hypot(np.abs(petal - s * 2.35) + 1.5, up - 3.4) - 2.35, 1.9 - up) for s in (-1, 1)]
    holes = np.minimum.reduce(sunk) + 0.04 * canvas.noise(270, 2.4)
    relief -= 1.0 * smooth(0.07, -0.16, holes)
    ivy = np.maximum(np.hypot(np.abs(boss) + 5.0, up - 13.2) - 7.4, 8.2 - up)
    relief += 0.8 * smooth(0.2, -1.4, ivy) - 0.3 * smooth(0.22, 0.05, np.abs(boss)) * (ivy < -0.4)
    girdle = smooth(0.95, 0.7, up)
    relief = relief * (1 - girdle) + girdle * (0.55 + 0.25 * np.cos(X * TAU / 1.55) ** 2 * smooth(0.8, 0.0, up))
    relief += 0.05 * canvas.noise(272, 7)

    columns, rows = 768, 220
    a = TAU * np.arange(columns) / columns
    b = np.linspace(-1.27, 1.27, rows)[:, None]
    radius = KNOP_R * np.cos(b) ** 0.82
    points = np.stack([radius * np.cos(a), radius * np.sin(a), KNOP_Z + KNOP_H * np.sin(b) + 0 * a], 2)
    x, y = a * KNOP_R + 0 * b, b * 17.0 + 0 * a
    height = canvas.sample(blur(relief, 1), x, y)
    points += normals(points, True) * height[..., None]
    hollow = height - blur(height, 6, True)
    shape = Shape()
    shape.grid(
        points,
        True,
        wear=smooth(0.10, 0.42, hollow),
        dirt=np.maximum(smooth(-0.10, -0.5, hollow), smooth(0.0, -0.2, canvas.sample(holes, x, y))),
    )

    glass = Shape()
    letters = textura()
    step = 0.15
    P, Q = np.meshgrid(np.arange(-6.6, 6.61, step), np.arange(-6.6, 6.61, step))
    diamond = (np.abs(P) + np.abs(Q)) * math.sqrt(0.5)
    angle = TAU * np.arange(160) / 160
    lozenge = 1 / (np.abs(np.cos(angle)) + np.abs(np.sin(angle)))
    lozenge = np.minimum(lozenge, 0.965)
    for k, letter in enumerate("ihesus"):
        k = (k + 5) % 6  # the word starts one boss left of the crucifix lobe
        turn = frame(k, 0.012 * math.sin(5 * k))
        profile = fillet(
            [(6.7, 14.0), (6.7, 19.6), (7.6, 20.2), (7.6, 21.0), (7.0, 21.7), (6.9, 23.6), (5.75, 23.7), (5.7, 23.0)],
            0.2,
        )
        reach = profile[:, :1] * lozenge
        lift = profile[:, 1:] + 0.03 * waves(280 + k, 5, reach * np.cos(angle), reach * np.sin(angle))
        points = np.stack([lift, reach * np.cos(angle), KNOP_Z + reach * np.sin(angle)], 2)
        shape.grid(points @ turn.T, True)
        dome = 0.16 * (1 - (diamond / 4.1) ** 2)

        def face(height, turn=turn):
            return np.stack([23.3 + height, P, KNOP_Z + Q], 2) @ turn.T

        sign = letters[letter](P, Q)
        edge = diamond - 5.72 * math.sqrt(0.5)
        glass.plate(
            edge,
            face(dome + 0.012 * waves(290 + k, 1.8, P, Q) - 0.05 * smooth(0.3, 0.0, np.abs(sign))),
            face(dome - 0.4),
        )
        sign = sign + 0.03 * waves(296 + k, 1.5, P, Q)
        shape.plate(np.maximum(sign, edge + 0.1), face(dome + 0.035 - rounded(sign, 0.07)), face(dome - 0.4), wear=0.3)
    add_to(parts, "Knop", shape, metal)
    add_to(parts, "Blue enamel", glass, enamel)


def textura():
    """The minuscules of `ihesus` in a broad-nib book hand, as signed distances around the origin."""

    def minim(x, low, high, w=0.62):
        return [(x - w, low + w), (x, low), (x + w, low + w), (x + w, high - w), (x, high), (x - w, high - w)]

    def diamond(x, y, w=0.72):
        return [(x - w, y), (x, y - w), (x + w, y), (x, y + w)]

    def slant(x0, y0, x1, y1, w=0.2):
        return [(x0, y0 - w), (x1, y1 - w), (x1, y1 + w), (x0, y0 + w)]

    glyphs = {
        "i": [minim(0, -2.2, 1.9), slant(-0.3, 2.7, 0.6, 3.2, 0.16)],
        "h": [minim(-1.05, -2.2, 3.4), diamond(0.35, 1.35), minim(1.15, -1.7, 1.6), slant(0.2, -2.6, 1.2, -1.4, 0.16)],
        "e": [
            minim(-0.75, -2.2, 1.9),
            diamond(0.75, 1.2, 0.8),
            slant(-0.7, -0.45, 1.3, 0.75, 0.16),
            diamond(0.45, -1.6, 0.62),
        ],
        "s": [
            minim(-0.75, 0.0, 1.9, 0.6),
            minim(0.75, -2.2, 0.35, 0.6),
            diamond(0.75, 1.35, 0.68),
            diamond(-0.75, -1.6, 0.68),
            slant(-0.8, 0.45, 0.8, -0.25, 0.3),
        ],
        "u": [minim(-1.05, -2.2, 1.9), minim(1.05, -2.2, 1.9), slant(-0.9, -1.9, 0.9, -1.0, 0.18)],
    }
    return {
        key: lambda X, Y, shapes=shapes: np.minimum.reduce([polygon(X, Y, s) for s in shapes])
        for key, shapes in glyphs.items()
    }


CUP_Z = 124.4
CUP = spline(
    [
        (0, 0),
        (9, 0.5),
        (18.5, 3.7),
        (25.8, 10),
        (31.2, 19.5),
        (35.6, 32),
        (39.6, 47),
        (43.4, 62),
        (46.8, 76),
        (49.0, 84.4),
    ],
    600,
)
CUP_ARC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(CUP, axis=0), axis=1))]


def cup_point(phi, arc, lift=0.0):
    """A point on the cup, `arc` along its profile from the centre of the base and `lift` off the surface."""
    r, z = (np.interp(arc, CUP_ARC, CUP[:, k]) for k in (0, 1))
    slope = [np.interp(arc, CUP_ARC, np.gradient(CUP[:, k], CUP_ARC)) for k in (0, 1)]
    r, z = r + slope[1] * lift, z - slope[0] * lift
    # Raised by eye: slightly oval, and the lip rises and falls.
    share = np.clip(arc / CUP_ARC[-1], 0, 1)
    r = r * (1 + share * (0.0045 * np.cos(2 * phi + 0.7) + 0.0022 * np.cos(3 * phi + 2.0) + 0.0012 * np.cos(5 * phi)))
    z = z + share**3 * (0.32 * np.cos(phi - 2.2) + 0.16 * np.cos(3 * phi + 0.4) + 0.09 * np.cos(7 * phi + 1.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), CUP_Z + z], -1)


def calyx(parts, metal):
    """Twelve engraved sepals around the bowl under a pierced cresting of lilies."""
    start, band, end = 11.0, 34.0, 47.5
    columns = 1080
    X, S = np.meshgrid(TAU * np.arange(columns + 1) / columns, np.arange(start, end + 0.01, 0.21))
    radius = np.interp(S, CUP_ARC, CUP[:, 0])
    shape = Shape()
    rng = np.random.default_rng(310)
    crest, relief = S - band - 2.0, np.zeros(X.shape)
    pitch = TAU / 12
    lights, ribs = np.full(X.shape, 9.0), np.full(X.shape, 9.0)
    per = columns // 12
    for j in range(13):  # lilies stand on the ribs between the sepals, half of one at each end of the sheet
        near = slice(None), slice(max(0, (j - 1) * per), (j + 1) * per + 1)
        s, x = S[near], (X[near] - j * pitch - rng.uniform(-0.004, 0.004)) * radius[near]
        flower = lily(x, s - band - 1.6, 10.6 * rng.uniform(0.97, 1.03))
        crest[near] = np.minimum(crest[near], flower)
        relief[near] = np.maximum(relief[near], 0.45 * smooth(0.0, -1.1, flower) * (s > band + 1.6))
        if j == 12:
            break
        near = slice(None), slice(max(0, j * per - per // 4), (j + 1) * per + per // 4)
        s, x = S[near], (X[near] - (j + 0.5) * pitch) * radius[near]
        arch = np.where(s > band + 1.2, np.abs(np.hypot(x, s - band - 1.2) - 5.2) - 0.42, 9)
        bud = np.minimum(
            foil(x, s - band - 8.2, 3, 0.85, 0.82, math.pi / 2),
            np.maximum(np.abs(x) - 0.35, np.abs(s - band - 6.9) - 0.9),
        )
        arch = np.minimum(arch, bud)
        crest[near] = np.minimum(crest[near], arch)
        relief[near] = np.maximum(relief[near], 0.3 * smooth(0.0, -0.4, arch))
        half = np.clip(radius[near] * pitch / 2 - 0.9, 0.5, None)
        sepal = np.maximum(np.abs(x) - half * np.sqrt(np.clip((band - 1.4 - s) / 9.0, 0, 1)), start + 1 - s)
        lights[near] = np.minimum(lights[near], sepal)
        veins = np.minimum.reduce(
            [np.abs(s - start - 3 - 3.2 * branch - 0.75 * np.abs(x)) * 0.8 for branch in range(6)]
        )
        ribs[near] = np.minimum(ribs[near], np.where(sepal < -0.45, np.minimum(np.abs(x), veins), 9))
    body = S < band
    relief += body * (
        0.55 * smooth(0.1, -1.4, lights)
        - 0.16 * smooth(0.22, 0.04, ribs)
        - 0.2 * smooth(0.35, 0.05, np.abs(lights - 0.1))
    )
    relief += 0.35 * smooth(0.9, 0.5, np.abs(S - band - 0.9)) + 0.03 * sheet(312, 6, X[0] * 30, S[:, 0])
    flare = 0.9 * smooth(band + 3, end, S) ** 1.5 * (1 + 0.5 * np.sin(12 * X + 3 * np.sin(X)))
    outline = np.maximum(crest + 0.03 * sheet(313, 2, X[0] * 34, S[:, 0]), start - S + 0.01)
    front = cup_point(X, S, 0.95 + relief - rounded(outline, 0.24) + flare)
    hollow = relief - blur(relief, 4)
    shape.plate(
        outline,
        front,
        cup_point(X, S, 0.12 + flare),
        wear=smooth(0.06, 0.32, hollow) + 0.5 * smooth(-0.5, -0.1, outline) * ~body,
        dirt=smooth(-0.04, -0.25, hollow),
    )
    for arc, thick in ((12.3, 0.55), (band - 0.55, 0.5), (band + 2.35, 0.36)):
        path = cup_point(TAU * np.arange(1200) / 1200, np.full(1200, arc), 1.15)
        rope(shape, path, thick, thick * 3.4, seed=int(arc * 10))
    add_to(parts, "Calyx", shape, metal)


def handling(columns, rows, around, up):
    """Fingerprints, wiping and scratches on the cup: red is skin grease, green a scratch height, blue rubbed gilding."""
    across, along = np.arange(columns) * around / columns, np.arange(rows) * up / rows
    X, Y = np.meshgrid(across, along)
    rng = np.random.default_rng(330)
    grease = 0.16 * smooth(0.2, 1.8, sheet(331, 38, across, along * 1.6)) + 0.10 * smooth(
        0.3, 1.6, sheet(332, 7, across * 0.35, along * 1.2)
    )
    prints = [
        (0.735, 62, 0.35),
        (0.775, 67, 0.15),
        (0.81, 60, -0.1),
        (0.69, 41, 0.9),
        (0.93, 72, -0.5),
        (0.60, 76, 0.4),
        (0.865, 80, -0.8),
        (0.35, 60, 0.2),
    ]
    for k, (share, height, angle) in enumerate(prints):
        x, y = X - share * around, Y - height
        x, y = x * math.cos(angle) + y * math.sin(angle), y * math.cos(angle) - x * math.sin(angle)
        oval = np.hypot(x / 7.0, y / 10.0)
        near = oval < 1.4
        # Ridges arch over the finger and flatten towards the first joint.
        bend = y[near] + 0.05 * x[near] ** 2 - 4.5 * np.exp(-((x[near] / 3.2) ** 2)) * smooth(-7, 2, y[near])
        bend = bend + 0.25 * waves(340 + k, 13, x[near], y[near])
        ridges = 0.5 + 0.5 * np.sin(TAU * bend / 0.5)
        press = smooth(1.05, 0.72, oval[near]) * np.clip(0.75 + 0.35 * waves(350 + k, 5, x[near], y[near]), 0, 1)
        grease[near] = np.maximum(
            grease[near], press * (0.25 + 0.75 * smooth(0.25, 0.7, ridges)) * rng.uniform(0.30, 0.62)
        )
    scratch = np.zeros(X.shape)
    for _ in range(170):
        a = rng.normal(0.25, 0.5) if rng.uniform() < 0.7 else rng.uniform(0, math.pi)
        size, x, y = rng.uniform(2, 26), rng.uniform(0, around), rng.uniform(15, up)
        steps = int(size / 0.05)
        t = np.linspace(-0.5, 0.5, steps)
        bow = rng.normal(0, 0.05) * size * (t**2 - 0.25)
        column = ((x + t * size * math.cos(a) - bow * math.sin(a)) * columns / around).astype(int) % columns
        row = ((y + t * size * math.sin(a) + bow * math.cos(a)) * rows / up).astype(int)
        keep = (row > 0) & (row < rows)
        scratch[row[keep], column[keep]] = rng.uniform(0.25, 1.0)
    rubbed = smooth(up - 2.4, up - 0.3, Y + 0.5 * sheet(360, 9, across, along)) + 0.5 * smooth(
        1.6, 2.6, sheet(361, 26, across, along) + 0.4 * sheet(362, 3, across, along)
    )
    return np.stack([grease, blur(scratch, 1) * 1.6, rubbed, np.ones(X.shape)], 2)


def cup(parts, gilt):
    columns, rim, wall = 576, 12, 1.0
    top = CUP_ARC[-1]
    phi = TAU * np.arange(columns) / columns
    outer, inner = np.linspace(9.0, top, 150)[:, None], np.linspace(top, 0.001, 110)[:, None]
    around = 42 * phi[None]
    outside = -0.050 * facets(320, around + 0 * outer, outer + 0 * phi, 6.4, 42 * TAU) + 0.05 * waves(
        321, 26, np.cos(phi) * 42, np.sin(phi) * 42, outer + 0 * phi
    )
    inside = -0.060 * facets(322, around + 0 * inner, inner + 0 * phi, 7.2, 42 * TAU) - 0.05 * waves(
        323, 24, np.cos(phi) * 42, np.sin(phi) * 42, inner + 0 * phi
    )
    thick = wall + 0.3 * smooth(top - 25, 20, inner) + 0.10 * waves(324, 60, np.cos(phi) * 42, np.sin(phi) * 42)
    a = np.linspace(0, math.pi, rim)[1:-1, None]
    lip = np.concatenate(
        [cup_point(phi, top + 0.45 * thick[:1] * np.sin(t), -thick[:1] * (1 - np.cos(t)) / 2) for t in a]
    )
    points = np.concatenate(
        [
            cup_point(phi, outer, outside * smooth(top, top - 3, outer)),
            lip,
            cup_point(phi, inner, -thick + inside * smooth(top, top - 3, inner)),
        ]
    )
    # The outline beyond the profile's end continues straight.
    rise = np.zeros((rim - 2, columns))
    rise[:] = 0.45 * thick[:1] * np.sin(a)
    points[len(outer) : len(outer) + rim - 2, :, 2] += rise
    v = np.concatenate([outer, np.full((rim - 2, 1), top), inner])[:, 0] / top
    uv = [np.stack(np.broadcast_arrays((np.arange(columns) + s)[None] / columns, v[:, None] * 0.98), 2) for s in (0, 1)]
    marks = picture("Cup handling", np.clip(handling(2200, 790, 42 * TAU, top), 0, 1).astype(np.float32))
    wear = np.zeros(points.shape[:2])
    wear[len(outer) : len(outer) + rim - 2] = 0.75
    shape = Shape()
    shape.grid(points, True, wear=wear, dirt=0.0, uv=uv)
    add_to(parts, "Cup", shape, gilt("Gilt, handled", marks))


# Materials


def node(tree, kind, inputs=None, **properties):
    """A new shader node with sockets linked or set. Mix nodes take their typed sockets by identifier."""
    item = tree.nodes.new("ShaderNode" + kind)
    for key, value in properties.items():
        setattr(item, key, value)
    for key, value in (inputs or {}).items():
        socket = (
            item.inputs[key] if isinstance(key, int) else next(s for s in item.inputs if key in (s.identifier, s.name))
        )
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, socket)
        else:
            socket.default_value = value
    return item


def maths(tree, operation, a, b=0.0, c=0.0, clamp=False):
    return node(tree, "Math", {0: a, 1: b, 2: c}, operation=operation, use_clamp=clamp).outputs[0]


def blend(tree, factor, a, b):
    item = node(tree, "Mix", {"Factor_Float": factor, "A_Color": a, "B_Color": b}, data_type="RGBA")
    return next(s for s in item.outputs if s.identifier == "Result_Color")


def ramp(tree, value, low, high):
    return node(
        tree, "MapRange", {"Value": value, "From Min": low, "From Max": high}, interpolation_type="SMOOTHSTEP"
    ).outputs[0]


def noise(tree, coordinates, size, detail=2.0, stretch=None):
    """Noise with features of about `size` metres."""
    if stretch:
        coordinates = node(
            tree, "Mapping", {"Vector": coordinates, "Rotation": stretch[:3], "Scale": stretch[3:]}
        ).outputs[0]
    return node(tree, "TexNoise", {"Vector": coordinates, "Scale": 1 / size, "Detail": detail}).outputs[0]


GOLD, PALE, THIN = (0.97, 0.70, 0.29, 1), (0.95, 0.74, 0.40, 1), (0.90, 0.58, 0.27, 1)
SILVER, TARNISH, GRIME = (0.93, 0.90, 0.83, 1), (0.42, 0.33, 0.23, 1), (0.030, 0.021, 0.014, 1)


def metal(name, image=None, kind="", base=(GOLD, PALE, THIN), under=SILVER, rough=0.115, scale=1.0, grime=1.0):
    """Worn precious metal: gilding over silver with residue in every hollow.

    `image` is the foot's engraving or the cup's handling map, read by UV. `scale` is the reach and `grime` the
    amount of the residue."""
    material, sharp = principled(name, Metallic=1.0)
    tree = material.node_tree
    link = tree.links.new
    # Every object gets its own stretch of the noise.
    offset = maths(tree, "MULTIPLY", node(tree, "ObjectInfo").outputs["Random"], 7.0)
    space = node(tree, "VectorMath", {0: node(tree, "TexCoord").outputs["Object"], 1: offset}, operation="ADD").outputs[
        0
    ]
    wear = node(tree, "Attribute", attribute_name="wear").outputs["Fac"]
    dirt = node(tree, "Attribute", attribute_name="dirt").outputs["Fac"]
    broad, patch, grain = noise(tree, space, 0.030, 3), noise(tree, space, 0.0045, 4), noise(tree, space, 0.0007, 3)
    film = maths(tree, "MULTIPLY", ramp(tree, noise(tree, space, 0.014, 5), 0.46, 0.72), 0.35)
    normal = None
    if image:
        sheet = node(tree, "TexImage", image=image, interpolation="Cubic")
        red, green, blue = node(tree, "SeparateColor", {"Color": sheet.outputs["Color"]}).outputs[:3]
        if kind == "engraving":
            wear, dirt = maths(tree, "MAXIMUM", wear, blue), maths(tree, "MAXIMUM", dirt, green)
            normal = node(tree, "Bump", {"Height": red, "Distance": 0.4 * MM, "Strength": 1.0}).outputs[0]
        else:
            film = maths(tree, "MAXIMUM", film, red)
            wear = maths(tree, "MAXIMUM", wear, blue)
            normal = node(tree, "Bump", {"Height": green, "Distance": -0.02 * MM, "Strength": 1.0}).outputs[0]
    # Polishing lines in two directions, far below a pixel wide.
    for turn, depth in (((0.3, 0.2, 0.4), 0.0011), ((1.2, 0.5, 2.0), 0.0009)):
        streak = noise(tree, space, 0.00016, 1, (*turn, 1, 1, 0.03))
        inputs = {"Height": streak, "Distance": depth * MM, "Strength": 1.0}
        if normal:
            inputs["Normal"] = normal
        normal = node(tree, "Bump", inputs).outputs[0]
    nook = node(tree, "AmbientOcclusion", {"Distance": 2.2 * MM * scale}, samples=6, only_local=False).outputs["AO"]
    nook = ramp(tree, nook, 0.62, 0.18)
    speck = maths(tree, "MULTIPLY_ADD", patch, 0.9, -0.45)
    bare = ramp(
        tree,
        maths(tree, "ADD", wear, maths(tree, "ADD", speck, maths(tree, "MULTIPLY_ADD", grain, 0.4, -0.2))),
        0.42,
        0.72,
    )
    soil = maths(
        tree,
        "ADD",
        maths(tree, "MAXIMUM", dirt, maths(tree, "MULTIPLY", nook, 0.85)),
        maths(tree, "MULTIPLY_ADD", grain, 0.3, -0.17),
        clamp=True,
    )
    soil = maths(
        tree, "MULTIPLY", soil, ramp(tree, maths(tree, "ADD", broad, maths(tree, "MULTIPLY", patch, 0.5)), 0.35, 0.75)
    )
    soil = maths(tree, "MULTIPLY", soil, grime, clamp=True)
    skin = blend(tree, ramp(tree, broad, 0.35, 0.65), base[0], base[1])
    skin = blend(tree, ramp(tree, patch, 0.56, 0.74), skin, base[2])
    skin = blend(tree, maths(tree, "MULTIPLY", bare, 0.85), skin, under)
    link(blend(tree, maths(tree, "MULTIPLY", soil, 0.94), skin, GRIME), sharp.inputs["Base Color"])
    level = maths(tree, "MULTIPLY_ADD", patch, 0.10, rough - 0.045)
    level = maths(tree, "MULTIPLY_ADD", film, 0.22, level)
    level = maths(tree, "MULTIPLY_ADD", soil, 0.40, level)
    link(maths(tree, "SUBTRACT", 1.0, maths(tree, "MULTIPLY", soil, 0.7)), sharp.inputs["Metallic"])
    link(level, sharp.inputs["Roughness"])
    link(normal, sharp.inputs["Normal"])
    # A polished surface keeps a wide faint haze around its sharp reflection.
    haze = node(
        tree,
        "BsdfPrincipled",
        {"Metallic": 1.0, "Roughness": maths(tree, "MULTIPLY_ADD", level, 1.3, 0.22), "Normal": normal},
    )
    link(sharp.inputs["Base Color"].links[0].from_socket, haze.inputs["Base Color"])
    link(sharp.inputs["Metallic"].links[0].from_socket, haze.inputs["Metallic"])
    mix = node(tree, "MixShader", {0: 0.26, 1: sharp.outputs[0], 2: haze.outputs[0]})
    link(mix.outputs[0], next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])
    return material


def enamel(name, color, deep, clear=0.55):
    """Glass fused over silver, seen as a clear coat on a coloured mirror. `clear` is how much of the silver shines through."""
    material, shader = principled(
        name, Metallic=clear, Roughness=0.32, Coat_Weight=1.0, Coat_Roughness=0.05, Coat_IOR=1.55
    )
    tree = material.node_tree
    space = node(tree, "TexCoord").outputs["Object"]
    mottled = blend(tree, ramp(tree, noise(tree, space, 0.0016, 4), 0.35, 0.70), color, deep)
    pits = ramp(tree, noise(tree, space, 0.00035, 1), 0.70, 0.76)
    tree.links.new(blend(tree, pits, mottled, GRIME), shader.inputs["Base Color"])
    uneven = node(tree, "Bump", {"Height": noise(tree, space, 0.0011, 2), "Distance": 0.012 * MM})
    tree.links.new(uneven.outputs[0], shader.inputs["Coat Normal"])
    return material


def add_to(parts, name, shape, material):
    collection, matrix = parts
    item = add(collection, name, shape.mesh(name, material))
    item.matrix_world = matrix
    return item


def chalice(collection):
    parts = collection, Matrix.Translation(CHALICE) @ Matrix.Rotation(TURN, 4, "Z")
    plain = metal("Gilt")
    foot(parts, lambda name, image: metal(name, image, "engraving"))
    base = Shape()
    ring(
        base,
        fillet([(-3, 0.0), (2.6, 0.0), (3.1, 0.5), (3.1, 1.2), (2.5, 1.6), (1.1, 1.9), (0.8, 2.5), (-0.6, 2.6)], 0.22),
        lobed,
        840,
        400,
    )
    ring(
        base,
        fillet(
            [
                (-0.8, 9.9),
                (0.5, 10.0),
                (1.2, 10.7),
                (2.1, 11.2),
                (2.1, 12.2),
                (1.5, 12.8),
                (0.9, 12.9),
                (0.4, 13.05),
                (-1.5, 12.9),
            ],
            0.22,
        ),
        lobed,
        840,
        404,
    )
    rope(base, loop(lobed, 0.62, 3.0, 2880), 0.5, 1.7, seed=408)
    rope(base, loop(lobed, 0.62, 9.6, 2880), 0.5, 1.7, seed=411)
    rope(base, loop(lobed, 0.55, 13.35, 2880), 0.40, 1.4, seed=414)
    gallery(base)
    red = Shape()
    crucifix(base)
    shield(base, red, 1)
    add_to(parts, "Foot mounts", base, plain)
    add_to(parts, "Red enamel", red, enamel("Red enamel", (0.30, 0.006, 0.005, 1), (0.13, 0.003, 0.004, 1), 0.2))
    stem(parts, plain)
    knop(parts, plain, enamel("Blue enamel", (0.018, 0.055, 0.42, 1), (0.008, 0.018, 0.16, 1)))
    calyx(parts, plain)
    cup(parts, lambda name, image: metal(name, image, "handling", rough=0.095))


# The paten


PATEN, PATEN_R = (0.283, -0.174, 0.8047), 60.0


def paten_height(X, Y):
    """The upper face: a wide rim around a six-lobed well."""
    well = foil(X, Y, 6, 21.0, 16.0)
    r = np.hypot(X, Y)
    z = (
        4.9
        + 0.03 * np.maximum(r - 45, -7)
        - 3.5 * smooth(0.5, -3.4, well)
        + 0.16 * np.exp(-(((well - 1.1) / 0.45) ** 2))
    )
    z = z + 0.4 * smooth(PATEN_R - 1.5, PATEN_R - 0.9, r) + 0.14 * waves(501, 55, X, Y) + 0.09 * waves(502, 17, X, Y)
    return z + 0.045 * facets(503, X, Y, 6.0)


def paten(collection):
    canvas = Canvas(-62, 62, -62, 62, 0.11)
    X, Y = canvas.X, canvas.Y
    everywhere = (slice(None), slice(None))
    well, r = foil(X, Y, 6, 21.0, 16.0), np.hypot(X, Y)
    rings = ((r - 56.4, 0.42), (r - 52.2, 0.30), (r - 41.4, 0.30), (r - 13.0, 0.42), (r - 12.0, 0.24))
    for distance, width in ((well - 2.4, 0.42), *rings):
        canvas.groove(everywhere, np.abs(distance), width, 0.38 * width)
    ink = legend(X, Y, "+CALICEM.SALVTARIS.ACCIPIAM.ET.NOMEN.DOMINI.INVOCABO", 43.6, 6.0)
    canvas.cut = np.maximum(canvas.cut, 0.15 * smooth(0.06, -0.32, ink))
    canvas.groove(everywhere, np.abs(ink), 0.26, 0.10)
    # A cross in a roundel at the centre of the well.
    size = 11.0
    u, v = X / size, Y / size
    upright = np.maximum(np.abs(u) - 0.10 - 0.26 * v**2, np.abs(v) - 0.86)
    across = np.maximum(np.abs(v) - 0.10 - 0.26 * u**2, np.abs(u) - 0.86)
    arms = np.minimum(upright, across) * size
    canvas.groove(everywhere, np.abs(arms), 0.36, 0.14)
    hatch = np.abs(((X + Y) * 0.7071 / 0.6) % 1 - 0.5) * 0.6
    canvas.groove(everywhere, np.where((arms > 0.2) & (r < 11.7), hatch, 9), 0.18, 0.07)
    columns = 400
    phi = TAU * np.arange(columns) / columns
    edge = PATEN_R * (1 + 0.0035 * np.cos(2 * phi + 1.1) + 0.0015 * np.cos(5 * phi))
    out, back = np.linspace(0.0001, 1, 36)[:, None], np.linspace(1, 0.0001, 140)[:, None]
    turn = np.linspace(-math.pi / 2, math.pi / 2, 9)[1:-1, None]
    share = np.vstack([out, 1 + 0.45 / PATEN_R * np.cos(turn), back])
    drop = np.concatenate([np.full(36, -0.9), -0.45 + 0.45 * np.sin(turn[:, 0]), np.zeros(140)])[:, None]
    x, y = share * edge * np.cos(phi), share * edge * np.sin(phi)
    points = np.stack([x, y, paten_height(x, y) + drop], 2)
    corners = np.stack([(x + 62.055) / 124.11, (y + 62.055) / 124.11], 2)
    shape = Shape()
    shape.grid(points, True, uv=(corners, np.roll(corners, -1, 1)))
    item = add(
        collection,
        "Paten",
        shape.mesh(
            "Paten", metal("Gilt, paten", picture("Paten engraving", packed(canvas, 510)), "engraving", rough=0.10)
        ),
    )
    item.matrix_world = Matrix.Translation(PATEN) @ Matrix.Rotation(0.4, 4, "Z")


# Coins


# Lombardic capitals as pen strokes in a box one unit high; a leading "~" smooths the stroke.
GLYPHS = {
    "A": (0.80, ["0,0 .24,.95", ".78,0 .48,.95", ".08,.96 .66,.96", ".16,.40 .64,.40"]),
    "B": (0.78, [".10,0 .10,1", "~.10,1 .62,1.06 .70,.70 .44,.54 .12,.54", "~.12,.54 .74,.58 .82,.20 .56,-.05 .10,0"]),
    "C": (0.78, ["~.72,.80 .45,1.06 .02,.88 -.02,.45 .08,.02 .50,-.06 .74,.20"]),
    "D": (0.80, [".10,0 .10,1", "~.10,1 .60,1.04 .82,.62 .78,.18 .50,-.04 .10,0"]),
    "E": (0.78, ["~.72,.82 .45,1.06 .02,.88 -.02,.45 .08,.02 .50,-.06 .74,.18", ".02,.50 .62,.50", ".72,.82 .74,.18"]),
    "G": (0.82, ["~.72,.82 .45,1.06 .02,.88 -.02,.45 .08,.02 .50,-.06 .76,.10 .76,.46", ".44,.46 .80,.46"]),
    "I": (0.34, [".17,0 .17,1", ".02,0 .32,0", ".02,1 .32,1"]),
    "L": (0.68, [".12,0 .12,1", ".02,1 .24,1", ".06,.02 .62,.02 .66,.26"]),
    "M": (1.00, ["~.50,.95 .10,1.04 .0,.55 .04,.15 .22,0", "~.50,.95 .90,1.04 1.0,.55 .96,.15 .78,0", ".50,0 .50,.95"]),
    "N": (0.80, [".10,0 .10,1", "~.10,.72 .40,1.06 .72,.92 .70,.30 .60,-.08"]),
    "O": (0.82, ["~.40,1 .02,.94 -.02,.46 .06,.0 .42,0", "~.40,1 .80,.94 .84,.46 .76,.0 .42,0"]),
    "P": (0.76, [".10,0 .10,1", "~.10,1 .66,1.08 .78,.68 .54,.40 .12,.46", ".0,0 .24,0"]),
    "R": (0.80, [".10,0 .10,1", "~.10,1 .62,1.06 .72,.72 .50,.50 .12,.52", "~.40,.50 .58,.30 .60,.06 .80,.02"]),
    "S": (0.70, ["~.64,.80 .50,1.06 .04,1.02 .06,.62 .40,.50 .68,.36 .62,-.06 .18,-.04 .04,.20"]),
    "T": (0.72, [".02,.96 .70,.96", "~.36,.96 .10,.70 .06,.20 .34,-.04 .66,.14"]),
    "V": (0.76, [".04,1 .36,0", ".70,1 .40,0"]),
    "X": (0.76, [".06,0 .68,1", ".08,1 .70,0"]),
    "+": (
        0.80,
        [".40,.08 .40,.92", "0,.5 .8,.5", ".28,.94 .52,.94", ".28,.06 .52,.06", "0,.38 0,.62", ".8,.38 .8,.62"],
    ),
    ".": (0.36, [".12,.5 .22,.5"]),
}


def legend(X, Y, text, radius, height):
    """Raised letters read clockwise around the coin, their feet on `radius`."""
    r, theta = np.hypot(X, Y), np.arctan2(X, Y)
    advance = np.array([GLYPHS[c][0] + 0.26 for c in text])
    at = (np.cumsum(advance) - advance) / advance.sum() * TAU
    ink = np.full(X.shape, 9.0)
    for letter, angle, room in zip(text, at, advance / advance.sum() * TAU, strict=True):
        middle = angle + room / 2
        off = (theta - middle + math.pi) % TAU - math.pi
        near = (np.abs(off) < room) & (np.abs(r - radius - height / 2) < height)
        stretch = room * radius / (GLYPHS[letter][0] + 0.26)
        x, y = off[near] * radius / stretch + GLYPHS[letter][0] / 2, (r[near] - radius) / height
        best = np.full(x.shape, 9.0)
        for stroke in GLYPHS[letter][1]:
            points = np.array([[float(v) for v in pair.split(",")] for pair in stroke.lstrip("~").split()])
            distance, along = polyline(x, y, curve(points, 2) if stroke[0] == "~" else points)
            heavy = 0.125 if stroke[0] != "~" else 0.07 + 0.09 * np.sin(math.pi * np.clip(along, 0, 1))
            best = np.minimum(best, distance - heavy)
        ink[near] = np.minimum(ink[near], best * height)
    return ink


def beads(X, Y, radius, count, size):
    r, theta = np.hypot(X, Y), np.arctan2(Y, X)
    off = ((theta * count / TAU) % 1 - 0.5) * TAU / count * radius
    return np.hypot(r - radius, off) - size


def die(kind):
    """The struck design as relief in mm over a 30 mm square, 0.1 mm per sample."""
    axis = np.arange(-15, 15.01, 0.1)
    X, Y = np.meshgrid(axis, axis)

    def raise_(sdf, height, soft=0.16):
        return height * smooth(soft * 0.5, -soft, sdf)

    if kind == "lily":
        parts = [
            raise_(legend(X, Y, "+MONETA.NOVA.AVREA.CIVITATIS", 7.45, 1.75), 0.20),
            raise_(beads(X, Y, 10.0, 76, 0.24), 0.20),
            raise_(beads(X, Y, 6.95, 56, 0.19), 0.16),
        ]
        flower = lily(X, Y + 5.4, 11.2)
        parts.append(0.30 * smooth(0.1, -0.9, flower) + 0.03 * np.cos(X * 9) * (flower < -0.2))
        for side in (-1, 1):
            bud = np.minimum(
                polyline(X, Y, curve([(side * 0.5, 0.2), (side * 1.4, 2.6), (side * 2.0, 4.4)]))[0] - 0.16,
                np.hypot(X - side * 2.0, Y - 4.6) - 0.42,
            )
            parts.append(raise_(bud, 0.18))
    elif kind == "arms":
        parts = [
            raise_(legend(X, Y, "+SANCTVS.IOANNES.DE.GRATIA", 7.45, 1.75), 0.20),
            raise_(beads(X, Y, 10.0, 76, 0.24), 0.20),
        ]
        trefoil = foil(X, Y, 3, 3.0, 3.75, math.pi / 2)
        parts += [raise_(np.abs(trefoil) - 0.16, 0.18), raise_(np.abs(trefoil + 0.75) - 0.09, 0.12)]
        y = Y + 0.4
        field = np.maximum(
            np.where(
                y > 0.4, np.abs(X) - 2.7, np.maximum(np.hypot(X + 2.2, y - 0.4), np.hypot(X - 2.2, y - 0.4)) - 4.9
            ),
            y - 2.8,
        )
        parts.append(raise_(np.abs(field) - 0.16, 0.24))
        parts.append(raise_(np.maximum(np.abs((X + y - 0.2) * 0.707) - 0.55, field), 0.22))
        parts += [raise_(foil(X - x, y - z, 5, 0.36, 0.28), 0.22) for x, z in ((1.3, 1.6), (-1.0, -1.2))]
    elif kind == "crown":
        parts = [
            raise_(legend(X, Y, "+DEI.GRATIA.REX.ET.DOMINVS.TERRE", 10.75, 1.8), 0.20),
            raise_(legend(X, Y, "+GROSSI.CIVITATIS.NOVE", 8.0, 1.7), 0.20),
        ]
        parts += [
            raise_(beads(X, Y, radius, count, 0.2), 0.17) for radius, count in ((13.1, 96), (10.25, 78), (7.55, 60))
        ]
        band = np.maximum(np.abs(X) - 4.6, np.abs(Y + 3.0 - 0.02 * X**2) - 0.75)
        parts.append(raise_(band, 0.26))
        parts += [raise_(lily(X - x, Y + 2.4, size), 0.26) for x, size in ((0, 6.2), (-3.9, 5.0), (3.9, 5.0))]
        parts += [raise_(np.hypot(X - x, Y + 0.6) - 0.5, 0.22) for x in (-2.0, 2.0)]
        parts += [-0.14 * smooth(0.05, -0.1, np.hypot(X - x, Y + 3.0) - 0.3) for x in (-3, -1.5, 0, 1.5, 3)]
        return 0.9 * (np.maximum.reduce(parts[:-5]) + sum(parts[-5:]))
    else:
        parts = [raise_(legend(X, Y, "+CRVX.ADORATA.SIGNVM.GLORIE.ET.LAVDIS", 10.75, 1.8), 0.20)]
        parts += [raise_(beads(X, Y, radius, count, 0.2), 0.17) for radius, count in ((13.1, 96), (10.25, 78))]
        frame_ = foil(X, Y, 4, 4.3, 4.9, 0.0)
        parts += [raise_(np.abs(frame_) - 0.17, 0.18), raise_(np.abs(frame_ + 0.8) - 0.09, 0.12)]
        for x, y in ((X, Y), (-Y, X), (-X, -Y), (Y, -X)):
            parts.append(raise_(np.maximum(np.abs(x) - 0.42 - 0.035 * y, np.maximum(-y, y - 4.6)), 0.24))
            parts.append(raise_(lily(x, y - 3.6, 4.0), 0.26))
            parts.append(raise_(foil((x + y) * 0.707, (y - x) * 0.707 - 3.6, 5, 0.6, 0.5), 0.2))
    return np.maximum.reduce(parts)


KINDS_OF_COIN = {"gulden": (10.75, 0.62, ("lily", "arms")), "groschen": (13.7, 0.66, ("crown", "cross"))}


def coin(kind, seed, steps, dies):
    """One struck flan: ragged outline, clipped or cracked edge, off-centre and uneven strike, bent and worn.

    `steps` are the grid spacings of the upper and lower face."""
    size, thickness, faces = KINDS_OF_COIN[kind]
    rng = np.random.default_rng(seed)
    ragged = [(k, rng.uniform(0.002, 0.018) / k**0.5, rng.uniform(0, TAU)) for k in (2, 3, 4, 5, 7, 9, 13)]
    clips = [(rng.uniform(0, TAU), size * rng.uniform(0.93, 0.985)) for _ in range(rng.integers(0, 3))]
    crack = (rng.uniform(0, TAU), rng.uniform(1.0, 2.6)) if rng.uniform() < 0.35 else None
    fold, bowl, axis = rng.uniform(0.0002, 0.0014), rng.uniform(-0.0006, 0.0006), rng.uniform(0, TAU)
    shape = Shape()
    for side, face, step in zip((1, -1), faces, steps, strict=True):
        line = np.arange(-size - 0.8, size + 0.8, step)
        X, Y = np.meshgrid(line * side, line)  # mirrored below, so the underside faces down
        theta = np.arctan2(Y, X)
        outline = np.hypot(X, Y) - size * (1 + sum(depth * np.cos(k * theta + phase) for k, depth, phase in ragged))
        for a, reach in clips:
            outline = np.maximum(outline, X * math.cos(a) + Y * math.sin(a) - reach)
        if crack:
            a, long = crack
            along, across = X * math.cos(a) + Y * math.sin(a), Y * math.cos(a) - X * math.sin(a) + 0.12 * np.sin(3 * X)
            outline = np.maximum(outline, -(np.abs(across) - 0.22 * np.clip((along - size + long) / long, -9, 1.2)))
        bend = (
            fold * (X * math.cos(axis) + Y * math.sin(axis)) ** 2
            + bowl * (X**2 + Y**2)
            + 0.02 * waves(seed + 1, 13, X, Y)
        )
        spin, slip = rng.uniform(0, TAU), rng.normal(0, 0.45, 2)
        x = side * X
        u, v = x * math.cos(spin) - Y * math.sin(spin) + slip[0], x * math.sin(spin) + Y * math.cos(spin) + slip[1]
        field = Canvas(-15, 15, -15, 15, 0.1)
        relief = 1.6 * field.sample(blur(dies[face], 1), u, v)
        if rng.uniform() < 0.2:  # slipped between two blows
            relief = np.maximum(relief, 0.9 * field.sample(dies[face], u + 0.55, v - 0.35))
        weak = rng.uniform(0, TAU)
        relief = relief * smooth(-1.9, 0.2, (X * math.cos(weak) + Y * math.sin(weak)) / size + rng.uniform(0.1, 0.9))
        cap = rng.uniform(0.17, 0.36)  # wear planes the high points
        worn = -np.log(np.exp(-relief * 20) + np.exp(-cap * 20)) / 20
        worn = worn + 0.012 * waves(seed + 2 + side, 2.6, X, Y) + 0.006 * waves(seed + 5 + side, 0.8, X, Y)
        for _ in range(3):  # nicks
            nx, ny, nr = *rng.uniform(-size, size, 2) * 0.7, rng.uniform(0.2, 0.6)
            worn = worn - rng.uniform(0.03, 0.10) * np.exp(
                -((X - nx) ** 2 + ((Y - ny) / rng.uniform(1, 4)) ** 2) / nr**2
            )
        height = thickness / 2 + worn - rounded(outline, 0.2) - 0.05 * smooth(-3, 0, outline)
        hollow = worn - blur(worn, max(1, round(0.7 / step)))
        wear = np.maximum(smooth(0.02, 0.11, hollow), 0.8 * smooth(-0.45, -0.05, outline))
        # Residue packs around the feet of the relief and thins out over the open field.
        near = smooth(0.03, 0.12, blur(worn, max(1, round(0.45 / step)))) * smooth(0.11, 0.03, worn)
        dirt = np.maximum(near, smooth(-0.015, -0.08, hollow))
        shape.plate(
            outline,
            np.stack([X, Y, bend + side * height], 2),
            np.stack([X, Y, bend], 2),
            wear,
            dirt,
        )
    return shape


def coins(collection):
    """Struck coins in the resting poses that a rigid-body drop of these same shapes settled into."""
    dies = {name: die(name) for name in ("lily", "arms", "crown", "cross")}
    gold = metal(
        "Coin gold",
        base=((0.96, 0.67, 0.25, 1), (0.93, 0.66, 0.29, 1), (0.80, 0.49, 0.20, 1)),
        under=(1.0, 0.77, 0.37, 1),
        rough=0.23,
        scale=0.7,
        grime=1.5,
    )
    silver = metal(
        "Coin silver",
        base=((0.36, 0.33, 0.29, 1), (0.50, 0.46, 0.41, 1), (0.22, 0.18, 0.15, 1)),
        under=(0.92, 0.90, 0.85, 1),
        rough=0.32,
        scale=0.7,
        grime=1.9,
    )
    for k, (kind, seed, x, y, z, *turn) in enumerate(json.loads((DATA / "coins.json").read_text())):
        up = (Quaternion(turn) @ Vector((0, 0, 1))).z > 0
        shape = coin(kind, seed, (0.22, 0.42) if up else (0.42, 0.22), dies)
        item = add(collection, f"Coin {k:02d}", shape.mesh(f"Coin {k:02d}", gold if kind == "gulden" else silver))
        item.matrix_world = Matrix.LocRotScale(Vector((x, y, z)), Quaternion(turn), None)


def build(collection):
    chalice(collection)
    paten(collection)
    coins(collection)
