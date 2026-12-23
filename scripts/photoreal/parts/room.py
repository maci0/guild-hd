"""The room: board floor, plastered timber-frame walls, smoke-dark ceiling, chimney hood, and a door behind the camera.

Every surface is a displaced grid in a wall frame: u along the wall, v up it, d into the room. The grids carry
relief down to about 5 mm and per-vertex fields (distance to timber, crack, lost render, soot, damp); the materials
turn those fields into sharp edges and add everything finer.
"""

import itertools
import math

import bpy
import numpy as np
from kit import add, image, maps, principled

X0, X1, Y0, Y1, TOP = -1.35, 1.75, -2.4, 3.0, 2.6
WINDOW = (0.40, 1.80, 0.90, 2.205)
HEARTH = (0.45, 1.70, 1.40)
HEARTH_FRONT = 2.60
MASONRY = 0.07  # The back wall is a brick fire wall right of this x, wattle and daub left of it.
FAR = 9.0
SHARP = 4.5  # Corners of the chips in lost render: higher is more angular.

# ---------------------------------------------------------------------------------------------- numeric helpers

_rng = np.random.default_rng(1400)
PERM = np.tile(_rng.permutation(256), 3).astype(np.int32)
GRADIENTS = _rng.normal(size=(256, 3))
SLOPES = (GRADIENTS / np.linalg.norm(GRADIENTS, axis=1, keepdims=True)).astype(np.float32).T.copy()


def noise(x, y, z=0.0, seed=0):
    """Gradient noise, about -1 to 1. A single number for `z` picks a slice and costs half as much."""
    flat = np.ndim(z) == 0
    if flat:
        y = y + z * 37.719
    cells, parts = [], []
    for value, shift in zip(
        np.broadcast_arrays(*((x, y) if flat else (x, y, z))), (17.137, 5.713, 11.931), strict=False
    ):
        value = value + seed * shift
        cell = np.floor(value)
        cells.append(cell.astype(np.int32) & 255)
        parts.append((value - cell).astype(np.float32))
    fades = [f * f * f * (f * (f * 6 - 15) + 10) for f in parts]
    weights = [(1 - fade, fade) for fade in fades]
    total = np.zeros(parts[0].shape, np.float32)
    for corner in range(4 if flat else 8):
        bits = (corner & 1, corner >> 1 & 1, corner >> 2)[: len(parts)]
        index, weight, value = 0, 1, 0
        for axis, bit in enumerate(bits):
            index = PERM[index + cells[axis] + bit]
            weight = weight * weights[axis][bit]
        for axis, bit in enumerate(bits):
            value = value + SLOPES[axis][index] * (parts[axis] - bit)
        total += weight * value
    return total.astype(np.float64) * (1.5 if flat else 1.6)


def fbm(x, y, z=0.0, octaves=4, seed=0, gain=0.5):
    total, size = 0.0, 1.0
    for octave in range(octaves):
        total = total + size * noise(x * 2**octave, y * 2**octave, z * 2**octave, seed + octave)
        size *= gain
    return total


def ease(x, low, high):
    """Smoothstep from 0 at `low` to 1 at `high`; `low` may be the larger."""
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def ticks(*spans):
    """Joined grid lines for (start, end, step) spans."""
    lines = [np.linspace(a, b, max(2, round((b - a) / step) + 1))[:-1] for a, b, step in spans]
    return np.concatenate([*lines, [spans[-1][1]]])


# ---------------------------------------------------------------------------------------------- mesh building


class Frame:
    """Maps wall coordinates (u, v, d) to the room."""

    def __init__(self, origin, u, v, d):
        self.origin, self.u, self.v, self.d = (np.array(a, float) for a in (origin, u, v, d))

    def at(self, u, v, d):
        u, v, d = np.broadcast_arrays(u, v, d)
        return self.origin + u[..., None] * self.u + v[..., None] * self.v + d[..., None] * self.d


LEFT = Frame((X0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))
RIGHT = Frame((X1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0))
BACK = Frame((0, Y1, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0))
FRONT = Frame((0, Y0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0))
FLOOR = Frame((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
CEILING = Frame((0, 0, TOP), (1, 0, 0), (0, 1, 0), (0, 0, -1))


class Soup:
    """Collects displaced grids with vertex fields and joins them into one mesh."""

    def __init__(self):
        self.points, self.quads, self.fields, self.count = [], [], {}, 0

    def grid(self, points, outward, keep=None, **fields):
        """`points` is (rows, columns, 3). `outward` orients the faces at the middle of the grid."""
        rows, columns = points.shape[:2]
        index = np.arange(rows * columns).reshape(rows, columns)
        quads = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], -1)
        i, j = (rows - 1) // 2, (columns - 1) // 2
        facing = np.cross(points[i + 1, j] - points[i, j], points[i, j + 1] - points[i, j])
        if np.dot(facing, outward) < 0:
            quads = quads[..., ::-1]
        quads = (quads if keep is None else quads[keep]).reshape(-1, 4)
        used = np.zeros(rows * columns, bool)
        used[quads] = True
        renumber = np.cumsum(used) - 1 + self.count
        self.points.append(points.reshape(-1, 3)[used])
        self.quads.append(renumber[quads])
        for name, values in fields.items():
            shape = (rows, columns, 3) if np.ndim(values) == 3 else (rows, columns)
            flat = np.broadcast_to(values, shape).reshape(rows * columns, -1)[used]
            self.fields.setdefault(name, []).append((self.count, flat))
        self.count += int(used.sum())

    def build(self, collection, name, material):
        mesh = bpy.data.meshes.new(name)
        points, quads = np.concatenate(self.points), np.concatenate(self.quads)
        mesh.vertices.add(len(points))
        # Ten micrometres absorb last-bit differences between processors.
        mesh.vertices.foreach_set("co", np.round(points, 5).astype(np.float32).ravel())
        mesh.loops.add(quads.size)
        mesh.loops.foreach_set("vertex_index", quads.astype(np.int32).ravel())
        mesh.polygons.add(len(quads))
        mesh.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
        for field, pieces in self.fields.items():
            width = pieces[0][1].shape[1]
            values = np.zeros((len(points), width), np.float32)
            for start, piece in pieces:
                values[start : start + len(piece)] = piece
            kind, key = ("FLOAT_VECTOR", "vector") if width == 3 else ("FLOAT", "value")
            mesh.attributes.new(field, kind, "POINT").data.foreach_set(key, values.ravel())
        mesh.update(calc_edges=True)
        mesh.shade_smooth()
        mesh.materials.append(material)
        return add(collection, name, mesh)


# ---------------------------------------------------------------------------------------------- timber and boards


class Timber:
    """One wooden member lying in a wall frame: a post, rail, brace, joist, floorboard or door plank."""

    def __init__(self, seed, start, end, width, proud=0.013, **options):
        self.seed, self.width, self.proud = seed, width, proud
        self.start, end = np.array(start, float), np.array(end, float)
        self.length = float(np.linalg.norm(end - self.start))
        self.axis = (end - self.start) / self.length
        self.side = np.array([-self.axis[1], self.axis[0]])
        settings: dict = {"sag": 0.0, "step": 0.02, "across": 0.012, "deep": 0.04, "wane": 0.005, "round": 0.007}
        settings |= {
            "adze": 0.0022,
            "cup": 0.0,
            "checks": 3,
            "knots": 2,
            "slab": False,
            "pegs": (),
            "smoke": 0.0,
            "stains": (),
        }
        if options.keys() - settings.keys():
            raise ValueError(f"unknown timber options {options.keys() - settings.keys()}")
        self.set = settings | options

    def edges(self, t):
        """Lateral position of both arrises: hewn timber is never straight."""
        wane, half, z = self.set["wane"], self.width / 2, self.seed * 1.37
        low = -half + wane * noise(t * 1.4, z) + 0.25 * wane * noise(t * 9, z, 3.3)
        high = half + wane * noise(t * 1.4, z, 7.7) + 0.25 * wane * noise(t * 9, z, 9.1)
        return low, high

    def local(self, u, v):
        du, dv = u - self.start[0], v - self.start[1]
        t = du * self.axis[0] + dv * self.axis[1]
        s = np.clip(t / self.length, 0, 1)
        return t, du * self.side[0] + dv * self.side[1] - self.set["sag"] * 4 * s * (1 - s)

    def distance(self, u, v):
        """In-plane distance to the member, negative inside."""
        t, q = self.local(u, v)
        along = np.arange(-0.4, self.length + 0.4, 0.004)
        low, high = (np.interp(t, along, line) for line in self.edges(along))
        return np.maximum(np.maximum(low - q, q - high), np.maximum(-t, t - self.length))

    def reach(self, us, vs, margin=0.32):
        """Index slices of the grid lines within `margin` of the member."""
        end, spread = self.start + self.axis * self.length, self.width / 2 + abs(self.set["sag"]) + margin
        low, high = np.minimum(self.start, end) - spread, np.maximum(self.start, end) + spread
        return tuple(slice(*np.searchsorted(line, [low[i], high[i]])) for i, line in enumerate((us, vs)))

    def scallops(self, t, q, rng):
        """Hollows left by the adze, with sharp ridges between them."""
        slant = rng.uniform(-0.45, 0.45)
        a, b = (t + slant * q) / rng.uniform(0.07, 0.10), (q - slant * t * 0.15) / rng.uniform(0.05, 0.075)
        jitter = rng.random((64, 64, 3))
        cell_a, cell_b = np.floor(a).astype(int), np.floor(b).astype(int)
        nearest = np.full(a.shape, 9.0)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                seed = jitter[(cell_a + i) % 64, (cell_b + j) % 64]
                da, db = cell_a + i + 0.15 + 0.7 * seed[..., 0] - a, cell_b + j + 0.15 + 0.7 * seed[..., 1] - b
                nearest = np.minimum(nearest, da * da + db * db + 0.25 * seed[..., 2])
        return np.minimum(nearest, 1.0)

    def carve(self, soup, frame, dirt=None):
        options, rng = self.set, np.random.default_rng(self.seed)
        t = ticks((0, self.length, options["step"]))
        t = np.concatenate([[0], t, [self.length]])
        low, high = self.edges(t)
        low, high = low[:, None], high[:, None]
        wane = np.maximum(0, noise(t * 1.9, self.seed * 0.77, 4.4) - 0.3)[:, None] * 5 * options["wane"]
        radius = options["round"] * (1 + 0.4 * noise(t * 5, self.seed * 1.9, 1.1))[:, None] + wane
        face = self.proud + 0.25 * options["wane"] * noise(t * 1.1, self.seed * 2.3, 2.2)[:, None]
        turn = np.radians([0, 22, 45, 68, 90])[None]
        middle = np.linspace(0, 1, max(3, round(self.width / options["across"])))[None, 1:-1]
        q = [low, low + radius * (1 - np.cos(turn)), low + radius + (high - low - 2 * radius) * middle]
        q = np.concatenate([*q, high - radius * (1 - np.cos(turn[:, ::-1])), high], 1)
        rounded = face - radius + radius * np.sin(turn)
        floor = np.full_like(low, -options["deep"])
        d = np.concatenate(
            [floor, rounded, np.broadcast_to(face, (len(t), middle.shape[1])), rounded[:, ::-1], floor], 1
        )
        t = np.broadcast_to(t[:, None], q.shape).copy()
        exposed = ease(d, face - 2 * radius - 0.004, face)
        relief = options["adze"] * (self.scallops(t, q, rng) - 0.5) if options["adze"] else 0.0
        relief = relief + 0.0007 * fbm(t * 6, q * 45, self.seed, 3) - options["cup"] * (1 - (2 * q / self.width) ** 2)

        # Knots push the growth rings aside and stand proud where the soft wood around them has worn.
        knot = np.zeros_like(q)
        for _ in range(options["knots"]):
            at, across, size = (
                rng.uniform(0, self.length),
                rng.uniform(-0.35, 0.35) * self.width,
                rng.uniform(0.010, 0.024),
            )
            knot = np.maximum(knot, np.exp(-(((t - at) / (1.7 * size)) ** 2) - ((q - across) / size) ** 2))
        relief = relief + 0.0012 * knot

        check, gape = np.full_like(q, 0.05), np.zeros_like(q)
        spacing = 0.72 * self.width / max(1, options["checks"])
        near = min(1.6 * options["across"], 0.4 * spacing)
        for index in range(options["checks"]):
            span = rng.uniform(0.15, 0.55) * min(self.length, 2.2)
            at, across = rng.uniform(0, self.length), (index + rng.uniform(0.35, 0.65)) * spacing - 0.36 * self.width
            path = (
                across + 0.006 * noise(t * 4, self.seed, across * 99) + 0.0015 * noise(t * 28, self.seed, across * 99)
            )
            opening = rng.uniform(0.0008, 0.0032) * np.clip(1 - (2 * (t - at) / span) ** 2, 0, 1)
            offset = q - path
            # The width drops to zero away from the check, or a sign change between two checks would draw a third.
            closer = (np.abs(offset) < np.abs(check)) & (np.abs(t - at) < 0.7 * span)
            check = np.where(closer, offset, check)
            gape = np.where(closer, opening * (np.abs(offset) < near), gape)

        d = d + relief * exposed
        d[0], d[-1] = -options["deep"], -options["deep"]
        s = t / self.length
        centre = options["sag"] * 4 * s * (1 - s) + q
        u = self.start[0] + self.axis[0] * t + self.side[0] * centre
        v = self.start[1] + self.axis[1] * t + self.side[1] * centre

        shift = rng.uniform(0, 40, 3)
        arc = q + np.where(q > (low + high) / 2, 1, -1) * (face - d)
        grain = np.stack([arc + shift[0], t + shift[1], np.full_like(q, shift[2])], -1)
        heart = (
            (rng.uniform(-0.12, 0.12), rng.uniform(0.02, 0.14))
            if options["slab"]
            else (rng.normal(0, 0.02), self.width * 0.45)
        )
        drift = (
            0.012 * noise(t * 0.8, shift[0], 1.5),
            0.02 * noise(t * 0.7, shift[1], 2.5) + rng.uniform(-0.02, 0.02) * t,
        )
        rings = np.stack([q - heart[0] + drift[0], d + heart[1] + drift[1] + 0.02 * knot, t + shift[2]], -1)
        rim = np.minimum(q - low, high - q) + np.maximum(0, face - d)
        fields = {"grain": grain, "rings": rings, "check": check, "gape": gape, "knot": knot, "rim": rim}
        fields |= {"tone": np.full_like(q, rng.random()), "smoke": np.full_like(q, options["smoke"])}
        fields["dirt"] = np.zeros_like(q) if dirt is None else dirt(u, v)
        for along, across in options["stains"]:
            fields["dirt"] = fields["dirt"] + 0.8 * np.exp(-(((t - along) / 0.030) ** 2) - ((q - across) / 0.014) ** 2)
        soup.grid(frame.at(u, v, d), frame.d, **fields)
        for along, across in options["pegs"]:
            self.peg(soup, frame, along, across, rng)

    def peg(self, soup, frame, along, across, rng):
        """A riven oak pin, faceted and cut off a little proud of the face."""
        along = along if along >= 0 else self.length + along
        s = along / self.length
        centre = self.start + self.axis * along + self.side * (across + self.set["sag"] * 4 * s * (1 - s))
        sides, radius, height = 14, rng.uniform(0.012, 0.016), self.proud + rng.uniform(0.002, 0.008)
        angle = np.linspace(0, 2 * math.pi, sides + 1)[None]
        ring = 1 + 0.10 * np.cos(angle * 6 + rng.uniform(0, 6)) + 0.05 * np.cos(angle * 2 + rng.uniform(0, 6))
        scale = np.array([1.0, 1.0, 0.9, 0.6, 0.3, 0.0])[:, None]
        lean = rng.uniform(-0.12, 0.12, 2)
        x, y = radius * scale * ring * np.cos(angle), radius * scale * ring * np.sin(angle)
        base = np.array([-0.012, height - 0.0015, height, height + 0.0002, height, height])[:, None]
        d = base + (x * lean[0] + y * lean[1]) * (scale < 2) * (base > 0)
        shift = rng.uniform(0, 40, 3)
        grain = np.stack([x + shift[0], y + shift[1], np.full_like(x, shift[2])], -1)
        rings = np.stack([x + 0.03, y + 0.02, np.full_like(x, shift[2])], -1)
        fields = {"grain": grain, "rings": rings, "check": 0.05, "gape": 0.0, "knot": 0.0, "rim": radius * (1 - scale)}
        fields |= {"tone": 0.8, "smoke": self.set["smoke"], "dirt": 0.5 * ease(scale, 0.8, 1.0)}
        fields = {k: v if np.ndim(v) == 3 else np.broadcast_to(v, x.shape) for k, v in fields.items()}
        soup.grid(frame.at(centre[0] + x, centre[1] + y, d), frame.d, **fields)


# ---------------------------------------------------------------------------------------------- plaster


def trowel(h, us, vs, rng):
    """Overlapping strokes: each pulls the surface toward its own tilted plane and leaves a lip along one edge."""
    area = (us[-1] - us[0]) * (vs[-1] - vs[0])
    for _ in range(int(area * 85)):
        cu, cv = rng.uniform(us[0], us[-1]), rng.uniform(vs[0], vs[-1])
        length, width = rng.uniform(0.16, 0.48), rng.uniform(0.06, 0.13)
        angle, bend = rng.normal(0.5, 0.7) * rng.choice([-1, 1]), rng.uniform(-0.8, 0.8)
        tilt, lip = rng.normal(0, 0.012), rng.uniform(0.0002, 0.0013)
        i0, i1 = np.searchsorted(us, [cu - length / 2, cu + length / 2])
        j0, j1 = np.searchsorted(vs, [cv - length / 2, cv + length / 2])
        if i1 - i0 < 3 or j1 - j0 < 3:
            continue
        du, dv = us[i0:i1, None] - cu, vs[None, j0:j1] - cv
        s, t = du * math.cos(angle) + dv * math.sin(angle), dv * math.cos(angle) - du * math.sin(angle)
        t = t - bend * s * s
        along = ease(np.abs(s), length / 2, length / 2 - 0.05)
        mask = along * ease(np.abs(t), width / 2, width / 2 - 0.012)
        if mask.sum() < 1:
            continue
        piece = h[i0:i1, j0:j1]
        level = (piece * mask).sum() / mask.sum()
        piece += mask * 0.55 * (level + tilt * t - piece) + lip * along * np.exp(-(((t - width / 2) / 0.005) ** 2))
    return h


def crack_paths(rng, seeds):
    """Wandering, forking polylines with a width at every point. Seeds: (u, v, heading, length, width)."""
    paths, queue = [], [(*seed, 0) for seed in seeds]
    while queue:
        u, v, heading, length, width, depth = queue.pop(0)
        steps = max(3, int(length / 0.016))
        points, aim = [(u, v, width * (0.3 if depth == 0 else 1.0))], heading
        for step in range(steps):
            kink = rng.choice([-1, 1]) * rng.uniform(0.5, 1.1) if rng.random() < 0.12 else 0.0
            heading += rng.normal(0, 0.16) + kink + 0.16 * (aim - heading)
            u, v = u + 0.016 * math.cos(heading), v + 0.016 * math.sin(heading)
            here = width * (1 - (step + 1) / steps) ** 0.6 * rng.uniform(0.6, 1.2)
            points.append((u, v, here))
            if depth < 2 and rng.random() < 0.055:
                queue.append(
                    (
                        u,
                        v,
                        heading + rng.choice([-1, 1]) * rng.uniform(0.6, 1.3),
                        length * rng.uniform(0.2, 0.5),
                        here * 0.8,
                        depth + 1,
                    )
                )
        paths.append(points)
    return paths


def crack_field(us, vs, paths, reach=0.022):
    """Signed distance to the nearest crack and its width, zero away from cracks."""
    shape = (len(us), len(vs))
    signed, width = np.full(shape, reach), np.zeros(shape)
    for points in paths:
        for (au, av, aw), (bu, bv, bw) in itertools.pairwise(points):
            i0, i1 = np.searchsorted(us, [min(au, bu) - reach, max(au, bu) + reach])
            j0, j1 = np.searchsorted(vs, [min(av, bv) - reach, max(av, bv) + reach])
            if i0 == i1 or j0 == j1:
                continue
            du, dv = us[i0:i1, None] - au, vs[None, j0:j1] - av
            eu, ev = bu - au, bv - av
            size = math.hypot(eu, ev)
            s = np.clip((du * eu + dv * ev) / size**2, 0, 1)
            gap = np.hypot(du - s * eu, dv - s * ev)
            side = np.where(eu * dv - ev * du < 0, -1.0, 1.0)
            old, old_width = signed[i0:i1, j0:j1], width[i0:i1, j0:j1]
            closer = gap < np.abs(old)
            old[closer] = (gap * side)[closer]
            old_width[closer] = (aw + (bw - aw) * s)[closer]
    return signed, width


def chips(u, v, losses, size, seed, crumble=1.0):
    """Distance inside the areas where a coat fell off. It breaks along chips, a Voronoi pattern with worn corners.

    `crumble` leaves islands of the coat standing and frays the outline.
    """
    jitter = np.random.default_rng(seed).random((64, 64, 2))
    lost = np.full(u.shape, -1.0)
    for cu, cv, ru, rv in losses:
        near = (np.abs(u - cu) < 2.2 * ru + 3 * size) & (np.abs(v - cv) < 2.2 * rv + 3 * size)
        if not near.any():
            continue
        # Some stretches break clean, others crumble.
        ragged = np.abs(noise(u[near] * 6, v[near] * 6, 3.1, seed))
        warp = size * (0.08 + 0.75 * ragged) * (1 + 0.5 * noise(u[near] * 38, v[near] * 38, 6.2, seed))
        a = (u[near] + warp * fbm(u[near] * 13, v[near] * 13, 1.7, 2, seed)) / size
        b = (v[near] + warp * fbm(u[near] * 13, v[near] * 13, 8.3, 2, seed)) / size
        cell_a, cell_b = np.floor(a).astype(int), np.floor(b).astype(int)
        gone, kept = np.full(a.shape, 1e-30), np.full(a.shape, 1e-30)
        for i in range(-2, 3):
            for j in range(-2, 3):
                shift = jitter[(cell_a + i) % 64, (cell_b + j) % 64]
                pa, pb = cell_a + i + shift[..., 0], cell_b + j + shift[..., 1]
                x, y = (pa * size - cu) / ru, (pb * size - cv) / rv
                inside = np.hypot(x, y) < 1 + 0.45 * noise(x * 1.6, y * 1.6, cu * 7 + cv, seed)
                pull = np.exp(-SHARP * ((pa - a) ** 2 + (pb - b) ** 2))
                gone, kept = gone + pull * inside, kept + pull * ~inside
        inside = np.clip(np.log(gone / kept) / (2 * SHARP), -1.5, 1.5)
        inside = inside - crumble * 1.1 * ease(fbm(u[near] * 15, v[near] * 15, 5.9, 3, seed), -0.05, 0.40)
        lost[near] = np.maximum(lost[near], inside * size)
    return lost


def catch(field, us, vs, u, v, glow):
    """How squarely the broken edge of a coat faces the light at `glow`: 1 toward it, -1 away."""
    du, dv = np.gradient(field, us, axis=0), np.gradient(field, vs, axis=1)
    lu, lv = glow[0] - u, glow[1] - v
    return (du * lu + dv * lv) / (np.hypot(du, dv) * np.hypot(lu, lv) + 1e-9)


def halo(losses, seed):
    """Seeds of the hairline cracks that run out from each break."""
    rng, seeds = np.random.default_rng(seed), []
    for cu, cv, ru, rv in losses:
        for angle in rng.uniform(0, 2 * math.pi, 4):
            start = cu + 0.8 * ru * math.cos(angle), cv + 0.8 * rv * math.sin(angle)
            seeds.append((*start, angle + rng.normal(0, 0.5), rng.uniform(0.10, 0.28), rng.uniform(0.0008, 0.0014)))
    return seeds


def bricks(u, v, rng):
    """Distance inside the nearest brick (negative in the joints), and a random tone per brick. Monastery format."""
    u, v = u + 0.004 * noise(u * 5, v * 5, 1.5), v + 0.005 * noise(u * 2.5, v * 5, 2.5)
    course = np.floor(v / 0.098).astype(int)
    shift = np.where(course % 2, 0.14, 0.0) + rng.uniform(-0.02, 0.02, 64)[course % 64]
    column = np.floor((u + shift) / 0.284).astype(int)
    a, b = (u + shift) / 0.284 - column, v / 0.098 - course
    inside = np.minimum(np.minimum(a, 1 - a) * 0.284, np.minimum(b, 1 - b) * 0.098) - 0.006
    return inside, rng.random((64, 64))[course % 64, column % 64]


def plaster(
    soup,
    frame,
    us,
    vs,
    timbers,
    seed,
    losses=(),
    cracks=(),
    glow=(-1.6, 1.6),
    hole=None,
    soot=None,
    damp=None,
    coarse=None,
):
    """One wall: a hand-laid lime coat over daub (or brick), lost in patches, cracked, and stained.

    `glow` is the point in wall coordinates, on or beyond the wall, that its light comes from.
    """
    rng = np.random.default_rng(seed)
    u, v = np.meshgrid(us, vs, indexing="ij")
    edge = np.full(u.shape, FAR)
    for timber in timbers:
        near = timber.reach(us, vs)
        edge[near] = np.minimum(edge[near], timber.distance(u[near], v[near]))
    h = (
        0.0075 * noise(u * 1.7, v * 1.7, seed)
        + 0.0035 * noise(u * 4.5, v * 4.5, seed, 1)
        + 0.0016 * noise(u * 13, v * 13, seed, 2)
    )
    h = trowel(h, us, vs, rng)
    h += 0.0005 * fbm(u * 45, v * 45, seed, 2, 3)
    coarse = np.zeros_like(u) if coarse is None else coarse(u, v)
    if coarse.any():
        # Render pressed on by hand and never floated smooth: lumps, ridges and finger drags.
        drag = noise(u * 7 + 0.6 * noise(u * 3, v * 3, seed, 41), v * 42, seed, 42)
        lumps = 0.0050 * noise(u * 9, v * 11, seed, 43) + 0.0050 * (0.35 - np.abs(noise(u * 15, v * 18, seed, 44)))
        lumps += 0.0022 * noise(u * 34, v * 38, seed, 45) + 0.0016 * drag
        h += coarse * lumps * ease(edge, 0.0, 0.05)
    hollow = np.clip(-h / 0.006, -0.5, 1.5)
    # The infill panels belly out a little and were dressed back to the timbers.
    h += 0.006 * ease(edge, 0.0, 0.20) - 0.004 * np.exp(-np.maximum(edge, 0) / 0.010)

    # The thin lime skim comes away over a wider area than the render under it.
    crumble, depth = (0.0, 0.0095) if frame is BACK else (1.0, 0.0050)
    lost = chips(u, v, losses, 0.042, seed, crumble)
    wider = [
        (cu + ru * rng.uniform(-0.6, 0.6), cv + rv * rng.uniform(-0.7, 0.5), ru * grown, rv * grown + 0.01)
        for (cu, cv, ru, rv), grown in zip(losses, rng.uniform(0.75, 1.75, len(losses)), strict=True)
    ]
    skim = np.maximum(chips(u, v, wider, 0.030, seed + 50, crumble), lost)
    mason = np.zeros_like(u)
    joint, tone = np.zeros_like(u), np.zeros_like(u)
    if frame is BACK:
        mason = ease(u, MASONRY - 0.004, MASONRY + 0.004)
        joint, tone = bricks(u, v, rng)
        lost = np.maximum(lost, np.minimum.reduce([u - HEARTH[0] - 0.03, HEARTH[1] - u + 0.2, HEARTH[2] - 0.02 - v]))
    bare = ease(lost, -0.001, 0.005)
    rough = 0.0042 * fbm(u * 14, v * 14, seed, 4, 11) - 0.020 * ease(lost, 0.045, 0.075) * (1 - mason)
    masonry = 0.004 * (tone - 0.5) - 0.007 * ease(joint, 0.004, -0.004) + 0.0015 * fbm(u * 20, v * 20, seed, 3, 21)
    facing = catch(skim, us, vs, u, v, glow)
    h -= 0.0022 * ease(skim, -0.001, 0.004)
    h += bare * (-depth + rough * (1 - mason) + masonry * mason)
    signed, width = crack_field(
        us, vs, crack_paths(rng, cracks) + crack_paths(np.random.default_rng(seed + 900), halo(losses, seed + 901))
    )
    width *= ease(lost, 0.004, -0.004)

    middle = lambda a: (a[:-1, :-1] + a[1:, :-1] + a[1:, 1:] + a[:-1, 1:]) / 4
    keep = middle(edge) > -0.025
    if hole:
        cu, cv = middle(u), middle(v)
        keep &= ~((cu > hole[0]) & (cu < hole[1]) & (cv > hole[2]) & (cv < hole[3]))
    grime = 0.55 * np.exp(-np.maximum(edge, 0) / 0.035) + 0.5 * np.exp(-np.maximum(v - 0.17, 0) / 0.16)
    grime += 0.35 * ease(v, 1.7, 2.6) + 0.25 * fbm(u * 1.8, v * 1.8, seed, 4, 31)
    grime += 0.22 * hollow + coarse * (0.16 + 0.30 * fbm(u * 5, v * 3.5, seed, 5, 51))
    fields = {
        "sheet": np.stack([u, v, np.full_like(u, seed * 3.17)], -1),
        "edge": np.clip(edge, -0.05, 0.3),
        "lost": lost,
        "skim": skim,
    }
    fields |= {
        "mason": mason,
        "joint": joint,
        "tone": tone,
        "facing": facing,
        "crack": signed,
        "gape": width,
        "grime": np.clip(grime, 0, 1),
    }
    fields["soot"] = np.zeros_like(u) if soot is None else np.clip(soot(u, v), 0, 1)
    fields["damp"] = np.zeros_like(u) if damp is None else np.clip(damp(u, v), 0, 1)
    soup.grid(frame.at(u, v, h), frame.d, keep, **fields)


def hood(soup):
    """The plastered smoke hood above the mantel: a hollow, tapering shell, open below."""
    corner = np.radians(np.linspace(0, 90, 7))
    r = 0.05
    back = np.linspace(0, 0.30 - r, 40)
    left = np.stack([np.zeros(40), back], -1)
    bend = np.stack([r - r * np.cos(corner), 0.30 - r + r * np.sin(corner)], -1)
    front = np.stack([np.linspace(r, 1.20 - r, 210), np.full(210, 0.30)], -1)[1:-1]
    half = np.concatenate([left[:-1], bend])
    path = np.concatenate([half, front, (half * [-1, 1] + [1.20, 0])[::-1]])
    # Up the inside from the smoke-black throat, around the lower lip, then up the outside.
    heights = np.concatenate(
        [[1.85, 1.44, 1.415], [1.40, 1.396, 1.40, 1.412], ticks((1.43, 1.80, 0.006), (1.80, TOP, 0.02))]
    )
    inset = np.concatenate([[0.09, 0.09, 0.085], [0.07, 0.04, 0.010, 0.002], np.zeros(len(heights) - 7)])
    x, y = path[None, :, 0], path[None, :, 1]
    rise = np.clip((heights - HEARTH[2]) / (TOP - HEARTH[2]), 0, 1)[:, None]
    centre = x - 0.60
    scale = (0.60 - 0.13 * rise - inset[:, None]) / 0.60
    px = 1.075 + centre * scale
    py = Y1 - y * (0.33 - 0.12 * rise - inset[:, None]) / 0.30
    points = np.stack([px, py, np.broadcast_to(heights[:, None], px.shape)], -1)
    normal = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    u, v = np.broadcast_to(arc[None], px.shape), points[..., 2]
    h = 0.010 * noise(u * 2.2, v * 2.2, 5.5) + 0.006 * noise(u * 5, v * 5, 6.5) + 0.0022 * noise(u * 14, v * 14, 7.5)
    outside = ease(np.arange(len(heights)), 4, 9)[:, None]
    rows, rng = v[:, 0] + np.linspace(0, 1e-6, len(heights)), np.random.default_rng(77)
    rows[:7] = np.linspace(1.40, 1.411, 7)
    h = trowel(np.array(h), rows, arc, rng)
    # Knocks have taken the render off the lower lip and the two arrises.
    losses = [
        (0.33, 1.62, 0.030, 0.09),
        (0.30, 1.41, 0.07, 0.030),
        (0.71, 1.40, 0.10, 0.022),
        (1.47, 1.43, 0.06, 0.05),
        (1.45, 1.86, 0.025, 0.11),
    ]
    lost = chips(u, v, losses, 0.030, 78)
    skim = np.maximum(chips(u, v, [(a, b, 1.5 * c + 0.015, 1.4 * d + 0.02) for a, b, c, d in losses], 0.024, 79), lost)
    h = (
        h
        - 0.0018 * ease(skim, -0.001, 0.004)
        - ease(lost, -0.001, 0.005) * (0.0045 - 0.003 * fbm(u * 14, v * 14, 9.5, 4))
    )
    points = points + normal * (h * outside)[..., None]
    across = (px - 1.075) / 0.6
    tongues = 0.34 + 0.55 * np.clip(0.5 + fbm(arc[None] * 3.2, v * 0.5, 8.5, 4), 0, 1.4)
    rising = np.exp(-((across / 0.72) ** 2)) * np.exp(-((np.maximum(v - 1.42, 0) / tongues) ** 1.3))
    lip = 0.40 * np.exp(-np.maximum(v - 1.40, 0) / 0.035)
    soot = np.where(outside > 0.01, 0.80 * rising + lip + 0.25 * fbm(u * 5, v * 1.6, 8.5, 5), 1.0)
    seeds = [(1.44, 0.55, 0.5, 0.75, 0.0016), (1.95, 1.15, -2.4, 0.7, 0.0013), (1.62, 0.36, 1.3, 0.4, 0.0010)]
    signed, width = crack_field(rows, arc, crack_paths(rng, seeds))
    facing = catch(skim.T, arc, rows, u.T, v.T, (-2.0, 1.9)).T
    fields = {
        "sheet": np.stack([u, v, np.full_like(u, 21.7)], -1),
        "edge": np.full_like(u, 0.3),
        "lost": lost,
        "skim": skim,
    }
    fields |= {
        "mason": np.zeros_like(u),
        "joint": np.zeros_like(u),
        "tone": np.zeros_like(u),
        "facing": facing,
        "crack": signed,
        "gape": width,
    }
    fields |= {
        "grime": np.clip(0.25 + 0.3 * ease(v, 1.8, 2.6) + 0.2 * fbm(u * 2, v * 2, 3.3), 0, 1),
        "damp": np.zeros_like(u),
    }
    soup.grid(points, (0, -1, 0), soot=np.clip(soot, 0, 1), **fields)


# ---------------------------------------------------------------------------------------------- materials


class Value:
    """A shader socket with arithmetic, so node graphs read as formulas."""

    def __init__(self, nodes, socket):
        self.nodes, self.socket = nodes, socket

    def __add__(self, other):
        return self.nodes.math("ADD", self, other)

    def __sub__(self, other):
        return self.nodes.math("SUBTRACT", self, other)

    def __rsub__(self, other):
        return self.nodes.math("SUBTRACT", other, self)

    def __mul__(self, other):
        return self.nodes.math("MULTIPLY", self, other)

    def __truediv__(self, other):
        return self.nodes.math("DIVIDE", self, other)

    def __abs__(self):
        return self.nodes.math("ABSOLUTE", self)

    __radd__, __rmul__ = __add__, __mul__


class Nodes:
    def __init__(self, tree):
        self.tree = tree

    def new(self, kind, inputs=(), output=0, **settings):
        node = self.tree.nodes.new(f"ShaderNode{kind}")
        for key, value in settings.items():
            setattr(node, key, value)
        for key, value in dict(inputs).items():
            self.set(node.inputs[key], value)
        return Value(self, node.outputs[output])

    def set(self, socket, value):
        if isinstance(value, Value):
            self.tree.links.new(value.socket, socket)
        else:
            socket.default_value = value

    def math(self, operation, *values, clamp=False):
        return self.new("Math", enumerate(values), operation=operation, use_clamp=clamp)

    def field(self, name):
        return self.new("Attribute", output=2, attribute_name=name)

    def vector(self, name):
        return self.new("Attribute", output=1, attribute_name=name)

    def ease(self, value, low, high):
        inputs = {"Value": value, "From Min": low, "From Max": high}
        return self.new("MapRange", inputs, interpolation_type="SMOOTHSTEP")

    def clip(self, value):
        return self.math("ADD", value, 0.0, clamp=True)

    def noise(self, vector, scale, detail=3.0, roughness=0.5, stretch=None, distortion=0.0):
        """Fractal noise around zero, mostly within -0.5 to 0.5."""
        if stretch:
            vector = self.new("VectorMath", {0: vector, 1: stretch}, operation="MULTIPLY")
        inputs = {"Vector": vector, "Scale": scale, "Detail": detail, "Roughness": roughness, "Distortion": distortion}
        return self.new("TexNoise", inputs) - 0.5

    def mix(self, factor, a, b):
        return self.new("Mix", {0: factor, 6: a, 7: b}, output=2, data_type="RGBA")

    def scale(self, colour, factor):
        return self.new("VectorMath", {0: colour, "Scale": factor}, operation="SCALE")

    def times(self, colour, factors):
        return self.new("VectorMath", {0: colour, 1: factors}, operation="MULTIPLY")

    def grey(self, colour):
        return self.new("RGBToBW", {0: colour})

    def place(self, vector, size, offset=(0, 0, 0), turn=0.0):
        """Metres to texture repeats of `size`, turned in the plane."""
        inputs = {"Vector": vector, "Location": offset, "Rotation": (0, 0, turn), "Scale": (1 / size,) * 3}
        return self.new("Mapping", inputs)

    def picture(self, path, vector, data):
        return self.new("TexImage", {"Vector": vector}, image=image(path, data))


def rgb(red, green, blue):
    return (red, green, blue, 1.0)


def finish(nodes, shader, colour, roughness, height):
    """Connect the results. `height` is in metres."""
    nodes.set(shader.inputs["Base Color"], colour)
    nodes.set(shader.inputs["Roughness"], roughness)
    nodes.set(shader.inputs["Normal"], nodes.new("Bump", {"Height": height, "Distance": 1.0}))


def plaster_material():
    material, shader = principled("Room plaster", Specular_IOR_Level=0.3)
    n = Nodes(material.node_tree)
    sheet = n.vector("sheet")
    files, stains = maps("white_plaster_02", "1k"), maps("plastered_wall_03", "1k")
    first, second = n.place(sheet, 1.0, (0.13, 0.37, 0)), n.place(sheet, 0.83, (0.61, 0.22, 0), 1.9)
    swap = n.ease(n.noise(sheet, 2.3, 3), -0.06, 0.06)

    def both(kind, data):
        return n.mix(swap, n.picture(files[kind], first, data), n.picture(files[kind], second, data))

    # Aged limewash. The maps supply contrast; dividing by their mean leaves the albedo to the tint.
    detail = n.times(both("Diffuse", False), (1 / 0.272, 1 / 0.246, 1 / 0.199))
    stain = n.times(
        n.picture(stains["Diffuse"], n.place(sheet, 3.1, (0.2, 0.4, 0), 0.4), False), (1 / 0.248, 1 / 0.206, 1 / 0.168)
    )
    lime = n.times(n.times(n.mix(0.55, rgb(1, 1, 1), detail), n.mix(0.7, rgb(1, 1, 1), stain)), (0.70, 0.645, 0.545))

    # Older, yellower coats show where the last limewash has flaked.
    fine = n.noise(sheet, 55, 5, 0.62)
    flake = n.ease(n.noise(sheet, 2.2, 7, 0.66) + fine * 0.12, 0.14, 0.17)
    lime = n.mix(flake * 0.6, lime, n.times(lime, (0.84, 0.76, 0.62)))
    brush = n.noise(sheet, 1.0, 3, 0.6, stretch=(9, 260, 1), distortion=0.4)

    # Bare daub with chopped straw, or brick with lime joints, where the render has fallen.
    lost = n.field("lost") + n.noise(sheet, 42, 8, 0.72) * 0.011
    bare = n.ease(lost, 0.0, 0.0016)
    straw = n.ease(n.noise(sheet, 1, 2, 0.5, stretch=(45, 700, 1), distortion=0.8), 0.13, 0.18)
    straw = straw + n.ease(n.noise(sheet, 1, 2, 0.5, stretch=(620, 50, 1), distortion=0.8), 0.15, 0.20)
    clay = n.mix(n.ease(n.noise(sheet, 24, 9, 0.76), -0.18, 0.18), rgb(0.42, 0.360, 0.280), rgb(0.57, 0.505, 0.405))
    clay = n.mix(n.clip(straw) * 0.7, clay, rgb(0.60, 0.52, 0.39))
    joint, tone = n.field("joint") + n.noise(sheet, 90, 4) * 0.006, n.field("tone")
    fired = n.mix(n.clip(tone + n.noise(sheet, 40, 5, 0.7) * 0.8), rgb(0.20, 0.080, 0.048), rgb(0.40, 0.190, 0.110))
    brick = n.mix(n.ease(joint, -0.001, 0.0015), rgb(0.36, 0.31, 0.24), fired)
    # Fallen render leaves a lime crust on whatever held it.
    crust = n.ease(n.noise(sheet, 13, 7, 0.70) + fine * 0.25, 0.02, 0.13)
    under = n.mix(crust * 0.62, n.mix(n.field("mason"), clay, brick), rgb(0.48, 0.425, 0.34))
    skim = n.field("skim")
    # Specks have dropped out of the skim around every break.
    specks = n.ease(n.noise(sheet, 75, 3, 0.55), 0.17, 0.22) * n.ease(skim, -0.040, -0.004)
    skim = skim + n.noise(sheet, 36, 8, 0.72) * 0.014
    peeled = n.math("MAXIMUM", n.ease(skim, 0.0, 0.0012), specks)
    # Limewash was brushed over old breaks, so parts of every outline are lost again.
    washed = n.ease(n.noise(sheet, 8, 5, 0.62), 0.12, -0.10) * 0.65 + 0.35
    render = n.mix(n.ease(n.noise(sheet, 30, 9, 0.78), -0.2, 0.2), rgb(0.42, 0.355, 0.265), rgb(0.60, 0.53, 0.415))
    colour = n.mix(bare * n.math("MAXIMUM", washed, n.field("mason")), n.mix(peeled * washed, lime, render), under)

    # Dirt gathers in the hollows, along the timbers and round the breaks in the render.
    hollow = n.ease(n.grey(both("Displacement", True)), 0.62, 0.38)
    runs = n.noise(sheet, 1.0, 5, 0.62, stretch=(17, 1.1, 1), distortion=0.3)
    grime = n.field("grime") + n.noise(sheet, 7, 6, 0.65) * 0.7 + hollow * 0.18 + runs * 0.55
    colour = n.mix(n.ease(grime, 0.15, 1.15) * (1.0 - bare * 0.6) * 0.52, colour, n.times(colour, (0.36, 0.29, 0.21)))
    # The broken edge of the lime is pale where it faces the light and shades the coat below where it does not.
    facing = n.field("facing")
    away = n.ease(facing, 0.25, -0.6)
    shade = bare * n.ease(lost, 0.010, 0.001) * 0.30 + peeled * (1.0 - bare) * n.ease(skim, 0.005, 0.0005) * 0.35
    colour = n.mix(shade * away * washed, colour, n.times(colour, (0.42, 0.36, 0.30)))
    lip = n.math("MAXIMUM", n.ease(abs(lost + 0.0016), 0.0019, 0.0), n.ease(abs(skim + 0.0009), 0.0014, 0.0))
    lip = lip * n.ease(facing, 0.0, 0.6) * n.ease(n.noise(sheet, 22, 4), -0.12, 0.08)
    colour = n.mix(lip * 0.75, colour, rgb(0.68, 0.625, 0.53))

    # Damp darkens the wall and leaves a pale tide line of salts at its edge.
    damp = n.field("damp") + n.noise(sheet, 9, 6, 0.6) * 0.5
    wet = n.ease(damp, 0.36, 0.44)
    tide = n.ease(abs(damp - 0.36), 0.035, 0.0)
    colour = n.mix(wet * 0.8, colour, n.times(colour, (0.50, 0.46, 0.37)))
    colour = n.mix(tide * 0.35, colour, rgb(0.62, 0.58, 0.50))

    soot = n.field("soot")
    smoke = n.ease(
        soot + n.noise(sheet, 4, 7, 0.68) * 0.55 + n.noise(sheet, 1, 4, 0.6, stretch=(30, 4, 1)) * 0.25, 0.05, 0.95
    )
    colour = n.mix(smoke * 0.93, colour, rgb(0.028, 0.023, 0.019))

    # Hairline cracks and the shrinkage gap against the timbers.
    wander = n.noise(sheet, 260, 3, 0.6) * 0.0013
    gape = n.field("gape")
    open_ = n.ease(abs(n.field("crack") + wander) - gape * 0.5, 0.0004, -0.0002) * n.ease(gape, 0.00005, 0.0003)
    gap = n.ease(n.field("edge") + wander - n.ease(n.noise(sheet, 6, 3), -0.12, 0.25) * 0.0035, 0.0004, -0.0004)
    split = n.math("MAXIMUM", open_, gap)
    colour = n.mix(split * 0.9, colour, rgb(0.022, 0.016, 0.011))

    relief = n.grey(both("Displacement", True)) * 0.0022 + n.noise(sheet, 420, 3, 0.6) * 0.00035 + brush * 0.00022
    relief = relief - flake * 0.00035 - split * 0.002 - peeled * 0.0008
    broken = n.noise(sheet, 48, 8, 0.72) * 0.006 + n.clip(straw) * 0.0006 - bare * 0.0022
    relief = n.math("ADD", relief * (1.0 - bare), broken * bare)
    roughness = n.clip(0.90 - wet * 0.18 - smoke * 0.12 + fine * 0.15)
    finish(n, shader, colour, roughness, relief)
    return material


def oak_material(name, dark, light, dust=0.0, bump=0.0016, sheen=0.62):
    """Old oak. `dark` and `light` bound the colour; `dust` whitens faces that look up."""
    material, shader = principled(name, Specular_IOR_Level=0.45)
    n = Nodes(material.node_tree)
    grain, rings = n.vector("grain"), n.vector("rings")
    files, veneer = maps("rough_wood", "1k"), maps("grey_oak_veneer_01", "1k")
    place = n.place(grain, 0.62)
    weathered = n.picture(files["Diffuse"], place, False)
    bump_map = n.grey(n.picture(files["Displacement"], place, True))
    pores = n.grey(n.picture(veneer["Diffuse"], n.place(grain, 0.7, turn=math.pi / 2), False)) / 0.50

    warp = n.noise(rings, 1.0, 4, 0.55, stretch=(22, 22, 2.2)) * 0.016
    across = n.new("VectorMath", {0: rings, 1: (1, 1, 0)}, operation="MULTIPLY")
    radius = n.new("VectorMath", {0: across}, output=1, operation="LENGTH") + warp
    # Good and bad years: ring width drifts between about 2 and 7 mm.
    ring = n.math(
        "FRACT",
        radius * 215 + n.new("TexNoise", {"W": radius, "Scale": 28.0, "Detail": 2.0}, noise_dimensions="1D") * 5.5,
    )
    late = n.ease(ring, 0.25, 0.85) * n.ease(ring, 1.0, 0.93)

    tone, knot = n.field("tone"), n.field("knot")
    value = (
        n.grey(weathered) / 0.128 * 0.42
        + pores * 0.35
        + late * -0.12
        + tone * 0.45
        + n.noise(grain, 1, 5, 0.6, stretch=(9, 1.4, 1)) * 0.7
    )
    value = value - knot * 0.55
    colour = n.mix(n.ease(value, 0.15, 1.65), rgb(*dark), rgb(*light))
    colour = n.mix(0.35, colour, n.times(n.scale(weathered, n.grey(colour) / 0.128), (1.10, 0.96, 0.80)))

    # Arrises rub pale where hands and sleeves pass; hollows and joints keep the dirt.
    rim = n.field("rim") + n.noise(grain, 26, 4, 0.6) * 0.02
    rubbed = n.ease(rim, 0.012, 0.0) * n.ease(n.noise(grain, 5, 3), -0.10, 0.20)
    colour = n.mix(rubbed * 0.35, colour, n.scale(colour, 1.9))
    dirt = n.ease(n.field("dirt") + n.noise(grain, 12, 5, 0.65) * 0.8 - bump_map * 0.25, 0.0, 1.0)
    colour = n.mix(dirt * 0.65, colour, n.times(colour, (0.30, 0.26, 0.22)))
    colour = n.mix(n.field("smoke") * 0.85, colour, n.times(colour, (0.32, 0.26, 0.22)))

    gape = n.field("gape")
    check = n.ease(abs(n.field("check") + n.noise(grain, 180, 2) * 0.0009) - gape, 0.0004, -0.0005) * n.ease(
        gape, 0.0, 0.0002
    )
    colour = n.mix(check * 0.93, colour, rgb(0.007, 0.005, 0.004))
    roughness = sheen + (pores - 1.0) * -0.5 + dirt * 0.18 - rubbed * 0.12
    if dust:
        up = n.new("SeparateXYZ", {0: n.new("NewGeometry", output=1)}, output=2)
        lying = n.ease(up, 0.6, 0.95) * n.ease(n.noise(grain, 3.2, 7, 0.68) + n.field("dirt") * 0.6, -0.20, 0.45) * dust
        colour = n.mix(lying, colour, rgb(0.22, 0.19, 0.152))
        roughness = roughness + lying * 0.4
    relief = bump_map * bump + pores * 0.00035 + late * 0.00018 - check * 0.004
    finish(n, shader, colour, n.clip(roughness), relief)
    return material


def plain_material(name, dark, light, scale, roughness, bump=0.0008, metallic=0.0):
    material, shader = principled(name, Metallic=metallic)
    n = Nodes(material.node_tree)
    where = n.new("TexCoord", output=3)
    value = n.noise(where, scale, 7, 0.68)
    finish(
        n,
        shader,
        n.mix(n.ease(value, -0.2, 0.2), rgb(*dark), rgb(*light)),
        n.clip(value * 0.4 + roughness),
        value * bump,
    )
    return material


# ---------------------------------------------------------------------------------------------- the set


def frame_left():
    fine = {"step": 0.010, "across": 0.007}
    return [
        Timber(101, (Y0, 0.08), (Y1, 0.08), 0.17, 0.030, pegs=((4.27, 0.05), (4.32, 0.045), (2.70, 0.05)), step=0.012),
        Timber(102, (Y0, 2.50), (Y1, 2.50), 0.18, 0.022),
        Timber(103, (2.905, 0.165), (2.905, 2.41), 0.185, 0.012, pegs=((0.66, 0.055), (0.72, 0.062))),
        Timber(
            104,
            (1.885, 0.165),
            (1.885, 2.41),
            0.170,
            0.017,
            pegs=((0.64, 0.050), (0.70, 0.056), (0.66, -0.055)),
            checks=5,
            **fine,
        ),
        Timber(105, (0.315, 0.165), (0.315, 2.41), 0.170, 0.015, pegs=((0.64, 0.05), (2.10, -0.05))),
        Timber(106, (-1.05, 0.165), (-1.05, 2.41), 0.180, 0.012, pegs=((1.02, 0.06), (1.07, -0.06))),
        Timber(107, (-2.31, 0.165), (-2.31, 2.41), 0.180, 0.015),
        Timber(108, (0.402, 0.835), (1.798, 0.835), 0.130, 0.020, checks=4, **fine),
        Timber(109, (0.402, 2.285), (1.798, 2.285), 0.160, 0.018),
        Timber(110, (1.972, 0.850), (2.811, 0.850), 0.135, 0.010, checks=4, **fine),
        Timber(111, (-0.955, 1.22), (0.228, 1.22), 0.140, 0.010),
        Timber(112, (-2.218, 1.22), (-1.142, 1.22), 0.140, 0.012),
        Timber(113, (1.10, 0.166), (1.10, 0.769), 0.130, 0.012, **fine),
        Timber(114, (2.855, 1.595), (2.125, 2.465), 0.125, 0.009, sag=0.05, pegs=((0.17, 0.0), (-0.17, 0.0))),
        Timber(115, (-1.006, 1.897), (-0.314, 2.453), 0.120, 0.009, sag=-0.04),
        Timber(116, (-1.098, 1.008), (-2.042, 0.122), 0.130, 0.009, sag=0.05),
    ]


def frame_back():
    return [
        Timber(201, (X0, 0.08), (0.47, 0.08), 0.17, 0.028),
        Timber(202, (X0, 2.50), (X1, 2.50), 0.18, 0.022),
        Timber(203, (-1.270, 0.165), (-1.270, 2.41), 0.155, 0.014, checks=4),
        Timber(204, (-0.020, 0.165), (-0.020, 2.41), 0.170, 0.014),
        Timber(205, (-1.190, 1.25), (-0.106, 1.25), 0.140, 0.010),
        Timber(206, (-1.222, 1.346), (-0.578, 2.474), 0.125, 0.009, sag=-0.05),
    ]


def frame_right():
    fine = {"step": 0.010, "across": 0.009}
    return [
        Timber(301, (Y0, 0.08), (Y1, 0.08), 0.17, 0.028),
        Timber(302, (Y0, 2.50), (Y1, 2.50), 0.18, 0.022),
        Timber(303, (2.905, 0.165), (2.905, 2.41), 0.185, 0.014, **fine),
        Timber(304, (1.64, 0.165), (1.64, 2.41), 0.170, 0.015, pegs=((0.98, 0.05), (1.03, 0.055))),
        Timber(305, (0.22, 0.165), (0.22, 2.41), 0.180, 0.013, pegs=((0.98, 0.05), (1.03, -0.055))),
        Timber(306, (-1.12, 0.165), (-1.12, 2.41), 0.175, 0.015),
        Timber(307, (-2.31, 0.165), (-2.31, 2.41), 0.180, 0.012),
        Timber(308, (1.730, 1.16), (2.808, 1.16), 0.140, 0.011, **fine),
        Timber(309, (0.315, 1.16), (1.550, 1.16), 0.145, 0.010),
        Timber(310, (-1.028, 1.16), (0.126, 1.16), 0.140, 0.012),
        Timber(311, (-2.216, 1.16), (-1.212, 1.16), 0.140, 0.010),
        Timber(312, (1.681, 1.739), (2.379, 2.461), 0.120, 0.009, sag=-0.04),
        Timber(313, (0.179, 1.121), (-0.799, 0.119), 0.130, 0.009, sag=0.06),
        Timber(314, (-1.164, 1.124), (-2.036, 0.116), 0.130, 0.009, sag=0.06),
    ]


def frame_front():
    return [
        Timber(401, (X0, 0.08), (0.42, 0.08), 0.17, 0.028),
        Timber(402, (X0, 2.50), (X1, 2.50), 0.18, 0.022),
        Timber(403, (-1.265, 0.165), (-1.265, 2.41), 0.170, 0.014),
        Timber(404, (-0.45, 0.165), (-0.45, 2.41), 0.170, 0.014),
        Timber(405, (0.47, 0.0), (0.47, 2.41), 0.170, 0.026),
        Timber(406, (1.475, 0.0), (1.475, 2.41), 0.170, 0.026),
        Timber(407, (1.70, 0.0), (1.70, 2.41), 0.11, 0.014),
        Timber(408, (0.556, 1.97), (1.389, 1.97), 0.16, 0.024),
        Timber(409, (-1.18, 1.22), (-0.536, 1.22), 0.14, 0.010),
        Timber(410, (-0.364, 1.22), (0.384, 1.22), 0.14, 0.010),
        Timber(411, (-1.230, 1.019), (-0.570, 0.111), 0.125, 0.009, sag=0.05),
    ]


def door():
    seams, planks = (0.558, 0.79, 0.985, 1.205, 1.388), []
    for index, (a, b) in enumerate(itertools.pairwise(seams)):
        middle = (a + b) / 2
        planks.append(
            Timber(
                430 + index,
                (middle, -0.005),
                (middle, 1.888),
                b - a - 0.004,
                0.006,
                wane=0.0015,
                round=0.003,
                adze=0.0006,
                slab=True,
            )
        )
    return planks


def wall_dirt(u, v):
    """Grime on the frame: low down, and where members meet the sill and plate."""
    return 0.45 * np.exp(-np.maximum(v - 0.1, 0) / 0.25) + 0.25 * ease(v, 1.6, 2.5)


def walls(collection, plaster_, oak):
    lime, wood = Soup(), Soup()
    left, back, right, front, planks = frame_left(), frame_back(), frame_right(), frame_front(), door()

    def seeping(u, v):
        """Rain driven in at the sill corners runs down the wall; ground damp rises at its foot."""
        runs = sum(
            a * np.exp(-(((u - c) / w) ** 2)) for c, w, a in ((1.74, 0.13, 0.9), (0.47, 0.10, 0.8), (2.03, 0.07, 0.55))
        )
        return runs * ease(v, 0.10, 0.70) * ease(v, 1.12, 0.92) + 0.75 * np.exp(-np.maximum(v - 0.17, 0) / 0.14)

    def smoked(u, v):
        beside = np.exp(-np.maximum(HEARTH[0] - u, 0) / 0.13) * ease(v, 0.55, 1.5)
        fireback = ease(u, HEARTH[0] - 0.02, HEARTH[0] + 0.10) * ease(v, 1.55, 1.40)
        return 0.20 * beside + 0.85 * fireback + 0.18 * ease(v, 1.6, 2.6)

    cracks = [
        (1.99, 1.72, 0.3, 0.55, 0.0011),
        (1.99, 1.17, -0.15, 0.62, 0.0009),
        (2.80, 1.38, 2.9, 0.5, 0.0010),
        (2.45, 1.02, 1.4, 0.35, 0.0007),
    ]
    cracks += [
        (2.30, 1.62, -1.2, 0.4, 0.0006),
        (1.2, 0.76, -1.2, 0.35, 0.0009),
        (0.75, 0.6, 0.2, 0.4, 0.0007),
        (-0.4, 1.7, 0.8, 0.7, 0.001),
    ]
    us = ticks((Y0, 0.60, 0.018), (0.60, 0.95, 0.018), (0.95, 1.80, 0.007), (1.80, 2.82, 0.007), (2.82, Y1, 0.03))
    vs = ticks((0.10, 0.45, 0.012), (0.45, 1.03, 0.006), (1.03, 1.72, 0.009), (1.72, TOP, 0.020))
    losses = [
        (2.76, 1.24, 0.13, 0.20),
        (2.60, 1.06, 0.10, 0.06),
        (2.02, 0.93, 0.10, 0.045),
        (1.70, 0.70, 0.10, 0.12),
        (1.20, 0.19, 0.22, 0.07),
    ]
    losses += [(-0.6, 0.20, 0.3, 0.10), (-0.92, 0.5, 0.06, 0.16), (-2.15, 2.3, 0.10, 0.22)]
    plaster(
        lime,
        LEFT,
        us,
        vs,
        left,
        1,
        losses,
        cracks,
        (1.10, 2.60),
        WINDOW,
        damp=seeping,
        coarse=lambda u, v: 1.5 * ease(v, 1.05, 0.80),
    )

    cracks = [
        (0.09, 1.42, 0.2, 0.42, 0.0011),
        (0.44, 1.12, 2.7, 0.35, 0.0009),
        (0.20, 0.55, 1.4, 0.5, 0.0008),
        (0.09, 0.85, -0.4, 0.3, 0.0007),
    ]
    us = ticks((X0, 0.0, 0.020), (0.0, 0.50, 0.0050), (0.50, X1, 0.016))
    losses = [(0.40, 0.90, 0.10, 0.19), (0.29, 0.72, 0.07, 0.05), (0.12, 0.20, 0.10, 0.07), (-0.30, 2.30, 0.22, 0.09)]
    plaster(
        lime,
        BACK,
        us,
        ticks((0.0, 0.25, 0.01), (0.25, 1.72, 0.005), (1.72, TOP, 0.015)),
        back,
        2,
        losses,
        cracks,
        soot=smoked,
    )

    cracks = [
        (1.74, 1.55, 0.3, 0.8, 0.0010),
        (2.80, 0.95, 2.8, 0.6, 0.0009),
        (0.1, 0.5, 2.4, 0.7, 0.001),
        (-0.4, 1.9, 0.5, 0.7, 0.001),
    ]
    us = ticks((Y0, 2.08, 0.015), (2.08, 2.82, 0.0045), (2.82, Y1, 0.012))
    losses = [
        (2.62, 1.06, 0.19, 0.06),
        (2.42, 1.27, 0.10, 0.05),
        (1.77, 0.90, 0.05, 0.13),
        (-0.2, 0.20, 0.34, 0.09),
        (0.34, 1.9, 0.07, 0.22),
        (-1.55, 0.2, 0.25, 0.07),
    ]

    def smoke_stain(u, v):
        """The hearth beside this wall smokes when the door opens; the stain climbs and thins away from it."""
        away = np.maximum(HEARTH_FRONT - u, 0)
        climbing = np.exp(-away / 0.90) * ease(v, 0.10, 1.30) * (0.75 + 0.35 * fbm(u * 6, v * 1.5, 4.4, 4))
        return 0.80 * climbing + 0.16 * ease(v, 1.6, 2.6)

    vs = ticks((0.10, 0.38, 0.012), (0.38, 1.72, 0.0055), (1.72, TOP, 0.020))
    plaster(
        lime,
        RIGHT,
        us,
        vs,
        right,
        3,
        losses,
        cracks,
        glow=(2.79, 0.50),
        soot=smoke_stain,
        coarse=lambda u, v: ease(u, 1.70, 2.10) * (1.3 + 0.7 * ease(v, 1.25, 1.10)),
    )
    losses = [(-0.1, 0.2, 0.24, 0.07), (-0.58, 1.6, 0.06, 0.16)]
    plaster(lime, FRONT, ticks((X0, X1, 0.018)), ticks((0.0, TOP, 0.018)), [*front, *planks], 4, losses)
    hood(lime)
    lime.build(collection, "Room plaster", plaster_)

    for frame, members in ((LEFT, left), (BACK, back), (RIGHT, right), (FRONT, [*front, *planks])):
        for member in members:
            member.carve(wood, frame, wall_dirt)
    wattle(wood)
    wood.build(collection, "Room frame", oak)


def wattle(soup):
    """Hazel rods woven round riven staves, seen through the deepest loss in the left wall."""
    rng = np.random.default_rng(55)
    angle = np.linspace(0, 2 * math.pi, 13)[None]
    for index, v in enumerate(np.arange(1.04, 1.44, 0.021)):
        along = np.linspace(2.50, 2.83, 66)[:, None]
        radius = rng.uniform(0.0065, 0.0095) * (1 + 0.08 * noise(along * 30, index))
        weave = 0.007 * np.sin(along * 2 * math.pi / 0.26 + index * math.pi)
        middle = v + 0.004 * noise(along * 9, index * 3.1)
        d = -0.033 + weave + radius * np.sin(angle)
        points = LEFT.at(along, middle + radius * np.cos(angle), d)
        shift = rng.uniform(0, 40, 3)
        grain = np.stack(
            [radius * angle + shift[0], np.broadcast_to(along, d.shape) + shift[1], np.full_like(d, shift[2])], -1
        )
        rings = np.stack(
            [0.02 * np.cos(angle) + 0 * d, 0.02 * np.sin(angle) + 0 * d, np.broadcast_to(along, d.shape)], -1
        )
        flat = {"check": 0.05, "gape": 0.0, "knot": 0.0, "rim": 0.05, "tone": rng.random(), "smoke": 0.0, "dirt": 0.35}
        soup.grid(points, LEFT.d, grain=grain, rings=rings, **{k: np.full_like(d, x) for k, x in flat.items()})


def traffic(u, v):
    """Floor dirt: little where people walk (bench, hearth, door), much along the walls and under the bench."""
    paths = [
        ((0.0, -0.9), (0.55, 0.33)),
        ((1.35, 0.6), (0.35, 1.3)),
        ((0.95, 2.1), (0.7, 0.45)),
        ((0.95, -1.7), (0.5, 0.7)),
    ]
    walked = sum(np.exp(-(((u - c[0]) / s[0]) ** 2) - ((v - c[1]) / s[1]) ** 2) for c, s in paths)
    wall = np.minimum(np.minimum(u - X0, X1 - u), np.minimum(v - Y0, Y1 - v))
    return np.clip(0.42 + 0.5 * np.exp(-np.maximum(wall, 0) / 0.12) - 0.55 * walked, 0, 1)


def floor(collection, boards, dust, iron):
    wood, fill, nails = Soup(), Soup(), Soup()
    rng = np.random.default_rng(600)
    x, index = X0 - 0.01, 0
    while x < X1:
        width = rng.uniform(0.21, 0.33)
        width = X1 + 0.02 - x if X1 - x - width < 0.14 else width
        gap, middle = rng.uniform(0.003, 0.008), x + width / 2
        joint = (-1.30, -0.47, 0.36, 1.19, 2.02)[int(rng.integers(5))]
        for a, b in ((Y0 - 0.02, joint - 0.001), (joint + 0.001, Y1 + 0.02)):
            top = rng.normal(-0.0015, 0.0012)
            seen = {"step": 0.032, "across": 0.018}
            options = {
                "deep": 0.026,
                "wane": 0.0022,
                "round": 0.0045,
                "adze": 0.0007,
                "cup": rng.uniform(-0.0005, 0.002),
            }
            rows = [y for y in (*np.arange(-2.13, 3.0, 0.83), joint - 0.025, joint + 0.025) if a < y < b]
            heads = [
                (side * width + rng.normal(0, 0.008), y + rng.normal(0, 0.009)) for y in rows for side in (-0.31, 0.31)
            ]
            options["stains"] = [(y - a, -across) for across, y in heads]
            board = Timber(
                610 + index,
                (middle, a),
                (middle, b),
                width - gap,
                top,
                slab=True,
                checks=4,
                knots=int(2 + 2 * (b - a)),
                **options,
                **seen,
            )
            board.carve(wood, FLOOR, traffic)
            index += 1
            for across, y in heads:
                nail(nails, FLOOR, middle + across, y, top - 0.62 * options["cup"], rng)
        x += width
    wood.build(collection, "Room floor", boards)
    u, v = np.meshgrid(ticks((X0 - 0.02, X1 + 0.02, 0.04)), ticks((Y0 - 0.02, Y1 + 0.02, 0.04)), indexing="ij")
    fill.grid(FLOOR.at(u, v, -0.011 + 0.006 * fbm(u * 7, v * 7, 0.5, 3)), FLOOR.d)
    fill.build(collection, "Room floor dust", dust)
    nails.build(collection, "Room nails", iron)


def nail(soup, frame, u, v, d, rng, size=0.0095):
    """A forged head, hammered slightly crooked."""
    angle = np.linspace(0, 2 * math.pi, 13)[None]
    scale = np.array([1.0, 0.95, 0.80, 0.45, 0.0])[:, None]
    ring = (
        size
        * rng.uniform(0.85, 1.2)
        * scale
        * (1 + 0.12 * np.cos(4 * angle + rng.uniform(0, 6)) + 0.08 * np.cos(angle + rng.uniform(0, 6)))
    )
    height = np.array([-0.003, 0.0006, 0.0014, 0.0021, 0.0023])[:, None] + rng.normal(0, 0.05) * ring * np.cos(angle)
    soup.grid(frame.at(u + ring * np.cos(angle), v + ring * np.sin(angle), d + height), frame.d)


def ceiling(collection, oak):
    wood, rng = Soup(), np.random.default_rng(700)
    for index, y in enumerate(np.arange(-2.12, 3.0, 0.565)):
        y = y + rng.normal(0, 0.012)
        Timber(
            710 + index,
            (X0 - 0.03, y),
            (X1 + 0.03, y),
            rng.uniform(0.125, 0.15),
            0.150,
            deep=0.005,
            step=0.05,
            smoke=1.0,
            checks=4,
        ).carve(wood, CEILING)
    x, index = X0 - 0.02, 0
    while x < X1:
        width = rng.uniform(0.20, 0.30)
        options = {
            "deep": 0.02,
            "wane": 0.002,
            "round": 0.003,
            "adze": 0.0012,
            "smoke": 0.9,
            "slab": True,
            "step": 0.04,
            "across": 0.02,
        }
        Timber(
            740 + index,
            (x + width / 2, Y0 - 0.02),
            (x + width / 2, Y1 + 0.02),
            width - 0.003,
            rng.uniform(0, 0.003),
            **options,
        ).carve(wood, CEILING)
        x, index = x + width, index + 1
    wood.build(collection, "Room ceiling", oak)


def litter(collection, wood, straw, lime):
    """Shavings, straw and fallen render on the floor."""
    rng = np.random.default_rng(800)
    curls, stalks, crumbs = Soup(), Soup(), Soup()
    spots = [(rng.uniform(-0.9, 0.95), rng.uniform(0.55, 1.45)) for _ in range(16)] + [
        (rng.uniform(-1.2, 1.6), rng.uniform(-2.2, 2.9)) for _ in range(45)
    ]
    for x, y in spots:
        turns, radius, width = rng.uniform(0.8, 3.2), rng.uniform(0.005, 0.013), rng.uniform(0.008, 0.022)
        angle = np.linspace(0, turns * 2 * math.pi, 34)[:, None]
        across = np.linspace(0, 1, 4)[None]
        r = radius * (1 + 0.07 * angle) * (1 + 0.09 * noise(angle * 0.9, across * 1.5, x))
        along = width * across * (1 + 0.15 * noise(angle * 3, across, y)) + rng.uniform(0.001, 0.006) * angle
        points = np.stack([along, r * np.cos(angle), r * np.sin(angle)], -1)
        lay(curls, points, x, y, rng)
    for _ in range(70):
        x, y = rng.uniform(-1.25, 1.65), rng.uniform(-2.3, 2.9)
        along, angle = np.linspace(0, rng.uniform(0.03, 0.14), 12)[:, None], np.linspace(0, 2 * math.pi, 7)[None]
        r = rng.uniform(0.0008, 0.0016)
        bend = rng.uniform(-1.2, 1.2) * along**2
        points = np.stack([along + 0 * angle, bend + r * np.cos(angle), r * 0.6 * np.sin(angle) + 0 * along], -1)
        lay(stalks, points, x, y, rng)
    falls = [
        (X0 + 0.07, 2.45, 60),
        (X0 + 0.07, 1.5, 45),
        (0.33, Y1 - 0.08, 40),
        (X1 - 0.07, -0.2, 50),
        (X1 - 0.07, 2.3, 30),
    ]
    for x, y, count in falls:
        for _ in range(count):
            lay(crumbs, crumb(rng), x + rng.normal(0, 0.07), y + rng.normal(0, 0.12), rng)
    # The break beside the hearth sheds onto the rail below it.
    rail = next(member for member in frame_right() if member.seed == 308)
    for y in rng.normal(2.42, 0.11, 46):
        top = rail.start[1] + rail.edges(np.array([y - rail.start[0]]))[1][0]
        lay(crumbs, crumb(rng), X1 - rng.uniform(0.003, 0.010), y, rng, rest=top - 0.0008, wall=0.0)
    curls.build(collection, "Room shavings", wood)
    stalks.build(collection, "Room straw", straw)
    crumbs.build(collection, "Room crumbs", lime)


def crumb(rng):
    """A lump of fallen render, mostly 1 to 5 mm across."""
    size = rng.gamma(2.0, 0.0011) + 0.0006
    turn, tilt = np.meshgrid(np.linspace(0, 2 * math.pi, 9), np.linspace(0, math.pi, 6), indexing="ij")
    ball = np.stack([np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn), np.cos(tilt)], -1)
    lump = 1 + 0.45 * noise(ball[..., 0] * 1.3, ball[..., 1] * 1.3, ball[..., 2] * 1.3 + size * 9999)
    return ball * lump[..., None] * size * rng.uniform(0.5, 1.3, 3)


def lay(soup, points, x, y, rng, rest=0.0005, wall=0.035):
    """Turn a small thing at random and rest it at height `rest`, at least `wall` from the walls."""
    turn = rng.uniform(0, 2 * math.pi)
    c, s = math.cos(turn), math.sin(turn)
    px, py = points[..., 0] * c - points[..., 1] * s + x, points[..., 0] * s + points[..., 1] * c + y
    px, py = np.clip(px, X0 + wall, X1 - wall), np.clip(py, Y0 + wall, Y1 - wall)
    soup.grid(np.stack([px, py, points[..., 2] - points[..., 2].min() + rest], -1), (0, 0, 1))


def ironwork(collection, iron):
    """Strap hinges, nails and a ring pull on the door behind the camera."""
    soup, rng = Soup(), np.random.default_rng(900)
    for v in (0.42, 1.50):
        strap = {"deep": 0.0, "wane": 0.002, "round": 0.002, "adze": 0.0006, "checks": 0, "knots": 0}
        Timber(910 + round(v), (0.56, v), (1.22, v + 0.004), 0.042, 0.0115, **strap).carve(soup, FRONT)
        for u in np.arange(0.62, 1.2, 0.135):
            nail(soup, FRONT, u, v + rng.normal(0, 0.004), 0.012, rng, 0.009)
    around, tube = np.meshgrid(np.linspace(0, 2 * math.pi, 40), np.linspace(0, 2 * math.pi, 11), indexing="ij")
    ring = 0.042 + 0.005 * np.cos(tube)
    soup.grid(
        FRONT.at(1.31 + ring * np.sin(around), 1.02 + ring * np.cos(around), 0.016 + 0.005 * np.sin(tube)), FRONT.d
    )
    soup.build(collection, "Room ironwork", iron)


def shell(collection, material):
    """Solid boxes behind every surface keep the room light-tight apart from the window."""
    u0, u1, v0, v1 = WINDOW
    low, high = -0.05, 2.70
    boxes = [(-1.60, Y0 - 0.2, low, -1.392, u0, high), (-1.60, u1, low, -1.392, 3.25, high)]
    boxes += [(-1.60, u0, low, -1.392, u1, v0 + 0.005), (-1.60, u0, v1, -1.392, u1, high)]
    boxes += [(-1.60, Y1 + 0.042, low, 2.0, 3.25, high), (X1 + 0.042, Y0 - 0.2, low, 2.0, 3.25, high)]
    boxes += [
        (-1.60, Y0 - 0.2, low, 2.0, Y0 - 0.042, high),
        (-1.60, Y0 - 0.2, low, 2.0, 3.25, -0.028),
        (-1.60, Y0 - 0.2, TOP + 0.022, 2.0, 3.25, high),
    ]
    points, faces = [], []
    for x0, y0, z0, x1, y1, z1 in boxes:
        base = len(points)
        points += [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        corners = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
        faces += [tuple(base + c for c in face) for face in corners]
    mesh = bpy.data.meshes.new("Room shell")
    mesh.from_pydata(points, [], faces)
    mesh.materials.append(material)
    add(collection, mesh.name, mesh)


def build(collection: bpy.types.Collection) -> None:
    lime = plaster_material()
    frame = oak_material("Room oak", (0.042, 0.027, 0.017), (0.300, 0.205, 0.128), dust=0.35)
    boards = oak_material(
        "Room floorboards", (0.036, 0.024, 0.015), (0.245, 0.166, 0.103), dust=0.45, bump=0.0009, sheen=0.50
    )
    iron = plain_material("Room iron", (0.045, 0.034, 0.027), (0.20, 0.165, 0.135), 90, 0.50, 0.0004, 0.75)
    dust = plain_material("Room dust", (0.030, 0.023, 0.017), (0.115, 0.092, 0.070), 40, 0.95, 0.003)
    clay = plain_material("Room shell", (0.05, 0.04, 0.03), (0.08, 0.06, 0.04), 5, 0.95)
    walls(collection, lime, frame)
    floor(collection, boards, dust, iron)
    ceiling(collection, frame)
    ironwork(collection, iron)
    shavings = plain_material("Room shaving", (0.30, 0.19, 0.10), (0.52, 0.38, 0.23), 35, 0.6, 0.0003)
    straw = plain_material("Room straw", (0.20, 0.13, 0.05), (0.46, 0.34, 0.16), 60, 0.5, 0.0002)
    crumbs = plain_material("Room crumb", (0.26, 0.21, 0.15), (0.52, 0.47, 0.39), 90, 0.95, 0.0005)
    litter(collection, shavings, straw, crumbs)
    shell(collection, clay)
