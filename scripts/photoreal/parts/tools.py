"""The right end of the bench: a stake anvil in a trunk, hammers, tongs, files, punches in a leather roll,
a crucible, gold wire, snippings and filings.

Shapes are numpy grids in millimetres, X right, Y away, Z up from the floor. Each tool is modelled about
its own origin and `settle` finds the pose in which it rests on whatever lies below it.
"""

import math
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import bpy
import numpy as np
from kit import add, image, maps, principled
from layout import BENCH
from mathutils import Matrix

TOP = BENCH * 1000
BARK, BARK_SIZE = "bark_willow_02", 900.0
TRUNK = 112.0
HIDE, HIDE_SIZE = "fabric_leather_02", 420.0


# --- Fields -----------------------------------------------------------------------------------------------

_rng = np.random.default_rng(1400)
_gradients = _rng.normal(size=(4096, 3)).astype(np.float32)
_gradients /= np.linalg.norm(_gradients, axis=1, keepdims=True)
_jitter = _rng.random((4096, 4)).astype(np.float32)
_primes = np.array([73856093, 19349663, 83492791])


def lattice(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int) -> np.ndarray:
    """A repeatable index into the random tables from the hashed coordinates of integer cells."""
    key = x ^ y ^ z ^ seed * 2654435761
    return ((key ^ key >> 13) * 1274126177 >> 9) & 4095


def noise(points: np.ndarray, size: float, seed: int, octaves: int = 1) -> np.ndarray:
    """Gradient noise in about -1..1 whose largest features measure `size` millimetres."""
    total, weight = np.zeros(len(points), np.float32), 1.6
    for octave in range(octaves):
        p = points.T * (2**octave / size) + seed * 7.31
        cell = np.floor(p)
        f = (p - cell).astype(np.float32)
        w = f * f * f * (f * (f * 6 - 15) + 10)
        hashed = [[(cell[i].astype(np.int64) + c) * _primes[i] for c in (0, 1)] for i in range(3)]
        sides = [[1 - w[i], w[i]] for i in range(3)]
        for a, b, c in np.ndindex(2, 2, 2):
            g = _gradients[lattice(hashed[0][a], hashed[1][b], hashed[2][c], seed + octave)]
            slope = g[:, 0] * (f[0] - a) + g[:, 1] * (f[1] - b) + g[:, 2] * (f[2] - c)
            total += weight * sides[0][a] * sides[1][b] * sides[2][c] * slope
        weight *= 0.5
    return total


def neighbours(points: np.ndarray, size: float, seed: int):
    """Yield the squared distance (in cells) to each nearby jittered point, and that point's random number."""
    p = points.T / size
    base = np.floor(p)
    f = (p - base).astype(np.float32)
    hashed = [[(base[i].astype(np.int64) + c) * _primes[i] for c in (-1, 0, 1)] for i in range(3)]
    for a, b, c in np.ndindex(3, 3, 3):
        table = _jitter[lattice(hashed[0][a], hashed[1][b], hashed[2][c], seed)]
        yield (f[0] - a + 1 - table[:, 0]) ** 2 + (f[1] - b + 1 - table[:, 1]) ** 2 + (
            f[2] - c + 1 - table[:, 2]
        ) ** 2, table[:, 3]


def cells(points: np.ndarray, size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the nearest of a set of jittered points `size` apart, and a random number per point."""
    nearest, value = np.full(len(points), 9.0, np.float32), np.zeros(len(points), np.float32)
    for d, number in neighbours(points, size, seed):
        closer = d < nearest
        nearest[closer], value[closer] = d[closer], number[closer]
    return np.sqrt(nearest) * size, value


def facets(points: np.ndarray, size: float, dome: float, seed: int, crisp: float = 9.0) -> np.ndarray:
    """Relief left by overlapping blows of a hammer with face radius `dome`, stronger in some places than others.

    `crisp` sharpens the ridges between blows.
    """
    total = np.full(len(points), 1e-9, np.float32)
    for d, number in neighbours(points, size, seed):
        total += np.exp(-crisp * (d + 0.25 * number))
    height = -np.log(total) / crisp * size * size / (2 * dome)
    return (height - height.mean()) * (0.62 + 0.55 * noise(points, size * 3.5, seed + 90))


def step(x: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def curve(t: np.ndarray, keys: list[tuple]) -> np.ndarray:
    """Smooth interpolation without overshoot through (position, value, ...) keys. Returns (len(t), values)."""
    table = np.array(keys, float)
    x, y = table[:, 0], table[:, 1:]
    slope = np.diff(y, axis=0) / np.diff(x)[:, None]
    tangent = np.zeros_like(y)
    product = slope[:-1] * slope[1:]
    tangent[1:-1] = np.where(product > 0, 2 * product / np.where(product > 0, slope[:-1] + slope[1:], 1), 0)
    tangent[0], tangent[-1] = slope[0], slope[-1]
    t = np.clip(t, x[0], x[-1])
    i = np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2)
    h = np.diff(x)[i][:, None]
    s = (t - x[i])[:, None] / h
    return (
        y[i]
        + s * h * tangent[i]
        + s * s * (3 * (y[i + 1] - y[i]) - h * (2 * tangent[i] + tangent[i + 1]))
        + s**3 * (2 * (y[i] - y[i + 1]) + h * (tangent[i] + tangent[i + 1]))
    )


# --- Shapes -----------------------------------------------------------------------------------------------


class Shape:
    """Points in millimetres, quads, end polygons, and named values per point for the shaders."""

    def __init__(self, points: np.ndarray, quads: np.ndarray, ends: tuple = ()):
        self.points, self.quads, self.ends = points, quads, ends
        self.marks: dict[str, np.ndarray] = {}
        self.ring: tuple[int, int] | None = None
        if self.volume()[0] < 0:
            self.quads, self.ends = quads[:, ::-1], tuple(e[::-1] for e in ends)

    def volume(self) -> tuple[float, np.ndarray]:
        """Signed volume and centroid."""
        a, b, c, d = (self.points[self.quads[:, i]] for i in range(4))
        v1, v2 = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6, np.einsum("ij,ij->i", a, np.cross(c, d)) / 6
        total = v1.sum() + v2.sum()
        return total, ((a + b + c) * v1[:, None] + (a + c + d) * v2[:, None]).sum(0) / 4 / (total or 1)

    def scatter(self, values: np.ndarray, index: np.ndarray) -> np.ndarray:
        return np.stack([np.bincount(index, values[:, k], len(self.points)) for k in range(values.shape[1])], 1)

    def normals(self) -> np.ndarray:
        a, b, c, d = (self.points[self.quads[:, i]] for i in range(4))
        face = np.cross(c - a, d - b)
        total = sum(self.scatter(face, self.quads[:, i]) for i in range(4))
        return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)

    def push(self, amount: np.ndarray) -> None:
        self.points = self.points + self.normals() * amount[:, None]

    def swell(self, rounds: int) -> np.ndarray:
        """Millimetres each point stands proud of its smoothed neighbourhood; negative in hollows."""
        if self.ring:
            smooth = self.points.reshape(*self.ring, 3).astype(np.float32)
            for _ in range(rounds):
                along = (np.concatenate([smooth[:1], smooth[:-1]]) + np.concatenate([smooth[1:], smooth[-1:]])) * 0.15
                across = (
                    np.concatenate([smooth[:, -1:], smooth[:, :-1]], 1)
                    + np.concatenate([smooth[:, 1:], smooth[:, :1]], 1)
                ) * 0.15
                smooth = smooth * 0.4 + along + across
            return np.einsum("ij,ij->i", self.points - smooth.reshape(-1, 3), self.normals())
        one, two = self.quads.ravel(), np.roll(self.quads, 1, axis=1).ravel()
        count = np.maximum(
            np.bincount(one, minlength=len(self.points)) + np.bincount(two, minlength=len(self.points)), 1
        )[:, None]
        smooth = self.points
        for _ in range(rounds):
            smooth = 0.4 * smooth + 0.6 * (self.scatter(smooth[two], one) + self.scatter(smooth[one], two)) / count
        return np.einsum("ij,ij->i", self.points - smooth, self.normals())


def grid(rows: int, columns: int, wrap: bool) -> np.ndarray:
    index = np.arange(rows * columns).reshape(rows, columns)
    right = np.roll(index, -1, axis=1) if wrap else index[:, 1:]
    left = index if wrap else index[:, :-1]
    return np.stack([left[:-1], right[:-1], right[1:], left[1:]], axis=-1).reshape(-1, 4)


def join(shapes: list[Shape]) -> Shape:
    """One shape from several that share the same marks."""
    starts = np.cumsum([0] + [len(s.points) for s in shapes])
    quads = np.concatenate([s.quads + n for s, n in zip(shapes, starts, strict=False)])
    merged = Shape(
        np.concatenate([s.points for s in shapes]),
        quads,
        tuple(e + n for s, n in zip(shapes, starts, strict=False) for e in s.ends),
    )
    for name in shapes[0].marks:
        merged.marks[name] = np.concatenate([s.marks[name] for s in shapes])
    return merged


def bar(length, sides, reach, pitch=0.5, ends=((0.6, 1.0), (0.6, 1.0)), power=14.0, spine=None, around=None) -> Shape:
    """A forged or whittled bar along X with closed, softly rounded ends.

    `sides` are the directions in degrees of its flat faces about X, and `reach(t)` their distances from
    the axis at positions t. `ends` hold (dome height, edge radius). `power` sharpens the edges between
    faces; 2 with four sides makes an ellipse. `spine(t)` bends the axis. Sets `t` and `turn`.
    """
    angles = np.radians(sides)
    pitches = pitch if isinstance(pitch, tuple) else (pitch, pitch)
    (dome0, edge0), (dome1, edge1) = ends
    stations = []
    for near, dome, edge in ((True, dome0, edge0), (False, dome1, edge1)):
        size = reach(np.array([0.0 if near else length])).min()
        flat = np.linspace(0.02, 1, max(4, int(size / pitches[1] / 1.3)))
        arc = np.linspace(0, math.pi / 2, max(4, int(edge * 1.6 / pitches[1])))[1:]
        cap = [(dome * q * q, edge, q) for q in flat] + [
            (dome + edge * (1 - math.cos(a)), edge * (1 - math.sin(a)), 1.0) for a in arc
        ]
        stations.append(cap if near else [(length - t, inset, scale) for t, inset, scale in reversed(cap)])
    first, last = stations[0][-1][0], stations[1][0][0]
    middle = [(t, 0.0, 1.0) for t in np.linspace(first, last, max(3, int((last - first) / pitches[0])))[1:-1]]
    t, inset, scale = np.array(stations[0] + middle + stations[1]).T
    distances = np.maximum(reach(t) - inset[:, None], 0.05) * scale[:, None]
    turns = np.linspace(0, 2 * math.pi, 1441)

    def radius(turn, d):
        lean = np.maximum(np.cos(turn[:, None] - angles[None]), 0)
        return ((lean[None] / d[:, None]) ** power).sum(-1) ** (-1 / power)

    outline = radius(turns, reach(np.array([length / 2])))[0]
    walk = np.hypot(np.diff(outline), np.diff(turns) * outline[:-1])
    walk = np.concatenate([[0], np.cumsum(walk)])
    around = around or max(12, int(walk[-1] / pitches[1]))
    turn = np.interp(np.arange(around) / around * walk[-1], walk, turns)
    r = radius(turn, distances)
    y, z = r * np.cos(turn), r * np.sin(turn)
    if spine is None:
        points = np.stack([np.repeat(t[:, None], around, 1), y, z], -1)
    else:
        centre = spine(t)
        ahead = spine(t + 0.5) - spine(t - 0.5)
        ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
        side = np.cross([0.0, 0.0, 1.0], ahead)
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        points = centre[:, None] + y[..., None] * side[:, None] + z[..., None] * np.cross(ahead, side)[:, None]
    rows = len(t)
    shape = Shape(
        points.reshape(-1, 3),
        grid(rows, around, True),
        (np.arange(around)[::-1], np.arange(around) + (rows - 1) * around),
    )
    shape.marks["t"], shape.marks["turn"] = np.repeat(t, around), np.tile(turn, rows)
    shape.ring = rows, around
    return shape


def nets(field, low: tuple[float, float, float], high: tuple[float, float, float], pitch: float) -> Shape:
    """Surface nets: a quad mesh of the zero level of `field(points)`, negative inside."""
    origin, block = np.array(low, float), 4
    blocks = np.ceil((np.array(high) - origin) / pitch / block).astype(int)
    axes = [origin[i] + (np.arange(blocks[i]) * block + (block - 1) / 2) * pitch for i in range(3)]
    rough = field(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)).reshape(blocks)
    near = np.abs(rough) < pitch * block * 1.6
    values = rough.astype(np.float32)
    for axis in range(3):
        values, near = np.repeat(values, block, axis), np.repeat(near, block, axis)
    index = np.argwhere(near)
    for part in np.array_split(np.arange(len(index)), max(1, len(index) // 400000)):
        values[tuple(index[part].T)] = field(origin + index[part] * pitch)
    inside = values < 0
    count = np.asarray(
        sum(
            inside[tuple(slice(o, n - 1 + o) for o, n in zip(c, inside.shape, strict=True))].astype(np.uint8)
            for c in np.ndindex(2, 2, 2)
        )
    )
    active = (count > 0) & (count < 8)
    number = np.full(active.shape, -1, np.int64)
    number[active] = np.arange(active.sum())
    points = origin + (np.argwhere(active) + 0.5) * pitch
    quads = []
    for axis in range(3):
        one, two = np.moveaxis(inside, axis, 0)[:-1, 1:-1, 1:-1], np.moveaxis(inside, axis, 0)[1:, 1:-1, 1:-1]
        ids = np.moveaxis(number, axis, 0)
        for flip in (False, True):
            i, j, k = np.nonzero(one & ~two if not flip else ~one & two)
            quad = np.stack([ids[i, j, k], ids[i, j + 1, k], ids[i, j + 1, k + 1], ids[i, j, k + 1]], 1)
            quads.append(quad[:, ::-1] if flip != (axis == 1) else quad)
    shape = Shape(points, np.concatenate(quads))
    for _ in range(4):
        value = field(shape.points)
        slope = np.stack([field(shape.points + e) - value for e in np.eye(3) * 0.05], 1) / 0.05
        shape.points = shape.points - slope * (value / np.maximum((slope**2).sum(1), 0.1))[:, None]
    return shape


def sheet(mid, columns: int, rows: int, thickness: float, round_over: float) -> Shape:
    """A closed sheet about the surface `mid(u, v)` for u and v in 0..1. Sets `u` and `v`."""
    u, v = np.meshgrid(np.linspace(0, 1, columns), np.linspace(0, 1, rows), indexing="ij")
    middle = mid(u, v)
    across = np.cross(np.gradient(middle, axis=0), np.gradient(middle, axis=1))
    across /= np.maximum(np.linalg.norm(across, axis=-1, keepdims=True), 1e-9)
    wide = np.linalg.norm(np.gradient(middle, axis=0), axis=-1).mean() * (columns - 1)
    deep = np.linalg.norm(np.gradient(middle, axis=1), axis=-1).mean() * (rows - 1)
    rim = np.minimum(np.minimum(u, 1 - u) * wide, np.minimum(v, 1 - v) * deep)
    half = thickness / 2 * np.sqrt(1 - (1 - np.clip(rim / round_over, 0, 1)) ** 2)[..., None]
    faces = grid(columns, rows, False)
    n = columns * rows
    shape = Shape(
        np.concatenate([(middle + across * half).reshape(-1, 3), (middle - across * half).reshape(-1, 3)]),
        np.concatenate([faces, faces[:, ::-1] + n]),
    )
    shape.marks["u"], shape.marks["v"] = np.tile(u.ravel(), 2), np.tile(v.ravel(), 2)
    shape.marks["rim"] = np.tile(rim.ravel(), 2)
    return shape


def thread(path: np.ndarray, radius, around: int = 8) -> Shape:
    """A round wire along a polyline of points."""
    ahead = np.gradient(path, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    side = np.cross(ahead, [0.13, 0.21, 0.97])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(ahead, side)
    turn = np.arange(around) / around * 2 * math.pi
    r = np.broadcast_to(radius, len(path))[:, None, None]
    points = path[:, None] + r * (
        np.cos(turn)[None, :, None] * side[:, None] + np.sin(turn)[None, :, None] * up[:, None]
    )
    last = (len(path) - 1) * around
    return Shape(
        points.reshape(-1, 3), grid(len(path), around, True), (np.arange(around)[::-1], np.arange(around) + last)
    )


# --- Resting ----------------------------------------------------------------------------------------------


class Ground:
    """Heights of everything already on the bench, on a half-millimetre grid."""

    pitch = 0.5
    low = np.array([590.0, -400.0])

    def __init__(self):
        self.heights = np.full((960, 1760), TOP, np.float64)
        bench = bpy.data.collections.get("bench")
        for board in bench.objects if bench else ():
            if board.name.startswith("Bench board"):
                points = np.empty(len(board.data.vertices) * 3, np.float32)
                board.data.vertices.foreach_get("co", points)
                self.lay(points.reshape(-1, 3) * 1000.0)

    def lay(self, points: np.ndarray, stride: int = 8) -> None:
        """Take over the worn surface of a bench board from its mesh, averaged over 4 mm squares."""
        cell = np.floor((points[:, :2] - self.low) / self.pitch / stride).astype(int)
        shape = np.array(self.heights.shape) // stride
        inside = ((cell >= 0) & (cell < shape)).all(1) & (np.abs(points[:, 2] - TOP) < 3)
        index = cell[inside] @ [shape[1], 1]
        count = np.bincount(index, minlength=shape.prod())
        level = np.bincount(index, points[inside, 2], shape.prod()) / np.maximum(count, 1)
        found = np.repeat(np.repeat((count > 0).reshape(shape), stride, 0), stride, 1)
        self.heights[found] = np.repeat(np.repeat(level.reshape(shape), stride, 0), stride, 1)[found]

    def cell(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        index = np.floor((points[:, :2] - self.low) / self.pitch).astype(int)
        return tuple(np.clip(index, 0, np.array(self.heights.shape) - 1).T)

    def add(self, points: np.ndarray) -> None:
        order = np.argsort(points[:, 2], kind="stable")
        i, j = self.cell(points[order])
        x, y = max(i.min() - 1, 0), max(j.min() - 1, 0)
        window = self.heights[x : i.max() + 2, y : j.max() + 2]
        layer = np.zeros((window.shape[0] + 2, window.shape[1] + 2))
        layer[i - x + 1, j - y + 1] = points[order, 2]
        layer[1:-1] = np.maximum(layer[1:-1], np.maximum(layer[:-2], layer[2:]))
        layer[:, 1:-1] = np.maximum(layer[:, 1:-1], np.maximum(layer[:, :-2], layer[:, 2:]))
        np.maximum(window, layer[1:-1, 1:-1], out=window)

    def at(self, points: np.ndarray) -> np.ndarray:
        return self.heights[self.cell(points)]


def lowest_plane(x: np.ndarray, y: np.ndarray, gap: np.ndarray, limit: float) -> np.ndarray:
    """The smallest c with c + a x + b y >= gap everywhere, |a|, |b| <= limit. Returns (c, a, b)."""
    fence = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    rows, bounds = np.column_stack([np.ones_like(x), x, y]), gap
    chosen = [int(np.argmax(gap))] + [
        int(np.argmax(np.where((x * sx >= 0) & (y * sy >= 0), gap, -np.inf))) for sx in (1, -1) for sy in (1, -1)
    ]
    best = np.zeros(3)
    for _ in range(40):
        active = sorted(set(chosen))
        a = np.concatenate([rows[active], fence])
        b = np.concatenate([bounds[active], np.full(4, -limit)])
        triples = np.array([(i, j, k) for i in range(len(a)) for j in range(i) for k in range(j)])
        m = a[triples]
        solid = np.abs(np.linalg.det(m)) > 1e-7
        corner = np.linalg.solve(m[solid], b[triples[solid]][..., None])[..., 0]
        fits = (corner @ a.T >= b - 1e-6).all(1)
        best = corner[fits][np.argmin(corner[fits][:, 0])]
        short = bounds - rows @ best
        worst = int(np.argmax(short))
        if short[worst] < 0.004:
            break
        chosen = [n for n in active if abs(rows[n] @ best - bounds[n]) < 3.0] + [worst]
    return best


def frame(x, z) -> np.ndarray:
    """Rotation whose columns are the world directions of a tool's X, Y and Z."""
    x, z = np.array(x, float), np.array(z, float)
    z /= np.linalg.norm(z)
    x -= z * (x @ z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def settle(
    ground: Ground, parts: list[tuple[Shape, float]], turn: np.ndarray, spot: tuple[float, float], sink: float = 0.05
) -> np.ndarray:
    """Lower a rigid tool until it rests, tilting it about its centre of mass. Returns its 4x4 pose.

    `parts` pair shapes with densities, `spot` is where the tool's origin starts, `sink` the depth in
    millimetres by which soft or rough contacts give way.
    """
    masses = [(shape.volume(), density) for shape, density in parts]
    weight = sum(v * density for (v, _), density in masses)
    middle = sum(c * v * density for (v, c), density in masses) / weight
    points = np.concatenate([shape.points for shape, _ in parts])
    pose = np.eye(4)
    pose[:3, :3], pose[:2, 3] = turn, spot
    for _ in range(14):
        world = points @ pose[:3, :3].T + pose[:3, 3]
        centre = pose[:3, :3] @ middle + pose[:3, 3]
        key = np.floor(world[:, :2]).astype(np.int64) @ [100003, 1]
        order = np.lexsort((world[:, 2], key))
        low = world[order[np.concatenate([[True], np.diff(key[order]) != 0])]]
        x, y = low[:, 0] - centre[0], low[:, 1] - centre[1]
        rise, a, b = lowest_plane(x, y, ground.at(low) - sink - low[:, 2], 0.12)
        tilt = np.array(Matrix.Rotation(math.hypot(a, b), 3, (b, -a, 0))) if math.hypot(a, b) > 1e-9 else np.eye(3)
        pose[:3, 3] = tilt @ (pose[:3, 3] - centre) + centre + [0, 0, rise]
        pose[:3, :3] = tilt @ pose[:3, :3]
        if abs(rise) < 0.01 and math.hypot(a, b) < 1e-4:
            break
    for shape, _ in parts:
        ground.add(shape.points @ pose[:3, :3].T + pose[:3, 3])
    return pose


def put(collection, name: str, shape: Shape, material, pose: np.ndarray) -> bpy.types.Object:
    """Turn a shape into a smooth-shaded object at `pose` (millimetres)."""
    mesh = bpy.data.meshes.new(name)
    corners = np.concatenate([shape.quads.ravel(), *shape.ends]).astype(np.int32)
    sizes = np.concatenate([np.full(len(shape.quads), 4), [len(e) for e in shape.ends]]).astype(np.int32)
    mesh.vertices.add(len(shape.points))
    mesh.vertices.foreach_set("co", (shape.points * 0.001).astype(np.float32).ravel())
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", corners)
    mesh.polygons.add(len(sizes))
    mesh.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(sizes), bool))
    for mark, values in shape.marks.items():
        if mark in ("t", "turn", "u", "v", "rim"):
            continue  # only the makers use these
        if values.ndim == 1:
            mesh.attributes.new(mark, "FLOAT", "POINT").data.foreach_set("value", values.astype(np.float32))
        else:
            mesh.attributes.new(mark, "FLOAT_VECTOR", "POINT").data.foreach_set(
                "vector", values.astype(np.float32).ravel()
            )
    mesh.update(calc_edges=True)
    mesh.materials.append(material)
    item = add(collection, f"Tools {name}", mesh)
    matrix = pose.copy()
    matrix[:3, 3] *= 0.001
    item.matrix_world = Matrix(matrix.tolist())
    return item


def at(x: float, y: float, z: float, turn: np.ndarray | None = None) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = x, y, z
    if turn is not None:
        pose[:3, :3] = turn
    return pose


# --- Shading ----------------------------------------------------------------------------------------------


class Value:
    """A shader socket that takes part in arithmetic."""

    def __init__(self, paint: "Paint", socket):
        self.paint, self.socket = paint, socket

    def __add__(self, other):
        return self.paint.math("ADD", self, other)

    def __sub__(self, other):
        return self.paint.math("SUBTRACT", self, other)

    def __rsub__(self, other):
        return self.paint.math("SUBTRACT", other, self)

    def __mul__(self, other):
        return self.paint.math("MULTIPLY", self, other)

    __radd__, __rmul__ = __add__, __mul__

    def step(self, low: float, high: float):
        return self.paint.node("ShaderNodeMapRange", {"interpolation_type": "SMOOTHSTEP"}, [self, low, high, 0.0, 1.0])

    def fract(self):
        return self.paint.math("FRACT", self)

    def floor(self):
        return self.paint.math("FLOOR", self)

    def abs(self):
        return self.paint.math("ABSOLUTE", self)

    def max(self, other):
        return self.paint.math("MAXIMUM", self, other)

    def min(self, other):
        return self.paint.math("MINIMUM", self, other)

    def clamp(self):
        return self.max(0.0).min(1.0)


class Paint:
    """Builds one Principled material. Coordinates are the object's own, in millimetres."""

    def __init__(self, name: str):
        self.material, self.shader = principled(name)
        self.tree = self.material.node_tree
        self.place = self.node(
            "ShaderNodeVectorMath",
            {"operation": "SCALE"},
            {0: self.node("ShaderNodeTexCoord", output="Object"), 3: 1000.0},
        )

    def node(self, kind: str, settings: dict | None = None, inputs=(), output=0) -> Value:
        made = self.tree.nodes.new(kind)
        for key, value in (settings or {}).items():
            setattr(made, key, value)
        for key, value in inputs.items() if isinstance(inputs, dict) else enumerate(inputs):
            self.feed(made.inputs[key], value)
        return Value(self, made.outputs[output])

    def feed(self, socket, value) -> None:
        if isinstance(value, Value):
            self.tree.links.new(value.socket, socket)
        else:
            socket.default_value = (*value, 1.0) if socket.type == "RGBA" and len(value) == 3 else value

    def math(self, operation: str, *values) -> Value:
        return self.node("ShaderNodeMath", {"operation": operation}, values)

    def mark(self, name: str, output="Fac") -> Value:
        return self.node("ShaderNodeAttribute", {"attribute_name": name}, output=output)

    def stretch(self, x: float, y: float, z: float, shift: float = 0.0, turn: float = 0.0, place=None) -> Value:
        """Coordinates scaled per axis; small factors draw a pattern out along that axis."""
        return self.node(
            "ShaderNodeMapping", {}, [place or self.place, (shift, shift * 0.7, -shift), (0.0, 0.0, turn), (x, y, z)]
        )

    def noise(self, size: float = 1.0, detail: float = 2.0, place=None, roughness: float = 0.5) -> Value:
        """Fractal noise around 0.5 with features of about `size` millimetres."""
        return self.node(
            "ShaderNodeTexNoise",
            {},
            {"Vector": place or self.place, "Scale": 1 / size, "Detail": detail, "Roughness": roughness},
        )

    def crackle(self, size: float, place=None, feature: str = "DISTANCE_TO_EDGE") -> Value:
        return self.node(
            "ShaderNodeTexVoronoi", {"feature": feature}, {"Vector": place or self.place, "Scale": 1 / size}
        )

    def mix(self, factor, one, two) -> Value:
        return self.node("ShaderNodeMix", {"data_type": "RGBA"}, {0: factor, 6: one, 7: two}, output=2)

    def blend(self, factor, one, two) -> Value:
        return self.node("ShaderNodeMix", {"data_type": "FLOAT"}, {0: factor, 2: one, 3: two})

    def split(self, vector: Value) -> list[Value]:
        made = self.tree.nodes.new("ShaderNodeSeparateXYZ")
        self.feed(made.inputs[0], vector)
        return [Value(self, made.outputs[i]) for i in range(3)]

    def picture(self, path, place: Value, data: bool = False) -> Value:
        return self.node("ShaderNodeTexImage", {"image": image(path, data)}, [place], output="Color")

    def done(self, height: Value | None = None, **inputs) -> bpy.types.Material:
        """Connect the shader. `height` is relief in millimetres."""
        for key, value in inputs.items():
            self.feed(self.shader.inputs[key.replace("_", " ")], value)
        if height is not None:
            relief = self.node("ShaderNodeBump", {}, {"Height": height, "Distance": 0.001, "Strength": 1.0})
            self.feed(self.shader.inputs["Normal"], relief)
        return self.material


def iron(
    name: str, seed: float, brown: float = 0.5, rust: float = 0.5, lines: tuple = (1.0, 1.0, 1.0)
) -> bpy.types.Material:
    """Forged iron: black scale and brown patina, rust blooms, bare metal where `bright` or an edge says so.

    `lines` scales the axes of the polishing scratches; the smallest factor is their direction.
    """
    p = Paint(name)
    bright, edge = p.mark("bright"), p.mark("edge")
    broad = p.noise(19, 4, p.stretch(1, 1, 1, seed))
    middle = p.noise(3.1, 5, p.stretch(1, 1, 1, seed + 3), 0.6)
    fine = p.noise(0.45, 3)
    hollow = (edge * -1.0).step(0.05, 0.9)
    patina = (broad * 1.1 + middle * 0.7 + hollow * 0.3).step(1.12 - brown * 0.5, 1.42 - brown * 0.5)
    oxide = p.mix(patina, (0.021, 0.019, 0.018), (0.078, 0.044, 0.026))
    oxide = p.mix(fine.step(0.42, 0.72) * middle.step(0.35, 0.65) * 0.6, oxide, (0.090, 0.068, 0.052))
    bloom = (p.noise(9, 6, p.stretch(1, 1, 1, seed + 11), 0.68) + hollow * 0.10).step(
        0.665 - rust * 0.13, 0.76 - rust * 0.13
    ) * (1 - bright)
    oxide = p.mix(bloom * 0.9, oxide, p.mix(middle.step(0.3, 0.7), (0.085, 0.030, 0.013), (0.260, 0.105, 0.038)))
    rubbed = (edge * 0.75 + broad * 0.7 + middle * 0.6 + fine * 0.2).step(1.02, 1.55) * 0.8
    worked = (bright * 1.2 + (middle - 0.5) * 0.9 * (1 - bright) + (fine - 0.5) * 0.2).step(0.28, 0.92)
    metal = worked.max(rubbed) * (1 - bloom * 0.9)
    x, y, z = lines
    scratch = (
        p.noise(0.22, 2, p.stretch(x, y, z, seed, 0.12)).step(0.52, 0.72)
        + p.noise(0.35, 2, p.stretch(x, y, z, seed + 5, -0.25)).step(0.58, 0.72) * 0.7
    )
    smudge = p.noise(7, 3, p.stretch(1, 1, 1, seed + 23))
    steel = p.mix((smudge + middle * 0.3).step(0.55, 0.95), (0.54, 0.51, 0.47), (0.38, 0.33, 0.28))
    steel = p.mix(worked, (0.315, 0.280, 0.245), steel)
    shine = p.blend(smudge.step(0.35, 0.7), 0.17, 0.33) + scratch * 0.10 + (1 - worked) * 0.20
    dull = p.blend(bloom, 0.36 + fine * 0.22 + broad.step(0.35, 0.7) * 0.20, 0.90)
    pits = 1 - p.crackle(1.0, p.stretch(1, 1, 0.8, seed), "F1").step(0.05, 0.34)
    pits = pits * (broad + (fine - 0.5) * 0.4).step(0.48, 0.70)
    height = (middle * 0.24 + fine * 0.07 - pits * 0.07 + bloom * fine * 0.16) * (
        1 - worked * 0.93
    ) - scratch * metal * 0.006
    return p.done(
        height, Base_Color=p.mix(metal, oxide, steel), Metallic=metal, Roughness=p.blend(metal, dull, shine), IOR=1.65
    )


def wood(
    name: str, axis: str, pith: tuple[float, float], ring: float, tone: float = 1.0, seed: float = 0.0
) -> bpy.types.Material:
    """Ash as a solid: growth rings about a pith line parallel to `axis`, with rows of open pores.

    Marks: `grime` for hand dirt and `split` for the dark inside of a crack.
    """
    p = Paint(name)
    x, y, z = p.split(p.place)
    u, v = (y, z) if axis == "X" else (x, y)

    def drawn(across: float, length: float, shift: float) -> Value:
        s, l = 1 / across, 1 / length
        return p.noise(1.0, 2, p.stretch(*((l, s, s) if axis == "X" else (s, s, l)), shift + seed))

    warp = drawn(30, 160, 1) * 9 + drawn(4, 50, 2) * 0.5
    distance = p.math("SQRT", (u - pith[0]) * (u - pith[0]) + (v - pith[1]) * (v - pith[1])) + warp
    phase = distance * (1 / ring) + drawn(40, 400, 3) * 2
    phase = phase.fract()
    early = phase.step(0.0, 0.08) * (1 - phase.step(0.16, 0.55))
    pore = drawn(0.24, 5, 4).step(0.56, 0.66) * (early * 0.9 + 0.12)
    fibre = drawn(0.12, 9, 5)
    broad, fleck = p.noise(24, 3, p.stretch(1, 1, 1, seed)), p.noise(1.1, 4, p.stretch(1, 1, 1, seed + 9))
    colour = p.mix(early, (0.36 * tone, 0.225 * tone, 0.115 * tone), (0.235 * tone, 0.128 * tone, 0.058 * tone))
    colour = p.mix((fibre - 0.3) * 0.5, colour, (0.17 * tone, 0.094 * tone, 0.045 * tone))
    colour = p.mix(broad.step(0.35, 0.75) * 0.45, colour, (0.19 * tone, 0.105 * tone, 0.052 * tone))
    grime = (p.mark("grime") + (broad - 0.5) * 0.7 + (fleck - 0.5) * 0.5).step(0.15, 0.95)
    colour = p.mix(grime * 0.88, colour, (0.050, 0.032, 0.021))
    colour = p.mix((pore * 0.8).max(p.mark("split")), colour, (0.028, 0.017, 0.011))
    polish = p.blend(grime, 0.50, 0.33) + (fleck - 0.5) * 0.22 + pore * 0.3
    height = early * -0.05 - pore * 0.09 + fibre * 0.035 + fleck * 0.03
    return p.done(height, Base_Color=colour, Roughness=polish, IOR=1.48)


def metal(name: str, colour: tuple, tarnish: tuple, amount: float, rough: float, seed: float) -> bpy.types.Material:
    """Gold and silver scraps: soft scratches, finger grease, and tarnish in patches."""
    p = Paint(name)
    broad, fine = p.noise(5, 4, p.stretch(1, 1, 1, seed)), p.noise(0.5, 3)
    scratch = p.noise(0.16, 2, p.stretch(0.05, 1, 1, seed, 0.6)).step(0.5, 0.72)
    patch = (broad + fine * 0.2).step(0.66 - amount * 0.3, 0.86 - amount * 0.2)
    height = broad * 0.08 + fine * 0.02 - scratch * 0.008
    return p.done(
        height,
        Base_Color=p.mix(patch, colour, tarnish),
        Metallic=1.0,
        Roughness=rough + scratch * 0.12 + patch * 0.18 + fine * 0.05,
    )


# --- The tools --------------------------------------------------------------------------------------------


def trunk(collection, ground: Ground, spot: tuple[float, float], bark_map: np.ndarray):
    """A length of oak trunk with its bark, battered on top."""
    radius, height, around = 74.0, TRUNK, 780
    rings = np.concatenate([np.linspace(0.3, radius - 9, 100), np.linspace(radius - 8.4, radius, 16)])
    down = np.linspace(0, height, 175)[1:]
    turn = np.arange(around) / around * 2 * math.pi + math.pi / 2
    r = np.concatenate([rings, np.full(len(down), radius)])
    z = np.concatenate([np.full(len(rings), height), height - down])
    rows = len(r)
    r, z, a = np.repeat(r, around), np.repeat(z, around), np.tile(turn, rows)
    side = np.repeat(np.arange(rows) >= len(rings), around)
    circle = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1)
    lobes = 1 + 0.045 * noise(circle * 100, 90, 5, 2) + 0.03 * np.cos(a - 0.6) * (1 - z / height)
    flat = circle * (r * lobes)[:, None]

    tall, wide = bark_map.shape
    place = np.stack([(a - math.pi / 2) * radius / BARK_SIZE + 0.02, 0.62 + z / BARK_SIZE, np.zeros_like(a)], 1)
    column, row = place[:, 0] * wide - 0.5, place[:, 1] * tall - 0.5
    i, j = np.floor(column).astype(int), np.floor(row).astype(int)
    f, g = column - i, row - j
    tap = lambda di, dj: bark_map[(j + dj) % tall, (i + di) % wide]
    bark = (tap(0, 0) * (1 - f) + tap(1, 0) * f) * (1 - g) + (tap(0, 1) * (1 - f) + tap(1, 1) * f) * g

    rim = np.concatenate([flat[:, :2], np.zeros((len(a), 1))], 1)
    strips = np.stack([a * radius, z * 0.36, a * 0], 1)
    bare = (
        noise(strips, 27, 8, 2)
        + 0.30 * noise(strips * [1, 3, 1], 6, 19, 3)
        + 0.30 * step(z, height - 24, height)
        - 0.5 * (bark - 0.5)
    )
    under = step(bare, 0.50, 0.545)
    bare = step(bare, 0.40, 0.47)
    points = flat + [0, 0, 1] * z[:, None]
    relief = (bark - 0.5) * 15 * (1 - bare) - bare * (1.6 + 2.2 * under - 0.5 * noise(points * [1, 1, 0.12], 5, 3, 2))
    # Axe-trimmed rim, then checks that run from the heart to the bark and down the side.
    chop, _ = cells(rim, 26, 14)
    chamfer = np.clip(1 - (height - z) / (7 + 4 * noise(rim, 30, 12)), 0, 1) * (2.5 + chop * 0.12)
    out = np.where(side, relief - chamfer, relief * step(r, radius - 11, radius) - 2.5 * step(r, radius - 5, radius))
    crack = np.zeros(len(a))
    for angle, reach, width, depth in (
        (3.95, 74, 3.2, 26),
        (5.35, 60, 1.5, 12),
        (1.2, 70, 1.6, 12),
        (2.75, 44, 1.0, 8),
        (4.75, 38, 0.9, 7),
        (0.2, 55, 1.2, 9),
    ):
        off = (
            (a - angle + math.pi) % (2 * math.pi)
            - math.pi
            + 0.05 * noise(np.stack([r, z * 0.6, a * 0], 1), 24, int(angle * 10), 3)
        )
        size = (
            width
            / 2
            * np.clip(r / 30, 0.25, 1)
            * np.where(
                side, step(z, height - depth * 3.4, height - 8), step(reach - r, -1, 14) if reach < radius else 1.0
            )
        )
        crack = np.maximum(
            crack,
            np.exp(-((np.abs(off) * r / np.maximum(size, 0.02)) ** 3)) * np.minimum(depth, size * 9) * (size > 0.05),
        )
    points[:, :2] += circle[:, :2] * (out - np.where(side, crack, 0))[:, None]
    blows = np.random.default_rng(77)
    dent = np.zeros(len(a))
    on_top = np.flatnonzero(~side)
    for _ in range(60):
        where = blows.normal(0, 38, 2) + [-8, -14]
        size, depth, bend = blows.uniform(3.5, 9), blows.uniform(0.25, 1.3), blows.uniform(0, math.pi)
        d = rim[on_top, :2] - where
        d = np.stack(
            [d @ [math.cos(bend), math.sin(bend)], d @ [-math.sin(bend), math.cos(bend)] * blows.uniform(0.9, 2.2)], 1
        )
        q = np.hypot(d[:, 0], d[:, 1] + d[:, 0] * 0.25) / size
        dent[on_top] = np.maximum(dent[on_top], depth * (1 - step(q, 0.55, 1.05)))
    plane, _ = cells(rim * [1, 0.45, 1], 17, 31)
    points[:, 2] += np.where(
        side, 0, -dent - crack + 0.025 * plane - 0.8 + 1.4 * noise(rim, 70, 21, 2) - 2.2 * step(r, radius - 9, radius)
    )
    shape = Shape(points, grid(rows, around, True), (np.arange(around),))
    shape.ring = rows, around
    shape.marks["bark"] = np.where(side, 1 - bare, step(r, radius - 7.5, radius - 6))
    shape.marks["under"] = under * side
    shape.marks["place"] = place
    shape.marks["split"] = step(crack, 0.4, 2.5)
    shape.marks["dent"] = np.where(side, 0, step(dent, 0.1, 0.9))
    shape.marks["edge"] = np.clip(shape.swell(25) / 0.6, -1, 1)

    yield
    p = Paint("Tools oak trunk")
    x, y, up = p.split(p.place)
    x, y = x + (p.noise(40, 2) - 0.5) * 16 + 9, y + (p.noise(34, 2, p.stretch(1, 1, 1, 40)) - 0.5) * 14 - 5
    angle, distance = p.math("ARCTAN2", y, x), p.math("SQRT", x * x + y * y)
    phase = (
        distance * 0.42
        + p.noise(60, 1) * 2
        + p.node("ShaderNodeTexNoise", {"noise_dimensions": "1D"}, {"W": distance, "Scale": 0.16}) * 3
    ).fract()
    early = phase.step(0, 0.1) * (1 - phase.step(0.2, 0.6))
    polar = p.node("ShaderNodeCombineXYZ", {}, [angle * 34, distance * 0.045, up * 0.02])
    ray = p.noise(1.0, 1, polar).step(0.60, 0.70) * distance.step(4, 20)
    pore = p.crackle(0.55, p.stretch(1, 1, 0.08), "F1")
    pore = (1 - pore.step(0.12, 0.30)) * early
    broad, middle, fine = p.noise(30, 4), p.noise(4, 4), p.noise(0.6, 3)
    heart = distance.step(52, 60)
    end = p.mix(early, (0.265, 0.168, 0.094), (0.125, 0.070, 0.037))
    end = p.mix(heart * 0.6, end, (0.27, 0.185, 0.110))
    end = p.mix(ray * 0.55, end, (0.31, 0.205, 0.115))
    dirt = (broad * 0.9 + middle * 0.5 - p.mark("dent") * 0.12 - p.mark("edge") * 0.2).step(0.45, 0.95)
    end = p.mix(dirt * 0.70, end, (0.052, 0.036, 0.025))
    end = p.mix(pore * 0.8, end, (0.02, 0.013, 0.009))
    rough_map = maps(BARK)
    skin = p.picture(rough_map["Diffuse"], p.mark("place", "Vector"))
    skin = p.node("ShaderNodeHueSaturation", {}, [0.485, 1.25, 0.74, 1.0, skin])
    skin = p.mix((broad + middle * 0.5).step(0.5, 1.0) * 0.55, skin, (0.090, 0.058, 0.038))
    skin = p.mix((p.mark("edge") * -1.0).step(0.25, 1.0) * 0.6, skin, (0.028, 0.020, 0.015))
    is_side = p.mark("side")
    string = p.noise(1.0, 4, p.stretch(1.1, 1.1, 0.06))
    bast = p.mix(string, (0.105, 0.058, 0.034), (0.225, 0.128, 0.070))
    naked = p.mix(p.mark("under"), bast, p.mix(string, (0.120, 0.072, 0.040), (0.255, 0.165, 0.095)))
    naked = p.mix((broad + middle * 0.4).step(0.45, 0.85) * 0.75, naked, (0.052, 0.034, 0.023))
    colour = p.mix(p.mark("bark"), p.mix(is_side, end, naked), skin)
    colour = p.mix(p.mark("split"), colour, (0.014, 0.009, 0.006))
    grain = early * -0.08 - pore * 0.2 + ray * 0.03 + middle * 0.12 + fine * 0.08 + string * is_side * 0.5
    knobbly = p.picture(rough_map["Displacement"], p.mark("place", "Vector"), True) * 5.0 + fine * 0.15
    shape.marks["side"] = side.astype(float)
    material = p.done(
        p.blend(p.mark("bark"), grain, knobbly), Base_Color=colour, Roughness=0.72 + fine * 0.2 - dirt * 0.12, IOR=1.45
    )
    shape.points = shape.points * [1, 1, 1]
    shape.points[:, 2] -= 0.2
    pose = at(*spot, TOP)
    put(collection, "Trunk", shape, material, pose)
    world = shape.points + pose[:3, 3]
    ground.add(world)


def anvil(collection, ground: Ground, spot: tuple[float, float], base: float) -> Iterator[None]:
    """A small bickern: square table, round horn, and a waisted body whose tang sits in the trunk."""

    def box(p, low, high, edge):
        q = (
            np.stack([np.maximum(l - p[:, i], p[:, i] - h) for i, (l, h) in enumerate(zip(low, high, strict=True))], 1)
            + edge
        )
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - edge

    def fuse(a, b, k):
        h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
        return b + (a - b) * h - k * h * (1 - h)

    def field(p):
        waist = curve(
            p[:, 2],
            [(-14, 15, 15), (0, 22, 20.5), (7, 21, 20), (13, 16.5, 16), (34, 13, 13), (52, 15.5, 14.5), (66, 21, 18)],
        )
        lean = p - [0, 0, 0] - np.outer(p[:, 2] * 0.02, [1, 0, 0])
        body = box(
            lean,
            (-waist[:, 0], -waist[:, 1], np.full(len(p), -14.0)),
            (waist[:, 0], waist[:, 1], np.full(len(p), 74.0)),
            3.2,
        )
        # The four corners of the waist are drawn to broad chamfers.
        corner = (np.abs(lean[:, 0]) + np.abs(lean[:, 1])) * 0.7071 - (
            waist.sum(1) * 0.7071 - 1 - 4.5 * step(p[:, 2], 9, 22) * (1 - step(p[:, 2], 50, 66))
        )
        body = np.maximum(body, corner)
        flare = curve(p[:, 0], [(-28, 20, 19), (0, 21, 19), (34, 22.5, 12)])
        table = box(
            p,
            (np.full(len(p), -27.0), -flare[:, 0], 94.5 - flare[:, 1] - 4),
            (np.full(len(p), 35.0), flare[:, 0], np.full(len(p), 94.5)),
            1.5,
        )
        horn = curve(
            -p[:, 0],
            [
                (0, 17, 75),
                (27, 15.5, 77.5),
                (45, 12.5, 80.5),
                (70, 8.0, 85),
                (86, 4.3, 88.2),
                (91, 3.0, 89.2),
                (94, 1.4, 89.8),
                (97, -2.0, 90),
            ],
        )
        cone = np.hypot(p[:, 1], p[:, 2] - horn[:, 1]) - horn[:, 0]
        cone = np.maximum(cone, p[:, 0] - 10)
        return fuse(fuse(table, cone, 3.0), body, 9.0)

    shape = nets(field, (-99, -27, -16), (39, 27, 99), 0.6)
    p, n = shape.points, shape.normals()
    face = step(p[:, 2], 92, 93.6) * step(n[:, 2], 0.5, 0.9)
    horn = step(-p[:, 0], 27, 34)
    worked = np.maximum(face, horn * step(n[:, 2] + 0.35 * noise(p, 14, 4, 2), -0.1, 0.55))
    forged = facets(p, 11, 26, 6) * 0.95 + 0.55 * noise(p, 19, 9, 2) + 0.09 * noise(p, 2.4, 10, 3)
    used = 0.35 * noise(p, 34, 15) + facets(p, 8, 120, 16)
    chips = -1.1 * step(noise(p, 7, 18, 2), 0.42, 0.75) * step(shape.swell(14), 0.12, 0.45)
    # A cold shut left where the horn was welded to the table.
    seam = np.abs(p[:, 0] + 30.5 + 1.2 * noise(p, 9, 22, 2))
    weld = -0.55 * np.exp(-((seam / 0.55) ** 2)) * step(noise(p, 13, 23), -0.35, 0.1) * (1 - face)
    shape.push(forged * (1 - worked) + used * worked + chips + weld)
    dents = np.random.default_rng(5)
    for _ in range(26):
        x, y = dents.uniform(-26, 34), dents.uniform(-20, 20)
        q = np.hypot(shape.points[:, 0] - x, (shape.points[:, 1] - y) * dents.uniform(0.6, 1.6)) / dents.uniform(
            0.8, 3.2
        )
        shape.points[:, 2] -= face * dents.uniform(0.05, 0.28) * np.exp(-q * q)
    shape.marks["edge"] = np.clip(shape.swell(12) / 0.35, -1, 1)
    shape.marks["bright"] = np.clip(
        worked * 1.05 - 0.45 * step(noise(p, 17, 30, 3), 0.15, 0.6) * (1 - 0.6 * face), 0, 1
    )
    yield
    pose = at(*spot, base - 1.6, frame((0.905, 0.425, 0.0), (0.012, -0.01, 1)))
    put(collection, "Anvil", shape, iron("Tools anvil iron", 4.0, 0.6, 0.6, (0.12, 1.0, 1.0)), pose)
    ground.add(shape.points @ pose[:3, :3].T + pose[:3, 3])


def handle(
    keys: list[tuple], seed: int, grip: tuple[float, float], split: float | None = None, bow: float = 1.5
) -> Shape:
    """A whittled stick along X. `keys` give (position, half width, half depth); `grip` spans the hand's dirt."""
    rng = np.random.default_rng(seed)
    sides = np.arange(11) * 360 / 11 + rng.uniform(-9, 9, 11)
    flats, wave = rng.normal(0, 0.022, 11), rng.uniform(0, 6, 11)
    lean = np.radians(sides)
    length = keys[-1][0]

    def reach(t):
        half = curve(t, keys)
        base = 1 / np.hypot(np.cos(lean)[None] / half[:, :1], np.sin(lean)[None] / half[:, 1:])
        return base * (1 + flats + 0.022 * np.sin(t[:, None] * 0.045 + wave))

    bend = lambda t: np.stack([t, bow * np.sin(t / length * math.pi), 0.6 * bow * np.sin(t / length * 4 + seed)], 1)
    shape = bar(length, sides, reach, (0.62, 0.45), ((0.3, 0.7), (1.8, 3.4)), 13, bend)
    p, t, turn = shape.points, shape.marks["t"], shape.marks["turn"]
    shape.push(
        0.12 * noise(p * [0.15, 1, 1], 3, seed, 2)
        + 0.18 * noise(p, 18, seed + 1)
        - 0.5 * step(noise(p * [0.5, 1, 1], 11, seed + 2), 0.55, 0.8)
    )
    crack = np.zeros(len(t))
    if split is not None:
        path = np.stack([t, t * 0, t * 0], 1)
        off = (turn - split - 0.30 * noise(path, 34, seed + 3, 3) + math.pi) % (2 * math.pi) - math.pi
        gape = 0.42 * step(t, length * 0.52, length) * (0.7 + 0.5 * noise(path, 13, seed + 4))
        crack = np.exp(-((off * 9 / np.maximum(gape, 0.02)) ** 2)) * step(t, length * 0.55, length * 0.72)
        shape.push(-1.2 * crack)
    shape.marks["split"] = crack
    held = step(t, grip[0] - 25, grip[0] + 20) * (1 - step(t, grip[1] - 10, grip[1] + 20))
    neck = 1 - step(t, 14, 42)
    shape.marks["grime"] = np.clip(0.16 + 0.60 * held + 0.65 * neck + 0.25 * step(-shape.swell(10), 0.05, 0.3), 0, 1)
    return shape


def whipping(haft: Shape, start: float, stop: float, gauge: float) -> Shape:
    """Waxed cord wound tightly round a haft between two positions, following its surface."""
    if haft.ring is None:
        raise ValueError("a whipping needs a round haft")
    rows, columns = haft.ring
    surface = haft.points + haft.normals() * gauge * 0.8
    surface = np.concatenate([surface.reshape(rows, columns, 3), surface.reshape(rows, columns, 3)[:, :1]], 1)
    along = haft.marks["t"].reshape(rows, columns)[:, 0]
    around = np.append(haft.marks["turn"].reshape(rows, columns)[0], 2 * math.pi)
    turns = (stop - start) / (gauge * 2.3)
    s = np.linspace(0, 1, int(turns * 52))
    wander = 0.35 * gauge * noise(np.stack([s * turns * 6, s * 0, s * 0], 1), 7, 33, 2)
    row = np.interp(start + s * (stop - start) + wander, along, np.arange(rows))
    column = np.interp(s * turns * 2 * math.pi % (2 * math.pi), around, np.arange(columns + 1))
    i, j = np.minimum(row.astype(int), rows - 2), np.minimum(column.astype(int), columns - 1)
    f, g = (row - i)[:, None], (column - j)[:, None]
    near = surface[i, j] * (1 - g) + surface[i, j + 1] * g
    path = near * (1 - f) + (surface[i + 1, j] * (1 - g) + surface[i + 1, j + 1] * g) * f
    return thread(path, gauge * (1 + 0.08 * noise(path, 2.5, 34)), 8)


def turned(shape: Shape, columns) -> Shape:
    """Rotate a shape so that its X, Y, Z axes become the given directions."""
    shape.points = shape.points @ np.array(columns, float)
    return shape


HAFT = ((0, 0, -1), (0, 1, 0), (1, 0, 0))  # X of a stick becomes -Z of a hammer


def hammer(
    collection,
    ground: Ground,
    name: str,
    head: Shape,
    haft: Shape,
    wedge_width: float,
    crown: float,
    turn,
    spot,
    looks: tuple,
    cord: Shape | None = None,
) -> None:
    """Assemble head (along X, eye through Z), haft (down -Z) and iron wedge, let them rest, and add them."""
    turned(haft, HAFT)
    haft.points[:, 2] += crown
    wedge = bar(
        12,
        (0, 90, 180, 270),
        lambda t: curve(t, [(0, wedge_width, 0.9), (12, wedge_width, 0.4)])[:, [0, 1, 0, 1]],
        0.4,
        ((0.3, 0.35), (0.1, 0.1)),
        10,
    )
    wedge.push(0.12 * noise(wedge.points, 3, 3, 2))
    turned(wedge, HAFT)
    wedge.points[:, 2] += crown + 0.7
    wedge.points = wedge.points @ np.array([[0.97, 0.24, 0], [-0.24, 0.97, 0], [0, 0, 1]]) + [0.5, 0.4, 0]
    wedge.marks["bright"], wedge.marks["edge"] = np.full(len(wedge.points), 0.25), np.clip(wedge.swell(6) / 0.2, -1, 1)
    pose = settle(ground, [(head, 7.8), (haft, 0.7)], turn, spot)
    put(collection, f"{name} head", head, looks[0], pose)
    put(collection, f"{name} haft", haft, looks[1], pose)
    if cord:
        cord.points = turned(cord, HAFT).points + [0, 0, crown]
        put(collection, f"{name} whipping", cord, linen(), pose)
    put(collection, f"{name} wedge", wedge, looks[0], pose)


def eye(shape: Shape, half: tuple[float, float], crush: float) -> None:
    """Sink the metal around the haft, so a dark gap shows where wood enters iron."""
    p = shape.points
    ring = np.hypot(p[:, 0] / half[0], p[:, 1] / half[1])
    shape.points = p - np.stack(
        [p[:, 0] * 0, p[:, 1] * 0, np.sign(p[:, 2]) * crush * (1 - step(ring, 0.98, 1.22)) * (np.abs(p[:, 2]) > 4)], 1
    )


def raising_hammer(collection, ground: Ground) -> Iterator[None]:
    sides = (0, 40, 90, 140, 180, 220, 270, 320)

    def reach(t):
        # Half width across the haft, half depth along it, and how far the arrises are drawn off.
        k = curve(
            t,
            [
                (0, 17.5, 6.2, 0.4),
                (8, 16.6, 7.0, 0.8),
                (30, 13.0, 9.6, 2.6),
                (46, 13.2, 12.0, 3.2),
                (60, 14.4, 12.6, 3.4),
                (74, 13.2, 11.8, 3.2),
                (92, 12.6, 10.4, 2.6),
                (112, 15.0, 9.6, 1.0),
                (120, 15.4, 9.4, 0.5),
            ],
        )
        slant = k[:, 0] * math.cos(math.radians(40)) + k[:, 1] * math.sin(math.radians(40)) - 0.8 - k[:, 2]
        return np.stack([k[:, 0], slant, k[:, 1], slant, k[:, 0], slant, k[:, 1], slant], 1)

    drop = lambda t: np.stack([t - 60, t * 0, -5.5 * ((t - 60) / 60) ** 2 + 0.6 * np.sin(t * 0.05)], 1)
    head = bar(120, sides, reach, 0.42, ((1.4, 1.8), (1.1, 1.5)), 22, drop)
    p, t = head.points, head.marks["t"]
    end = np.maximum(1 - step(t, 2.0, 7.0), step(t, 113.5, 118))
    head.push(
        (facets(p, 7.5, 30, 41) * 0.75 + 0.04 * noise(p, 1.4, 42, 2) + 0.3 * noise(p, 15, 43)) * (1 - end)
        + (facets(p, 5, 150, 44) + 0.12 * noise(p, 12, 45)) * end
    )
    eye(head, (12.0, 8.2), 1.1)
    head.marks["edge"] = np.clip(head.swell(12) / 0.28, -1, 1)
    head.marks["bright"] = np.clip(
        np.maximum(1 - step(t, 3, 12 + 5 * noise(p, 9, 46, 2)), step(t, 108 + 5 * noise(p, 9, 47, 2), 116)), 0, 1
    )
    haft = handle(
        [
            (0, 11, 7.2),
            (28, 11, 7.2),
            (40, 11.8, 8.6),
            (100, 8.6, 7.8),
            (175, 11.6, 10.2),
            (232, 14.2, 12.2),
            (262, 13.2, 11.4),
            (278, 14.4, 12.4),
        ],
        7,
        (140, 266),
        1.9,
    )
    cord = whipping(haft, 52, 86, 0.85)
    lean = np.array([0.112, 0.215, 0.115])
    yield
    looks = iron("Tools raising hammer", 9.0, 0.35, 0.3, (1.0, 0.10, 1.0)), wood(
        "Tools ash haft", "Z", (55, 70), 2.5, 0.80, 2.0
    )
    hammer(
        collection,
        ground,
        "Raising hammer",
        head,
        haft,
        9.5,
        14.6,
        frame((-0.887, 0.462, 0.0), -lean),
        (697, 28),
        looks,
        cord,
    )


def chasing_hammer(collection, ground: Ground) -> Iterator[None]:
    sides = np.arange(8) * 45.0

    def reach(t):
        k = curve(
            t,
            [
                (0, 13.6, 13.6),
                (4.5, 13.2, 13.2),
                (7.5, 9.0, 9.0),
                (13, 6.2, 6.4),
                (20, 6.8, 7.4),
                (30, 8.8, 9.0),
                (40, 7.0, 7.4),
                (52, 6.6, 4.4),
                (64, 8.4, 2.0),
            ],
        )
        slant = (
            np.hypot(k[:, 0], k[:, 1])
            * 0.7071
            * curve(t, [(0, 1.0), (10, 1.02), (18, 1.12), (42, 1.12), (50, 1.25), (64, 1.38)])[:, 0]
        )
        return np.stack([k[:, 0], slant, k[:, 1], slant] * 2, 1)

    head = bar(64, sides, reach, 0.34, ((0.9, 0.9), (0.5, 1.0)), 16)
    head.points[:, 0] -= 30
    p, t = head.points, head.marks["t"]
    # The struck rim of the face has spread and split a little.
    rim = np.exp(-(((t - 2.4) / 1.6) ** 2)) * step(np.hypot(p[:, 1], p[:, 2]), 11, 13)
    turn = head.marks["turn"]
    end = np.maximum(1 - step(t, 1.4, 3.0), step(t, 60, 62.5))
    head.push(
        facets(p, 4.2, 22, 51) * (1 - end)
        + 0.03 * noise(p, 1.2, 52, 2) * (1 - end)
        + 0.10 * noise(p, 14, 53)
        + rim * (0.5 * noise(np.stack([np.cos(turn), np.sin(turn), turn * 0], 1) * 13, 5, 54, 3))
    )
    eye(head, (8.2, 5.8), 0.8)
    head.marks["edge"] = np.clip(head.swell(10) / 0.22, -1, 1)
    head.marks["bright"] = np.clip(
        np.maximum(1 - step(t, 2.5, 7 + 2 * noise(p, 6, 55)), step(t, 55 + 3 * noise(p, 6, 56), 60)), 0, 1
    )
    haft = handle(
        [
            (0, 7.4, 4.9),
            (20, 7.4, 4.9),
            (30, 7.2, 5.6),
            (70, 5.2, 5.0),
            (105, 7.0, 6.6),
            (146, 9.6, 8.4),
            (174, 8.6, 7.6),
        ],
        17,
        (92, 168),
        4.4,
        2.2,
    )
    yield
    looks = iron("Tools chasing hammer", 19.0, 0.4, 0.25, (1.0, 0.3, 0.3)), wood(
        "Tools ash haft pale", "Z", (-80, 38), 1.9, 0.78, 5.0
    )
    hammer(
        collection,
        ground,
        "Chasing hammer",
        head,
        haft,
        6.0,
        10.6,
        frame((0.99, 0.13, 0.0), (0.13, -0.99, 0.0)),
        (648, -154),
        looks,
    )


def files(collection, ground: Ground) -> Iterator[None]:
    """Hand-cut files. Every tooth was struck with a chisel, so spacing and depth wander."""

    def blade(length, wide, thick, tooth, lay, seed):
        rng = np.random.default_rng(seed)
        keys = [
            (0, 3.0, 2.2),
            (10, 3.6, 2.4),
            (16, wide * 0.9, thick),
            (length * 0.6, wide, thick),
            (length, wide * 0.55, thick * 0.6),
        ]
        shape = bar(
            length,
            (0, 90, 180, 270),
            lambda t: curve(t, keys)[:, [0, 1, 0, 1]],
            (0.13, 0.42),
            ((0.1, 0.4), (0.4, 0.6)),
            18,
            lambda t: np.stack([t, 0.4 * np.sin(t * 0.03), 0.7 * np.sin(t * 0.022 + seed)], 1),
        )
        p, t = shape.points, shape.marks["t"]
        n = shape.normals()
        broad = np.abs(n[:, 2]) > 0.6
        line = (t + np.where(broad, p[:, 1] * lay, p[:, 2] * 0.2) + 0.25 * noise(p, 9, seed, 2)) / tooth
        index = np.floor(line).astype(int) % 997
        depth = rng.uniform(0.7, 1.2, 997)[index] * tooth * 0.36
        phase = line - np.floor(line)
        rise = np.where(phase < 0.78, phase / 0.78, (1 - phase) / 0.22)
        cut = step(t, 19, 21.5) * (1 - 0.75 * step(noise(p, 16, seed + 1, 2), 0.1, 0.6))
        shape.push((rise - 0.6) * depth * cut * np.where(broad, 1, 0.4) + 0.06 * noise(p, 5, seed + 2, 2) * (1 - cut))
        shape.marks["bright"] = np.clip(cut * step(rise, 0.55, 0.95) * 0.85 + 0.1, 0, 1)
        shape.marks["edge"] = np.clip(shape.swell(8) / 0.15, -1, 1) * 0.6 - 0.3 * cut * (1 - rise)
        return shape

    kinds = (
        (
            124,
            7.6,
            2.6,
            0.95,
            [(0, 7.0, 6.6), (12, 8.6, 8.2), (45, 10.2, 9.6), (78, 9.0, 8.4), (92, 7.2, 6.8)],
            0.85,
            (-0.965, -0.26, 0.0),
            (744, -46),
            (40, 60),
        ),
        (
            108,
            4.6,
            3.4,
            0.72,
            [(0, 5.6, 5.4), (10, 7.0, 6.8), (40, 8.8, 8.0), (66, 7.8, 7.4), (78, 5.8, 5.6)],
            0.9,
            (-0.13, -0.99, 0.0),
            (632, 126),
            (-50, 30),
        ),
    )
    made = []
    for index, (length, wide, thick, tooth, grip, *_) in enumerate(kinds):
        grasp = handle(grip, 70 + index, (10, 80), 1.2 + index * 2.4, 0.8)
        grasp.points = grasp.points * [-1, 1, 1] + [9, 0, 0]
        grasp.quads, grasp.ends = grasp.quads[:, ::-1], tuple(e[::-1] for e in grasp.ends)
        made.append((blade(length, wide, thick, tooth, 0.42, 60 + index), grasp))
    yield
    for index, ((steel, grasp), (*_, tone, along, spot, pith)) in enumerate(zip(made, kinds, strict=True)):
        pose = settle(ground, [(steel, 7.8), (grasp, 0.7)], frame(along, (0, 0.05, 1)), spot)
        put(
            collection,
            f"File {index}",
            steel,
            iron(f"Tools file {index}", 31.0 + index * 7, 0.5, 0.35, (1.0, 0.2, 1.0)),
            pose,
        )
        put(
            collection,
            f"File grip {index}",
            grasp,
            wood(f"Tools file grip {index}", "X", pith, 2.2, tone, 11.0 + index),
            pose,
        )


def tongs(collection, ground: Ground) -> Iterator[None]:
    """Two forged halves crossing at a riveted boss."""

    def half(sign, seed):
        keys = [
            (0, 4.0, 2.6),
            (6, 5.0, 3.0),
            (24, 5.6, 4.2),
            (40, 6.4, 4.6),
            (52, 11.0, 4.0),
            (59, 12.2, 3.8),
            (66, 10.8, 4.0),
            (80, 5.4, 4.8),
            (130, 3.9, 4.1),
            (225, 3.0, 3.1),
            (252, 3.2, 3.2),
            (262, 4.6, 4.4),
            (268, 3.8, 3.6),
        ]
        path = [
            (0, 2.6, 0),
            (20, 6.0, 0),
            (38, 7.5, 0),
            (59, 0, 1),
            (78, -5.0, 1),
            (120, -9.5, 0.8),
            (180, -14.0, 0.5),
            (240, -12.5, 0.2),
            (268, -11, 0),
        ]
        spine = lambda t: np.stack([t, sign * curve(t, path)[:, 0], sign * 3.9 * curve(t, path)[:, 1]], 1)
        shape = bar(
            268,
            (0, 45, 90, 135, 180, 225, 270, 315),
            lambda t: rounded(curve(t, keys), t),
            0.5,
            ((0.4, 1.0), (1.2, 2.4)),
            14,
            spine,
        )
        p, t = shape.points, shape.marks["t"]
        shape.push(facets(p, 6, 20, seed) + 0.06 * noise(p, 1.5, seed + 1, 2) + 0.25 * noise(p, 20, seed + 2))
        # The rein is welded on behind the boss; the lap still shows.
        lap = t - 104 - p[:, 2] * 1.6 - 1.5 * noise(p, 8, seed + 3)
        shape.push(-0.6 * np.exp(-((lap / 0.6) ** 2)) + 0.35 * np.exp(-(((lap - 3) / 3) ** 2)))
        shape.marks["edge"] = np.clip(shape.swell(10) / 0.25, -1, 1)
        shape.marks["bright"] = np.clip(
            0.75 * (1 - step(t, 2, 16)) * step(-sign * shape.normals()[:, 1], 0.1, 0.7) + 0.16 * step(t, 165, 220), 0, 1
        )
        return shape

    def rounded(k, t):
        slant = (
            np.hypot(k[:, 0], k[:, 1]) * curve(t, [(0, 0.93), (44, 0.90), (80, 0.84), (120, 0.74), (268, 0.72)])[:, 0]
        )
        return np.stack([k[:, 0], slant, k[:, 1], slant] * 2, 1)

    rivet = bar(
        19,
        (0, 90, 180, 270),
        lambda t: np.repeat(curve(t, [(0, 5.4), (3.0, 5.2), (4.2, 3.6), (14.6, 3.6), (15.8, 5.0), (19, 5.6)]), 4, 1),
        0.4,
        ((1.6, 1.0), (1.4, 1.0)),
        2.2,
    )
    rivet.push(facets(rivet.points, 3.2, 8, 90) + 0.1 * noise(rivet.points, 2, 91, 2))
    turned(rivet, ((0, 0, 1), (0, 1, 0), (-1, 0, 0)))
    rivet.points += [59, 0, -9.5]
    rivet.marks["edge"], rivet.marks["bright"] = np.clip(rivet.swell(8) / 0.2, -1, 1), np.full(len(rivet.points), 0.1)
    whole = join([half(1, 81), half(-1, 85), rivet])
    yield
    pose = settle(ground, [(whole, 7.8)], frame((0.985, -0.10, 0.0), (0, 0, 1)), (660, 150))
    put(collection, "Tongs", whole, iron("Tools tongs iron", 14.0, 0.75, 0.75, (0.15, 1.0, 1.0)), pose)


def punch(length: float, half: float, sides: int, tip: str, seed: int) -> Shape:
    """A chasing punch along X, tip at 0 and the mushroomed struck end at `length`."""
    rng = np.random.default_rng(seed)
    flat = {
        "liner": (half * 0.75, 0.5),
        "planisher": (half * 0.75, half * 0.7),
        "matting": (1.2, 1.2),
        "ring": (1.7, 1.7),
    }[tip]
    burr = rng.uniform(0.9, 1.35)
    keys = [
        (0, *flat),
        (2, *flat),
        (26, half * 0.93, half * 0.93),
        (45, half, half),
        (length - 16, half * 0.96, half),
        (length - 3.5, half, half),
        (length - 1.2, half * burr, half * burr * 0.95),
        (length, half * burr, half * burr * 0.92),
    ]
    angles = np.arange(sides) * 360 / sides

    def reach(t):
        k = curve(t, keys)
        lean = np.abs(np.radians(angles)[None] % math.pi)
        oval = 1 / np.hypot(np.cos(lean) / k[:, :1], np.sin(lean) / k[:, 1:])
        return oval

    shape = bar(
        length,
        angles,
        reach,
        0.55,
        ((0.15, 0.3), (0.9, 0.7)),
        9,
        lambda t: np.stack([t, 0.5 * np.sin(t * 0.03 + seed), 0.3 * np.sin(t * 0.05)], 1),
    )
    p, t, turn = shape.points, shape.marks["t"], shape.marks["turn"]
    ring = np.stack([np.cos(turn), np.sin(turn), turn * 0], 1) * half
    shape.push(
        facets(p, 3.4, 16, seed) * (1 - step(t, length - 5, length - 2))
        + 0.5 * noise(ring, half * 1.1, seed + 1, 3) * step(t, length - 3, length - 1)
    )
    shape.marks["edge"] = np.clip(shape.swell(8) / 0.15, -1, 1)
    shape.marks["bright"] = np.clip(
        0.95 * step(t, length - 1.6, length - 0.5) + 0.8 * (1 - step(t, 3, 14)) + 0.10, 0, 1
    )
    return shape


def roll(collection, ground: Ground) -> Iterator[None]:
    """A half-unrolled leather roll with a stitched pocket, and the punches in it."""
    rng = np.random.default_rng(23)
    wide, deep, pocket_deep, first, gap = 236.0, 132.0, 66.0, 62.0, 15.0
    slots = first + gap * (np.arange(11) + 0.5)
    kinds = (
        "liner",
        "planisher",
        "matting",
        "liner",
        "ring",
        "planisher",
        "liner",
        "matting",
        "planisher",
        "ring",
        "liner",
    )
    bars = [(3.0 + rng.uniform(-0.5, 0.9), 92 + rng.uniform(-9, 14)) for _ in slots]
    empty = {3, 8}

    def surface(x, y):
        """The outspread leather, with its rolled left end."""
        shape = np.stack([x, y, 0.9 + 0.6 * np.sin(x * 0.045 + y * 0.03) + 0.5 * np.sin(y * 0.09 + 1)], -1)
        lift = np.clip((y + 6) / 10, 0, 1) * 2.0 * (1 + np.sin(x * 0.06)) + step(y, 118, 134) * 3.0 * (
            1 + np.sin(x * 0.05 + 2)
        )
        shape[..., 2] += lift * 0.5
        curl = np.maximum(50 - x, 0)
        radius = 11.5 - 0.035 * curl + 0.012 * y
        angle = curl / radius
        rolled = curl > 0
        shape[..., 0] = np.where(rolled, 50 - radius * np.sin(angle), x)
        shape[..., 2] = np.where(
            rolled,
            shape[..., 2] * (1 - step(curl, 0, 40)) + radius * (1 - np.cos(angle)) + 0.9 * step(curl, 0, 40),
            shape[..., 2],
        )
        return shape

    def bed(u, v):
        wander = 1.8 * np.sin(u * 9) * (v - 0.5) + 1.2 * np.sin(u * 31)
        return surface(u * wide, v * deep + wander * step(np.abs(v - 0.5), 0.3, 0.5))

    def cover(u, v):
        x, y = first - 5 + u * (wide - first + 3), 1.5 + v * pocket_deep + 0.8 * np.sin(u * 37) * v
        flat = surface(x, y)
        near = np.argmin(np.abs(x[..., None] - slots), axis=-1)
        radius = np.array([1.2 if i in empty else b[0] for i, b in enumerate(bars)])[near]
        off = np.abs(x - slots[near]) / (gap / 2 - 1.0)
        drape = np.clip(1 - off**2.0, 0, 1) ** 1.15
        flat[..., 2] += (
            1.9
            + (radius * 2 + 0.4) * drape * (0.35 + 0.65 * step(v * pocket_deep, 2, 14))
            + 1.2 * drape * step(v, 0.86, 1.0)
        )
        return flat

    turn = frame((0.985, -0.174, 0), (0, 0, 1))
    layers = []
    for mid, columns, rows, thick in ((bed, 400, 205, 1.9), (cover, 300, 110, 1.6)):
        layer = sheet(mid, columns, rows, thick, 0.8)
        u, v = layer.marks["u"], layer.marks["v"]
        flat = np.stack(
            [
                u * (wide if mid is bed else wide - first),
                v * (deep if mid is bed else pocket_deep),
                np.full(len(u), 300.0 * (mid is cover)),
            ],
            1,
        )
        layer.push(
            0.16 * noise(flat, 7, 101, 3) + 0.10 * noise(flat, 1.6, 102, 2) * (1 - step(layer.marks["rim"], 0, 2))
        )
        layer.marks["place"] = np.stack(
            [0.45 + flat[:, 0] / HIDE_SIZE * 0.85, 0.1 + flat[:, 1] / HIDE_SIZE + (0.4 if mid is cover else 0), u * 0],
            1,
        )
        layer.marks["edge"] = np.clip(layer.swell(14) / 0.25, -1, 1)
        layer.marks["raw"] = 1 - step(layer.marks["rim"], 0.35, 1.0)
        layers.append(layer)
    whole = join(layers)
    whole.points = whole.points * [1, -1, 1]
    whole.quads = whole.quads[:, ::-1]
    items = {
        i: punch(length, half, (4, 8, 6)[i % 3], kinds[i], 110 + i)
        for i, (half, length) in enumerate(bars)
        if i not in empty
    }
    yield
    hide = leather("Tools roll leather", 3.0)
    pose = at(730, 214, TOP, turn)
    world = whole.points @ pose[:3, :3].T + pose[:3, 3]
    pose[2, 3] -= np.quantile(world[:, 2] - ground.at(world), 0.012)
    put(collection, "Leather roll", whole, hide, pose)
    ground.add(whole.points @ pose[:3, :3].T + pose[:3, 3])

    steel = [
        iron(f"Tools punch steel {i}", 50.0 + 9 * i, 0.2 + 0.3 * i, 0.15 + 0.25 * i, (1.0, 0.4, 0.4)) for i in range(3)
    ]
    for index, x in enumerate(slots):
        if index in empty:
            continue
        half, item = bars[index][0], items[index]
        yaw, start = rng.normal(0, 0.035), rng.uniform(5, 16)
        inside = np.array([x + 8 * yaw, -start, 0])
        floor = surface(np.array([x]), np.array([60.0]))[0, 2]
        local = np.eye(4)
        spin = np.array(Matrix.Rotation(rng.uniform(0, 1.5), 3, "X"))
        local[:3, :3] = frame((yaw, -1, 0.012), (0, 0.012, 1)) @ spin
        local[:3, 3] = inside + [0, 0, floor + 0.9 + half + 0.2]
        world = pose @ local
        put(collection, f"Punch {index}", item, steel[index % 3], world)
        ground.add(item.points @ world[:3, :3].T + world[:3, 3])

    # Waxed linen: a running stitch between the slots and along the bottom.
    stitches = []
    lines = [(first + gap * i, np.arange(4, pocket_deep - 1, 5.2)) for i in range(len(slots) + 1)]
    for x, ys in lines:
        for y in ys:
            a = surface(np.array([x + rng.normal(0, 0.25)] * 9), y + np.linspace(0, 3.4, 9))
            a[:, 2] += 2.75 + 0.55 * np.sin(np.linspace(0, math.pi, 9)) - 0.6
            stitches.append(thread(a * [1, -1, 1], 0.42, 7))
    put(collection, "Stitches", join(stitches), linen(), pose)


def leather(name: str, seed: float) -> bpy.types.Material:
    """Oiled and waxed cowhide, dark with handling, cracked where it bends, with a pale raw edge."""
    p = Paint(name)
    skin = p.picture(maps(HIDE)["Diffuse"], p.mark("place", "Vector"))
    skin = p.node("ShaderNodeHueSaturation", {}, [0.485, 0.78, 0.42, 1.0, skin])
    broad, middle, fine = p.noise(28, 4, p.stretch(1, 1, 1, seed)), p.noise(3.5, 4), p.noise(0.5, 3)
    edge = p.mark("edge")
    cracks = 1 - p.crackle(3.2, p.stretch(1, 0.55, 1, seed)).step(0.0, 0.055)
    cracks = cracks * (broad + middle * 0.4).step(0.62, 0.85)
    grain = p.crackle(0.75, None, "F1")
    colour = p.mix((broad + middle * 0.35 - edge * 0.25).step(0.5, 0.95) * 0.8, skin, (0.030, 0.019, 0.013))
    colour = p.mix((edge + (middle - 0.5) * 0.9).step(0.35, 1.0) * 0.55, colour, (0.200, 0.110, 0.055))
    colour = p.mix(cracks * 0.7, colour, (0.17, 0.10, 0.058))
    raw = (p.mark("raw") + (fine - 0.5) * 0.6).step(0.4, 0.8)
    colour = p.mix(raw * 0.8, colour, (0.235, 0.150, 0.088))
    rough = p.blend((broad + fine * 0.2).step(0.45, 0.85), 0.36, 0.62) + raw * 0.3 + cracks * 0.2
    height = grain * -0.10 + middle * 0.10 - cracks * 0.22 + raw * fine * 0.5
    return p.done(height, Base_Color=colour, Roughness=rough, IOR=1.5)


def linen() -> bpy.types.Material:
    p = Paint("Tools waxed thread")
    twist = p.noise(0.5, 2)
    return p.done(twist * 0.15, Base_Color=p.mix(twist, (0.070, 0.045, 0.026), (0.235, 0.165, 0.095)), Roughness=0.62)


def crucible(collection, ground: Ground, spot: tuple[float, float]) -> Iterator[None]:
    """A fired clay crucible with three pouring lips, fluxed and scorched by use."""
    around = 330
    # Profile from the centre of the foot, up the outside, over the rim and down to the inner bottom.
    outside = curve(np.linspace(0, 58, 104), [(0, 14.5), (3, 16.2), (22, 19.2), (44, 23.0), (58, 24.6)])[:, 0]
    r = np.concatenate(
        [
            np.linspace(0.3, 13.6, 16),
            outside,
            [24.2, 23.2, 21.8, 20.6, 19.8],
            np.linspace(19.5, 11.5, 78),
            np.linspace(12, 0.3, 18),
        ]
    )
    z = np.concatenate(
        [
            np.full(16, 0.0),
            np.linspace(0.5, 58, 104),
            [58.9, 59.4, 59.4, 58.9, 58.2],
            np.linspace(57.5, 8, 78),
            np.linspace(7.4, 6.4, 18),
        ]
    )
    rows = len(r)
    turn = np.arange(around) / around * 2 * math.pi
    a, r, z = np.tile(turn, rows), np.repeat(r, around), np.repeat(z, around)
    lip = step(z, 24, 59)
    trefoil = np.cos(3 * (a - 3.7))
    r = r * (1 + lip * (0.085 * trefoil + 0.05 * np.abs(trefoil) * trefoil) + 0.018 * np.cos(a * 2 + 1))
    points = np.stack([r * np.cos(a), r * np.sin(a), z + lip * 1.4 * trefoil - lip * 1.0 * np.cos(a + 1)], 1)
    shape = Shape(points, grid(rows, around, True), (np.arange(around)[::-1], np.arange(around) + (rows - 1) * around))
    shape.ring = rows, around
    p, inner = shape.points, np.repeat(np.arange(rows) > 122, around)
    glaze = np.zeros(len(a))
    for angle, size, foot in ((3.80, 3.0, 17), (4.02, 1.6, 36), (5.25, 2.0, 41), (2.2, 2.4, 20), (0.6, 3.0, 14)):
        off = ((a - angle + 0.05 * np.sin(z * 0.16 + angle * 9) + math.pi) % (2 * math.pi) - math.pi) * 21
        bead = np.where(z > foot, (off / size) ** 2, (off / size / 1.25) ** 2 + ((z - foot) / size / 1.4) ** 2)
        glaze = np.maximum(glaze, np.sqrt(np.clip(1 - bead, 0, 1)) * (0.32 + 0.30 * (1 - step(z, foot, foot + 9))))
    spread = step(z + 15 * noise(p, 13, 61, 4) + 9 * np.cos(a - 3.9), 52, 60)
    glaze = np.maximum(glaze * ~inner, spread * 0.30)
    shape.push(
        glaze * 1.5 + (0.32 * noise(p, 3.6, 62, 4) + 1.1 * noise(p, 24, 63, 2)) * (1 - 0.7 * step(glaze, 0.05, 0.3))
    )
    pits, chance = cells(p, 3.1, 65)
    shape.push(-0.6 * (1 - step(pits, 0.2, 0.9)) * (chance > 0.7) * (glaze < 0.05))
    shape.marks["glaze"], shape.marks["edge"] = step(glaze, 0.04, 0.22), np.clip(shape.swell(14) / 0.3, -1, 1)
    shape.marks["inner"], shape.marks["rise"] = inner.astype(float), z / 60

    yield
    q = Paint("Tools crucible clay")
    broad, middle, grit = q.noise(14, 4), q.noise(1.8, 4), q.crackle(0.9, None, "F1")
    rise, melt = q.mark("rise"), q.mark("glaze")
    clay = q.mix(middle.step(0.3, 0.7), (0.175, 0.118, 0.080), (0.330, 0.245, 0.172))
    clay = q.mix(grit.step(0.0, 0.26), (0.42, 0.35, 0.27), clay)
    # The foot stood in the coals: black and ash grey below, paler and iron-stained above.
    soot = ((1 - rise) * 0.8 + broad * 1.1 + (middle - 0.5) * 0.6).step(0.72, 1.20)
    clay = q.mix(soot * 0.92, clay, (0.026, 0.022, 0.020))
    clay = q.mix((q.noise(6, 5, q.stretch(1, 1, 1, 50)) + soot * 0.08).step(0.60, 0.74) * 0.7, clay, (0.27, 0.25, 0.23))
    skin = q.noise(5, 5, q.stretch(1, 1, 0.5, 80))
    glass = q.mix(skin.step(0.38, 0.66), (0.020, 0.026, 0.014), (0.090, 0.036, 0.016))
    glass = q.mix(skin.step(0.62, 0.74), glass, (0.13, 0.12, 0.075))
    colour = q.mix(melt * (0.72 + middle * 0.4).clamp(), clay, glass)
    colour = q.mix(q.mark("inner") * 0.8, colour, (0.022, 0.018, 0.016))
    seeds = 1 - q.crackle(1.3, None, "F1").step(0.05, 0.22)
    height = (middle * 0.42 - grit * 0.16) * (1 - melt * 0.80) - seeds * melt * 0.10
    gloss = q.blend(melt, 0.88, 0.17 + skin * 0.36)
    clay_material = q.done(height, Base_Color=colour, Roughness=gloss, IOR=1.52)
    pose = settle(ground, [(shape, 2.0)], frame((0.95, 0.3, 0), (0, 0, 1)), spot)
    put(collection, "Crucible", shape, clay_material, pose)


def gold(collection, ground: Ground) -> Iterator[None]:
    """A curl of drawn wire, snipped sheet, and filings where the file was used."""
    yield
    yellow = metal("Tools gold", (0.97, 0.70, 0.31), (0.62, 0.36, 0.13), 0.25, 0.22, 2.0)
    white = metal("Tools silver", (0.90, 0.88, 0.83), (0.24, 0.19, 0.14), 0.45, 0.26, 8.0)
    rng = np.random.default_rng(64)

    turns = np.linspace(0, 4.35 * 2 * math.pi, 900)
    loose = np.stack([turns, turns * 0, turns * 0], 1)
    r = (
        16.5
        + 1.4 * np.sin(turns * 0.31)
        + 1.1 * noise(loose, 5, 71, 2)
        + 26 * step(turns, turns[-1] - 1.7, turns[-1] + 1.4) ** 1.5
    )
    path = np.stack([r * np.cos(turns), r * np.sin(turns) * 0.93, turns * 0], 1)
    path[:, 2] = (
        0.55
        + 1.05 * np.floor(turns / 2 / math.pi) * 0.75
        + 0.7 * (1 + np.sin(turns * 1.0 + 0.7)) * step(turns, 5, 9)
        + 9 * step(turns, turns[-1] - 1.6, turns[-1]) ** 2
    )
    path[:, :2] += np.stack([1.6 * np.sin(turns * 0.23), 1.3 * np.cos(turns * 0.31)], 1)
    wire = thread(path, 0.48 * (1 + 0.05 * noise(loose, 0.7, 72, 2)), 10)
    pose = settle(ground, [(wire, 15.0)], frame((0.7, -0.71, 0), (0, 0, 1)), (683, -112), 0.02)
    put(collection, "Gold wire", wire, yellow, pose)

    scraps = {True: [], False: []}
    spots = [(684, -24), (617, -104), (659, -24), (654, 96), (612, 118), (703, -38)]
    for index, spot in enumerate(spots):
        size = rng.uniform(6, 14, 2) if index else np.array([22.0, 11.0])
        shear, bend, phase = rng.uniform(-0.7, 0.7), rng.uniform(0.4, 3.4), rng.uniform(0, 6)

        def mid(u, v, size=size, shear=shear, bend=bend, phase=phase):
            x, y = (u - 0.5) * size[0], (v - 0.5) * size[1] * (1.15 - 0.75 * u * abs(shear))
            x = x + y * shear
            z = bend * (np.sin(u * 2.6 + phase) + 0.6 * np.cos(v * 2.4 + phase * 2)) + 0.05 * x * y / 6
            return np.stack([x, y, z], -1)

        piece = sheet(mid, 46, 34, 0.42, 0.22)
        burr = 1 - step(piece.marks["rim"], 0.2, 0.9)
        piece.push(0.07 * noise(piece.points, 2.5, 80 + index, 2) + 0.05 * burr)
        turn = rng.uniform(0, 6.28)
        pose = settle(ground, [(piece, 12.0)], frame((math.cos(turn), math.sin(turn), 0), (0, 0, 1)), spot, 0.02)
        piece.points = piece.points @ pose[:3, :3].T + pose[:3, 3]
        scraps[index % 3 != 1].append(piece)
    for is_gold, pieces in scraps.items():
        put(
            collection,
            "Gold snippings" if is_gold else "Silver snippings",
            join(pieces),
            yellow if is_gold else white,
            np.eye(4),
        )

    # The piece in work: a strip of gold, spread and curved by the hammer, left across the table.
    def struck(u, v):
        x, y = (u - 0.5) * 58, (v - 0.5) * (10.5 + 2.2 * np.sin(u * 5 + 1) - 3.5 * step(u, 0.7, 1.0))
        return np.stack([x, y + 1.6 * np.sin(u * 2.4), 0.0016 * (x + 6) ** 2 + 0.02 * y * y], -1)

    strip = sheet(struck, 150, 34, 1.15, 0.6)
    strip.push(facets(strip.points * [1, 1, 0], 4.6, 40, 95) + 0.12 * noise(strip.points, 6, 96, 2))
    pose = settle(ground, [(strip, 10.3)], frame((0.56, -0.83, 0), (0, 0, 1)), (790, 302), 0.02)
    put(collection, "Gold strip", strip, yellow, pose)

    corners = (
        np.array(
            [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], float
        )
        / 2
    )
    sides = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)])
    for name, material, count, centre, spread in (
        ("Gold filings", yellow, 1900, (672, -66), (19, 9)),
        ("Silver filings", white, 900, (640, -96), (16, 20)),
    ):
        where = rng.normal(centre, spread, (count, 2)) * 1.0
        stray = rng.random(count) < 0.22
        where[stray] += rng.normal(0, 26, (stray.sum(), 2))
        where[:, 0] = np.where(where[:, 0] < 612, 1240 - where[:, 0], where[:, 0])  # none on the velvet
        size = np.exp(rng.normal(-1.95, 0.5, (count, 3))) * [2.0, 0.8, 0.5]
        turn, tip = rng.uniform(0, 6.28, count), rng.normal(0, 0.35, count)
        local = corners[None] * size[:, None] + rng.normal(0, 0.015, (count, 8, 3))
        local[..., 2] += local[..., 0] ** 2 * 0.5 + local[..., 0] * tip[:, None]
        x = local[..., 0] * np.cos(turn)[:, None] - local[..., 1] * np.sin(turn)[:, None] + where[:, :1]
        y = local[..., 0] * np.sin(turn)[:, None] + local[..., 1] * np.cos(turn)[:, None] + where[:, 1:]
        base = ground.at(where)
        z = local[..., 2] - local[..., 2].min(1, keepdims=True) + base[:, None] - 0.02
        points = np.stack([x, y, z], -1).reshape(-1, 3)
        quads = (sides[None] + np.arange(count)[:, None, None] * 8).reshape(-1, 4)
        put(collection, name, Shape(points, quads), material, np.eye(4))


def build(collection: bpy.types.Collection) -> None:
    ground = Ground()
    picture = image(maps(BARK)["Displacement"], True)
    pixels = np.empty(picture.size[0] * picture.size[1] * 4, np.float32)
    picture.pixels.foreach_get(pixels)
    bark = pixels.reshape(picture.size[1], picture.size[0], 4)[..., 0]
    # Each maker shapes its tool, yields, then lays it on whatever the makers before it have put down.
    makers = [
        trunk(collection, ground, (786, 300), bark),
        anvil(collection, ground, (786, 300), TOP + TRUNK),
        crucible(collection, ground, (670, 235)),
        roll(collection, ground),
        tongs(collection, ground),
        raising_hammer(collection, ground),
        chasing_hammer(collection, ground),
        files(collection, ground),
        gold(collection, ground),
    ]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(next, makers))
    for maker in makers:
        next(maker, None)
