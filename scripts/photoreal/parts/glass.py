"""Forest-glass flask of oil, prunted beaker of wine, running hourglass and a phial of quicksilver.

Vessels are lathed as one closed skin (outside, lip, inside) and then pushed about like hot glass. Every
surface is one interface between two media: where the inner wall is wet its index of refraction is the ratio
glass/liquid, so no air gap or overlap exists. Colour is Beer-Lambert absorption over the ray's length inside
the medium that it just crossed, which equals an absorbing volume without the cost of one.
"""

import math

import bpy
import numpy as np
from kit import HERE, add, image
from layout import BENCH
from look import SUN
from mathutils import Vector

MM = 0.001
GLASS = 1.52
# Shadow rays cross the vessels tinted. Those towards the sun read its caustics from data/glass/sun.exr instead,
# unless this is off. Cycles' own shadow caustics find no path through four walls.
CAUSTICS: bool = True
# The bench area that sun.exr covers: x0, y0, x1, y1. Rebuild the map with data/glass/caustics.py when a vessel,
# its place or the sun changes.
SUNLIT = (-0.56, -0.34, 0.44, 0.42)

# Feet on the bench.
FLASK = (-0.335, 0.325)
BEAKER = (-0.262, 0.232)
HOURGLASS = (-0.470, 0.345)
PHIAL = (-0.118, 0.262)

# Light passed by one centimetre, and for liquids the index of refraction.
FOREST, BLUISH, PALE, SMALL = (0.50, 0.76, 0.41), (0.48, 0.75, 0.47), (0.62, 0.84, 0.60), (0.52, 0.78, 0.54)
OIL, WINE = ((0.97, 0.87, 0.42), 1.47), ((0.86, 0.22, 0.30), 1.344)


# ---------------------------------------------------------------- geometry


def smooth(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def curve(points, step):
    """Centripetal Catmull-Rom through 2D or 3D `points`, resampled every `step`. Also returns the
    fractional index of the control points at each sample."""
    p = np.asarray(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    dense, index = [], []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1 : i + 3]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(b - a), 1e-9) ** 0.5
        t2 = t1 + max(np.linalg.norm(c - b), 1e-9) ** 0.5
        t3 = t2 + max(np.linalg.norm(d - c), 1e-9) ** 0.5
        t = np.linspace(t1, t2, 24, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * a + (t - t0) / (t1 - t0) * b
        a2 = (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c
        a3 = (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        dense.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
        index.append(i - 1 + (t[:, 0] - t1) / (t2 - t1))
    dense = np.vstack([*dense, p[-2:-1]])
    index = np.append(np.concatenate(index), len(points) - 1)
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    even = np.linspace(0, length[-1], max(8, round(length[-1] / step)))
    return np.column_stack([np.interp(even, length, dense[:, k]) for k in range(dense.shape[1])]), np.interp(
        even, length, index
    )


def ripple(rng, theta, s, count, turns, pitch):
    """Smooth unit-variance noise over angle and arc length, periodic in the angle. `pitch` in metres."""
    total = 0.0
    for _ in range(count):
        m = rng.integers(-turns, turns + 1)
        k = 2 * math.pi / rng.uniform(*pitch) * rng.choice([-1, 1])
        total = total + np.cos(m * theta + k * s + rng.uniform(0, 2 * math.pi))
    return total / math.sqrt(count / 2)


class Skin:
    """A lathed closed skin. `points` run in mm from the axis under the base, over the lip (control point
    `lip`), to the axis inside. Arrays are indexed [ring, meridian]."""

    def __init__(self, points, lip, segments, step):
        rz, index = curve(np.asarray(points, float) * MM, step * MM)
        rz[:, 0] = np.maximum(rz[:, 0], 0)
        self.r, self.z = rz[:, 0:1], rz[:, 1:2]
        tangent = np.gradient(rz, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        self.nr, self.nz = tangent[:, 1:2], -tangent[:, 0:1]
        self.s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rz, axis=0), axis=1))])[:, None]
        self.theta = np.arange(segments)[None, :] * 2 * math.pi / segments
        # 1 on the outside, 0 inside, blending over the lip so that the two noises meet.
        self.outside = 1 - smooth(index, lip - 0.8, lip + 0.8)[:, None]
        self.lip = int(np.argmin(np.abs(index - lip)))
        # Displacement along the normal times `sheet`, taken from noise over `level`, moves both faces of the
        # wall together.
        self.sheet, self.level = 2 * self.outside - 1, self.z + 0.5 * self.r
        near = np.linalg.norm(rz[:, None] - rz[None], axis=2)
        far_side = (np.arange(len(rz))[:, None] <= self.lip) == (np.arange(len(rz))[None] <= self.lip)
        near[far_side] = 1.0
        self.opposite = near.argmin(axis=1)
        self.wall = np.minimum(near.min(axis=1), 0.02)[:, None]
        self.points = np.empty((0, segments, 3))

    def form(self, along=0.0, up=0.0, oval=(0.0, 0.0), lean=(0.0, 0.0), sway=0.0):
        """Push the skin `along` its normal and `up`, then squash, lean and bend the whole vessel."""
        fade = smooth(self.r, 0, 3 * MM)
        r = np.maximum(self.r + self.nr * along * fade, 0)
        z = self.z + self.nz * along * fade + up * fade
        amount, turn = oval
        r = r * (1 + amount * np.cos(2 * (self.theta - turn)))
        height = np.maximum(z, 0)
        bend = sway * np.sin(height * 23.0)
        x = r * np.cos(self.theta) + lean[0] * height + bend
        y = r * np.sin(self.theta) + lean[1] * height - 0.6 * bend
        self.points = np.stack(np.broadcast_arrays(x, y, z), axis=2).astype(np.float64)
        return self

    def settle(self, position):
        """Stand the vessel on the bench at `position`."""
        self.points += np.array([position[0], position[1], BENCH - 0.0002 - self.points[..., 2].min()])
        return self

    def contact(self, height):
        """Where the inner wall first drops through `height`, per meridian."""
        inner = self.points[self.lip :]
        k = np.argmax(inner[..., 2] < height, axis=0)
        j = np.arange(inner.shape[1])
        upper, lower = inner[k - 1, j], inner[k, j]
        t = (upper[:, 2] - height) / np.maximum(upper[:, 2] - lower[:, 2], 1e-12)
        return upper + (lower - upper) * t[:, None]


def mesh_from(name, points, quads, triangles=None, attributes=None):
    """A smooth-shaded mesh. `attributes` maps names to per-vertex floats or vectors."""
    mesh = bpy.data.meshes.new(name)
    triangles = np.empty((0, 3), int) if triangles is None else np.asarray(triangles, int)
    quads = np.empty((0, 4), int) if quads is None else np.asarray(quads, int)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", np.asarray(points, np.float32).ravel())
    corners = np.concatenate([quads.ravel(), triangles.ravel()]).astype(np.int32)
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", corners)
    mesh.polygons.add(len(quads) + len(triangles))
    starts = np.concatenate([np.arange(len(quads)) * 4, len(quads) * 4 + np.arange(len(triangles)) * 3])
    mesh.polygons.foreach_set("loop_start", starts.astype(np.int32))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    for key, values in (attributes or {}).items():
        values = np.asarray(values, np.float32)
        kind = "FLOAT_VECTOR" if values.ndim == 2 else "FLOAT"
        mesh.attributes.new(key, kind, "POINT").data.foreach_set(
            "vector" if values.ndim == 2 else "value", values.ravel()
        )
    return mesh


def grid(rings, segments, first=0, flip=False):
    """Quads between closed rings of `segments` vertices."""
    a = first + np.arange((rings - 1) * segments).reshape(rings - 1, segments)
    b = np.roll(a, -1, axis=1)
    quads = np.stack([a, b, b + segments, a + segments], axis=2).reshape(-1, 4)
    return quads[:, ::-1] if flip else quads


def capped(points, flip=False):
    """Quads and pole triangles for [ring, meridian] points whose first and last ring lie on the axis."""
    rings, segments = points.shape[:2]
    body = points[1:-1].reshape(-1, 3)
    vertices = np.vstack([body, points[0].mean(axis=0), points[-1].mean(axis=0)])
    j = np.arange(segments)
    nxt = np.roll(j, -1)
    last = (rings - 3) * segments
    south, north = len(body), len(body) + 1
    triangles = np.vstack(
        [
            np.stack([np.full(segments, south), nxt, j], axis=1),
            np.stack([last + j, last + nxt, np.full(segments, north)], axis=1),
        ]
    )
    return vertices, grid(rings - 2, segments, flip=flip), triangles[:, ::-1] if flip else triangles


def cap_values(values, shape):
    values = np.broadcast_to(values, shape)
    return np.concatenate([values[1:-1].ravel(), [values[0].mean(), values[-1].mean()]])


def vessel(collection, name, skin, material, wet=None, **masks):
    """Link a skin. `wet` is the height of the liquid's contact line."""
    vertices, quads, triangles = capped(skin.points)
    shape = skin.points.shape[:2]
    depth = (
        np.full(shape, -0.01)
        if wet is None
        else np.where(np.arange(shape[0])[:, None] > skin.lip, wet - skin.points[..., 2], -0.01)
    )
    values = {"wet": np.clip(depth, -0.01, 0.05), "wall": skin.wall, "outside": skin.outside, **masks}
    values = {key: cap_values(value, shape) for key, value in values.items()}
    values["wet"][-1] = depth[-1].mean()
    mesh = mesh_from(name, vertices, quads, triangles, values)
    mesh.materials.append(material)
    return add(collection, name, mesh)


def surface(collection, name, rim, level, rise, length, material, rings=56):
    """The free surface of a liquid, climbing (or, with a negative `rise`, dipping) to the contact line `rim`."""
    centre = np.append(rim[:, :2].mean(axis=0), level)
    t = np.concatenate(
        [np.linspace(0, 0.8, rings // 3, endpoint=False), 1 - 0.2 * (1 - np.linspace(0, 1, rings - rings // 3)) ** 1.6]
    )
    # A hair into the glass, so that rounding leaves no slit at the wall.
    reach = np.linalg.norm(rim[:, :2] - centre[:2], axis=1)
    points = (
        centre[None, None]
        + t[:, None, None] * (rim - centre)[None] * np.array([1, 1, 0]) * (1 + 0.00002 / reach)[None, :, None]
    )
    points[..., 2] = level + rise * np.exp(-(1 - t[:, None]) * reach[None] / length)
    segments = len(rim)
    vertices = np.vstack([points[1:].reshape(-1, 3), centre])
    j = np.arange(segments)
    fan = np.stack([np.full(segments, len(vertices) - 1), j, np.roll(j, -1)], axis=1)
    mesh = mesh_from(name, vertices, grid(rings - 1, segments, flip=True)[:, ::-1][:, [0, 3, 2, 1]], fan)
    mesh.materials.append(material)
    return add(collection, name, mesh)


def ball(subdivisions):
    """Unit icosphere as arrays."""
    t = (1 + 5**0.5) / 2
    vertices = [
        (-1, t, 0),
        (1, t, 0),
        (-1, -t, 0),
        (1, -t, 0),
        (0, -1, t),
        (0, 1, t),
        (0, -1, -t),
        (0, 1, -t),
        (t, 0, -1),
        (t, 0, 1),
        (-t, 0, -1),
        (-t, 0, 1),
    ]
    faces = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
    ]
    faces += [
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    vertices = [np.array(v) / np.linalg.norm(v) for v in vertices]
    for _ in range(subdivisions):
        middles, finer = {}, []

        def middle(a, b, middles=middles):
            key = (min(a, b), max(a, b))
            if key not in middles:
                m = vertices[a] + vertices[b]
                vertices.append(m / np.linalg.norm(m))
                middles[key] = len(vertices) - 1
            return middles[key]

        for a, b, c in faces:
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            finer += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = finer
    return np.array(vertices), np.array(faces)


def scatter(name, shape, centres, frames, inward=False):
    """One mesh of many copies of `shape` (vertices, faces). `frames` are 3x3 matrices of scaled axes in rows."""
    vertices, faces = shape
    points = np.einsum("vk,nkx->nvx", vertices, frames) + centres[:, None]
    triangles = (faces[None] + np.arange(len(centres))[:, None, None] * len(vertices)).reshape(-1, 3)
    flipped = np.linalg.det(frames) < 0
    order = np.where(np.repeat(flipped != inward, len(faces))[:, None], triangles[:, ::-1], triangles)
    return mesh_from(name, points.reshape(-1, 3), None, order)


def seeds(collection, name, skin, rng, count, size, stretch, material, blisters=0):
    """Gas trapped in the wall: round seeds and long bubbles drawn out along the blowing direction.
    Faces point into the gas, away from the glass, like every other surface of the glass."""
    segments = skin.points.shape[1]
    weight = (skin.r[: skin.lip, 0] + 2 * MM) * (skin.wall[: skin.lip, 0] > 0.7 * MM)
    k = rng.choice(skin.lip, count + blisters, p=weight / weight.sum())
    k = np.clip(k, 3, skin.lip - 6)
    j = rng.integers(0, segments, count + blisters)
    outer, inner = skin.points[k, j], skin.points[skin.opposite[k], j]
    along = skin.points[k + 2, j] - skin.points[k - 2, j]
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    normal = outer - inner
    thickness = np.linalg.norm(normal, axis=1)
    normal /= thickness[:, None]
    side = np.cross(normal, along)
    twist = rng.normal(0.25, 0.25, len(k))[:, None]
    along, side = along * np.cos(twist) + side * np.sin(twist), side * np.cos(twist) - along * np.sin(twist)
    width = size * MM * np.exp(rng.normal(0, 0.55, len(k)))
    width[count:] = rng.uniform(0.5, 0.9, blisters) * MM
    length = width * (1 + rng.exponential(stretch, len(k)))
    depth = np.minimum(width, thickness * 0.3)
    frames = np.stack([along * length[:, None], side * width[:, None], normal * depth[:, None]], axis=1)
    centres = inner + (outer - inner) * rng.uniform(0.42, 0.58, len(k))[:, None]
    mesh = scatter(name, ball(1), centres, frames, inward=True)
    mesh.materials.append(material)
    item = add(collection, name, mesh)
    item.visible_shadow = False
    return item


def tube(points, radius, sides=10, strands=0, pitch=0.004):
    """[ring, side] points of a round cord along `points`; `strands` twists that many plies into it."""
    p = np.asarray(points, float)
    radius = np.broadcast_to(radius, len(p))
    tangent = np.gradient(p, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.empty_like(p)
    first = np.cross(tangent[0], (0.31, 0.17, 0.93))
    normal[0] = first / np.linalg.norm(first)
    for i in range(1, len(p)):
        n = normal[i - 1] - tangent[i] * normal[i - 1].dot(tangent[i])
        normal[i] = n / np.linalg.norm(n)
    other = np.cross(tangent, normal)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])[:, None]
    phi = np.arange(sides)[None] * 2 * math.pi / sides
    swell = 1.0
    if strands:
        swell = 0.74 + 0.30 * np.abs(np.cos((phi * strands - 2 * math.pi * s / pitch) / 2))
    r = radius[:, None] * swell
    skin = p[:, None] + (np.cos(phi) * r)[..., None] * normal[:, None] + (np.sin(phi) * r)[..., None] * other[:, None]
    skin = np.concatenate([p[None, :1].repeat(sides, 1), skin, p[None, -1:].repeat(sides, 1)])
    return skin


def join(pieces):
    """Merge (vertices, quads, triangles) pieces into one."""
    vertices, quads, triangles, base = [], [], [], 0
    for v, q, t in pieces:
        vertices.append(v)
        quads.append(q + base)
        triangles.append(t + base)
        base += len(v)
    return np.vstack(vertices), np.vstack(quads), np.vstack(triangles)


# ---------------------------------------------------------------- shading


class Graph:
    """Terse node building. Values are sockets or constants."""

    def __init__(self, name):
        self.material = bpy.data.materials.new(name)
        self.material.use_nodes = True
        self.tree = self.material.node_tree
        self.output = next(n for n in self.tree.nodes if n.type == "OUTPUT_MATERIAL")
        self.tree.nodes.remove(next(n for n in self.tree.nodes if n.type == "BSDF_PRINCIPLED"))
        self.cache = {}

    def put(self, kind, inputs=None, **properties):
        node = self.tree.nodes.new(f"ShaderNode{kind}")
        for key, value in properties.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            socket = node.inputs[key]
            if isinstance(value, bpy.types.NodeSocket):
                self.tree.links.new(value, socket)
            else:
                socket.default_value = value
        return node

    def math(self, operation, a, b=0.0, c=0.0, clamp=False):
        return self.put("Math", {0: a, 1: b, 2: c}, operation=operation, use_clamp=clamp).outputs[0]

    def vector(self, operation, a, b=(0, 0, 0), out="Vector"):
        inputs = {0: a, "Scale": b} if operation == "SCALE" else {0: a, 1: b}
        return self.put("VectorMath", inputs, operation=operation).outputs[out]

    def ramp(self, value, low, high, to_low=0.0, to_high=1.0):
        return self.put(
            "MapRange", {0: value, 1: low, 2: high, 3: to_low, 4: to_high}, interpolation_type="SMOOTHSTEP"
        ).outputs[0]

    def mix(self, factor, a, b):
        """Colour mix."""
        a, b = ((*v, 1) if isinstance(v, tuple) and len(v) == 3 else v for v in (a, b))
        return self.put("Mix", {0: factor, 6: a, 7: b}, data_type="RGBA").outputs[2]

    def multiply(self, a, b):
        a, b = ((*v, 1) if isinstance(v, tuple) and len(v) == 3 else v for v in (a, b))
        return self.put("Mix", {0: 1.0, 6: a, 7: b}, data_type="RGBA", blend_type="MULTIPLY").outputs[2]

    def lerp(self, factor, a, b):
        return self.put("Mix", {0: factor, 2: a, 3: b}).outputs[0]

    def shade(self, factor, a, b):
        return self.put("MixShader", {0: factor, 1: a, 2: b}).outputs[0]

    def attribute(self, name, out="Factor"):
        if name not in self.cache:
            self.cache[name] = self.put("Attribute", attribute_name=name)
        return self.cache[name].outputs[out]

    def single(self, kind):
        if kind not in self.cache:
            self.cache[kind] = self.put(kind)
        return self.cache[kind].outputs

    def noise(self, position, scale, detail=2.0, roughness=0.5, distortion=0.0, offset=(0, 0, 0), out="Factor"):
        """`scale` in features per metre, one number or one per axis."""
        scale = (scale,) * 3 if isinstance(scale, (int, float)) else scale
        moved = self.put("Mapping", {"Vector": position, "Scale": scale, "Location": offset}).outputs[0]
        return self.put(
            "TexNoise",
            {"Vector": moved, "Scale": 1.0, "Detail": detail, "Roughness": roughness, "Distortion": distortion},
        ).outputs[out]

    def specks(self, position, spacing, size, share):
        """Round specks up to `size` metres across on a grid of `spacing`, filling `share` of its cells."""
        cells = self.put("TexVoronoi", {"Vector": position, "Scale": 1 / spacing})
        chance = self.put("SeparateColor", {0: cells.outputs["Color"]}).outputs
        reach = self.math("MULTIPLY", chance[1], size / spacing / 2)
        inside = self.math("LESS_THAN", cells.outputs["Distance"], reach)
        return self.math("MULTIPLY", inside, self.math("LESS_THAN", chance[0], share))

    def finish(self, shader):
        self.tree.links.new(shader, self.output.inputs["Surface"])
        return self.material


def absorption(per_centimetre, g, length):
    """exp(-sigma * length) for a medium that passes `per_centimetre` of the light through one centimetre."""
    return g.put("Gamma", {0: (*per_centimetre, 1), 1: g.math("MULTIPLY", length, 100.0)}).outputs[0]


def print_mark(g, position, frame):
    """A finger mark: ridges inside a smudged ellipse. `frame` is (centre, across, along) in world space."""
    centre, across, along = frame
    local = g.vector("SUBTRACT", position, tuple(centre))
    u = g.math("DIVIDE", g.vector("DOT_PRODUCT", local, tuple(across), out="Value"), 7.5 * MM)
    v = g.math("DIVIDE", g.vector("DOT_PRODUCT", local, tuple(along), out="Value"), 10.5 * MM)
    w = g.math("DIVIDE", g.vector("DOT_PRODUCT", local, tuple(across.cross(along)), out="Value"), 7.0 * MM)
    away = g.math("ADD", g.math("ADD", g.math("MULTIPLY", u, u), g.math("MULTIPLY", v, v)), g.math("MULTIPLY", w, w))
    warp = g.noise(local, 160.0, 1.0)
    # Loops around a core below the middle of the print.
    core = g.math(
        "SQRT",
        g.math("ADD", g.math("MULTIPLY", u, u), g.math("POWER", g.math("ADD", g.math("MULTIPLY", v, 0.6), 0.25), 2.0)),
    )
    ridges = g.math("SINE", g.math("MULTIPLY_ADD", core, 88.0, g.math("MULTIPLY", warp, 22.0)))
    contact = g.math("MULTIPLY", g.ramp(away, 1.0, 0.45), g.ramp(g.noise(local, 420.0, 3.0), 0.35, 0.6))
    return g.math("MULTIPLY", contact, g.ramp(ridges, -0.2, 0.5, 0.25, 1.0))


def glass(name, tint, liquid=None, dust=1.0, prints=(), stain=None):
    """Glass that passes `tint` through one centimetre. `liquid` is (tint, index, chord) of the filling, whose
    `chord` is half the inner width for tinted shadows. `stain` tints the attribute `drip`."""
    g = Graph(name)
    geometry, path = g.single("NewGeometry"), g.single("LightPath")
    position, back = geometry["Position"], geometry["Backfacing"]
    wet = g.math("GREATER_THAN", g.attribute("wet"), 0.0)
    outside = g.attribute("outside")
    index, before = GLASS, absorption(tint, g, g.math("MULTIPLY", path["Ray Length"], back))
    if liquid:
        colour, liquid_index, chord = liquid
        index = g.lerp(wet, GLASS, GLASS / liquid_index)
        inside = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, back), wet)
        before = g.multiply(before, absorption(colour, g, g.math("MULTIPLY", path["Ray Length"], inside)))

    # Dust lies on what faces up and where hands do not reach, in a film, in clots and as single specks.
    up = g.put("SeparateXYZ", {0: geometry["Normal"]}).outputs[2]
    up = g.math("MULTIPLY", up, g.math("SUBTRACT", 1.0, g.math("MULTIPLY", back, 2.0)))
    lying = g.ramp(up, 0.05, 0.95)
    cloud = g.ramp(g.noise(position, 55.0, 5.0, 0.62), 0.38, 0.72)
    grain = g.ramp(g.noise(position, 2600.0, 2.0, 0.6), 0.42, 0.68)
    film = g.math("MULTIPLY", g.math("MULTIPLY_ADD", lying, 0.85, 0.075), g.math("MULTIPLY_ADD", cloud, 0.8, 0.2))
    film = g.math("MULTIPLY", film, g.math("MULTIPLY_ADD", grain, 1.3, 0.25))
    speck = g.specks(position, 2.4 * MM, 0.75 * MM, 0.42)
    dirt = g.math("ADD", film, g.math("MULTIPLY", speck, g.math("MULTIPLY_ADD", lying, 0.45, 0.45)))
    dirt = g.math("MULTIPLY", g.math("MULTIPLY", dirt, dust), outside)
    grease = g.math("MULTIPLY", g.ramp(g.noise(position, 38.0, 4.0, 0.6, offset=(3, 1, 7)), 0.5, 0.75), 0.05)
    for frame in prints:
        mark = print_mark(g, position, frame)
        grease = g.math("MAXIMUM", grease, g.math("MULTIPLY", mark, 0.22))
        dirt = g.math("MAXIMUM", dirt, g.math("MULTIPLY", mark, 0.24))
    grease = g.math("MULTIPLY", grease, outside)

    # Cords and shears of the metal, then the faint pitting of a surface that weathered.
    cords = g.noise(position, (90.0, 90.0, 900.0), 2.0, 0.5, 0.6)
    pits = g.noise(position, 1500.0, 2.0)
    height = g.math("ADD", g.math("MULTIPLY", cords, 0.011), g.math("MULTIPLY", pits, 0.0016))
    normal = g.put("Bump", {"Strength": 1.0, "Distance": MM, "Height": height}).outputs[0]
    roughness = g.math("ADD", g.math("MULTIPLY", grease, 1.0), 0.004)

    if stain:
        drip = g.attribute("drip")
        crust = g.ramp(g.noise(position, 900.0, 3.0), 0.3, 0.7, 0.6, 1.0)
        before = g.multiply(before, g.put("Gamma", {0: (*stain, 1), 1: g.math("MULTIPLY", drip, crust)}).outputs[0])
        roughness = g.math("ADD", roughness, g.math("MULTIPLY", drip, 0.12))
        dirt = g.math("ADD", dirt, g.math("MULTIPLY", drip, 0.10))
    if liquid:
        # Dried residue above the present level: a hard line where the liquid stood for days, a haze below it.
        above = g.math("MULTIPLY", g.attribute("wet"), -1000.0)
        ragged = g.math("ADD", above, g.math("MULTIPLY", g.noise(position, 140.0, 3.0), 3.0))
        line = g.math("MULTIPLY", g.ramp(ragged, 6.0, 7.6), g.ramp(ragged, 8.4, 7.9))
        haze = g.math("MULTIPLY", g.ramp(ragged, 8.0, 7.4), g.math("GREATER_THAN", above, 0.0))
        inner = g.math("SUBTRACT", 1.0, outside)
        tide = g.math("MULTIPLY", inner, g.math("MULTIPLY_ADD", line, 0.75, g.math("MULTIPLY", haze, 0.16)))
        before = g.multiply(
            before, g.put("Gamma", {0: (*(c**0.5 for c in colour), 1), 1: g.math("MULTIPLY", tide, 0.8)}).outputs[0]
        )
        roughness = g.math("ADD", roughness, g.math("MULTIPLY", tide, 0.10))
        dirt = g.math("ADD", dirt, g.math("MULTIPLY", tide, 0.10))

    clear = g.put("BsdfGlass", {"Color": before, "Roughness": roughness, "IOR": index, "Normal": normal}).outputs[0]
    dusty = g.multiply(before, (0.46, 0.41, 0.34))
    lit = g.shade(
        0.5, g.put("BsdfDiffuse", {"Color": dusty}).outputs[0], g.put("BsdfTranslucent", {"Color": dusty}).outputs[0]
    )
    seen = g.shade(g.math("MINIMUM", dirt, 0.9), clear, lit)

    # Shadow and diffuse rays pass straight through: the wall's own thickness along the refracted ray sets the
    # tint, and Fresnel loss darkens the outlines.
    facing = g.math("ABSOLUTE", g.vector("DOT_PRODUCT", geometry["Normal"], geometry["Incoming"], out="Value"))
    refracted = g.math(
        "SQRT",
        g.math(
            "SUBTRACT", 1.0, g.math("DIVIDE", g.math("SUBTRACT", 1.0, g.math("MULTIPLY", facing, facing)), GLASS**2)
        ),
    )
    through = absorption(tint, g, g.math("DIVIDE", g.math("MULTIPLY", g.attribute("wall"), 0.5), refracted))
    if liquid:
        through = g.multiply(through, absorption(colour, g, g.math("MULTIPLY", g.math("MULTIPLY", facing, chord), wet)))
    kept = g.math("SUBTRACT", 0.96, g.math("MULTIPLY", g.math("POWER", g.math("SUBTRACT", 1.0, facing), 3.0), 0.96))
    kept = g.math("MULTIPLY", kept, g.math("SUBTRACT", 1.0, dirt, clamp=True))
    passed = g.multiply(through, g.put("CombineColor", {0: kept, 1: kept, 2: kept}).outputs[0])
    if CAUSTICS:
        passed = g.mix(sunward(g)[0], passed, (1.0, 1.0, 1.0))
    straight = g.math("MAXIMUM", path["Is Shadow Ray"], path["Is Diffuse Ray"])
    return g.finish(g.shade(straight, seen, g.put("BsdfTransparent", {"Color": passed}).outputs[0]))


def sunward(g):
    """Whether this is a shadow ray towards the sun from a point that reads the caustic map, and where that
    point lies in the map. The vessels themselves, which stand behind y=0.185, keep the plain tint."""
    geometry, path = g.single("NewGeometry"), g.single("LightPath")
    aligned = g.vector("DOT_PRODUCT", geometry["Incoming"], tuple(SUN), out="Value")
    start = g.vector("ADD", geometry["Position"], g.vector("SCALE", geometry["Incoming"], path["Ray Length"]))
    x, y, z = g.put("SeparateXYZ", {0: start}).outputs
    beside = g.math("MAXIMUM", g.math("LESS_THAN", y, 0.185), g.math("GREATER_THAN", x, -0.095))
    reads = g.math("MAXIMUM", beside, g.math("LESS_THAN", z, BENCH + 0.003))
    fall = g.math("DIVIDE", g.math("SUBTRACT", BENCH, z), SUN.z)
    x0, y0, x1, y1 = SUNLIT
    u = g.math("DIVIDE", g.math("SUBTRACT", g.math("MULTIPLY_ADD", fall, SUN.x, x), x0), x1 - x0)
    v = g.math("DIVIDE", g.math("SUBTRACT", g.math("MULTIPLY_ADD", fall, SUN.y, y), y0), y1 - y0)
    flag = g.math(
        "MULTIPLY", g.math("MULTIPLY", path["Is Shadow Ray"], g.math("GREATER_THAN", aligned, 0.99995)), reads
    )
    return flag, g.put("CombineXYZ", {0: u, 1: v}).outputs[0]


def sun_screen(collection):
    """An unseen pane between the vessels and the sun. Shadow rays cross it once and pick up the traced light."""
    g = Graph("Traced sunlight")
    flag, place = sunward(g)
    picture = image(HERE / "data/glass/sun.exr", data=True)
    picture.pack()
    light = g.put("TexImage", {"Vector": place}, image=picture, extension="EXTEND").outputs[0]
    shader = g.put("BsdfTransparent", {"Color": g.mix(flag, (1.0, 1.0, 1.0), light)}).outputs[0]
    middle = Vector((-0.30, 0.25, 0.92)) - SUN * 0.45
    across = SUN.cross((0, 0, 1)).normalized()
    up = across.cross(SUN)
    corners = [middle + across * a * 0.9 + up * b * 0.6 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    mesh = mesh_from("Traced sunlight", [tuple(c) for c in corners], [(0, 1, 2, 3)])
    mesh.materials.append(g.finish(shader))
    item = add(collection, mesh.name, mesh)
    item.visible_camera = item.visible_diffuse = item.visible_glossy = item.visible_transmission = (
        item.visible_volume_scatter
    ) = False


def liquid_top(name, tint, index):
    """The free surface: air above, liquid below."""
    g = Graph(name)
    geometry, path = g.single("NewGeometry"), g.single("LightPath")
    before = absorption(tint, g, g.math("MULTIPLY", path["Ray Length"], geometry["Backfacing"]))
    clear = g.put("BsdfGlass", {"Color": before, "Roughness": 0.0, "IOR": index}).outputs[0]
    straight = g.math("MAXIMUM", path["Is Shadow Ray"], path["Is Diffuse Ray"])
    return g.finish(g.shade(straight, clear, g.put("BsdfTransparent").outputs[0]))


def bubble(name, tint):
    """Gas in glass, met from the glass side first."""
    g = Graph(name)
    geometry, path = g.single("NewGeometry"), g.single("LightPath")
    before = absorption(tint, g, g.math("MULTIPLY", path["Ray Length"], geometry["Backfacing"]))
    clear = g.put("BsdfGlass", {"Color": before, "Roughness": 0.0, "IOR": GLASS}).outputs[0]
    straight = g.math("MAXIMUM", path["Is Shadow Ray"], path["Is Diffuse Ray"])
    return g.finish(g.shade(straight, clear, g.put("BsdfTransparent").outputs[0]))


def turned_wood(name, dark, light, seed):
    """Solid wood: growth rings around a pith, fibres and pores along the attribute `grain`, wax, wear and dirt."""
    g = Graph(name)
    grain = g.attribute("grain", "Vector")
    axes = g.put("SeparateXYZ", {0: grain}).outputs
    drift = g.noise(grain, (7.0, 26.0, 26.0), 3.0, offset=(seed, 0, 0))
    y = g.math("ADD", axes[1], 0.034)
    z = g.math("ADD", axes[2], 0.021)
    radius = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", y, y), g.math("MULTIPLY", z, z)))
    rings = g.math("FRACT", g.math("MULTIPLY_ADD", radius, 460.0, g.math("MULTIPLY", drift, 3.0)))
    late = g.math("MULTIPLY", g.ramp(rings, 0.25, 0.92), g.ramp(rings, 1.0, 0.95))
    fibre = g.noise(grain, (28.0, 1500.0, 1500.0), 3.0, 0.65, offset=(0, seed, 0))
    pores = g.ramp(g.noise(grain, (70.0, 2800.0, 2800.0), 1.0, offset=(0, 0, seed)), 0.66, 0.74)
    blotch = g.noise(grain, 42.0, 3.0, offset=(seed, seed, 0))
    wear, turning = g.attribute("wear"), g.attribute("turning")
    tone = g.math("ADD", g.math("MULTIPLY", late, 0.62), g.math("MULTIPLY", fibre, 0.55))
    colour = g.mix(g.math("ADD", tone, -0.12, clamp=True), light, dark)
    colour = g.multiply(colour, g.mix(g.ramp(blotch, 0.3, 0.7), (0.62, 0.56, 0.50), (1.0, 1.0, 1.0)))
    colour = g.mix(g.math("MULTIPLY", pores, 0.7), colour, tuple(c * 0.25 for c in dark))
    worn = g.math(
        "MULTIPLY", g.ramp(wear, 0.15, 0.8), g.ramp(g.noise(grain, 260.0, 4.0, offset=(1, seed, 2)), 0.35, 0.65)
    )
    colour = g.mix(g.math("MULTIPLY", worn, 0.55), colour, tuple(min(c * 1.7, 0.6) for c in light))
    grime = g.math("MULTIPLY", g.ramp(wear, -0.1, -0.7), g.ramp(g.noise(grain, 420.0, 4.0), 0.25, 0.55))
    colour = g.mix(g.math("MULTIPLY", grime, 0.85), colour, (0.035, 0.027, 0.020))
    geometry = g.single("NewGeometry")
    up = g.put("SeparateXYZ", {0: geometry["Normal"]}).outputs[2]
    dust = g.math("MULTIPLY", g.ramp(up, 0.3, 1.0), g.ramp(g.noise(geometry["Position"], 330.0, 5.0, 0.65), 0.4, 0.75))
    speck = g.specks(geometry["Position"], 2.6 * MM, 0.5 * MM, 0.16)
    dust = g.math("MAXIMUM", g.math("MULTIPLY", dust, 0.22), g.math("MULTIPLY", speck, g.ramp(up, 0.0, 0.8, 0.0, 0.5)))
    colour = g.mix(dust, colour, (0.42, 0.37, 0.30))
    chatter = g.math("SINE", g.math("MULTIPLY", turning, 2 * math.pi / (0.62 * MM)))
    height = g.math("ADD", g.math("MULTIPLY", chatter, 0.007), g.math("MULTIPLY", fibre, 0.045))
    height = g.math("SUBTRACT", height, g.math("MULTIPLY", pores, 0.06))
    normal = g.put("Bump", {"Strength": 1.0, "Distance": MM, "Height": height}).outputs[0]
    rough = g.math("ADD", g.math("MULTIPLY_ADD", g.noise(grain, 120.0, 4.0), 0.28, 0.27), g.math("MULTIPLY", dust, 0.5))
    shader = g.put(
        "BsdfPrincipled", {"Base Color": colour, "Roughness": rough, "Normal": normal, "Specular IOR Level": 0.5}
    )
    return g.finish(shader.outputs[0])


def matt(name, colour, variation, scale, roughness, bump, translucency=0.0):
    """A dull material with two scales of tone and a grain of `bump` millimetres."""
    g = Graph(name)
    position = g.single("NewGeometry")["Position"]
    broad, fine = g.noise(position, scale / 9, 4.0), g.noise(position, scale, 3.0, 0.65)
    tone = g.math("ADD", g.math("MULTIPLY", broad, 0.55), g.math("MULTIPLY", fine, 0.55))
    shown = g.mix(
        g.ramp(tone, 0.32, 0.78),
        tuple(c * (1 - variation) for c in colour),
        tuple(min(c * (1 + variation), 0.75) for c in colour),
    )
    normal = g.put("Bump", {"Strength": 1.0, "Distance": MM, "Height": g.math("MULTIPLY", fine, bump)}).outputs[0]
    shader = g.put("BsdfPrincipled", {"Base Color": shown, "Roughness": roughness, "Normal": normal}).outputs[0]
    if translucency:
        shader = g.shade(translucency, shader, g.put("BsdfTranslucent", {"Color": shown}).outputs[0])
    return g.finish(shader)


def quicksilver(name, tint):
    """Mercury against glass (attribute `wet` above zero) or air, with a skin of dross on the free surface."""
    g = Graph(name)
    geometry, path = g.single("NewGeometry"), g.single("LightPath")
    against = g.math("GREATER_THAN", g.attribute("wet"), 0.0)
    before = absorption(tint, g, g.math("MULTIPLY", path["Ray Length"], against))
    skin = g.math(
        "MULTIPLY", g.ramp(g.noise(geometry["Position"], 900.0, 5.0, 0.7), 0.56, 0.74), g.math("SUBTRACT", 1.0, against)
    )
    colour = g.multiply(before, g.mix(g.math("MULTIPLY", skin, 0.35), (0.75, 0.74, 0.72), (0.30, 0.29, 0.28)))
    rough = g.math("MULTIPLY_ADD", skin, 0.35, 0.02)
    return g.finish(g.put("BsdfAnisotropic", {"Color": colour, "Roughness": rough}).outputs[0])


# ---------------------------------------------------------------- objects


def finger(skin, k, angle, turn):
    """Frame for print_mark on ring k at `angle` degrees, with the finger turned from the axis by `turn`."""
    segments = skin.points.shape[1]
    j = round(angle / 360 * segments)
    centre = Vector(skin.points[k, j % segments])
    along = Vector(skin.points[k + 6, j % segments] - skin.points[k - 6, j % segments]).normalized()
    around = Vector(skin.points[k, (j + 5) % segments] - skin.points[k, (j - 5) % segments])
    around = (around - along * around.dot(along)).normalized()
    across = around * math.cos(turn) + along * math.sin(turn)
    return centre, across, along * math.cos(turn) - around * math.sin(turn)


def ring_at(skin, height):
    """Index of the outer ring at `height` metres above the vessel's foot, before forming."""
    start = int(np.argmin(np.where(skin.outside[:, 0] > 0.5, skin.z[:, 0], 9)))
    return start + int(np.argmin(np.abs(skin.z[start : skin.lip, 0] - height)))


def trail(skin, angle, top, bottom, width, rng):
    """Mask of a drip running down the outside from ring height `top` to `bottom` (metres), ending in a bead."""
    centre = angle + 0.10 * np.sin(skin.z * 41 + rng.uniform(0, 6)) + 0.05 * np.sin(skin.z * 117)
    across = np.angle(np.exp(1j * (skin.theta - centre))) * np.maximum(skin.r, 4 * MM)
    run = (skin.z - bottom) / (top - bottom)
    half = (
        width
        * (0.55 + 0.5 * smooth(run, 0.12, 0.0) + 0.45 * smooth(run, 0.86, 1.0))
        * (1 + 0.15 * np.sin(skin.z * 310))
    )
    end = np.sqrt(across**2 + np.maximum(bottom + half - skin.z, 0) ** 2)
    return (
        smooth(half - end, -0.25 * width, 0.45 * width)
        * (skin.z < top)
        * (skin.z > bottom - width)
        * smooth(skin.outside, 0.4, 0.9)
    )


def flask(collection):
    """Long-necked bottle of forest glass, 28 cm, mould-ribbed and twisted, with a finger of lamp oil."""
    rng = np.random.default_rng(1401)
    outer: list[tuple[float, float]] = [
        (0, 25),
        (6, 24),
        (14, 19.5),
        (24, 10),
        (32, 3),
        (38, 0.4),
        (43, 0.2),
        (48, 3),
        (53, 12),
        (56.5, 28),
        (57, 44),
        (54, 62),
        (46, 80),
        (34, 94),
        (23, 106),
    ]
    outer += [
        (16.5, 120),
        (13.2, 140),
        (11.6, 165),
        (10.8, 190),
        (10.6, 215),
        (11, 240),
        (12.2, 258),
        (14.6, 270),
        (17.4, 277),
        (18.8, 279.8),
    ]
    inner = [
        (16.8, 280.4),
        (14.6, 276.6),
        (12.3, 268.6),
        (10.2, 257),
        (9.1, 240),
        (8.7, 215),
        (8.8, 190),
        (9.5, 165),
        (11, 140),
        (14.1, 120.4),
        (20.2, 106.5),
        (31.1, 94),
    ]
    inner += [
        (43.6, 80),
        (51.7, 62),
        (54.7, 44),
        (54, 29),
        (50.2, 15.6),
        (44.4, 8.6),
        (38, 7),
        (31, 9.8),
        (23, 16.4),
        (14, 25.6),
        (6, 29.8),
        (0, 30.6),
    ]
    skin = Skin([*outer, (18.2, 281.4), *inner], len(outer), 320, 1.15)
    theta, s, z = skin.theta, skin.s, skin.z
    slow = ripple(rng, theta, skin.level, 14, 3, (0.05, 0.16))
    mid_out, mid_in = ripple(rng, theta, s, 26, 9, (0.018, 0.06)), ripple(rng, theta, s, 26, 9, (0.018, 0.06))
    fine = ripple(rng, theta, s, 30, 30, (0.005, 0.015))
    # Sixteen ribs from the mould, twisted by the blower and almost blown out over the belly.
    ribs = (
        np.cos(16 * theta + z * 34)
        * (0.10 + 0.30 * smooth(z, 0.05, 0.13))
        * smooth(z, 0.27, 0.235)
        * smooth(z, 0.004, 0.02)
    )
    drip = trail(skin, math.radians(-52), 0.2795, 0.118, 2.1 * MM, rng)
    # A trail of glass wound twice around the neck below the lip.
    wound = 0.0
    for turn in range(-1, 3):
        height = 0.2475 + 0.0042 * ((theta + 1.1) % (2 * math.pi) / (2 * math.pi) + turn) + 0.0006 * np.sin(3 * theta)
        if turn in (0, 1):
            wound = wound + np.exp(-(((z - height) / (1.25 * MM)) ** 2))
    pontil = smooth(skin.r, 9 * MM, 6 * MM) * (z < 0.028) * ripple(rng, theta, s, 30, 14, (0.0015, 0.005))
    outside = skin.outside
    push = outside * (
        0.11 * mid_out + 0.012 * fine + ribs + 0.36 * drip + 1.35 * wound * (0.9 + 0.12 * mid_out) + 0.5 * pontil
    )
    push = (push + (1 - outside) * (0.10 * mid_in + 0.25 * ribs) + 0.40 * slow * skin.sheet) * MM
    lip = 0.8 * MM * np.cos(theta - 0.7) + 0.35 * MM * np.cos(3 * theta + 2)
    skin.form(push, lip * smooth(z, 0.262, 0.279), oval=(0.012, 0.6), lean=(0.016, -0.007), sway=1.3 * MM).settle(FLASK)
    level = BENCH + 0.0335
    rise = 2.2 * MM
    prints = [
        finger(skin, ring_at(skin, 0.156), 299, 0.5),
        finger(skin, ring_at(skin, 0.180), 283, 0.35),
        finger(skin, ring_at(skin, 0.085), 265, -0.5),
        finger(skin, ring_at(skin, 0.052), 309, 0.9),
    ]
    material = glass("Forest glass, flask", FOREST, (*OIL, 0.05), dust=1.0, prints=prints, stain=(0.62, 0.36, 0.08))
    vessel(collection, "Flask", skin, material, wet=level + rise, drip=drip)
    surface(collection, "Flask oil", skin.contact(level + rise), level, rise, 1.9 * MM, liquid_top("Lamp oil", *OIL))
    seeds(collection, "Flask seeds", skin, rng, 420, 0.17, 1.8, bubble("Gas, flask", FOREST), blisters=7)


def beaker(collection):
    """Prunted beaker with a pinched foot ring and a thread below the cupped lip, a third full of wine."""
    rng = np.random.default_rng(1388)
    outer = [
        (0, 15),
        (6, 14.4),
        (14, 10),
        (22, 4.6),
        (28, 1.6),
        (33, 0.5),
        (36.5, 0.2),
        (38, 2),
        (37.4, 5),
        (35.6, 8),
        (35.4, 12),
        (36.6, 22),
        (38.4, 36),
        (39, 48),
    ]
    outer += [(38.2, 60), (36, 70), (34.8, 76), (35.4, 80.5), (38.3, 88.5), (41.2, 97), (43, 104.5), (43.6, 107.4)]
    inner = [
        (41.9, 107.5),
        (40.9, 104),
        (39.1, 97),
        (36.3, 88.5),
        (33.3, 80.5),
        (32.6, 76),
        (33.7, 70),
        (35.8, 60),
        (36.5, 48),
        (35.7, 36),
        (33.6, 22),
        (31.4, 13.5),
    ]
    inner += [(27, 8.4), (21.6, 9), (14, 14.4), (6, 19), (0, 19.8)]
    skin = Skin([*outer, (42.8, 108.6), *inner], len(outer), 448, 0.65)
    theta, s, z = skin.theta, skin.s, skin.z
    slow = ripple(rng, theta, skin.level, 12, 3, (0.04, 0.12))
    mid_out, mid_in = ripple(rng, theta, s, 26, 10, (0.014, 0.05)), ripple(rng, theta, s, 26, 10, (0.014, 0.05))
    fine = ripple(rng, theta, s, 30, 34, (0.004, 0.012))
    outside = smooth(skin.outside, 0.5, 1.0)
    raised, pulled = 0.0, 0.0
    for row, height in enumerate((20.5, 38.0, 55.0)):
        for n in range(8):
            angle = (n + 0.5 * (row % 2)) * math.pi / 4 + rng.normal(0, 0.06) + 0.2
            middle, size = (height + rng.normal(0, 1.2)) * MM, rng.uniform(8.6, 11.4) * MM
            u = np.angle(np.exp(1j * (theta - angle))) * np.maximum(skin.r, 0.02) / size
            v = (z - middle) / (size * rng.uniform(0.86, 0.98))
            u = u + rng.normal(0, 0.08) * v
            away = np.sqrt(u * u + v * v)
            blob = 0.62 * np.clip(1 - away**2.6, 0, 1) ** 0.6 + 0.55 * np.clip(1 - away, 0, 1) ** 1.3
            blob = blob * (1 + 0.10 * np.cos(3 * np.arctan2(v, u) + rng.uniform(0, 6)) * away)
            # The iron leaves a drawn point, bent upwards and to one side.
            aside, lift = rng.normal(0, 0.13), rng.normal(0.12, 0.10)
            tip = np.exp(-(((u - aside) ** 2 + (v - lift) ** 2) / rng.uniform(0.030, 0.075)))
            raised = raised + blob * rng.uniform(2.5, 3.7) + tip * rng.uniform(1.2, 3.8)
            pulled = pulled + tip * rng.uniform(1.4, 2.6)
    thread = (
        np.exp(-(((z - 0.0768 - 0.0006 * np.sin(theta * 2 + 1) - 0.0003 * np.sin(theta * 5)) / (1.3 * MM)) ** 2)) * 1.5
    )
    pinch = np.maximum(
        0.5 + 0.5 * np.cos(25 * theta + 0.9 * np.sin(2 * theta) + 0.8 * np.sin(5 * theta + 2) + 90 * (z - 0.003)), 0
    )
    foot = (
        np.exp(-np.square(np.square((z - 0.0032) / (2.9 * MM))))
        * smooth(skin.r, 0.030, 0.0365)
        * (0.7 + (2.3 + 0.7 * np.sin(3 * theta + 1) + 0.5 * np.sin(7 * theta)) * pinch**0.8)
    )
    drip = trail(skin, math.radians(-118), 0.1072, 0.0815, 1.7 * MM, rng)
    pontil = smooth(skin.r, 8 * MM, 5.5 * MM) * (z < 0.0175) * ripple(rng, theta, s, 30, 14, (0.0015, 0.005))
    calm = smooth(z, 0.10, 0.09)
    push = outside * (0.07 * mid_out + 0.012 * fine + raised + thread + foot + 0.22 * drip + 0.4 * pontil)
    push = (push + (1 - outside) * 0.08 * mid_in + 0.40 * slow * skin.sheet * (0.4 + 0.6 * calm)) * MM
    lip = (0.7 * np.cos(theta + 2.0) + 0.3 * np.cos(3 * theta)) * MM * smooth(z, 0.08, 0.107)
    skin.form(push, outside * pulled * MM + lip, oval=(0.014, 2.0), lean=(-0.012, 0.010)).settle(BEAKER)
    level, rise = BENCH + 0.0405, 2.0 * MM
    prints = [finger(skin, ring_at(skin, 0.090), 262, 0.7), finger(skin, ring_at(skin, 0.094), 233, 0.4)]
    material = glass("Forest glass, beaker", BLUISH, (*WINE, 0.034), dust=0.6, prints=prints, stain=(0.60, 0.16, 0.14))
    vessel(collection, "Beaker", skin, material, wet=level + rise, drip=drip)
    surface(collection, "Beaker wine", skin.contact(level + rise), level, rise, 2.1 * MM, liquid_top("Red wine", *WINE))
    seeds(collection, "Beaker seeds", skin, rng, 260, 0.15, 1.2, bubble("Gas, beaker", BLUISH), blisters=4)


def lathe_piece(points, segments, step, chips, rng):
    """A turned solid from an (r, z) profile in mm. Returns points and the wear and turning attributes."""
    rz, _ = curve(np.asarray(points, float) * MM, step * MM)
    rz[:, 0] = np.maximum(rz[:, 0], 0)
    tangent = np.gradient(rz, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    s = np.arange(len(rz))[:, None] * step * MM
    heading = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    bend = np.gradient(heading) / step
    bend = np.convolve(np.pad(bend, 4, "edge"), np.ones(9) / 9, "valid")[:, None]
    theta = np.arange(segments)[None] * 2 * math.pi / segments
    dents = ripple(rng, theta, s, 24, 9, (0.008, 0.03))
    broken = np.clip(ripple(rng, theta, s, 30, 24, (0.004, 0.02)) - 1.5, 0, 1.4) * np.clip(bend * 3, 0, 1)
    d = (0.05 * dents - chips * broken) * MM
    r = np.maximum(rz[:, 0:1] + tangent[:, 1:2] * d, 0)
    z = rz[:, 1:2] - tangent[:, 0:1] * d
    skin = np.stack(np.broadcast_arrays(r * np.cos(theta), r * np.sin(theta), z), axis=2).astype(float)
    return (
        skin,
        np.broadcast_to(np.clip(bend * 2.2 + 0.8 * broken, -1, 1), skin.shape[:2]),
        np.broadcast_to(s, skin.shape[:2]),
    )


def frame_mesh(name, pieces, material):
    """One mesh of lathed pieces: (points, wear, turning, grain coordinates)."""
    solids = [capped(points) for points, *_ in pieces]
    vertices, quads, triangles = join(solids)
    shapes = [p[0].shape[:2] for p in pieces]
    values = {
        "wear": np.concatenate([cap_values(p[1], shape) for p, shape in zip(pieces, shapes, strict=True)]),
        "turning": np.concatenate([cap_values(p[2], shape) for p, shape in zip(pieces, shapes, strict=True)]),
        "grain": np.vstack([capped(p[3])[0] for p in pieces]),
    }
    mesh = mesh_from(name, vertices, quads, triangles, values)
    mesh.materials.append(material)
    return mesh


def hourglass(collection):
    """Two blown bulbs bound at the waist with waxed thread, in a turned frame of four spindles; sand running."""
    rng = np.random.default_rng(1410)
    x0, y0 = HOURGLASS
    turn = math.radians(17)
    base = np.array([x0, y0, BENCH])
    waist, top = 0.0855, 0.171

    def place(points):
        """Turn, lean by a hair and stand on the bench."""
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        x, y = x * math.cos(turn) - y * math.sin(turn) + 0.006 * z, x * math.sin(turn) + y * math.cos(turn) + 0.004 * z
        return np.stack([x, y, z], axis=-1) + base

    # Frame.
    disc = [
        (0, 0.8),
        (20, 0.7),
        (38, 0.1),
        (42, 0),
        (44.6, 0.8),
        (45.6, 2.6),
        (45.0, 4.4),
        (43.2, 5.2),
        (43.0, 6.2),
        (43.9, 7.4),
        (43.4, 9.2),
        (41.6, 10.6),
        (40.2, 11.2),
        (39.8, 12.2),
        (38.6, 12.5),
    ]
    disc += [(32.5, 12.4), (31.6, 12.0), (31.2, 10.6), (29.8, 10.2), (15, 10.1), (0, 10.1)]
    pieces = []
    for number in range(2):
        points, wear, turning = lathe_piece(disc, 160, 0.5, 0.55, rng)
        points[..., 2] += 0.35 * MM * (points[..., 0] / 0.045) ** 2 * (1 if number else 0.0)
        if number:
            points = points * np.array([1, -1, -1]) + np.array([0, 0, top])
        grain = points + np.array([0.3 * number, 0.012 * number, 0.02 * number])
        pieces.append((place(points), wear, turning, grain))
    spindle = [
        (0, 9),
        (2.6, 9),
        (2.7, 12.2),
        (4.3, 12.5),
        (5.3, 14),
        (5.2, 16),
        (3.9, 17.4),
        (3.4, 18.6),
        (4.4, 20),
        (4.4, 21.4),
        (3.2, 23),
        (3.0, 27),
        (3.6, 36),
        (4.6, 48),
        (5.0, 57),
        (4.5, 65),
        (3.5, 71),
    ]
    spindle += [(3.1, 75.5), (3.9, 77.2), (4.0, 78.8), (3.2, 80.2), (4.4, 82), (5.5, 84.2)]
    spindle += [(r, 171 - z) for r, z in reversed(spindle)]
    for number in range(4):
        jitter = [(max(r + rng.normal(0, 0.10), 0) if r else 0, z) for r, z in spindle]
        points, wear, turning = lathe_piece(jitter, 32, 0.5, 0.30, rng)
        angle = math.pi / 2 * number + math.pi / 4 + rng.normal(0, 0.02)
        lean = rng.normal(0, 0.0045, 2)
        grain = points[..., [2, 0, 1]] + np.array([0.21 * number, 0.017 * number, 0.4])
        points[..., 0] += 0.0368 * math.cos(angle) + lean[0] * (points[..., 2] - waist)
        points[..., 1] += 0.0368 * math.sin(angle) + lean[1] * (points[..., 2] - waist)
        pieces.append((place(points), wear, turning, grain))
    add(
        collection,
        "Hourglass frame",
        frame_mesh(
            "Hourglass frame", pieces, turned_wood("Turned pearwood", (0.085, 0.036, 0.016), (0.27, 0.135, 0.062), 5.0)
        ),
    )

    # Bulbs. The profile hangs from the waist: z=0 at the plate, 74 mm at the mouth.
    outer = [
        (0, 0.5),
        (8, 0.3),
        (14.5, 1.2),
        (21.5, 5.6),
        (27, 14),
        (29.2, 26),
        (27.6, 38),
        (22.6, 49),
        (15.6, 58),
        (9.6, 64.8),
        (6.4, 69.4),
        (5.7, 73.6),
    ]
    inner = [
        (3.6, 73.5),
        (3.4, 69.6),
        (6.9, 64.2),
        (13.8, 56.8),
        (21.2, 47.9),
        (26.3, 37.5),
        (27.8, 26),
        (25.6, 14.8),
        (20.4, 7.2),
        (13.6, 3.1),
        (6, 2.2),
        (0, 2.2),
    ]
    gas = bubble("Gas, hourglass", PALE)
    clear = glass("Pale glass, hourglass", PALE, dust=0.55)
    sand = matt("Hourglass sand", (0.50, 0.36, 0.23), 0.42, 5200.0, 0.85, 0.30)
    for upper in (False, True):
        skin = Skin([*outer, (4.6, 74.2), *inner], len(outer), 176, 0.85)
        theta, s = skin.theta, skin.s
        wobble = 0.30 * ripple(rng, theta, skin.level, 14, 3, (0.03, 0.09))
        push = (
            wobble * skin.sheet
            + skin.outside * 0.10 * ripple(rng, theta, s, 24, 9, (0.01, 0.04))
            + (1 - skin.outside) * 0.10 * ripple(rng, theta, s, 24, 9, (0.01, 0.04))
        )
        neck = smooth(skin.z, 0.066, 0.05)
        skin.form(push * MM * neck, oval=(0.016 if upper else -0.012, 1.0 + upper))
        fit = (0.0745 / 0.0742, 0.0112)
        points = skin.points * np.array([1, 1, fit[0]]) + np.array([0, 0, fit[1]])
        if upper:
            points = points * np.array([1, -1, -1]) + np.array([0, 0, 2 * waist])
        skin.points = place(points)
        name = "upper" if upper else "lower"
        vessel(collection, f"Hourglass {name} bulb", skin, clear)
        seeds(collection, f"Hourglass {name} seeds", skin, rng, 90, 0.13, 1.4, gas)
        heap(collection, f"Hourglass {name} sand", skin, rng, sand, upper, place(np.array([0, 0, waist])))
    binding(collection, place(np.array([0.0, 0.0, waist])), rng)


def heap(collection, name, skin, rng, material, upper, axis):
    """Sand in a bulb: a heap under the stream below, a funnel sinking towards the waist above."""
    # The inner wall from its pole at the plate to the mouth, kept a grain's width inside the glass.
    inner = skin.points[skin.lip + 4 :][::-1]
    centre = np.append(axis[:2], 0)
    inner = np.where(np.array([True, True, False]), centre + (inner - centre) * 0.993, inner)
    segments = inner.shape[1]
    if upper:
        inner = inner[::-1]
        inner = inner[inner[..., 2].mean(axis=1) > axis[2] + 0.002]
        edge, middle = axis[2] + 0.0405, axis[2] + 0.0265
    else:
        inner = inner.copy()
        inner[..., 2] += 0.0002
        edge, middle = BENCH + 0.0335, BENCH + 0.0490
    rows = int(np.argmax(inner[..., 2].mean(axis=1) > edge))
    side = inner[:rows]
    ring = side[-1].copy()
    theta = skin.theta[0]
    t = np.linspace(1, 0, 60)[1:, None]
    slope = 1 - np.sqrt(t**2 + 0.004)
    lift = (middle - ring[:, 2]) * slope / slope.max()
    grains = 0.16 * ripple(rng, theta[None], t * 0.026, 30, 30, (0.002, 0.008)) + 0.30 * ripple(
        rng, theta[None], t * 0.026, 14, 5, (0.01, 0.03)
    )
    top = np.empty((len(t), segments, 3))
    top[..., :2] = axis[:2] + (ring[None, :, :2] - axis[:2]) * t[..., None]
    top[..., 2] = ring[None, :, 2] + lift + grains * MM * smooth(1 - t, 0, 0.15) * smooth(t, 0, 0.08)
    points = np.concatenate([side, top])
    points[0] = points[0].mean(axis=0)
    points[-1] = points[-1].mean(axis=0)
    vertices, quads, triangles = capped(points, flip=upper)
    mesh = mesh_from(name, vertices, quads, triangles)
    mesh.materials.append(material)
    add(collection, name, mesh)
    if upper:
        return
    # The falling thread of sand and grains that bounced off the heap.
    count = 900
    drop = rng.uniform(0, 1, count) ** 0.8
    spread = (0.22 + 0.32 * drop) * MM * np.sqrt(rng.uniform(0, 1, count))
    angle = rng.uniform(0, 2 * math.pi, count)
    centres = np.stack(
        [
            axis[0] + spread * np.cos(angle),
            axis[1] + spread * np.sin(angle),
            axis[2] + 0.004 - drop * (axis[2] + 0.004 - middle),
        ],
        axis=1,
    )
    stray = 260
    out = rng.uniform(0.2, 0.95, stray)
    k = np.clip(((1 - out) * (len(t) - 1)).astype(int), 0, len(t) - 1)
    centres = np.vstack([centres, top[k, rng.integers(0, segments, stray)] + np.array([0, 0, 0.0001])])
    size = rng.uniform(0.09, 0.17, len(centres))[:, None, None] * MM
    turned = np.linalg.qr(rng.normal(size=(len(centres), 3, 3)))[0]
    mesh = scatter(
        "Hourglass falling sand", ball(0), centres, turned * size * rng.uniform(0.7, 1.2, (len(centres), 3, 1))
    )
    mesh.materials.append(material)
    add(collection, mesh.name, mesh)


def binding(collection, centre, rng):
    """The joint: a lump of dark wax wound with linen thread, tied off with a loose end."""
    lump = [(0, -9), (5.6, -9), (6.6, -8.4), (7.4, -6), (7.7, -2), (7.5, 2), (7.7, 5), (6.9, 8), (5.8, 9.2), (0, 9.2)]
    rz, _ = curve(np.array(lump) * MM, 0.35 * MM)
    theta = np.arange(96)[None] * 2 * math.pi / 96
    s = np.arange(len(rz))[:, None] * 0.35 * MM
    r = np.maximum(
        rz[:, 0:1] + 0.33 * MM * ripple(rng, theta, s, 24, 6, (0.006, 0.02)) * smooth(rz[:, 0:1], 0.003, 0.006), 0
    )
    points = np.stack(np.broadcast_arrays(r * np.cos(theta), r * np.sin(theta), rz[:, 1:2]), axis=2) + centre
    vertices, quads, triangles = capped(points)
    mesh = mesh_from("Hourglass wax", vertices, quads, triangles)
    mesh.materials.append(matt("Dark wax", (0.115, 0.070, 0.032), 0.35, 1400.0, 0.42, 0.05))
    add(collection, mesh.name, mesh)

    cords = []
    for layer, (turns, low, high, radius, gauge) in enumerate(
        ((11.3, -6.4, 6.2, 7.75, 0.52), (6.4, 4.6, -4.4, 8.55, 0.50))
    ):
        a = np.linspace(0, turns * 2 * math.pi, int(turns * 70)) + layer * 2.2
        height = (
            np.interp(np.linspace(0, 1, len(a)), [0, 1], [low, high])
            + 0.28 * np.sin(a * 0.37 + layer)
            + 0.16 * np.sin(a * 1.9)
        )
        radii = radius + 0.16 * np.sin(a * 0.71 + 1) + 0.10 * np.sin(a * 2.3)
        path = np.stack([radii * np.cos(a), radii * np.sin(a), height], axis=1) * MM + centre
        cords.append(tube(path, gauge * MM, 12, 2, 1.7 * MM))
    # Knot and tail, towards the camera.
    knot = math.radians(-70)
    out, side = np.array([math.cos(knot), math.sin(knot), 0]), np.array([-math.sin(knot), math.cos(knot), 0])
    a = np.linspace(0, 2 * math.pi, 90)
    loop = (
        (np.sin(a) + 2 * np.sin(2 * a))[:, None] * side * 0.62
        + (np.cos(a) - 2 * np.cos(2 * a))[:, None] * np.array([0, 0, 0.62])
        + (-np.sin(3 * a))[:, None] * out * 0.55
    )
    cords.append(tube(centre + out * 9.1 * MM + loop * MM, 0.5 * MM, 12, 2, 1.7 * MM))
    for ends in (
        [(9.2, 0, 0), (10.0, 1.6, -1.5), (10.4, 3.0, -4.6), (10.0, 3.9, -9), (10.6, 3.6, -13.5), (11.4, 4.4, -16.5)],
        [(9.2, 0, 0), (10.4, -1.5, 0.6), (11.4, -3.2, -0.6), (11.6, -4.6, -3.4)],
    ):
        path, _ = curve([o * out + a * side + np.array([0, 0, h]) for o, a, h in ends], 0.12)
        cords.append(tube(centre + path * MM, np.linspace(0.5, 0.42, len(path)) * MM, 12, 2, 1.7 * MM))
    vertices, quads, triangles = join([capped(c, flip=False) for c in cords])
    mesh = mesh_from("Hourglass thread", vertices, quads, triangles)
    mesh.materials.append(matt("Waxed linen thread", (0.36, 0.27, 0.16), 0.45, 2600.0, 0.72, 0.10))
    add(collection, mesh.name, mesh)


def phial(collection):
    """Small bottle of quicksilver for fire gilding, its mouth tied over with parchment."""
    rng = np.random.default_rng(1399)
    outer = [
        (0, 4.5),
        (4, 4),
        (8, 1.4),
        (11, 0.3),
        (13.5, 0.4),
        (15.6, 2.6),
        (16.6, 8),
        (16.7, 18),
        (16.4, 27),
        (14.6, 33),
        (10.2, 38),
        (7.4, 42),
        (6.7, 47),
        (7.4, 51),
        (9.4, 53.6),
        (10.2, 54.8),
    ]
    inner = [
        (8.6, 55.4),
        (6.4, 53),
        (5.1, 50),
        (4.8, 46.5),
        (5.3, 42.2),
        (8, 38),
        (12.6, 32.4),
        (14.6, 26.5),
        (15, 18),
        (14.8, 8.6),
        (13.6, 4.4),
        (11, 3.2),
        (8, 4.2),
        (4, 6.4),
        (0, 6.9),
    ]
    skin = Skin([*outer, (9.6, 56), *inner], len(outer), 176, 0.6)
    theta, s, z = skin.theta, skin.s, skin.z
    push = 0.26 * ripple(rng, theta, skin.level, 12, 3, (0.02, 0.06)) * skin.sheet + skin.outside * 0.13 * ripple(
        rng, theta, s, 24, 9, (0.008, 0.03)
    )
    push = push + (1 - skin.outside) * 0.13 * ripple(rng, theta, s, 24, 9, (0.008, 0.03))
    skin.form(
        push * MM, 0.4 * MM * np.cos(theta) * smooth(z, 0.045, 0.054), oval=(0.02, 0.4), lean=(0.022, 0.012)
    ).settle(PHIAL)
    level, rise = BENCH + 0.0215, -1.5 * MM
    vessel(
        collection,
        "Phial",
        skin,
        glass("Forest glass, phial", SMALL, dust=0.9, prints=[finger(skin, ring_at(skin, 0.02), 267, 0.3)]),
    )
    seeds(collection, "Phial seeds", skin, rng, 70, 0.13, 1.0, bubble("Gas, phial", SMALL))

    # The metal overlaps the glass by two hundredths of a millimetre: light reaches it through glass alone.
    rim = skin.contact(level + rise)
    centre = np.append(rim[:, :2].mean(axis=0), level)
    below = skin.points[skin.lip :]
    start = int(np.argmax(below[..., 2].max(axis=1) < level + rise))
    walls = below[start:][::-1].copy()
    away = walls - centre
    away[..., 2] = 0
    walls += (
        away
        / np.maximum(np.linalg.norm(away, axis=2, keepdims=True), 1e-6)
        * 0.00002
        * smooth(np.linalg.norm(away, axis=2, keepdims=True), 0, 0.004)
    )
    walls[..., 2] -= 0.00002
    t = (1 - np.linspace(0, 1, 40)[:, None]) ** 0.7
    reach = np.linalg.norm(rim[:, :2] - centre[:2], axis=1)
    top = centre + t[..., None] * (rim - centre)[None]
    top[..., 2] = level + rise * np.exp(-(1 - t) * reach[None] / (1.9 * MM))
    points = np.concatenate([walls, top])
    vertices, quads, triangles = capped(points)
    against = cap_values(np.where(np.arange(len(points))[:, None] < len(walls), 1.0, -1.0), points.shape[:2])
    mesh = mesh_from("Quicksilver", vertices, quads, triangles, {"wet": against})
    mesh.materials.append(quicksilver("Quicksilver", SMALL))
    add(collection, mesh.name, mesh)

    # Parchment cap, pleated where the thread draws it in under the lip.
    theta = np.arange(300)[None] * 2 * math.pi / 300
    cap = [
        (0, 57.4),
        (5, 57.2),
        (9, 56.7),
        (10.6, 55.6),
        (10.7, 53.6),
        (9.2, 50.8),
        (8.2, 48.6),
        (8.3, 47.2),
        (9.6, 45.2),
        (11.4, 42.6),
        (12.8, 40.6),
    ]
    rz, index = curve(np.array(cap) * MM, 0.35 * MM)
    drawn = smooth(index, 3.2, 6.2)[:, None]
    flare = smooth(index, 7.0, 10.0)[:, None]
    pleats = np.cos(17 * theta + 0.9 * np.sin(2 * theta) + 0.7 * np.sin(5 * theta + 1)) * (0.42 * drawn + 1.35 * flare)
    creases = ripple(rng, theta, np.arange(len(rz))[:, None] * 0.35 * MM, 24, 8, (0.006, 0.02)) * 0.16
    r = rz[:, 0:1] + (pleats + creases * smooth(rz[:, 0:1], 0, 0.004)) * MM * smooth(rz[:, 0:1], 0, 0.009)
    z = (
        rz[:, 1:2]
        + (creases * 0.8 + flare * (1.3 * np.sin(2 * theta + 1) + 0.9 * np.sin(5 * theta) + 0.5 * np.sin(11 * theta)))
        * MM
    )
    lean = np.array([0.022, 0.012])
    sheet = np.stack(np.broadcast_arrays(r * np.cos(theta), r * np.sin(theta), z), axis=2)
    sheet[..., :2] += lean * sheet[..., 2:3]
    sheet += np.array([*PHIAL, BENCH])
    under = (
        sheet[::-1]
        - np.stack([np.cos(theta) + 0 * r, np.sin(theta) + 0 * r, 0 * r], axis=2) * 0.00022
        - np.array([0, 0, 0.00018])
    )
    points = np.concatenate([sheet, under])
    vertices, quads, triangles = capped(points, flip=True)
    mesh = mesh_from("Phial cap", vertices, quads, triangles)
    mesh.materials.append(matt("Parchment", (0.56, 0.46, 0.31), 0.25, 900.0, 0.6, 0.06, translucency=0.3))
    add(collection, mesh.name, mesh)
    a = np.linspace(0, 3.4 * 2 * math.pi, 420)
    height = 48.1 + 0.95 * (a / a[-1] - 0.5) * 2 + 0.15 * np.sin(a * 1.7)
    cord = np.stack(
        [8.75 * np.cos(a) + 0.02 * height, 8.75 * np.sin(a) + 0.01 * height, height], axis=1
    ) * MM + np.array([*PHIAL, BENCH])
    vertices, quads, triangles = capped(tube(cord, 0.42 * MM, 10, 2, 1.5 * MM))
    mesh = mesh_from("Phial thread", vertices, quads, triangles)
    mesh.materials.append(matt("Flax thread", (0.42, 0.33, 0.21), 0.4, 2600.0, 0.75, 0.10))
    add(collection, mesh.name, mesh)


def build(collection):
    flask(collection)
    beaker(collection)
    hourglass(collection)
    phial(collection)
    if CAUSTICS:
        sun_screen(collection)
