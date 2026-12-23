"""A goldsmith's equal-arm balance, cup weights, a weight box, and stones on a folded paper.

Shapes are built in millimetres and scaled to metres by `emit`. The sun comes from behind on the left, so
the left pan and the front of the bench are lit and the right end of the beam is in the window's shadow.
"""

import math
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from kit import add, pbr, principled
from layout import BENCH
from mathutils import Matrix, Vector

TAU = 2 * math.pi
TURN = math.radians(-20)  # heading of the beam
TILT = math.radians(-2.0)  # the right pan, nearer the camera, is the heavier one
PIVOT = Vector((0.410, 0.190, 1.062))
REACH = 108.0  # half the beam, mm
PAN_RADIUS, PAN_DEPTH = 40.0, 9.5


# Shapes


@dataclass
class Shape:
    points: np.ndarray  # (n, 3) in mm
    quads: np.ndarray  # (q, 4)
    tris: np.ndarray  # (t, 3)
    uv: np.ndarray  # (q, 4, 2): fraction around, mm along


def merge(shapes: list[Shape]) -> Shape:
    offsets = np.cumsum([0] + [len(s.points) for s in shapes[:-1]])
    return Shape(
        np.concatenate([s.points for s in shapes]),
        np.concatenate([s.quads + o for s, o in zip(shapes, offsets, strict=True)]),
        np.concatenate([s.tris + o for s, o in zip(shapes, offsets, strict=True)]),
        np.concatenate([s.uv for s in shapes]),
    )


def moved(shape: Shape, matrix: Matrix) -> Shape:
    m = np.array(matrix, np.float64)
    return Shape(shape.points @ m[:3, :3].T + m[:3, 3], shape.quads, shape.tris, shape.uv)


def wobble(points: np.ndarray, size: float, seed: int, waves: int = 18) -> np.ndarray:
    """Smooth noise of about unit variance with features of `size` mm."""
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(waves, 3))
    k *= (TAU / size * rng.uniform(0.5, 1.5, waves) / np.linalg.norm(k, axis=1))[:, None]
    return np.sin(points @ k.T + rng.uniform(0, TAU, waves)).sum(-1) / math.sqrt(waves / 2)


def tube(sections: np.ndarray, loop: bool = False) -> Shape:
    """Skin rings of points (m, n, 3). Open tubes get end caps. Faces point outward."""
    m, n = sections.shape[:2]
    i, j = (a.ravel() for a in np.meshgrid(np.arange(m if loop else m - 1), np.arange(n), indexing="ij"))
    i2, j2 = (i + 1) % m, (j + 1) % n
    quads = np.stack([i * n + j, i * n + j2, i2 * n + j2, i2 * n + j], 1)
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(sections[:, 0], axis=0), axis=1))])
    v0, v1 = along[i], along[np.minimum(i + 1, m - 1)]
    uv = np.stack([np.stack(p, 1) for p in ((j / n, v0), ((j + 1) / n, v0), ((j + 1) / n, v1), (j / n, v1))], 1)
    points, tris = sections.reshape(-1, 3), np.empty((0, 3), int)
    if not loop:
        ring, after, last = np.arange(n), (np.arange(n) + 1) % n, (m - 1) * n
        tris = np.concatenate(
            [
                np.stack([np.full(n, m * n), after, ring], 1),
                np.stack([np.full(n, m * n + 1), last + ring, last + after], 1),
            ]
        )
        points = np.concatenate([points, sections[0].mean(0)[None], sections[-1].mean(0)[None]])
    centred = points - points.mean(0)
    a, b, c = (centred[quads[:, k]] for k in range(3))
    d = centred[quads[:, 3]]
    if np.einsum("ij,ij->i", a, np.cross(b, c) + np.cross(c, d)).sum() < 0:
        quads, tris, uv = quads[:, ::-1], tris[:, ::-1], uv[:, ::-1]
    return Shape(points, quads, tris, uv)


def resample(path: np.ndarray, step: float) -> np.ndarray:
    path = np.asarray(path, np.float64)
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    at = np.linspace(0, along[-1], max(2, round(along[-1] / step) + 1))
    return np.stack([np.interp(at, along, path[:, k]) for k in range(path.shape[1])], 1)


def spline(points, step: float = 0.5) -> np.ndarray:
    """A Catmull-Rom curve through the points, sampled evenly."""
    p = np.asarray(points, np.float64)
    p = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    t = np.linspace(0, 1, 24, endpoint=False)[:, None]
    pieces = [
        0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
        for a, b, c, d in zip(p[:-3], p[1:-2], p[2:-1], p[3:], strict=True)
    ]
    return resample(np.concatenate([*pieces, p[-2:-1]]), step)


def frames(path: np.ndarray, up=(0, 0, 1)) -> tuple[np.ndarray, np.ndarray]:
    """Normals and binormals along a path, carried without twist."""
    tangents = np.gradient(path, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    normal = np.cross(tangents[0], up)
    if np.linalg.norm(normal) < 1e-3:
        normal = np.cross(tangents[0], (0, 1, 0))
    normals = np.empty_like(path)
    for index, tangent in enumerate(tangents):
        normal = normal - tangent * normal.dot(tangent)
        normal = normal / np.linalg.norm(normal)
        normals[index] = normal
    return normals, np.cross(tangents, normals)


def ellipse(n: int, power: float = 2.0) -> np.ndarray:
    """A unit ring; powers above 2 square it off."""
    a = np.linspace(0, TAU, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.sign(c) * abs(c) ** (2 / power), np.sign(s) * abs(s) ** (2 / power)], 1)


def sweep(
    path: np.ndarray, width, height=None, ring: np.ndarray | None = None, up=(0, 0, 1), loop: bool = False, twist=None
) -> Shape:
    """Half widths along the normal and half heights along the binormal, constant or one value per path point.
    `twist` turns the section by an angle at each point."""
    ring = ellipse(16) if ring is None else ring
    normals, binormals = frames(path, up)
    if twist is not None:
        c, d = np.cos(twist)[:, None], np.sin(twist)[:, None]
        normals, binormals = normals * c + binormals * d, binormals * c - normals * d
    width = np.broadcast_to(np.asarray(width, np.float64), len(path))
    height = width if height is None else np.broadcast_to(np.asarray(height, np.float64), len(path))
    offsets = normals[:, None] * (ring[None, :, :1] * width[:, None, None])
    offsets = offsets + binormals[:, None] * (ring[None, :, 1:] * height[:, None, None])
    return tube(path[:, None] + offsets, loop)


def rounded(corners, step: float = 0.35) -> np.ndarray:
    """A profile through (r, z, fillet radius) corners."""
    corners = np.asarray(corners, np.float64)
    out = [corners[0, :2]]
    for before, here, after in zip(corners[:-2], corners[1:-1], corners[2:], strict=True):
        p, a, b = here[:2], before[:2] - here[:2], after[:2] - here[:2]
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        cut = min(here[2], la * 0.48, lb * 0.48)
        s, e = p + a / la * cut, p + b / lb * cut
        t = np.linspace(0, 1, 9)[:, None]
        out.extend((1 - t) ** 2 * s + 2 * t * (1 - t) * p + t**2 * e)
    out.append(corners[-1, :2])
    return resample(np.array(out), step)


def lathe(profile: np.ndarray, segments: int = 128, wear: float = 0.0, seed: int = 0) -> Shape:
    """Turn an (r, z) profile. `wear` is the depth in mm of dents and ovality."""
    angle = np.linspace(0, TAU, segments, endpoint=False)
    r, z = np.maximum(profile[:, 0], 0.02)[:, None], profile[:, 1][:, None]
    points = np.stack([r * np.cos(angle), r * np.sin(angle), np.broadcast_to(z, (len(profile), segments))], -1)
    if wear:
        size = float(profile[:, 0].max())
        amount = wear * (0.6 * wobble(points, size * 2.5, seed) + 0.25 * wobble(points, size * 0.5, seed + 1))
        points[..., :2] *= 1 + (amount / np.maximum(r, size * 0.25))[..., None]
        points[..., 2] += 0.3 * wear * wobble(points, size * 1.8, seed + 2)
    return tube(points)


def slab(half, radius: float, step: float, top=None, bottom=None, front=None) -> Shape:
    """A box with rounded edges. `top` and `bottom` map (x, y), and `front` (x, z), to an offset along the
    face's axis for recesses, stamps and scribed lines."""
    half = np.asarray(half, np.float64)
    lines = []
    for h in half:
        edge = h - radius + radius * np.sin(np.linspace(0, math.pi / 2, 5))
        middle = np.linspace(-(h - radius), h - radius, max(2, round(2 * (h - radius) / step) + 1))
        lines.append(np.concatenate([-edge[:0:-1], middle, edge[1:]]))
    points, quads, count = [], [], 0
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for sign in (-1, 1):
            a, b = np.meshgrid(lines[u], lines[v], indexing="ij")
            p = np.empty((*a.shape, 3))
            p[..., axis], p[..., u], p[..., v] = sign * half[axis], a, b
            inner = np.clip(p, -(half - radius), half - radius)
            away = p - inner
            p = inner + away / np.linalg.norm(away, axis=-1, keepdims=True) * radius
            relief = {(2, 1): top, (2, -1): bottom, (1, -1): front}.get((axis, sign))
            if relief:
                p[..., axis] += relief(p[..., 0], p[..., 3 - axis])
            rows, columns = a.shape
            i, j = (g.ravel() for g in np.meshgrid(np.arange(rows - 1), np.arange(columns - 1), indexing="ij"))
            face = np.stack([i * columns + j, (i + 1) * columns + j, (i + 1) * columns + j + 1, i * columns + j + 1], 1)
            quads.append((face if sign > 0 else face[:, ::-1]) + count)
            points.append(p.reshape(-1, 3))
            count += rows * columns
    points, quads = np.concatenate(points), np.concatenate(quads)
    _, first, index = np.unique(np.round(points, 4), axis=0, return_index=True, return_inverse=True)
    quads = index.reshape(-1)[quads]
    whole = np.array([len(set(q)) == 4 for q in quads.tolist()])
    quads = quads[whole]
    return Shape(points[first], quads, np.empty((0, 3), int), points[first][quads][..., :2] * 0)


def worn(points: np.ndarray, half, depth: float, seed: int) -> np.ndarray:
    """Rub and knock down the edges and corners of a box by up to `depth` mm, unevenly."""
    near = np.clip((abs(points) - (np.asarray(half) - 3.0)) / 3.0, 0, 1) ** 2
    edge = near[:, 0] * near[:, 1] + near[:, 1] * near[:, 2] + near[:, 2] * near[:, 0]
    blunt = 0.45 + 0.35 * wobble(points, 24, seed) + 0.25 * np.maximum(wobble(points, 6, seed + 1) - 0.8, 0)
    return points - np.sign(points) * near * (edge * np.clip(blunt, 0.1, 1.3))[:, None] * depth


def pebble(size, seed: int, rough: float = 0.08, flat: float = 0.0, n: int = 40) -> Shape:
    """An uneven ellipsoid. `flat` raises the underside towards a cabochon's base."""
    polar = np.linspace(0.02, math.pi - 0.02, n)
    ring = ellipse(n * 2)
    unit = np.concatenate(
        [np.sin(polar)[:, None, None] * ring[None], np.broadcast_to(np.cos(polar)[:, None, None], (n, n * 2, 1))], -1
    )
    points = unit * (1 + rough * wobble(unit, 1.9, seed) + rough * 0.25 * wobble(unit, 0.7, seed + 1))[..., None]
    if flat:
        points[..., 2] = np.where(points[..., 2] < 0, points[..., 2] * (1 - flat), points[..., 2])
    return tube(points * np.asarray(size, np.float64))


def hairs(roots: np.ndarray, directions: np.ndarray, lengths: np.ndarray, radius: float, seed: int) -> Shape:
    """Loose fibres as thin three-sided tubes."""
    rng = np.random.default_rng(seed)
    count, steps = len(roots), 6
    t = np.linspace(0, 1, steps)[None, :, None]
    bend = rng.normal(size=(count, 1, 3)) * lengths[:, None, None] * 0.45
    axis = roots[:, None] + directions[:, None] * lengths[:, None, None] * t + bend * t**2 * (1.3 - 0.6 * t)
    angle = np.arange(3) * TAU / 3
    side = np.cross(directions, rng.normal(size=(count, 3)))
    side /= np.linalg.norm(side, axis=1)[:, None]
    other = np.cross(directions, side)
    ring = side[:, None] * np.cos(angle)[None, :, None] + other[:, None] * np.sin(angle)[None, :, None]
    points = axis[:, :, None] + ring[:, None] * radius
    h, i, j = (a.ravel() for a in np.meshgrid(np.arange(count), np.arange(steps - 1), np.arange(3), indexing="ij"))
    base, j2 = h * steps * 3, (j + 1) % 3
    quads = np.stack([base + i * 3 + j, base + i * 3 + j2, base + (i + 1) * 3 + j2, base + (i + 1) * 3 + j], 1)
    return Shape(points.reshape(-1, 3), quads, np.empty((0, 3), int), np.zeros((len(quads), 4, 2)))


def cord(path: np.ndarray, radius: float, pitch: float, seed: int, fuzz: float = 1.6) -> Shape:
    """Three-ply twisted silk with `fuzz` loose fibres per millimetre."""
    rng = np.random.default_rng(seed)
    path = resample(path, 0.24)
    along = np.arange(len(path)) * 0.24
    normals, binormals = frames(path)
    points3 = np.stack([along, along * 0, along * 0], 1)
    swell = 1 + 0.07 * wobble(points3, 9, seed) + 0.04 * wobble(points3, 1.7, seed + 1)
    twist = TAU * along / pitch + 0.5 * wobble(points3, 25, seed + 2)
    shapes = []
    for ply in range(3):
        angle = twist + TAU * ply / 3
        out = normals * np.cos(angle)[:, None] + binormals * np.sin(angle)[:, None]
        shapes.append(sweep(path + out * (radius * 0.55 * swell)[:, None], radius * 0.49 * swell, ring=ellipse(9)))
    count = int(along[-1] * fuzz)
    if count:
        at, angle = rng.integers(0, len(path), count), rng.uniform(0, TAU, count)
        out = normals[at] * np.cos(angle)[:, None] + binormals[at] * np.sin(angle)[:, None]
        lean = np.gradient(path, axis=0)[at] / 0.24
        direction = out * rng.uniform(0.25, 1, count)[:, None] + lean * rng.choice([-1.0, 1.0], count)[:, None]
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        shapes.append(hairs(path[at] + out * radius * 0.85, direction, rng.gamma(2.2, 0.55, count), 0.011, seed + 3))
    return merge(shapes)


def at_rest(x: float, y: float, turn: Matrix, *shapes: Shape) -> Matrix:
    """Place shapes at (x, y) in metres with their lowest point pressed a hair into the bench."""
    r = np.array(turn, np.float64)[2, :3]
    low = min(float((shape.points @ r).min()) for shape in shapes)
    return Matrix.Translation((x, y, BENCH - (low + 0.03) * 0.001)) @ turn


def emit(collection, name: str, shape: Shape, material, matrix: Matrix | None = None, cavity=(12, 0.06)):
    """Create the object. The `cavity` attribute runs from -1 on proud edges to 1 in recesses; the pair sets
    how many smoothing passes measure it and the relief in mm that counts as full."""
    mesh = bpy.data.meshes.new(name)
    q, t = len(shape.quads), len(shape.tris)
    mesh.vertices.add(len(shape.points))
    mesh.vertices.foreach_set("co", (shape.points * 0.001).astype(np.float32).ravel())
    corners = np.concatenate([shape.quads.ravel(), shape.tris.ravel()]).astype(np.int32)
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", corners)
    mesh.polygons.add(q + t)
    mesh.polygons.foreach_set(
        "loop_start", np.concatenate([np.arange(q) * 4, q * 4 + np.arange(t) * 3]).astype(np.int32)
    )
    layer = mesh.uv_layers.new(name="UVMap")
    layer.uv.foreach_set(
        "vector", np.concatenate([shape.uv.reshape(-1, 2), np.zeros((t * 3, 2))]).astype(np.float32).ravel()
    )
    mesh.polygons.foreach_set("use_smooth", np.ones(q + t, bool))
    mesh.update(calc_edges=True)
    if mesh.validate():
        raise ValueError(f"{name}: invalid mesh")
    if cavity:
        passes, full = cavity
        edges = [
            np.stack([faces[:, k], faces[:, (k + 1) % c]], 1)
            for faces, c in ((shape.quads, 4), (shape.tris, 3))
            for k in range(c)
        ]
        edges = np.concatenate(edges)
        a, b, n = edges[:, 0], edges[:, 1], len(shape.points)
        # Neighbouring faces walk a shared edge in opposite directions, so one direction covers both ends.
        weight = np.maximum(np.bincount(a, minlength=n), 1)
        smooth = shape.points
        for _ in range(passes):
            smooth = np.stack([np.bincount(a, smooth[b, k], n) for k in range(3)], 1) / weight[:, None]
        normals = np.empty(n * 3, np.float32)
        mesh.vertex_normals.foreach_get("vector", normals)
        depth = np.einsum("ij,ij->i", smooth - shape.points, normals.reshape(-1, 3)) / full
        depth -= np.median(depth)  # a thin rod is convex all over; only its corners and collars wear
        attribute = mesh.attributes.new("cavity", "FLOAT", "POINT")
        attribute.data.foreach_set("value", np.clip(depth, -1, 1).astype(np.float32))
    mesh.materials.append(material)
    item = add(collection, name, mesh)
    if matrix is not None:
        item.matrix_world = matrix
    return item


# Materials


class Shade:
    """Short names for the shader nodes this part uses. Noise sizes are in mm, in object space."""

    def __init__(self, material, shader):
        self.tree, self.shader = material.node_tree, shader
        self.coordinates = self.node("ShaderNodeTexCoord")

    def node(self, kind: str, **settings):
        node = self.tree.nodes.new(kind)
        for key, value in settings.items():
            setattr(node, key, value)
        return node

    def feed(self, socket, value) -> None:
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def set(self, **inputs) -> None:
        for key, value in inputs.items():
            self.feed(self.shader.inputs[key.replace("_", " ")], value)

    def math(self, operation: str, a, b=0.0, c=0.0):
        node = self.node("ShaderNodeMath", operation=operation)
        for socket, value in zip(node.inputs, (a, b, c), strict=True):
            self.feed(socket, value)
        return node.outputs[0]

    def total(self, *terms):
        """Sum of (socket, weight) pairs and plain numbers."""
        result = sum(t for t in terms if isinstance(t, (int, float)))
        for socket, weight in (t for t in terms if isinstance(t, tuple)):
            result = self.math("MULTIPLY_ADD", socket, weight, result)
        return result

    def step(self, value, low: float, high: float, to=(0.0, 1.0)):
        node = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        for socket, v in zip(node.inputs, (value, low, high, *to), strict=False):
            self.feed(socket, v)
        return node.outputs[0]

    def vector(self, scale, source: str = "Object", rotation=(0.0, 0.0, 0.0)):
        node = self.node("ShaderNodeMapping")
        self.feed(node.inputs["Vector"], self.coordinates.outputs[source])
        node.inputs["Scale"].default_value = scale
        node.inputs["Rotation"].default_value = rotation
        return node.outputs[0]

    def noise(self, size: float, detail: float = 3.0, rough: float = 0.55, vector=None, seed: float = 0.0):
        node = self.node("ShaderNodeTexNoise", noise_dimensions="4D")
        self.feed(node.inputs["Vector"], vector or self.coordinates.outputs["Object"])
        for key, value in (
            ("W", seed),
            ("Scale", 1000 / size if vector is None else 1 / size),
            ("Detail", detail),
            ("Roughness", rough),
        ):
            node.inputs[key].default_value = value
        return node.outputs[0]

    def attribute(self, name: str):
        return self.node("ShaderNodeAttribute", attribute_name=name).outputs[2]

    def ramp(self, value, *stops):
        node = self.node("ShaderNodeValToRGB")
        elements = node.color_ramp.elements
        while len(elements) < len(stops):
            elements.new(0.5)
        for element, (position, colour) in zip(elements, stops, strict=True):
            element.position, element.color = position, (*colour, 1)
        self.feed(node.inputs[0], value)
        return node.outputs[0]

    def mix(self, factor, a, b, blend: str = "MIX"):
        node = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for index, value in ((0, factor), (6, a), (7, b)):
            self.feed(node.inputs[index], (*value, 1) if isinstance(value, tuple) and len(value) == 3 else value)
        return node.outputs[2]

    def bump(self, height, depth: float, normal=None, strength: float = 1.0):
        """`depth` is the relief in mm between heights 0 and 1."""
        node = self.node("ShaderNodeBump")
        node.inputs["Strength"].default_value = strength
        node.inputs["Distance"].default_value = depth * 0.001
        self.feed(node.inputs["Height"], height)
        if normal:
            self.feed(node.inputs["Normal"], normal)
        return node.outputs[0]

    def dust(self, amount: float):
        """0 to `amount` on surfaces that face up, patchy where a cloth has passed."""
        parts = self.node("ShaderNodeSeparateXYZ")
        self.feed(parts.inputs[0], self.node("ShaderNodeNewGeometry").outputs["Normal"])
        patches = self.step(
            self.total((self.noise(11, 5, 0.65, seed=31), 1.0), (self.noise(0.4, 2, 0.6, seed=33), 0.35)), 0.45, 0.95
        )
        return self.math("MULTIPLY", self.step(parts.outputs[2], 0.35, 0.95, (0.0, amount)), patches)

    def scratches(self, size: float = 70.0):
        """Fine and deep scratches, 0 to 1, from the shared map repeated every `size` mm."""
        node = self.node("ShaderNodeTexImage", image=scratch_map(), projection="BOX", projection_blend=0.15)
        self.feed(node.inputs["Vector"], self.vector((1000 / size,) * 3))
        split = self.node("ShaderNodeSeparateColor")
        self.feed(split.inputs[0], node.outputs[0])
        return split.outputs[0], split.outputs[1]


def scratch_map() -> bpy.types.Image:
    """Red holds a fine haze of scratches, green a few deep ones. Drawn once, tiles in both directions."""
    name, size = "scales scratches", 1536
    if name in bpy.data.images:
        return bpy.data.images[name]
    rng = np.random.default_rng(1400)
    pixels = np.zeros((size, size, 4), np.float32)
    pixels[..., 3] = 1
    for channel, count, length, width in ((0, 2600, 190, 1), (1, 170, 300, 2)):
        plane = np.zeros(size * size, np.float32)
        for _ in range(count):
            n = int(rng.gamma(2, length / 2)) + 12
            t = np.arange(n) * 0.7
            heading = rng.uniform(0, TAU) + rng.normal(0, 0.0012) * t
            x = rng.uniform(0, size) + np.cumsum(np.cos(heading)) * 0.7
            y = rng.uniform(0, size) + np.cumsum(np.sin(heading)) * 0.7
            fade = (
                np.sin(np.linspace(0, math.pi, n)) ** 0.5
                * rng.uniform(0.25, 1)
                * np.clip(rng.normal(0.8, 0.25, n), 0, 1)
            )
            for dx in range(width + 1):
                for dy in range(width + 1):
                    ix, iy = np.floor(x).astype(int) + dx, np.floor(y).astype(int) + dy
                    near = np.clip(1.1 - np.hypot(ix - x, iy - y) / width, 0, 1)
                    np.maximum.at(plane, (iy % size) * size + ix % size, (fade * near).astype(np.float32))
        pixels[..., channel] = plane.reshape(size, size)
    image = bpy.data.images.new(name, size, size, alpha=False, is_data=True)
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    image.pack()
    return image


def brass(
    name: str, age: float, seed: float, turned: float = 0.0, scratch: float = 1.0, dusty: float = 0.30, dish=False
):
    """Old brass. `age` 0 is freshly rubbed and 1 is brown all over; `turned` adds lathe rings along z.
    A `dish` is rubbed bright in the middle and browns towards the rim."""
    material, shader = principled(name)
    s = Shade(material, shader)
    broad, middle, fine = (
        s.noise(24, 3, 0.6, seed=seed),
        s.noise(3.6, 5, 0.62, seed=seed + 3),
        s.noise(0.5, 3, 0.6, seed=seed + 7),
    )
    haze, deep = s.scratches()
    tarnish = s.total(
        age - 0.75,
        (s.attribute("cavity"), 0.42),
        (broad, 0.75),
        (middle, 0.62),
        (fine, 0.16),
        (haze, -0.10 * scratch),
        (deep, -0.12 * scratch),
    )
    if dish:
        radius = s.node("ShaderNodeVectorMath", operation="LENGTH")
        s.feed(radius.inputs[0], s.coordinates.outputs["Object"])
        reach = s.total((radius.outputs["Value"], 1000 / PAN_RADIUS), (s.noise(16, 3, seed=seed + 19), 0.5), -0.25)
        tarnish = s.total((tarnish, 1.0), (s.step(reach, 0.15, 0.95), 0.34), -0.16)
    colour = s.ramp(
        tarnish,
        (0.0, (0.82, 0.65, 0.32)),
        (0.3, (0.62, 0.45, 0.185)),
        (0.55, (0.36, 0.245, 0.108)),
        (0.78, (0.165, 0.103, 0.050)),
        (1.0, (0.050, 0.035, 0.022)),
    )
    spots = s.step(s.noise(1.3, 2, 0.5, seed=seed + 11), 0.69, 0.76)
    colour = s.mix(s.math("MULTIPLY", spots, 0.65), colour, (0.10, 0.055, 0.028))
    green = s.math(
        "MULTIPLY", s.step(s.attribute("cavity"), 0.35, 0.9), s.step(s.noise(6, 4, 0.7, seed=seed + 17), 0.52, 0.66)
    )
    colour = s.mix(s.math("MULTIPLY", green, 0.55), colour, (0.075, 0.105, 0.070))
    dust = s.dust(dusty)
    colour = s.mix(dust, colour, (0.34, 0.29, 0.225))
    grease = s.noise(9, 4, 0.7, seed=seed + 5)
    s.set(
        Base_Color=colour,
        Metallic=s.math("SUBTRACT", s.step(tarnish, 0.75, 1.15, (1.0, 0.55)), dust),
        Roughness=s.total(
            0.13,
            (s.step(tarnish, 0.0, 1.0), 0.36),
            (grease, 0.16),
            (fine, 0.05),
            (spots, 0.15),
            (green, 0.2),
            (dust, 0.6),
        ),
    )
    normal = s.bump(s.step(s.noise(1.1, 2, 0.5, seed=seed + 13), 0.66, 0.80), -0.05)
    normal = s.bump(fine, 0.012, normal)
    normal = s.bump(haze, -0.005 * scratch, normal)
    normal = s.bump(deep, -0.022 * scratch, normal)
    if turned:
        rings = s.noise(0.33, 4, 0.75, s.vector((40, 40, 1000)), seed)
        normal = s.bump(rings, 0.02 * turned, normal)
    s.set(Normal=normal)
    return material


def iron(name: str, bright: float, seed: float):
    """Forged iron: black scale, metal rubbed bare on the edges, a little rust. `bright` 1 is filed and polished."""
    material, shader = principled(name)
    s = Shade(material, shader)
    middle, fine = s.noise(5, 5, 0.65, seed=seed), s.noise(0.45, 4, 0.65, seed=seed + 2)
    haze, deep = s.scratches(55)
    bare = s.step(
        s.total(bright - 0.55, (s.attribute("cavity"), -0.6), (middle, 0.8), (fine, 0.25), (haze, 0.15)), 0.25, 0.75
    )
    rust = s.math(
        "MULTIPLY",
        s.step(s.noise(7, 5, 0.7, seed=seed + 4), 0.54, 0.72),
        s.math("SUBTRACT", 1.0, s.math("MULTIPLY", bare, 0.7)),
    )
    colour = s.mix(bare, s.mix(middle, (0.030, 0.027, 0.026), (0.065, 0.055, 0.050)), (0.46, 0.44, 0.415))
    s.set(
        Base_Color=s.mix(
            s.math("MULTIPLY", rust, 0.8), colour, s.mix(fine, (0.19, 0.075, 0.028), (0.075, 0.035, 0.02))
        ),
        Metallic=s.math("SUBTRACT", s.total(0.35, (bare, 0.65)), s.math("MULTIPLY", rust, 0.35)),
        Roughness=s.total(0.44, (bare, -0.20), (rust, 0.30), (fine, 0.16), (middle, 0.14)),
    )
    normal = s.bump(s.noise(5.5, 2, 0.5, seed=seed + 6), 0.22)
    normal = s.bump(s.step(s.noise(1.5, 4, 0.7, seed=seed + 8), 0.50, 0.66), -0.045 * (1.3 - bright), normal)
    normal = s.bump(fine, 0.03, normal)
    s.set(Normal=s.bump(deep, -0.03, normal))
    return material


def gold(name: str, colour, seed: float, polish: float = 0.5):
    material, shader = principled(name, Metallic=1.0)
    s = Shade(material, shader)
    middle, fine = s.noise(2.5, 4, 0.6, seed=seed), s.noise(0.35, 3, 0.6, seed=seed + 1)
    haze, deep = s.scratches(30)
    dirt = s.step(s.total((s.attribute("cavity"), 0.8), (middle, 0.35), -0.05), 0.30, 0.95)
    s.set(
        Base_Color=s.mix(dirt, colour, (0.16, 0.075, 0.03)),
        Roughness=s.total(0.42 - 0.34 * polish, (middle, 0.16), (dirt, 0.30), (haze, 0.08)),
        Normal=s.bump(haze, -0.006, s.bump(fine, 0.012 * (1.4 - polish), s.bump(deep, -0.018))),
    )
    return material


def silk(name: str, colour, shade):
    """Reeled silk: long bright filaments along each ply, greyed where fingers and grease have been."""
    material, shader = principled(
        name, Subsurface_Weight=0.35, Subsurface_Radius=(1.0, 0.75, 0.5), Subsurface_Scale=0.0004
    )
    s = Shade(material, shader)
    filaments = s.noise(1.0, 3, 0.7, s.vector((11, 0.10, 1), "UV"))
    grime = s.noise(14, 4, 0.65)
    s.set(
        Base_Color=s.mix(s.step(grime, 0.45, 0.75), s.mix(filaments, shade, colour), shade),
        Roughness=0.42,
        Sheen_Weight=0.35,
        Sheen_Roughness=0.35,
        Normal=s.bump(filaments, 0.09),
    )
    return material


def gem(name: str, colour, density: float, ior: float, cloudy: float = 0.0, seed: float = 0.0):
    """A polished stone whose colour deepens with thickness. `density` is absorption per mm;
    a channel of `colour` near 1 passes almost freely."""
    material, shader = principled(name, Transmission_Weight=1.0, IOR=ior)
    s = Shade(material, shader)
    s.set(
        Roughness=s.total(0.015 + cloudy * 0.25, (s.step(s.noise(2.2, 4, 0.7, seed=seed), 0.4, 0.8), 0.10)),
        Normal=s.bump(s.noise(1.6, 2, 0.5, seed=seed + 2), 0.03),
    )
    volume = s.node("ShaderNodeVolumeAbsorption")
    volume.inputs["Color"].default_value = (*colour, 1)
    volume.inputs["Density"].default_value = density * 1000
    output = next(n for n in s.tree.nodes if n.type == "OUTPUT_MATERIAL")
    s.tree.links.new(volume.outputs[0], output.inputs["Volume"])
    return material


def pearl_material():
    material, shader = principled(
        "Pearl", Subsurface_Weight=0.35, Subsurface_Radius=(1.0, 0.8, 0.65), Subsurface_Scale=0.0008
    )
    s = Shade(material, shader)
    s.set(
        Base_Color=s.mix(s.noise(2.6, 3), (0.72, 0.66, 0.56), (0.62, 0.55, 0.47)),
        Roughness=0.30,
        Coat_Weight=0.8,
        Coat_Roughness=0.10,
        Thin_Film_Thickness=s.total(300.0, (s.noise(2.0, 2, seed=4), 180.0)),
        Thin_Film_IOR=1.55,
        Normal=s.bump(s.noise(0.9, 3), 0.02),
    )
    return material


def rag_paper():
    """Laid rag paper: wire lines every 1.1 mm, chain lines every 30 mm, soiled along the folds."""
    material, shader = principled("Rag paper", Roughness=0.86, Specular_IOR_Level=0.3)
    s = Shade(material, shader)
    pulp, fibre = s.noise(1.6, 4, 0.7), s.noise(0.35, 3, 0.7)
    fold = s.attribute("fold")
    stain = s.step(s.total((s.noise(26, 5, 0.65, seed=3), 1.0), (fold, 0.30)), 0.40, 0.80)
    foxing = s.step(s.noise(4.5, 3, 0.6, seed=8), 0.70, 0.80)
    colour = s.mix(pulp, (0.56, 0.475, 0.345), (0.64, 0.565, 0.43))
    colour = s.mix(stain, colour, (0.36, 0.265, 0.155))
    colour = s.mix(s.math("MULTIPLY", foxing, 0.5), colour, (0.33, 0.20, 0.09))
    parts = s.node("ShaderNodeSeparateXYZ")
    s.feed(parts.inputs[0], s.coordinates.outputs["UV"])
    laid = s.math("SINE", s.math("MULTIPLY", parts.outputs[0], TAU / 1.1))
    chain = s.step(s.math("PINGPONG", parts.outputs[1], 15.0), 0.0, 0.5, (1.0, 0.0))
    normal = s.bump(s.total((laid, 0.5), (chain, 1.0)), 0.012)
    normal = s.bump(s.total((pulp, 1.0), (fibre, 0.5)), 0.05, normal)
    s.set(Base_Color=colour, Normal=normal)
    through = s.node("ShaderNodeBsdfTranslucent")
    s.feed(through.inputs["Color"], s.mix(0.5, colour, (0.62, 0.45, 0.24)))
    s.feed(through.inputs["Normal"], normal)
    blend = s.node("ShaderNodeMixShader")
    blend.inputs[0].default_value = 0.22
    s.tree.links.new(shader.outputs[0], blend.inputs[1])
    s.tree.links.new(through.outputs[0], blend.inputs[2])
    output = next(n for n in s.tree.nodes if n.type == "OUTPUT_MATERIAL")
    s.tree.links.new(blend.outputs[0], output.inputs["Surface"])
    return material


def fruitwood():
    """Oiled cherry, darkened by handling, with polish on the edges and dirt in the recesses."""
    material, shader, _ = pbr("Cherry box", "cherry_veneer", 0.34, "2k", bump=0.00006)
    s = Shade(material, shader)
    grain = shader.inputs["Base Color"].links[0].from_socket
    relief = shader.inputs["Normal"].links[0].from_socket
    cavity, broad = s.attribute("cavity"), s.noise(30, 4, 0.6)
    pores = s.step(s.noise(0.9, 3, 0.7, s.vector((60, 900, 900))), 0.60, 0.72)
    # Growth rings run along x and wander a little; the endgrain pores are finer still.
    rings = s.noise(1.0, 4, 0.62, s.vector((9, 210, 330)), 5)
    colour = s.mix(1.0, grain, (0.255, 0.235, 0.185), "MULTIPLY")
    colour = s.mix(s.step(rings, 0.42, 0.66), colour, s.mix(1.0, colour, (0.36, 0.30, 0.27), "MULTIPLY"))
    colour = s.mix(s.math("MULTIPLY", pores, 0.7), colour, (0.035, 0.019, 0.010))
    dirt = s.step(s.total((cavity, 0.7), (broad, 0.9), (s.noise(3, 4, 0.7), 0.3)), 0.62, 1.25)
    colour = s.mix(s.step(s.total((cavity, -1.0), (broad, 0.6)), 0.55, 1.2, (0.0, 0.45)), colour, (0.27, 0.205, 0.135))
    colour = s.mix(s.math("MULTIPLY", dirt, 0.75), colour, (0.030, 0.019, 0.012))
    colour = s.mix(s.dust(0.35), colour, (0.30, 0.25, 0.19))
    _, deep = s.scratches(90)
    s.set(
        Base_Color=colour,
        Roughness=s.total(0.46, (dirt, 0.22), (cavity, 0.10), (broad, -0.12)),
        Normal=s.bump(deep, -0.06, s.bump(pores, -0.07, s.bump(rings, -0.05, relief))),
    )
    return material


# The balance


def stand(collection, metal, black) -> None:
    """Turned pillar on a stepped foot, and a forged crook that carries the shears."""
    heading = Matrix.Rotation(TURN, 4, "Z")
    base = Vector((PIVOT.x, PIVOT.y, 0)) + heading @ Vector((0.031, 0.046, 0))
    base.z = BENCH
    # fmt: off
    foot = rounded(
        [
            (0, 1.2, 0), (30, 1.2, 1), (33, 0, 0.6), (42, 0, 0.8), (42.6, 3.4, 1.2), (40, 4.4, 0.5), (39.4, 6.8, 1.0), (36, 7.6, 0.8), (26, 10.2, 8), (17, 15.5, 6),
            (13.2, 21, 1), (14.8, 22.4, 1.2), (14.8, 24.8, 1.2), (12.2, 26, 0.6), (9.4, 27.5, 1.5), (8.0, 32, 0),
        ],
        0.42,
    )
    shaft = rounded(
        [
            (0, 30.5, 0), (7.6, 30.5, 0.5), (7.8, 32, 0.5), (9.6, 33.2, 0.8), (9.6, 35, 0.8), (6.6, 36.6, 1.2),
            (5.3, 62, 40), (4.9, 104, 10), (5.4, 116, 2), (8.0, 117.4, 0.8), (8.0, 119.4, 0.8), (6.6, 120.6, 0.5), (10.8, 126.5, 4), (12.2, 130, 3), (10.8, 133.5, 4),
            (6.6, 139.4, 0.5), (8.0, 140.6, 0.8), (8.0, 142.6, 0.8), (5.2, 144, 2), (4.6, 160, 20), (4.4, 222, 20), (4.8, 236, 2), (7.2, 237.4, 0.8), (7.2, 239.2, 0.8),
            (5.6, 240.4, 0.5), (7.4, 244.5, 2.5), (7.0, 249, 2), (4.4, 252.5, 1), (4.0, 254, 0.4), (0, 254.2, 0),
        ],
        0.42,
    )
    # fmt: on
    shapes = [lathe(foot, 384, 0.16, 11), lathe(shaft, 112, 0.10, 14)]
    x, y, z = shapes[0].points.T
    nick = (
        np.sin(np.arctan2(y, x) * 74 + 0.5 * wobble(shapes[0].points, 40, 12))
        * np.exp(-(((z - 2.2) / 1.1) ** 2))
        * (np.hypot(x, y) > 41)
    )
    shapes[0].points[:, :2] *= (1 - 0.009 * np.maximum(nick, 0))[:, None]  # filed cable edge
    emit(
        collection,
        "Balance pillar",
        merge(shapes),
        metal,
        Matrix.Translation(base) @ Matrix.Rotation(math.radians(0.5), 4, "X"),
        cavity=(26, 0.10),
    )
    top = np.array(base) * 1000
    hang = np.array((PIVOT.x, PIVOT.y, 0)) * 1000
    away = hang - top
    height = PIVOT.z * 1000
    along = lambda t, z: (top[0] + away[0] * t, top[1] + away[1] * t, z)
    path = spline(
        [
            along(0, 1050),
            along(-0.01, 1078),
            along(-0.05, height + 48),
            along(-0.02, height + 78),
            along(0.20, height + 97),
            along(0.52, height + 99),
            along(0.80, height + 91),
            along(0.96, height + 82),
            along(1.04, height + 78.5),
            along(1.14, height + 80),
            along(1.20, height + 85.5),
            along(1.17, height + 90),
        ],
        0.6,
    )
    t = np.linspace(0, 1, len(path))
    width = np.interp(t, [0, 0.25, 0.7, 0.93, 0.985, 1], [2.8, 2.6, 2.1, 1.25, 0.95, 0.6])
    # A square bar, twisted hot along its upright.
    twist = TAU * 2.25 * np.clip((t - 0.17) / 0.24, 0, 1)
    emit(
        collection,
        "Balance crook",
        sweep(
            path,
            width * (1 + 0.035 * wobble(path, 26, 5)),
            width * (1.06 + 0.035 * wobble(path, 21, 6)),
            ellipse(32, 5.0),
            twist=twist,
        ),
        black,
        cavity=(14, 0.22),
    )


def shears(collection, metal, steel) -> None:
    """The fork that holds the pivot: two pierced lancet cheeks under a cap and a ring."""
    level = Matrix.Translation(PIVOT) @ Matrix.Rotation(TURN, 4, "Z") @ Matrix.Rotation(math.radians(0.35), 4, "Y")
    shapes = []
    for side in (-1, 1):
        depth = lambda z, side=side: side * np.interp(z, [0, 34, 48, 58], [4.9, 4.9, 4.2, 2.0])
        half = [(1.6, 3.2), (2.9, 7), (3.6, 14), (3.9, 24), (3.5, 34), (2.4, 43), (1.1, 49), (0.5, 53), (0.35, 59)]
        for hand in (-1, 1):
            path = spline([(hand * x, depth(z), z) for x, z in half], 0.35)
            shapes.append(sweep(path, 0.95 + 0.05 * wobble(path, 6, 20 + hand), 0.5, ellipse(16, 4), up=(0, 1, 0)))
        boss = rounded(
            [(0, -0.9, 0), (3.7, -0.9, 0.4), (4.0, 0, 0.5), (3.7, 0.9, 0.4), (2.6, 1.2, 0.3), (0, 1.2, 0)], 0.25
        )
        shapes.append(
            moved(
                lathe(boss, 48, 0.06, 31),
                Matrix.Translation((0, side * 4.9, 0)) @ Matrix.Rotation(-side * math.pi / 2, 4, "X"),
            )
        )
    cap = rounded(
        [
            (0, 55, 0),
            (3.0, 55, 0.5),
            (3.9, 56.2, 0.6),
            (3.9, 58, 0.6),
            (2.7, 59, 0.4),
            (2.9, 62, 1),
            (3.4, 63, 0.5),
            (3.4, 64, 0.5),
            (1.8, 65.2, 0.6),
            (1.2, 68, 1),
            (0, 68.4, 0),
        ],
        0.25,
    )
    shapes.append(lathe(cap, 56, 0.08, 33))
    a = np.linspace(0, TAU, 72, endpoint=False)
    eye = np.stack([a * 0, 3.0 * np.sin(a), 70.6 + 3.0 * np.cos(a)], 1)
    shapes.append(sweep(eye, 0.95, ring=ellipse(14), up=(1, 0, 0), loop=True))
    emit(collection, "Shears", merge(shapes), metal, level, cavity=(10, 0.05))
    link = np.stack([4.6 * np.cos(a), 0.9 * np.sin(2 * a), 76.2 + 4.6 * np.sin(a)], 1)
    emit(
        collection,
        "Hanging ring",
        sweep(link, 0.75, ring=ellipse(14), up=(0, 1, 0), loop=True),
        steel,
        level @ Matrix.Rotation(0.5, 4, "Z"),
    )


def beam_matrix() -> Matrix:
    return Matrix.Translation(PIVOT) @ Matrix.Rotation(TURN, 4, "Z") @ Matrix.Rotation(-TILT, 4, "Y")


def beam(collection, metal, steel) -> None:
    """A beam that swells towards the pivot and ends in upturned eyes, with the tongue standing on it."""
    curl = np.linspace(-math.pi / 2, math.pi * 1.02, 34)
    eye = np.stack([REACH + 2.7 * np.cos(curl) * np.linspace(1, 0.86, 34), curl * 0, 2.7 + 2.7 * np.sin(curl)], 1)
    right = np.concatenate([[(0, 0, 0)], [(REACH - 8, 0, 0)], eye]) - (0, 0, 2.2)
    right[0, 2] = 0
    path = resample(np.concatenate([(right * (-1, 1, 1))[::-1], right[1:]]), 0.35)
    path[:, 2] += 0.12 * wobble(path * (1, 0, 0), 90, 41)
    x = abs(path[:, 0])
    inside = path[:, 2] < -1.2
    height = np.interp(x, [0, 5, 9, 40, 80, 100, 110], [3.7, 3.6, 2.5, 1.9, 1.35, 1.15, 0.95])
    height = np.where((x > 98) & ~inside, 0.85, height)
    for at, swell, spread in ((11.5, 0.95, 0.8), (14.2, 0.6, 0.6), (52, 0.45, 0.8), (97, 0.75, 0.8), (99.2, 0.4, 0.5)):
        height = height + swell * np.exp(-(((x - at) / spread) ** 2)) * (inside | (x < 90))
    height = height * (1 + 0.02 * wobble(path, 14, 42))
    shape = sweep(path, height * np.interp(x, [0, 8, 110], [0.86, 0.80, 0.9]), height, ellipse(24, 1.65), up=(0, 0, 1))
    emit(collection, "Balance beam", shape, metal, beam_matrix(), cavity=(16, 0.07))
    z = np.linspace(2.0, 51, 150)
    width = np.interp(z, [2, 5, 7, 8.4, 10, 12, 51], [2.4, 1.5, 1.1, 1.9, 1.1, 1.25, 0.24])
    needle = np.stack([0.10 * np.sin(z / 14), z * 0, z], 1)
    emit(
        collection,
        "Balance tongue",
        sweep(needle, width * 0.62, width, ellipse(16, 1.6), up=(1, 0, 0)),
        steel,
        beam_matrix(),
    )
    pin = rounded(
        [(0, -6.9, 0), (1.35, -6.9, 0.5), (1.5, -6.2, 0.3), (1.5, 6.2, 0.3), (1.35, 6.9, 0.5), (0, 6.9, 0)], 0.25
    )
    emit(collection, "Balance pivot", lathe(pin, 32), steel, beam_matrix() @ Matrix.Rotation(math.pi / 2, 4, "X"))


# The pans


def pan_height(r):
    return PAN_DEPTH * (np.asarray(r, np.float64) / PAN_RADIUS) ** 2.5


def pan_shape(seed: int) -> Shape:
    """Raised from sheet: rows of planishing marks, a thickened rim, slightly out of round."""
    rng = np.random.default_rng(seed)
    centres = [(0.0, 0.0)]
    for row in range(1, 9):
        count = round(TAU * row * 5.0 / 5.4)
        a = (np.arange(count) + rng.uniform(0, 1)) * TAU / count + rng.normal(0, 0.10 / row, count)
        r = row * 5.0 + rng.normal(0, 0.5, count)
        centres.extend(zip(r * np.cos(a), r * np.sin(a), strict=True))
    centres = np.array(centres)
    blow, bend = rng.uniform(-0.035, 0.035, len(centres)), rng.uniform(75, 150, len(centres))
    inner = resample(np.stack([np.linspace(0.1, 39.2, 200), pan_height(np.linspace(0.1, 39.2, 200))], 1), 0.38)
    outer = (inner + (0, -0.75))[::-1]
    top = float(inner[-1, 1])
    rim = rounded(
        [(*inner[-1], 0), (39.5, top + 0.75, 0.4), (40.5, top + 0.7, 0.5), (40.7, top - 0.5, 0.5), (*outer[0], 0)], 0.2
    )
    profile = np.concatenate([inner, rim[1:-1], outer])
    angle = np.linspace(0, TAU, 360, endpoint=False)
    x, y = profile[:, :1] * np.cos(angle), profile[:, :1] * np.sin(angle)
    dents = np.empty_like(x)
    for index in range(len(profile)):
        gap = (x[index, :, None] - centres[:, 0]) ** 2 + (y[index, :, None] - centres[:, 1]) ** 2
        dents[index] = (gap / (2 * bend) + blow).min(-1)
    points = np.stack([x, y, profile[:, 1:] + dents * np.clip((41 - profile[:, :1]) / 4, 0.15, 1)], -1)
    points[..., 2] += 0.35 * wobble(points * (1, 1, 0), 85, seed + 1)
    points[..., :2] *= (1 + 0.006 * wobble(points * (1, 1, 0), 75, seed + 2))[..., None]
    return tube(points)


def wire_hook() -> Shape:
    """An S of brass wire. The origin is where it hangs in the beam's eye; the cords' loop sits at z=-9.6."""
    a = np.linspace(math.radians(-50), math.radians(195), 24)
    b = np.linspace(math.radians(130), math.radians(375), 24)
    upper = np.stack([2.0 * np.cos(a), a * 0, -2.0 + 2.0 * np.sin(a)], 1)
    lower = np.stack([2.3 * np.cos(b), b * 0, -7.3 + 2.3 * np.sin(b)], 1)
    return sweep(
        spline(np.concatenate([upper[::-1][:-2:3], [(0.1, 0, -4.4)], lower[1::3]]), 0.25),
        0.48,
        ring=ellipse(12),
        up=(0, 1, 0),
    )


def knot(centre, size: float, seed: int) -> np.ndarray:
    a = np.linspace(0, TAU, 60)
    trefoil = (
        np.stack([np.sin(a) + 2 * np.sin(2 * a), np.cos(a) - 2 * np.cos(2 * a), -1.3 * np.sin(3 * a)], 1) * size / 3
    )
    turn = np.array(Matrix.Rotation(seed * 1.7, 3, "Z") @ Matrix.Rotation(seed * 0.9, 3, "X"))
    return trefoil @ turn.T + centre


def pan(collection, end: int, spin: float, load, metal, wire, thread, seed: int) -> None:
    """One pan with its hook, cords and load, hung so that its centre of mass lies under the beam's eye.

    `load` lists (shape, material, name, x, y, lift, heading, grams).
    """
    drop = 190.0  # hook to rim
    eye = beam_matrix() @ Vector((end * (REACH + 0.2) * 0.001, 0, -0.0012))
    offset = sum((np.array(item[3:5]) * item[7] for item in load), np.zeros(2)) / (31 + sum(item[7] for item in load))
    lean = Matrix.Rotation(-math.atan2(offset[1], drop), 4, "X") @ Matrix.Rotation(math.atan2(offset[0], drop), 4, "Y")
    hang = Matrix.Translation(eye) @ Matrix.Rotation(spin, 4, "Z") @ lean
    emit(
        collection, "Cord hook", wire_hook(), wire, Matrix.Translation(eye) @ Matrix.Rotation(TURN + 0.25 * end, 4, "Z")
    )
    floor = -drop - PAN_DEPTH
    emit(
        collection,
        "Balance pan",
        pan_shape(seed),
        metal,
        hang @ Matrix.Translation((0, 0, floor * 0.001)),
        cavity=(28, 0.04),
    )
    gather, silkwork, rng = np.array((0.0, 0.0, -14.5)), [], np.random.default_rng(seed)
    loop = np.linspace(-math.pi * 0.08, math.pi * 1.08, 20)
    bight = np.stack([1.25 * np.cos(loop), loop * 0, -10.9 + 1.7 * np.sin(loop)], 1)
    silkwork.append(
        cord(spline(np.concatenate([[(0.5, 0.2, -16)], bight, [(-0.5, -0.2, -16)]]), 0.24), 0.52, 3.3, seed + 5, 0.5)
    )
    winding = np.linspace(0, TAU * 6.5, 200)
    silkwork.append(
        sweep(
            np.stack([1.42 * np.cos(winding), 1.42 * np.sin(winding), -12.9 - winding / TAU * 0.52], 1),
            0.29,
            ring=ellipse(8),
        )
    )
    for index in range(3):
        a = TAU * index / 3 + rng.normal(0, 0.03)
        out = np.array((math.cos(a), math.sin(a), 0))
        hole = out * 37.4 + (0, 0, floor + float(pan_height(37.4)) + 0.4)
        start = gather + out * 0.7 + (0, 0, -0.6)
        t = np.linspace(0, 1, 60)[:, None]
        line = start * (1 - t) + hole * t
        slack = (0.5, 2.6, 1.1)[(index + seed) % 3]
        side = np.cross(out, (0, 0, 1))
        line = line + (out * -0.8 + side * 0.6 - np.array((0, 0, 0.2))) * slack * np.sin(math.pi * t)
        waves = np.stack([wobble(line, 34, seed + index * 7 + k) for k in range(3)], 1) * 0.22
        line = line + waves * np.sin(math.pi * t) ** 0.6
        silkwork.append(cord(np.concatenate([line, [hole + (0, 0, -1.6)]]), 0.60, 4.0 + 0.2 * index, seed + 11 * index))
        under = hole + (0, 0, -2.5)
        silkwork.append(cord(spline(knot(under, 1.15, seed + index), 0.24), 0.45, 3.0, seed + 60 + index, 1.5))
        tail = under + np.array([(0, 0, 0), (0.7, 0.4, -1.6), (0.9, 1.1, -3.4), (1.6, 1.4, -5.0)])
        silkwork.append(cord(spline(tail, 0.24), 0.45, 4.5, seed + 70 + index, 5.0))
    emit(collection, "Silk cords", merge(silkwork), thread, hang, cavity=None)
    for shape, material, name, x, y, lift, heading, _ in load:
        r = math.hypot(x, y)
        slope = math.atan(PAN_DEPTH * 2.5 / PAN_RADIUS * (r / PAN_RADIUS) ** 1.5)
        rest = Matrix.Translation((x * 0.001, y * 0.001, (floor + float(pan_height(r)) + lift) * 0.001))
        tip = Matrix.Rotation(slope, 4, Vector((y, -x, 0)) if r else Vector((1, 0, 0)))
        emit(collection, name, shape, material, hang @ rest @ tip @ Matrix.Rotation(heading, 4, "Z"), cavity=(8, 0.05))


# Weights, gold and stones


def cup(size: float, seed: int) -> Shape:
    """A tapered cup weight with turned lines, wall 2 mm, standing on z=0. `size` is the rim's outer radius."""
    height, foot, wall = size * 1.28, size * 0.80, 1.35 + size * 0.05
    side = lambda z: foot + (size - foot) * z / height
    corners = [(0, 0.5, 0), (foot * 0.75, 0.5, 0.3), (foot * 0.82, 0, 0.3), (side(0), 0, 0.5)]
    for z in (0.16, 0.24, 0.74, 0.82):
        z *= height
        corners += [(side(z - 0.42), z - 0.42, 0.12), (side(z) - 0.38, z, 0.15), (side(z + 0.42), z + 0.42, 0.12)]
    corners += [
        (size, height, 0.45),
        (size - wall, height, 0.4),
        (side(wall * 1.2) - wall, wall * 1.2, 0.9),
        (0, wall * 1.2, 0),
    ]
    return lathe(rounded(corners, 0.24), 144, 0.09, seed)


def stamped(size: float, thick: float, seed: int, marks: int) -> Shape:
    """A square brass weight with a ring punch and one dot for each unit of value."""
    rng = np.random.default_rng(seed)
    half = size / 2
    spots = [(0.0, half * 0.30, half * 0.36, half * 0.10)]
    spots += [
        ((k - (marks - 1) / 2) * half * 0.42, -half * 0.45 + rng.normal(0, 0.15), 0.0, 0.42) for k in range(marks)
    ]

    def top(x, y):
        z = 0.06 * wobble(np.stack([x, y, x * 0], -1), size * 0.9, seed)
        for cx, cy, ring, width in spots:
            z = z - 0.38 * np.exp(-np.square(np.square((np.hypot(x - cx, y - cy) - ring) / width)))
        return z

    shape = slab((half, half * rng.uniform(0.95, 1.0), thick / 2), 0.45, 0.22, top)
    points = shape.points
    points[:, :2] *= (1 + 0.006 * wobble(points, size, seed + 1))[:, None]
    points[:, 2] += thick / 2
    return shape


def clipping(size, bend: float, taper: float, seed: int) -> Shape:
    """A snip of gold sheet, cut askew and curled by the shears."""
    shape = slab((size[0] / 2, size[1] / 2, 0.19), 0.08, 0.2)
    p = shape.points
    p[:, 1] *= 1 - taper * (p[:, 0] / size[0] + 0.5)
    a = p[:, 0] * bend
    p[:, 0], p[:, 2] = np.sin(a) / bend - p[:, 2] * np.sin(a), (1 - np.cos(a)) / bend + p[:, 2] * np.cos(a)
    p[:, 2] += 0.10 * wobble(p * (1, 1, 0), 4, seed) + 0.19
    return shape


def curl(length: float, seed: int) -> Shape:
    """A springy end of gold wire."""
    t = np.linspace(0, 1, 40)
    a = 1.2 + 5.5 * t**1.4
    path = np.stack([length * 0.16 * np.cos(a) * (0.6 + t), length * 0.16 * np.sin(a) * (0.6 + t), 0.5 + 1.8 * t**2], 1)
    return sweep(
        spline(path + 0.12 * np.stack([wobble(path, 5, seed + k) for k in range(3)], 1), 0.2), 0.42, ring=ellipse(12)
    )


def cut_ring() -> Shape:
    """Half of an old ring, snipped open and squashed."""
    a = np.linspace(0.5, TAU - 0.35, 120)
    path = np.stack([8.6 * np.cos(a) * (1 + 0.07 * np.cos(2 * a)), 7.4 * np.sin(a), 1.3 + 0.7 * np.cos(a)], 1)
    return sweep(path, 0.8 + 0.25 * np.cos(a), 1.25, ellipse(16, 2.6))


def finger_ring(collection, x: float, y: float, turn: Matrix, metal, stone, seed: int, stone_size) -> None:
    """A stirrup-shouldered ring with a cabochon in a rubbed-over collet."""
    a = np.linspace(0, TAU, 160, endpoint=False)
    near = np.exp(-(((a - math.pi / 2) / 0.62) ** 2))
    path = np.stack([9.4 * np.cos(a), a * 0, 9.4 * np.sin(a) + near * 1.6], 1)
    path += 0.05 * np.stack([wobble(path, 12, seed + k) for k in range(3)], 1)
    hoop = sweep(path, 0.95 + 0.25 * near, 1.35 + 1.25 * near, ellipse(18, 2.4), up=(0, 1, 0), loop=True)
    w, d, h = stone_size
    collet = lathe(
        rounded(
            [
                (0, 9.6, 0),
                (0.62, 9.6, 0.1),
                (0.80, 10.6, 0.2),
                (1.06, 12.9, 0.2),
                (1.12, 13.6, 0.1),
                (0.96, 13.9, 0.05),
                (0.90, 13.2, 0.1),
                (0, 13.0, 0),
            ],
            0.045,
        ),
        96,
        0.012,
        seed,
    )
    collet.points[:, :2] *= (w, d)
    dome = moved(pebble((w * 0.97, d * 0.97, h), seed + 5, 0.02, 0.8), Matrix.Translation((0, 0, 13.35)))
    place = at_rest(x, y, turn, hoop, collet, dome)
    emit(collection, "Gold ring", merge([hoop, collet]), metal, place, cavity=(9, 0.05))
    emit(collection, "Ring stone", dome, stone, place, cavity=None)


def cut_stone(name: str, size, table: float, seed: int) -> bpy.types.Mesh:
    """A natural octahedron with its points polished; `table` cuts the top off flat."""
    rng = np.random.default_rng(seed)
    w, d, h = size
    corners = [(w, d, 0), (-w, d, 0), (-w, -d, 0), (w, -d, 0)]
    corners += (
        [(sx * w * table, sy * d * table, h * (1 - table)) for sx in (-1, 1) for sy in (-1, 1)]
        if table
        else [(0, 0, h)]
    )
    corners += [(sx * w * 0.2, sy * d * 0.2, -h * 0.8) for sx in (-1, 1) for sy in (-1, 1)]
    work = bmesh.new()
    for corner in corners:
        work.verts.new((np.array(corner) + rng.normal(0, 0.06, 3) * min(size)) * 0.001)
    hull = bmesh.ops.convex_hull(work, input=work.verts)
    loose = [v for v in hull["geom_interior"] if isinstance(v, bmesh.types.BMVert)]
    bmesh.ops.delete(work, geom=loose, context="VERTS")
    bmesh.ops.dissolve_limit(work, angle_limit=0.05, verts=work.verts, edges=work.edges)
    bmesh.ops.bevel(work, geom=list(work.edges), offset=0.00012, segments=2, profile=0.6, affect="EDGES")
    mesh = bpy.data.meshes.new(name)
    work.to_mesh(mesh)
    work.free()
    return mesh


PAPER = Matrix.Translation((0.318, 0.184, BENCH)) @ Matrix.Rotation(math.radians(9), 4, "Z")


def paper_height(x, y):
    """Relief in mm of the opened packet: a flat middle panel, the others springing up from old folds."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    bend = lambda t, at, rise: rise * (np.hypot(np.maximum(t - at, 0), 1.2) - 1.2)
    z = bend(x, 17, 0.30) + bend(-x, 18, 0.16) + bend(y, 13, 0.42) + bend(-y, 14, 0.12)
    ridge = lambda t, at: 0.28 * np.exp(-(((t - at) / 0.7) ** 2))
    z = z + ridge(x, 17) * 0.4 + ridge(x, -18) + ridge(y, 13) * 0.4 + ridge(y, -14)
    flat = np.stack([x, y, x * 0], -1)
    crumple = 0.30 * abs(wobble(flat, 26, 71)) + 0.06 * abs(wobble(flat, 9, 72)) + 0.01 * wobble(flat, 2.5, 73)
    return z + crumple * np.clip(0.35 + np.hypot(x / 40, y / 32) ** 2, 0, 1.4) + 0.15


def paper(collection, material) -> None:
    u, v = np.meshgrid(np.linspace(-45, 45, 300), np.linspace(-35, 33, 230), indexing="ij")
    outer = np.clip((np.maximum(abs(u) / 45, abs(v + 1) / 34) - 0.9) / 0.1, 0, 1) ** 2
    edge = outer * (
        0.45 * wobble(np.stack([u, v, u * 0], -1), 11, 74) + 0.05 * wobble(np.stack([u, v, u * 0], -1), 3.0, 75)
    )
    x = u * (1 - 0.012 * np.clip(abs(u) - 17, 0, 40) / 28) + edge
    y = v * (1 - 0.02 * np.clip(v - 13, 0, 40) / 20) + edge + 0.03 * u
    points = np.stack([x, y, paper_height(u, v)], -1).reshape(-1, 3)
    rows, columns = u.shape
    i, j = (g.ravel() for g in np.meshgrid(np.arange(rows - 1), np.arange(columns - 1), indexing="ij"))
    quads = np.stack([i * columns + j, (i + 1) * columns + j, (i + 1) * columns + j + 1, i * columns + j + 1], 1)
    sheet = Shape(points, quads, np.empty((0, 3), int), np.stack([u.ravel(), v.ravel()], 1)[quads])
    item = emit(collection, "Stone paper", sheet, material, PAPER, cavity=None)
    near = sum(np.exp(-abs(t - at) / 0.8) for t, at in ((u, 17), (u, -18), (v, 13), (v, -14)))
    fold = item.data.attributes.new("fold", "FLOAT", "POINT")
    fold.data.foreach_set("value", np.clip(near, 0, 1.3).astype(np.float32).ravel())


def stones(collection) -> None:
    """Garnets, sapphires, an emerald, pearls and rock crystal, scattered from the fold of the paper."""
    garnet = gem("Garnet", (0.955, 0.05, 0.09), 0.62, 1.77, seed=1)
    sapphire = gem("Sapphire", (0.18, 0.40, 0.97), 0.34, 1.765, 0.06, 2)
    emerald = gem("Emerald", (0.25, 0.96, 0.58), 0.26, 1.58, 0.10, 3)
    crystal = gem("Rock crystal", (0.93, 0.94, 0.92), 0.02, 1.545, 0.0, 4)
    nacre = pearl_material()
    # x, y on the paper, half size, material, kind
    # fmt: off
    lots = [
        (-6, -4, (3.1, 2.6, 2.3), garnet, "dome"), (3, -8, (2.4, 2.2, 1.9), garnet, "pebble"), (-13, 3, (2.0, 1.8, 1.7), garnet, "pebble"),
        (8, 1, (2.7, 2.2, 1.8), garnet, "dome"), (-2, 4, (1.7, 1.6, 1.4), garnet, "pebble"), (12, -9, (1.9, 1.5, 1.4), garnet, "pebble"), (-15, -8, (1.6, 1.5, 1.3), garnet, "pebble"),
        (1.5, -1.5, (4.1, 3.2, 2.7), sapphire, "dome"), (-9.5, -10.5, (2.8, 2.3, 2.0), sapphire, "dome"), (13.5, 5, (2.2, 2.0, 1.8), sapphire, "pebble"),
        (-10, 8, (4.6, 3.4, 2.6), emerald, "dome"), (5, 9, (6.2, 5.0, 4.2), crystal, "dome"), (-19, -2, (3.0, 3.0, 2.9), crystal, "point"), (9.5, -14, (2.6, 2.3, 2.0), garnet, "table"),
        (-4.5, -14, (2.0, 2.0, 1.95), nacre, "pearl"), (-1, -11.5, (1.6, 1.6, 1.6), nacre, "pearl"), (17, -4, (2.3, 2.2, 2.1), nacre, "pearl"),
        (-15.5, -13, (1.5, 1.5, 1.5), nacre, "pearl"), (6, -4.5, (1.7, 1.7, 1.6), nacre, "pearl"), (14.5, -12, (1.8, 1.8, 1.8), nacre, "pearl"),
    ]
    # fmt: on
    rng = np.random.default_rng(77)
    for index, (x, y, size, material, kind) in enumerate(lots):
        base = float(paper_height(x, y))
        place = PAPER @ Matrix.Translation((x * 0.001, y * 0.001, 0)) @ Matrix.Rotation(rng.uniform(0, TAU), 4, "Z")
        if kind in ("point", "table"):
            tip = (
                Matrix.Rotation(math.radians(38), 4, "X")
                if kind == "point"
                else Matrix.Rotation(math.radians(8), 4, "Y")
            )
            mesh = cut_stone(material.name, size, 0.55 if kind == "table" else 0.0, 80 + index)
            mesh.materials.append(material)
            mesh.transform(place @ tip)
            low = min(v.co.z for v in mesh.vertices)
            mesh.transform(Matrix.Translation((0, 0, BENCH + base * 0.001 - low)))
            add(collection, material.name, mesh)
            continue
        shape = pebble(
            size, 90 + index, {"dome": 0.035, "pebble": 0.10, "pearl": 0.03}[kind], 0.72 if kind == "dome" else 0.0, 44
        )
        lift = base - float(shape.points[:, 2].min()) - 0.05
        emit(collection, material.name, moved(shape, Matrix.Translation((0, 0, lift))), material, place, cavity=None)
    bright = gold("Ring gold", (0.98, 0.70, 0.29), 5, 0.85)
    lying = Matrix.Rotation(math.radians(205), 4, "Z") @ Matrix.Rotation(math.radians(-84), 4, "X")
    finger_ring(collection, 0.385, 0.190, lying, bright, sapphire, 61, (3.6, 3.0, 2.6))
    lying = Matrix.Rotation(math.radians(140), 4, "Z") @ Matrix.Rotation(math.radians(-82), 4, "X")
    finger_ring(collection, 0.405, 0.171, lying, bright, garnet, 66, (3.0, 3.4, 2.9))


def cup_weights(collection, metal) -> None:
    """A nest of cups with its smaller members taken out, one of them on its side."""
    place = Matrix.Translation((0.452, 0.150, BENCH)) @ Matrix.Rotation(0.7, 4, "Z")
    sizes, floor = (21.0, 17.9, 15.0), 0.0
    for index, size in enumerate(sizes):
        nudge = Matrix.Translation((0.0002 * index, -0.0001 * index, floor * 0.001))
        emit(
            collection,
            "Cup weight",
            cup(size, 120 + index),
            metal,
            place @ nudge @ Matrix.Rotation(index * 1.3, 4, "Z"),
            cavity=(14, 0.10),
        )
        floor += (1.35 + size * 0.05) * 1.2 + 0.1
    small = cup(12.3, 126)
    # On its side a cup rests on foot and rim, so the axis dips by the angle of its wall.
    slope = math.atan(12.3 * 0.20 / (12.3 * 1.28))
    tipped = Matrix.Rotation(math.radians(205), 4, "Z") @ Matrix.Rotation(math.pi / 2 - slope, 4, "Y")
    emit(collection, "Cup weight", small, metal, at_rest(0.4835, 0.137, tipped, small), cavity=(14, 0.10))


def weight_box(collection, metal) -> None:
    """A cherry box hollowed from the solid, square weights in fitted recesses, its lid open on wire hinges."""
    wood, black = fruitwood(), iron("Box iron", 0.45, 9)
    place = Matrix.Translation((0.592, 0.262, BENCH)) @ Matrix.Rotation(math.radians(-13), 4, "Z")
    half = np.array((50.0, 29.0, 10.5))
    # Centre, width and depth of each recess, then the thickness of its weight.
    wells = [
        (-36, 8, 21, 7.0),
        (-13, 10, 17.5, 6.2),
        (6, 12, 14.5, 5.4),
        (22.5, 13, 12, 4.6),
        (37, 14, 10, 3.8),
        (-36, -15, 15, 5.0),
        (-17, -15.5, 13, 4.2),
    ]
    tray = (18.5, -14, 50, 18)

    def notch(t, centre, width):
        edge = lambda d: 1 / (1 + np.exp(np.clip(d / 0.10, -50, 50)))
        return edge(abs(t - centre) - width / 2)

    def top(x, y):
        z = 0.10 * wobble(np.stack([x, y, x * 0], -1), 40, 131)
        for cx, cy, w, thick in wells:
            z = z - (thick + 0.4) * notch(x, cx, w + 1) * notch(y, cy, w + 1)
        return z - 7.5 * notch(x, tray[0], tray[2]) * notch(y, tray[1], tray[3])

    def front(x, z):
        """Two scribed border lines, a row of compass-cut rings and dots, and the knocks of long use."""
        rim = np.minimum(half[0] - abs(x), half[2] - abs(z))
        cut = np.exp(-(((rim - 2.1) / 0.22) ** 2)) + 0.8 * np.exp(-(((rim - 3.3) / 0.22) ** 2))
        for k in range(9):
            r = np.hypot(x - (k - 4) * 10.1 - 0.25 * math.sin(k * 2.3), z - 0.2 * math.sin(k * 5.1))
            cut = cut + np.exp(-(((r - 2.7) / 0.26) ** 2)) + 1.7 * np.exp(-((r / 0.6) ** 2))
        rng, knocks = np.random.default_rng(134), 0
        for _ in range(26):
            cx, cz, w, d = rng.uniform(-48, 48), rng.normal(0, 7), rng.uniform(0.4, 1.8), rng.uniform(0.05, 0.35)
            knocks = knocks + d * np.exp(-(((x - cx) / w) ** 2) - ((z - cz) / (w * 0.6)) ** 2)
        # A drying split follows the grain in from the right end.
        split = np.exp(-(((z - 4.6 - 0.5 * np.sin(x / 9)) / 0.28) ** 2)) * np.clip((x - 14) / 30, 0, 1)
        return 0.45 * cut + 1.5 * split + knocks + 0.08 * wobble(np.stack([x, z, x * 0], -1), 14, 135)

    body = slab(half, 1.1, 0.30, top, front=front)
    body.points = worn(body.points, half, 0.9, 136)
    body.points[:, 2] += half[2] + 0.1 * wobble(body.points * (1, 1, 0), 70, 132)
    emit(collection, "Weight box", body, wood, place, cavity=(10, 0.25))
    for index, (cx, cy, w, thick) in enumerate(wells):
        if index == 2:
            continue  # this one is on the pan
        z = 2 * half[2] - thick - 0.4 + 0.15
        turn = Matrix.Rotation(math.radians((1.5, -2, 0, 2.5, -3, 1, -1.5)[index]), 4, "Z")
        seat = place @ Matrix.Translation((cx * 0.001, cy * 0.001, z * 0.001)) @ turn
        emit(
            collection,
            "Square weight",
            stamped(w, thick + 0.9, 140 + index, 5 - index if index < 5 else 2),
            metal,
            seat,
            cavity=(10, 0.10),
        )

    hollow = lambda x, y: 2.4 * notch(x, 0, 90) * notch(y, 0, 48)
    lid = slab((50.0, 29.0, 4.2), 1.2, 0.5, None, hollow)
    lid.points = worn(lid.points, (50.0, 29.0, 4.2), 0.8, 138)
    lid.points += (0, -29.0, 4.2)
    lid.points[:, 2] += 0.16 * wobble(lid.points * (1, 1, 0), 80, 133)
    # The lid has fallen right back: its far edge rests on the bench.
    fallen = Matrix.Translation((0, 0.0302, 2 * half[2] * 0.001 + 0.0006)) @ Matrix.Rotation(
        math.radians(-193.2), 4, "X"
    )
    emit(collection, "Weight box lid", lid, wood, place @ fallen, cavity=(10, 0.25))
    a = np.linspace(0, TAU, 40, endpoint=False)
    for x in (-33, 34):
        eye = np.stack([x + 0.6 * np.sin(a), 30.4 + 2.3 * np.cos(a), 21.2 + 2.3 * np.sin(a)], 1)
        emit(collection, "Box hinge", sweep(eye, 0.55, ring=ellipse(10), up=(1, 0, 0), loop=True), black, place)
    catch = spline([(2, -29, 13), (2, -31, 14), (2.4, -31.6, 11), (2.2, -31.2, 7.5), (1.6, -30.2, 6)], 0.3)
    emit(collection, "Box catch", sweep(catch, 0.6, ring=ellipse(10)), black, place)


def tweezers(collection) -> None:
    """Two sprung iron leaves joined at the heel, lying on their side."""
    steel = iron("Tweezer iron", 0.85, 15)
    leaves = []
    for hand in (-1, 1):
        x = np.linspace(0, 98, 260)
        y = hand * np.interp(x, [0, 6, 45, 80, 98], [0.75, 0.9, 4.6, 3.0, 1.1])
        y = np.convolve(np.pad(y, 12, mode="edge"), np.ones(25) / 25, mode="valid")
        width = np.interp(x, [0, 3, 12, 60, 90, 98], [2.6, 3.4, 3.5, 2.9, 1.0, 0.55]) * (
            1 + 0.015 * wobble(np.stack([x, y, y * 0], 1), 18, 150)
        )
        path = np.stack([x, y, 3.55 - 2.4 * (x / 98) ** 3], 1)
        leaves.append(sweep(path, np.interp(x, [0, 90, 98], [0.62, 0.6, 0.35]), width, ellipse(18, 4), up=(0, 0, 1)))
    pair = merge(leaves)
    place = at_rest(0.598, 0.204, Matrix.Rotation(math.radians(205), 4, "Z"), pair)
    emit(collection, "Tweezers", pair, steel, place, cavity=(12, 0.05))


def build(collection: bpy.types.Collection) -> None:
    pillar, rubbed = brass("Brass pillar", 0.62, 1, turned=1.0), brass("Brass beam", 0.40, 5, dusty=0.12)
    dish, wire = brass("Brass pan", 0.40, 9, scratch=1.6, dusty=0.08, dish=True), brass("Brass wire", 0.5, 13)
    black, steel = iron("Crook iron", 0.22, 2), iron("Pivot steel", 0.58, 6)
    stand(collection, pillar, black)
    shears(collection, rubbed, steel)
    beam(collection, rubbed, steel)
    thread = silk("Undyed silk", (0.56, 0.42, 0.22), (0.26, 0.175, 0.085))
    scrap, red = gold("Scrap gold", (0.95, 0.68, 0.29), 3, 0.45), gold("Red gold", (0.93, 0.60, 0.30), 8, 0.35)
    rng = np.random.default_rng(200)
    left = [
        (cut_ring(), scrap, "Cut ring", -5, 4, 0.1, 0.6, 3.1),
        (clipping((9.0, 5.0), 0.06, 0.8, 1), red, "Gold clipping", 9, -3, 0.1, 2.2, 0.35),
        (clipping((7.0, 3.6), -0.09, 0.3, 2), scrap, "Gold clipping", 5, 9, 0.9, 0.4, 0.3),
        (clipping((6.0, 4.4), 0.12, 0.6, 3), scrap, "Gold clipping", 12, 5, 0.1, 4.0, 0.25),
        (clipping((11.0, 2.6), 0.05, 0.2, 4), scrap, "Gold clipping", -2, -10, 0.1, 5.6, 0.3),
        (curl(24, 5), scrap, "Gold wire", 1, -3, 0.0, 1.0, 0.4),
        (curl(17, 6), red, "Gold wire", -12, -7, 0.0, 3.4, 0.3),
        (pebble((3.6, 3.3, 2.2), 7, 0.05, 0.5), scrap, "Gold button", 3, 1.5, 1.0, 0.0, 1.0),
    ]
    for index in range(11):
        size = rng.uniform(0.45, 1.25)
        x, y = rng.normal(3, 7), rng.normal(-3, 7)
        left.append(
            (
                pebble((size, size * 0.9, size * 0.8), 210 + index, 0.12, 0.0, 14),
                scrap,
                "Gold grain",
                x,
                y,
                size * 0.7,
                0.0,
                0.05,
            )
        )
    square = brass("Brass square weights", 0.52, 31)
    cups = brass("Brass cup weights", 0.60, 21, turned=0.8)
    right = [
        (cup(9.4, 127), cups, "Cup weight", -4, 4, 0.1, 0.0, 11.0),
        (stamped(14.5, 6.3, 142, 3), square, "Square weight", 12.2, -8.4, 0.25, 0.5, 11.3),
    ]
    pan(collection, -1, math.radians(38), left, dish, wire, thread, 301)
    pan(collection, 1, math.radians(-12), right, dish, wire, thread, 302)
    paper(collection, rag_paper())
    stones(collection)
    cup_weights(collection, cups)
    weight_box(collection, square)
    tweezers(collection)
