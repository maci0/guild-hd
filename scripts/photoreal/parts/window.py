"""The window: sandstone reveal, mullion and sill, leaded forest glass, saddle bars, shutters and the winter street.

Direct sun and sky samples have to cross the glazing without caustics. The panes are therefore tinted
transparency for shadow, diffuse and rough glossy rays, and refract only what the camera or a mirror-sharp
surface sees. A rough glossy ray that refracted here would reach the sun with a second, unweighted sample.
"""

import math
from itertools import pairwise

import bpy
import kit
import numpy as np

NEAR, FAR = 0.40, 1.80  # the opening in y
GLASS_X = -1.50
SILL = 0.950
FOOT, HEAD = 0.948, 2.172  # the leaded panels in z
ROWS = 8
LIGHTS = ((0.462, 0.991, 4), (1.069, 1.738, 5))  # y0, y1, quarries across; the mullion spares the chalice its shadow
MULLION = 1.03
STREET = -0.35
X_AXIS = np.array([1.0, 0.0, 0.0])


# Geometry helpers


def noise(points, size: float, seed: int) -> np.ndarray:
    """Gradient noise, roughly -1..1, with features `size` metres across."""
    q = np.asarray(points, np.float64) / size
    cell = np.floor(q).astype(np.int64)
    f = q - cell
    u = f * f * f * (f * (f * 6 - 15) + 10)
    total = np.zeros(q.shape[:-1])
    for corner in np.ndindex(2, 2, 2):
        h = (
            (cell[..., 0] + corner[0]) * 73856093
            ^ (cell[..., 1] + corner[1]) * 19349663
            ^ (cell[..., 2] + corner[2]) * 83492791
        )
        h = (h ^ seed * 2654435761) & 0xFFFFFFFF
        h = ((h ^ (h >> 15)) * 2246822519) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 3266489917) & 0xFFFFFFFF
        h ^= h >> 16
        value, weight = 0.0, 1.0
        for axis in range(3):
            value = value + ((h >> (8 * axis) & 255) / 127.5 - 1) * (f[..., axis] - corner[axis])
            weight = weight * (u[..., axis] if corner[axis] else 1 - u[..., axis])
        total += weight * value
    return total * 1.5


def fbm(points, size: float, seed: int, octaves: int = 3) -> np.ndarray:
    return sum(noise(points, size / 2**k, seed + k) / 2**k for k in range(octaves)) / 1.6


def smooth(value, low: float, high: float) -> np.ndarray:
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.sqrt((vectors**2).sum(-1, keepdims=True)), 1e-12)


def slope(grid: np.ndarray, axis: int, close: bool) -> np.ndarray:
    if close:
        return np.roll(grid, -1, axis) - np.roll(grid, 1, axis)
    return np.gradient(grid, axis=axis)


def normals(grid: np.ndarray, close: bool = False) -> np.ndarray:
    return unit(np.cross(slope(grid, 1, close), slope(grid, 0, False)))


def fillet(corners, radii, step: float, close: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Round a polyline's corners and resample it. Returns the points and a 0..1 weight that peaks on corners."""
    corners = np.asarray(corners, np.float64)
    count, line, marks = len(corners), [], []
    for i, (point, radius) in enumerate(zip(corners, radii, strict=True)):
        if radius == 0 or (not close and i in (0, count - 1)):
            line.append(point[None])
            continue
        before, after = corners[i - 1] - point, corners[(i + 1) % count] - point
        reach = [min(radius, 0.45 * math.hypot(*v)) / math.hypot(*v) for v in (before, after)]
        t = np.linspace(0, 1, 7)[:, None]
        line.append(
            (1 - t) ** 2 * (point + before * reach[0]) + 2 * t * (1 - t) * point + t**2 * (point + after * reach[1])
        )
        marks.append(line[-1][3])
    line = np.concatenate(line + ([line[0][:1]] if close else []))
    length = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    stations = np.linspace(0, length[-1], max(4, round(length[-1] / step)) + 1)
    if close:
        stations = stations[:-1]
    points = np.stack([np.interp(stations, length, line[:, k]) for k in range(2)], 1)
    edge = np.zeros(len(points))
    for mark in marks:
        edge = np.maximum(edge, np.exp(-((points - mark) ** 2).sum(1) / 0.008**2))
    return points, edge


class Soup:
    """Quads gathered into one mesh, with named per-vertex attributes (floats or colours)."""

    def __init__(self):
        self.points, self.faces, self.data, self.count = [], [], {}, 0

    def add(self, points, faces, **data) -> None:
        points = np.asarray(points, np.float64).reshape(-1, 3)
        self.points.append(points)
        self.faces.append(np.asarray(faces) + self.count)
        self.count += len(points)
        for key, value in data.items():
            value = np.asarray(value, np.float64)
            shape = (
                (len(points), 3)
                if value.ndim and value.shape[-1] == 3 and value.size != len(points)
                else (len(points),)
            )
            self.data.setdefault(key, []).append(
                np.broadcast_to(value, shape) if value.ndim < 2 else value.reshape(shape)
            )

    def sheet(self, grid: np.ndarray, close: bool = False, **data) -> None:
        """A grid of points (rows, columns, 3). Its faces look along columns x rows."""
        rows, columns = grid.shape[:2]
        index = np.arange(rows * columns).reshape(rows, columns)
        if close:
            index = np.hstack([index, index[:, :1]])
        faces = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], -1).reshape(-1, 4)
        self.add(grid, faces, **data)

    def box(self, low, high, **data) -> None:
        (x0, y0, z0), (x1, y1, z1) = low, high
        self.prism([[x, y, z] for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], **data)

    def prism(self, eight, **data) -> None:
        """A box from its lower and upper rings of four corners, with split edges so that it shades flat."""
        eight = np.asarray(eight, np.float64)
        sides = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        self.add(eight[np.array(sides)].reshape(-1, 3), np.arange(24).reshape(6, 4), **data)

    def build(self, collection, name: str, material, uv: str | None = None) -> bpy.types.Object:
        points, faces = np.concatenate(self.points), np.concatenate(self.faces).astype(np.int32)
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(points))
        mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
        mesh.loops.add(faces.size)
        mesh.loops.foreach_set("vertex_index", faces.ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 4, dtype=np.int32))
        mesh.update(calc_edges=True)
        mesh.shade_smooth()
        for key, pieces in self.data.items():
            values = np.concatenate(pieces).astype(np.float32)
            if key == uv:
                layer = mesh.uv_layers.new(name="UVMap")
                layer.uv.foreach_set("vector", values[faces.ravel()][:, :2].ravel())
            elif values.ndim == 2:
                colour = np.concatenate([values, np.ones((len(values), 1), np.float32)], 1)
                mesh.attributes.new(key, "FLOAT_COLOR", "POINT").data.foreach_set("color", colour.ravel())
            else:
                mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", values)
        mesh.materials.append(material)
        return kit.add(collection, name, mesh)


def eye_only(item: bpy.types.Object) -> None:
    """Hide from every ray except those from the camera, directly or through clear glass."""
    item.visible_diffuse = item.visible_glossy = item.visible_shadow = item.visible_volume_scatter = False


def tube(path, radius, sides: int = 10, ring=None) -> np.ndarray:
    """A swept grid around a 3D path. `radius` is a number or one value per point; `ring` replaces the circle."""
    path = np.asarray(path, np.float64)
    tangent = unit(np.gradient(path, axis=0))
    side = np.empty_like(path)
    start = X_AXIS if abs(tangent[0, 0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    for i, t in enumerate(tangent):
        start = start - (start * t).sum() * t
        start = start / math.sqrt((start**2).sum())
        side[i] = start
    up = np.cross(tangent, side)
    if ring is None:
        angle = np.linspace(0, 2 * math.pi, sides, endpoint=False)
        ring = np.stack([np.cos(angle), np.sin(angle)], 1)
    scale = np.broadcast_to(radius, len(path))[:, None, None]
    return path[:, None] + scale * (side[:, None] * ring[None, :, :1] + up[:, None] * ring[None, :, 1:])


def lathe(profile, segments: int) -> np.ndarray:
    """Revolve (radius, height) points about Z; list them from the top down the inside or up the outside."""
    angle = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    r, z = np.asarray(profile, np.float64).T
    return np.stack([r[:, None] * np.cos(angle), r[:, None] * np.sin(angle), np.repeat(z[:, None], segments, 1)], -1)


def turn(points, angle: float, offset) -> np.ndarray:
    """Rotate about Z, then move."""
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    return np.stack([x * c - y * s, x * s + y * c, z], -1) + np.asarray(offset)


# Shader helpers


class Nodes:
    """Terse node building. Sockets, numbers and colours can all serve as inputs."""

    def __init__(self, material):
        self.tree = material.node_tree

    def new(self, kind: str, inputs: dict | None = None, **settings):
        node = self.tree.nodes.new(f"ShaderNode{kind}")
        for key, value in settings.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.set(node.inputs[key], value)
        return node

    def set(self, socket, value) -> None:
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        elif isinstance(value, tuple) and len(value) == 3 and socket.type == "RGBA":
            socket.default_value = (*value, 1)
        else:
            socket.default_value = value

    def math(self, operation: str, a, b=0.0):
        return self.new("Math", {0: a, 1: b}, operation=operation).outputs[0]

    def mix(self, factor, a, b, blend: str = "MIX"):
        return self.new("Mix", {0: factor, 6: a, 7: b}, data_type="RGBA", blend_type=blend).outputs[2]

    def range(self, value, low: float, high: float, start: float = 0.0, end: float = 1.0):
        inputs = {"Value": value, "From Min": low, "From Max": high, "To Min": start, "To Max": end}
        return self.new("MapRange", inputs, interpolation_type="SMOOTHSTEP").outputs[0]

    def attribute(self, name: str, output: str = "Fac"):
        return self.new("Attribute", attribute_name=name).outputs[output]

    def noise(self, size: float, detail: float = 4.0, roughness: float = 0.55, stretch=(1, 1, 1)):
        """Noise in 0..1 with features `size` metres across in object space."""
        where = self.new("Mapping", {"Vector": self.new("TexCoord").outputs["Object"], "Scale": stretch})
        inputs = {"Vector": where.outputs[0], "Scale": 1 / size, "Detail": detail, "Roughness": roughness}
        return self.new("TexNoise", inputs).outputs[0]

    def bump(self, height, distance: float, normal=None):
        node = self.new("Bump", {"Height": height, "Distance": distance})
        if normal is not None:
            self.set(node.inputs["Normal"], normal)
        return node.outputs[0]


def source(shader, name: str):
    return shader.inputs[name].links[0].from_socket


def surface(name: str, colour, dark, size: float, roughness=(0.5, 0.75), bump: float = 0.0004, metallic: float = 0.0):
    """A plain material: two colours, roughness and relief driven by noise at two scales."""
    material, shader = kit.principled(name, Metallic=metallic)
    n = Nodes(material)
    broad, fine = n.noise(size, 5), n.noise(size / 9, 4)
    n.set(
        shader.inputs["Base Color"],
        n.mix(
            n.range(n.math("ADD", n.math("MULTIPLY", broad, 0.7), n.math("MULTIPLY", fine, 0.3)), 0.35, 0.65),
            dark,
            colour,
        ),
    )
    n.set(shader.inputs["Roughness"], n.range(fine, 0.3, 0.7, *roughness))
    n.set(shader.inputs["Normal"], n.bump(n.math("ADD", broad, n.math("MULTIPLY", fine, 0.4)), bump))
    return material


def stone_material():
    """Buff sandstone under a limewash that has worn off the arrises, with dust and soot. Attributes: edge, joint, wash, dust."""
    material, shader, _ = kit.pbr("Window sandstone", "worn_rock_natural_01", 0.55, "2k", 0.0022)
    n = Nodes(material)
    edge, joint, wash, dust = (n.attribute(name) for name in ("edge", "joint", "wash", "dust"))
    patches, fine, broad = n.noise(0.05, 6, 0.65), n.noise(0.004, 3), n.noise(0.35, 3)
    rock = n.new("HueSaturation", {"Color": source(shader, "Base Color"), "Saturation": 0.55, "Value": 1.15}).outputs[0]
    rock = n.mix(n.range(broad, 0.35, 0.65, 0, 0.5), rock, (0.30, 0.25, 0.19))
    rock = n.mix(n.math("MULTIPLY", joint, 0.85), rock, (0.46, 0.42, 0.35))
    lime = n.mix(n.range(broad, 0.3, 0.7), (0.53, 0.48, 0.395), (0.63, 0.595, 0.525))
    lime = n.mix(n.range(patches, 0.45, 0.75, 0, 0.18), lime, (0.44, 0.39, 0.31))
    # Handling wears the coat through at corners first, then in patches.
    rubbed = n.math("MULTIPLY", n.math("POWER", edge, 1.6), n.range(n.noise(0.08, 4, 0.6), 0.36, 0.60, 0.05, 0.62))
    flaking = n.math("MULTIPLY", n.range(n.noise(0.22, 3), 0.46, 0.64, 0.14, 0.72), patches)
    cover = n.math("SUBTRACT", n.math("SUBTRACT", 0.70, rubbed), flaking)
    cover = n.math("MULTIPLY", n.range(n.math("ADD", cover, n.math("MULTIPLY", fine, 0.12)), 0.42, 0.53), wash)
    colour = n.mix(cover, rock, lime)
    crevice = n.range(n.new("NewGeometry").outputs["Pointiness"], 0.42, 0.5, 0.55, 0.0)
    colour = n.mix(crevice, colour, (0.10, 0.08, 0.06))
    beds = n.noise(0.02, 7, 0.68, (1, 0.35, 1))
    colour = n.mix(n.math("MULTIPLY", n.range(beds, 0.42, 0.62), 0.35), colour, (0.24, 0.19, 0.135))
    colour = n.mix(
        n.math("MULTIPLY", n.range(n.noise(0.045, 5, 0.6), 0.60, 0.68), n.range(wash, 0, 1, 0.65, 0.1)),
        colour,
        (0.085, 0.066, 0.05),
    )
    # Hands, wet sleeves and years of soot grey the wall just above the sill.
    height = n.new("SeparateXYZ", {0: n.new("TexCoord").outputs["Object"]}).outputs[2]
    stain = n.math("MULTIPLY", n.range(height, 0.95, 1.32, 0.75, 0.10), n.range(patches, 0.34, 0.66, 0.15, 1.0))
    colour = n.mix(n.math("MULTIPLY", stain, wash), colour, (0.20, 0.165, 0.12))
    settled = n.math(
        "MULTIPLY",
        dust,
        n.range(n.math("ADD", n.math("MULTIPLY", patches, 0.6), n.math("MULTIPLY", fine, 0.4)), 0.36, 0.68, 0, 0.8),
    )
    colour = n.mix(settled, colour, (0.34, 0.315, 0.27))
    n.set(shader.inputs["Base Color"], colour)
    n.set(shader.inputs["Roughness"], n.range(patches, 0.3, 0.7, 0.72, 0.92))
    relief = n.bump(
        n.math("ADD", n.math("MULTIPLY", cover, 0.6), n.math("MULTIPLY", fine, 0.5)), 0.0005, source(shader, "Normal")
    )
    n.set(shader.inputs["Normal"], relief)
    return material


def glass_material():
    """See the module docstring. Attributes: `tint` to the eye (per face), `sun` to light (the whole pane), dirt and frost.

    The light branch reads one attribute and no textures, because every shadow ray to the sun and sky runs it.
    """
    material = bpy.data.materials.new("Forest glass")
    material.use_nodes = True
    material.node_tree.nodes.clear()
    n = Nodes(material)
    grime = n.math("MULTIPLY", n.attribute("grime"), n.range(n.noise(0.008, 6, 0.7), 0.30, 0.62))
    waves = n.bump(n.noise(0.009, 1), 0.00001)
    glass = n.new("BsdfGlass", {"Color": n.attribute("tint", "Color"), "Roughness": 0.0, "IOR": 1.52, "Normal": waves})
    film = n.new(
        "MixShader",
        {
            0: 0.35,
            1: n.new("BsdfDiffuse", {"Color": (0.17, 0.15, 0.12)}).outputs[0],
            2: n.new("BsdfTranslucent", {"Color": (0.16, 0.145, 0.11)}).outputs[0],
        },
    )
    ferns = n.math(
        "ADD", n.math("MULTIPLY", n.noise(0.011, 8, 0.72), 0.75), n.math("MULTIPLY", n.noise(0.045, 3), 0.45)
    )
    frost = n.math("MULTIPLY", n.range(n.math("SUBTRACT", n.attribute("frost"), ferns), -0.12, 0.16), 0.6)
    ice = n.new(
        "MixShader",
        {
            0: 0.5,
            1: n.new("BsdfDiffuse", {"Color": (0.62, 0.65, 0.68)}).outputs[0],
            2: n.new("BsdfTranslucent", {"Color": (0.50, 0.53, 0.56)}).outputs[0],
        },
    )
    seen = n.new("MixShader", {0: grime, 1: glass.outputs[0], 2: film.outputs[0]})
    seen = n.new("MixShader", {0: frost, 1: seen.outputs[0], 2: ice.outputs[0]})
    light = n.new("BsdfTransparent", {"Color": n.attribute("sun", "Color")})
    path = n.new("LightPath").outputs
    sharp = n.math("MAXIMUM", path["Is Camera Ray"], path["Is Singular Ray"])
    face = n.new("MixShader", {0: sharp, 1: light.outputs[0], 2: seen.outputs[0]})
    n.new("OutputMaterial", {"Surface": face.outputs[0]})
    return material


def mist_material():
    """Thin sheets of morning mist. Attribute: density."""
    material = bpy.data.materials.new("Street mist")
    material.use_nodes = True
    material.node_tree.nodes.clear()
    n = Nodes(material)
    faces = [n.new(kind, {"Color": (0.75, 0.75, 0.74)}).outputs[0] for kind in ("BsdfDiffuse", "BsdfTranslucent")]
    drops = n.new("MixShader", {0: 0.5, 1: faces[0], 2: faces[1]}).outputs[0]
    veil = n.new("MixShader", {0: n.attribute("density"), 1: n.new("BsdfTransparent").outputs[0], 2: drops}).outputs[0]
    n.new("OutputMaterial", {"Surface": veil})
    return material


def lead_material(name: str, bright: float):
    material, shader = kit.principled(name)
    n = Nodes(material)
    broad, fine = n.noise(0.03, 5, 0.6), n.noise(0.0022, 4)
    metal = n.mix(
        n.range(fine, 0.3, 0.7),
        (0.30 * bright, 0.31 * bright, 0.33 * bright),
        (0.42 * bright, 0.43 * bright, 0.45 * bright),
    )
    crust = n.range(broad, 0.46, 0.66, 0.0, 0.8 / bright)
    n.set(shader.inputs["Base Color"], n.mix(crust, metal, (0.185, 0.19, 0.195)))
    n.set(shader.inputs["Metallic"], n.math("SUBTRACT", 0.95, crust))
    n.set(shader.inputs["Roughness"], n.range(fine, 0.25, 0.75, 0.42 / bright, 0.68 / bright))
    n.set(shader.inputs["Normal"], n.bump(n.math("ADD", fine, n.math("MULTIPLY", broad, 2.0)), 0.0002))
    return material


def iron_material():
    material, shader = kit.principled("Window iron")
    n = Nodes(material)
    broad, fine = n.noise(0.025, 6, 0.65), n.noise(0.0016, 4)
    rust = n.range(n.math("ADD", n.math("MULTIPLY", broad, 0.75), n.math("MULTIPLY", fine, 0.25)), 0.46, 0.60)
    n.set(
        shader.inputs["Base Color"],
        n.mix(rust, (0.105, 0.098, 0.092), n.mix(fine, (0.085, 0.038, 0.020), (0.21, 0.095, 0.042))),
    )
    n.set(shader.inputs["Metallic"], n.math("SUBTRACT", 0.9, n.math("MULTIPLY", rust, 0.85)))
    n.set(shader.inputs["Roughness"], n.range(rust, 0, 1, 0.42, 0.85))
    n.set(
        shader.inputs["Normal"],
        n.bump(n.math("ADD", n.math("MULTIPLY", broad, 1.5), n.math("MULTIPLY", fine, 0.6)), 0.0006),
    )
    return material


def oak_material():
    """Shutter boards: weathered oak read along the grain (UV in metres), darkened by hands and hinge rust."""
    material, shader, _ = kit.pbr("Shutter oak", "rough_wood", 0.5, "1k", 0.0025, uv=True)
    n = Nodes(material)
    tone, edge, fine = n.attribute("tone"), n.attribute("edge"), n.noise(0.09, 5, 0.6, (1, 1, 0.25))
    warm = n.new(
        "HueSaturation",
        {"Color": source(shader, "Base Color"), "Saturation": 1.15, "Value": n.range(tone, 0, 1, 0.95, 1.35)},
    ).outputs[0]
    colour = n.mix(0.55, warm, (0.78, 0.55, 0.36), "MULTIPLY")
    colour = n.mix(n.range(fine, 0.42, 0.72, 0, 0.55), colour, (0.055, 0.036, 0.022))
    n.set(shader.inputs["Base Color"], n.mix(n.math("MULTIPLY", edge, 0.35), colour, (0.24, 0.165, 0.10)))
    return material


# Stonework


def carve(grid, close: bool, edge, stations, joints, seed: int, wash: float) -> tuple[np.ndarray, dict]:
    """Dress a swept stone: sag, chisel furrows, chipped arrises and mortar joints across the stations."""
    normal = normals(grid, close)
    across = np.cumsum(np.sqrt((np.diff(grid[0], axis=0, prepend=grid[0][:1]) ** 2).sum(1)))[None]
    along = np.asarray(stations)[:, None]
    block = np.searchsorted(joints, stations)[:, None]
    tilt = np.where(block % 2, 0.72, -0.60) + 0.05 * block
    furrow = np.sin(
        (across * np.sin(tilt) + along * np.cos(tilt)) * (2 * math.pi / 0.0085) + 3.5 * noise(grid, 0.04, seed + 9)
    )
    depth = 0.0016 * fbm(grid, 0.22, seed) + 0.0007 * fbm(grid, 0.035, seed + 3)
    depth += 0.00028 * furrow * smooth(noise(grid, 0.12, seed + 5), -0.45, 0.25) * (1 - edge)
    depth += (block % 3 - 1) * 0.0007
    joint = np.zeros((len(stations), 1))
    if joints:
        wander = along + 0.0012 * noise(grid, 0.03, seed + 7)
        gap = np.min([np.abs(wander - j) for j in joints], axis=0)
        joint = np.exp(-((gap / 0.0032) ** 4))
        edge = np.maximum(edge * np.ones_like(gap), 0.7 * np.exp(-((gap / 0.007) ** 2)))
    edge = edge * np.ones(grid.shape[:2])
    depth -= 0.0030 * joint
    depth -= edge * (
        0.0008
        + 0.0060 * smooth(noise(grid, 0.028, seed + 11), 0.34, 0.70)
        + 0.0012 * smooth(noise(grid, 0.009, seed + 12), 0.2, 0.6)
    )
    data = {"edge": edge, "joint": joint * np.ones(grid.shape[:2]), "wash": wash, "dust": 0.0}
    return grid + normal * depth[..., None], data


def capped(grid: np.ndarray, inset: float) -> np.ndarray:
    """Close a tube's ends with slightly rounded faces."""
    ends = []
    for row, step in ((grid[0], grid[0] - grid[1]), (grid[-1], grid[-1] - grid[-2])):
        middle, out = row.mean(0), unit(step.mean(0))
        shrink = 1 - inset / np.sqrt(((row - middle) ** 2).sum(1).mean())
        ends.append(
            [
                row + out * inset * 0.0,
                middle + (row - middle) * shrink + out * inset * 0.8,
                middle + (row - middle) * 0.5 + out * inset,
                middle + (row - middle) * 0.002 + out * inset,
            ]
        )
    return np.concatenate([np.array(ends[0][:0:-1]), grid, np.array(ends[1][1:])])


def extrude(profile: np.ndarray, stations: np.ndarray, vertical: bool) -> np.ndarray:
    """A grid of profile points at every station: an (x, y) plan raised along z, or an (x, z) section run along y."""
    x, other = (np.tile(profile[:, k], (len(stations), 1)) for k in range(2))
    along = np.repeat(np.asarray(stations)[:, None], len(profile), 1)
    return np.stack([x, other, along] if vertical else [x, along, other], -1)


def stonework(collection, material) -> np.ndarray:
    """Jambs, lintel, mullion and sill. Returns the sill's top points, for things to stand on."""
    soup = Soup()
    radii = (0, 0.012, 0.004, 0.004, 0.011, 0)
    plan = [(-1.60, 1.812), (-1.60, 1.744), (-1.532, 1.740), (-1.486, 1.737), (-1.352, 1.788), (-1.344, 1.812)]
    # The hero camera sees the far jamb; the near one and the lintel show only in reflections.
    for far, step, joints, seed in (
        (True, 0.0036, (1.318, 1.702, 2.046), 11),
        (False, 0.006, (1.262, 1.655, 1.990), 29),
    ):
        profile, edge = fillet(plan, radii, step)
        if not far:
            profile, edge = (profile * (1, -1) + (0, NEAR + FAR))[::-1], edge[::-1]
        height = np.arange(0.93, 2.215, step)
        grid, data = carve(extrude(profile, height, True), False, edge[None], height, joints, seed, 1.0)
        soup.sheet(grid, **data)

    plan = [(-1.60, 2.215), (-1.60, 2.176), (-1.532, 2.173), (-1.486, 2.171), (-1.352, 2.192), (-1.344, 2.215)]
    profile, edge = fillet(plan, radii, 0.006)
    width = np.arange(NEAR - 0.01, FAR + 0.01, 0.006)
    grid, data = carve(extrude(profile[::-1], width, False), False, edge[None, ::-1], width, (1.13,), 41, 1.0)
    soup.sheet(grid, **data)

    # The mullion is chamfered on all four corners; the panels sit in its grooves.
    half = [(-1.566, 0.019), (-1.528, 0.039), (-1.472, 0.039), (-1.424, 0.019)]
    profile, edge = fillet([(x, -y) for x, y in half] + half[::-1], (0.006,) * 8, 0.0036, close=True)
    height = np.arange(0.93, 2.215, 0.0036)
    grid, data = carve(extrude(profile + (0, MULLION), height, True), True, edge[None], height, (1.55,), 53, 0.85)
    soup.sheet(grid, True, **data)

    section = [(-1.60, 0.900), (-1.60, 0.930), (-1.515, SILL), (-1.254, SILL - 0.001)]
    section += [(-1.246, 0.941), (-1.247, 0.912), (-1.260, 0.900), (-1.340, 0.900)]
    profile, edge = fillet(section, (0, 0.01, 0.02, 0.009, 0.006, 0.010, 0.005, 0), 0.003)
    width = np.arange(NEAR - 0.032, FAR + 0.033, 0.003)
    grid, data = carve(extrude(profile, width, False), False, edge[None], width, (), 67, 0.0)
    top = profile[:, 1] > SILL - 0.004
    # Elbows and tools have dished the front half of the sill.
    worn = smooth(grid[..., 0], -1.42, -1.27) * (0.5 + 0.5 * np.cos((grid[..., 1] - 1.02) / 0.42 * 2.2)) * top
    grid[..., 2] -= 0.0030 * np.clip(worn, 0, 1)
    corner = np.maximum(
        smooth(grid[..., 0], -1.40, -1.49),
        np.maximum(smooth(grid[..., 1], 1.62, 1.745), smooth(grid[..., 1], 0.58, 0.455)),
    )
    data["dust"] = np.clip(0.30 + 0.75 * corner + 0.35 * noise(grid, 0.09, 71) - 0.35 * worn, 0, 1) * top
    ends = capped(grid, 0.004)
    padded: dict = {k: np.pad(v * np.ones(grid.shape[:2]), ((3, 3), (0, 0)), "edge") for k, v in data.items()}
    soup.sheet(ends, **padded)
    soup.build(collection, "Window stone", material)
    return grid[:, top].reshape(-1, 3)


# Glazing


def pane(corners, bounds, rng, inner: Soup, outer: Soup, seeds: Soup, bullseye: bool) -> None:
    """One quarry: two wavy faces a couple of millimetres apart, tilted in its lead, with bubbles between."""
    count = 20
    s, t = np.meshgrid(np.linspace(0, 1, count), np.linspace(0, 1, count), indexing="ij")
    a, b, c, d = corners  # around the quarry
    flat = (1 - s)[..., None] * ((1 - t)[..., None] * a + t[..., None] * d) + s[..., None] * (
        (1 - t)[..., None] * b + t[..., None] * c
    )
    y, z = np.clip(flat[..., 0], bounds[0], bounds[1]), np.clip(flat[..., 1], FOOT, HEAD)
    y0, z0 = (a[0] + c[0]) / 2, (a[1] + c[1]) / 2
    drawn, seed = rng.uniform(0, math.pi), int(rng.integers(1 << 30))
    base, wave = rng.uniform(0.0019, 0.0027), rng.uniform(0.5, 1.2)

    def thickness(dy, dz):
        along, across = dy * math.cos(drawn) + dz * math.sin(drawn), dz * math.cos(drawn) - dy * math.sin(drawn)
        streaks = np.stack([along * 0.16, across, np.zeros_like(across)], -1)
        lumps = np.stack([dy, dz, np.full_like(dy, 0.5)], -1)
        value = wave * (
            0.00009 * noise(streaks, 0.026, seed)
            + 0.000022 * noise(streaks, 0.010, seed + 1)
            + 0.00016 * noise(lumps, 0.055, seed + 2)
        )
        if bullseye:
            r = np.sqrt(dy**2 + dz**2)
            value = value + 0.0030 * np.exp(-((r / 0.0085) ** 2)) + 0.00016 * np.cos(r / 0.0021) * np.exp(-r / 0.022)
        return base + value

    dy, dz = y - y0, z - z0
    thick, e = thickness(dy, dz), 0.003
    bend = (
        thickness(dy + e, dz) + thickness(dy - e, dz) + thickness(dy, dz + e) + thickness(dy, dz - e) - 4 * thick
    ) / e**2
    # Thick spots gather sunlight on the bench and thin ones spread it, about 2 m away.
    gather = 1 + 0.32 * np.tanh(-bend / 0.8)
    lean = np.clip(rng.normal(0, 0.009, 2), -0.016, 0.016)
    dome = rng.normal(0.0004, 0.0006)
    middle = GLASS_X + lean[0] * dy + lean[1] * dz + dome * (1 - (dy**2 + dz**2) / 0.05**2)
    colours = np.array(
        [
            (0.80, 0.90, 0.74),
            (0.76, 0.86, 0.74),
            (0.86, 0.90, 0.70),
            (0.75, 0.88, 0.82),
            (0.89, 0.93, 0.85),
            (0.88, 0.83, 0.62),
            (0.58, 0.76, 0.52),
        ]
    )
    tint = colours[rng.choice(len(colours), p=(0.27, 0.21, 0.17, 0.12, 0.13, 0.06, 0.04))] ** rng.uniform(0.6, 1.15)
    tint = (
        tint[None, None]
        ** (thick / 0.0023 * (1 + 0.25 * noise(np.stack([dy * 0.4, dz, dy * 0], -1), 0.03, seed + 4)))[..., None]
    )
    border = np.minimum(
        np.minimum(np.minimum(s, 1 - s), np.minimum(t, 1 - t)) * 0.098,
        np.minimum(np.minimum(y - bounds[0], bounds[1] - y), np.minimum(z - FOOT, HEAD - z)),
    )
    low = smooth(-dz, -0.01, 0.07)
    grime = np.clip(
        rng.uniform(0.3, 1.0) * np.exp(-np.maximum(border - 0.0052, 0) / (0.0016 + 0.0045 * low * rng.uniform()))
        + 0.02,
        0,
        0.9,
    )
    # Breath freezes on the coldest glass: the foot of the lowest quarries.
    frost = rng.uniform(0.45, 1.2) * smooth(0.02 - dz, 0.0, 0.085) * smooth(z0, FOOT + 0.42, FOOT + 0.05)
    veil = 0.88 * gather * (1 - 0.35 * grime) * (1 - 0.35 * smooth(frost, 0.45, 0.85))
    share = {"tint": np.sqrt(tint), "sun": tint * veil[..., None], "grime": grime, "frost": frost}
    room = np.stack([middle + thick / 2, y, z], -1)
    back = np.stack([middle - thick / 2, y, z], -1)
    if normals(room)[count // 2, count // 2, 0] < 0:
        inner.sheet(room[:, ::-1], **{key: value[:, ::-1] for key, value in share.items()})
        outer.sheet(back, tint=share["tint"])
    else:
        inner.sheet(room, **share)
        outer.sheet(back[:, ::-1], tint=share["tint"][:, ::-1])

    # Bubbles are cavities, so their faces look inwards.
    for _ in range(int(rng.integers(3, 15))):
        i, j = rng.integers(3, count - 3, 2)
        if border[i, j] < 0.008:
            continue
        size = min(float(rng.lognormal(math.log(0.00032), 0.45)), 0.0010)
        ball = lathe([(math.sin(v), -math.cos(v)) for v in np.linspace(0.02, math.pi - 0.02, 6)], 8)[:, ::-1]
        length, deep = size * rng.uniform(1.0, 3.2), min(size, thick[i, j] * 0.36)
        u, v = ball[..., 0] * length, ball[..., 1] * size
        jitter = rng.uniform(-0.002, 0.002, 2)
        place = np.stack(
            [
                middle[i, j] + ball[..., 2] * deep,
                y[i, j] + jitter[0] + u * math.cos(drawn) - v * math.sin(drawn),
                z[i, j] + jitter[1] + u * math.sin(drawn) + v * math.cos(drawn),
            ],
            -1,
        )
        seeds.sheet(place, True, tint=np.ones((*ball.shape[:2], 3)))


def came(path, rng, lead: Soup, putty: Soup) -> None:
    """A soft lead strip along a path in the glass plane, with the cement squeezed out beside it."""
    path = np.asarray(path, np.float64)
    length = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    at = np.linspace(0, length[-1], max(3, round(length[-1] / 0.006)))
    line = np.stack(
        [np.full(len(at), GLASS_X), np.interp(at, length, path[:, 0]), np.interp(at, length, path[:, 1])], 1
    )
    seed = int(rng.integers(1 << 30))
    line[:, 1] += 0.0005 * noise(line, 0.05, seed)
    line[:, 2] += 0.0005 * noise(line, 0.05, seed + 1)
    line[:, 0] += 0.0008 * noise(line, 0.13, seed + 2)
    tangent = unit(np.gradient(line, axis=0))
    side = unit(np.cross(X_AXIS, tangent))
    angle = np.linspace(0, 2 * math.pi, 14, endpoint=False)
    ring = (
        np.sign(np.cos(angle)) * np.abs(np.cos(angle)) ** 0.62 * 0.0050,
        np.sign(np.sin(angle)) * np.abs(np.sin(angle)) ** 0.55 * 0.0028,
    )
    wide = 1 + 0.08 * noise(line, 0.03, seed + 3)[:, None]
    grid = line[:, None] + side[:, None] * (wide * ring[0])[..., None] + X_AXIS * ring[1][None, :, None]
    dent = 0.00013 * fbm(grid, 0.011, seed + 4, 2) - 0.0006 * smooth(noise(grid, 0.022, seed + 5), 0.5, 0.8)
    lead.sheet(grid + normals(grid, True) * dent[..., None], True)
    ragged = 0.0062 + 0.0011 * noise(line, 0.012, seed + 6) + 0.0005 * noise(line, 0.004, seed + 7)
    for face in (1, -1):
        rim = np.array([(-1, 0.0008), (-0.72, 0.0021), (0.72, 0.0021), (1, 0.0008)])
        strip = (
            line[:, None]
            + side[:, None] * (ragged[:, None] * rim[:, 0])[..., None]
            + X_AXIS * (face * rim[:, 1])[None, :, None]
        )
        putty.sheet(strip[:, ::-face])


def solder(y: float, z: float, rng, soup: Soup) -> None:
    angle, radius = np.linspace(0, 2 * math.pi, 18, endpoint=False), np.linspace(0.02, 1, 6)
    for face in (1, -1):
        reach = rng.uniform(0.0080, 0.0102) * (
            1 + 0.16 * np.cos(4 * angle + rng.normal(0, 0.3)) + 0.10 * np.cos(angle * 2 + rng.uniform(0, 6))
        )
        lift = rng.uniform(0.0004, 0.0011)
        out = GLASS_X + face * (
            0.0020
            + (0.0009 + lift) * (1 - radius[:, None] ** 2.4)
            + 0.00025 * np.cos(angle * 3 + rng.uniform(0, 6)) * radius[:, None]
        )
        grid = np.stack(
            [out, y + radius[:, None] * reach * np.cos(angle), z + radius[:, None] * reach * np.sin(angle)], -1
        )
        soup.sheet(grid[:, ::-face], True)


def glazing(collection, iron: Soup) -> None:
    rng = np.random.default_rng(1400)
    inner, outer, seeds, lead, putty, joints, wire = (Soup() for _ in range(7))
    step = (HEAD - FOOT) / ROWS
    for y0, y1, columns in LIGHTS:
        width = (y1 - y0) / columns
        shake = rng.normal(0, 0.0011, (columns + ROWS + 3, columns + ROWS + 3, 2))

        def node(i: int, j: int, y0=y0, width=width, shake=shake, y1=y1) -> np.ndarray:
            """Lattice crossings; i counts lines rising with y and j lines falling."""
            y, z = y0 + width * (i + j) / 2, FOOT + step * (i - j) / 2
            slip = shake[i + 1, j + ROWS + 1]
            free_y, free_z = y0 + 1e-6 < y < y1 - 1e-6, FOOT + 1e-6 < z < HEAD - 1e-6
            return np.array([y + slip[0] * free_y * free_z, z + slip[1] * free_y * free_z])

        def inside(point, slack: float, y0=y0, y1=y1) -> bool:
            return y0 - slack <= point[0] <= y1 + slack and FOOT - slack <= point[1] <= HEAD + slack

        spans = range(-1, columns + ROWS + 1), range(-ROWS - 1, columns + 1)
        special = int(rng.integers(12, 20))
        whole = 0
        for i in spans[0]:
            for j in spans[1]:
                corners = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
                if inside((corners[0] + corners[2]) / 2, 0.004):
                    whole += 1
                    pane(corners, (y0, y1), rng, inner, outer, seeds, whole % special == 7)
        for fixed in (0, 1):
            for i in spans[fixed]:
                line = [
                    p for p in (node(i, j) if fixed == 0 else node(j, i) for j in spans[1 - fixed]) if inside(p, 0.0005)
                ]
                if len(line) > 1:
                    came(line, rng, lead, putty)
                if fixed == 0:
                    for y, z in line:
                        solder(y, z, rng, joints)
        for ends in (
            ((y0, FOOT), (y1, FOOT)),
            ((y0, HEAD), (y1, HEAD)),
            ((y0, FOOT), (y0, HEAD)),
            ((y1, FOOT), (y1, HEAD)),
        ):
            came(ends, rng, lead, putty)

        for row in (5, 11):  # half rows of the lattice, so that the bars pass crossings they can be tied to
            z = FOOT + step * row / 2
            bar_x = GLASS_X + 0.0118
            reach = np.arange(y0 - 0.012, y1 + 0.012, 0.004)
            line = np.stack([np.full(len(reach), bar_x), reach, np.full(len(reach), z)], 1)
            line += 0.0016 * np.stack([noise(line, 0.2, row), 0 * reach, noise(line, 0.23, row + 1)], 1)
            ring, _ = fillet([(-1, -1), (1, -1), (1, 1), (-1, 1)], (0.45,) * 4, 0.35, close=True)
            grid = tube(line, 0.0061, ring=ring)
            iron.sheet(grid + normals(grid, True) * (0.0006 * fbm(grid, 0.018, row + 3))[..., None], True)
            first = row % 2
            for k in range(first, 2 * columns, 4):
                y = y0 + width * k / 2
                if y - y0 < 0.03 or y1 - y < 0.03:
                    continue
                y += rng.uniform(-0.002, 0.002)
                turnaround = np.linspace(-0.35, 2 * math.pi + 0.35, 34)
                loop = np.stack(
                    [
                        bar_x - 0.0088 * np.cos(turnaround),
                        y + 0.0017 * np.sin(turnaround / 2) * np.ones(34),
                        z + 0.0088 * np.sin(turnaround),
                    ],
                    1,
                )
                wire.sheet(tube(loop, 0.00105, 8), True)
                fall, lean = np.linspace(0, 1, 44), rng.uniform(-0.5, 0.5)
                for strand in (0, math.pi):
                    twist = strand + fall * 15
                    tail = np.stack(
                        [
                            bar_x + 0.0094 + 0.0010 * np.cos(twist) - 0.004 * fall**2,
                            y + 0.0010 * np.sin(twist) + 0.016 * lean * fall,
                            z - 0.019 * fall,
                        ],
                        1,
                    )
                    wire.sheet(tube(tail, 0.0010, 8), True)
    glass, lead_grey = glass_material(), lead_material("Lead came", 1.0)
    inner.build(collection, "Quarries", glass)
    # One hit per shadow ray is enough: the inner face already carries the tint of the whole pane.
    eye_only(outer.build(collection, "Quarries, street side", glass))
    eye_only(seeds.build(collection, "Seeds in the glass", glass))
    lead.build(collection, "Lead cames", lead_grey)
    wire.build(collection, "Bar ties", lead_grey)
    joints.build(collection, "Solder joints", lead_material("Solder", 1.35))
    putty.build(
        collection,
        "Glazing cement",
        surface("Glazing cement", (0.24, 0.22, 0.18), (0.10, 0.09, 0.075), 0.01, (0.8, 0.95)),
    )


# Shutters


def shutter(low: float, high: float, hinge: float, rng, wood: Soup, iron: Soup) -> None:
    """One leaf folded back flat against the wall. `hinge` is the y of its pintles."""
    foot, top, back, face = 0.972, 2.172, -1.324, -1.301
    widths = rng.uniform(0.85, 1.15, 3)
    edges = low + (high - low) * np.concatenate([[0], np.cumsum(widths) / widths.sum()])
    for left, right in pairwise(edges):
        seed = int(rng.integers(1 << 30))
        plan = [(back, left + 0.001), (face, left + 0.001), (face, right - 0.001), (back, right - 0.001)]
        profile, edge = fillet(plan, (0.002, 0.004, 0.004, 0.002), 0.005, close=True)
        profile, edge = np.concatenate([profile, profile[:1]]), np.concatenate([edge, edge[:1]])
        height = np.arange(foot + rng.uniform(-0.003, 0.003), top + rng.uniform(-0.003, 0.003), 0.011)
        grid = np.stack(
            [
                np.tile(profile[:, 0], (len(height), 1)),
                np.tile(profile[:, 1], (len(height), 1)),
                np.repeat(height[:, None], len(profile), 1),
            ],
            -1,
        )
        stretched = grid * np.array([1, 1, 0.12])
        normal = normals(grid)
        normal[:, 0] = normal[:, -1] = unit(normal[:, 0] + normal[:, -1])
        relief = 0.0009 * fbm(stretched, 0.03, seed) - edge * 0.0028 * smooth(
            noise(grid * np.array([1, 1, 0.35]), 0.025, seed + 4), 0.1, 0.6
        )
        cup = 0.0022 * (((grid[..., 1] - left) / (right - left) - 0.5) ** 2 * 4) * rng.uniform(-0.2, 1)
        grid = grid + normal * relief[..., None]
        grid[..., 0] += cup
        around = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(profile, axis=0).T))])
        shift = rng.uniform(0, 0.5, 2)
        uv = np.stack(
            [
                np.tile(around + shift[0], (len(height), 1)),
                np.repeat(height[:, None] + shift[1], len(around), 1),
                np.zeros(grid.shape[:2]),
            ],
            -1,
        )
        ends = capped(grid, 0.003)
        pad = ((3, 3), (0, 0))
        wood.sheet(
            ends,
            uv=np.pad(uv, (*pad, (0, 0)), "edge"),
            tone=rng.uniform(),
            edge=np.pad(edge * np.ones(grid.shape[:2]), pad, "edge"),
        )

    inward = 1 if hinge < low else -1
    span = abs(high - low)
    for z in (1.20, 1.93):
        t = np.linspace(0, 1, 90)[:, None]
        half = 0.0215 - 0.0095 * t
        finial = 0.0125 * np.exp(-(((t - 0.90) / 0.035) ** 2)) - 0.03 * np.maximum(t - 0.93, 0) ** 0.8
        half = np.maximum(half * smooth(-t, -1.0, -0.955) + finial, 0.0008)
        side = np.linspace(-1, 1, 15)[None]
        reach = hinge + inward * (0.004 + 0.86 * span * t)
        lift = 0.0052 * (1 - np.abs(side) ** 7) - 0.0005
        grid = np.stack([face + 0.0012 + lift * np.ones_like(reach), reach * np.ones_like(side), z + side * half], -1)
        grid[..., 0] += 0.0007 * fbm(grid, 0.03, int(z * 100)) + 0.0012 * smooth(t, 0.12, 0.0)
        iron.sheet(grid[:, ::-1] if inward > 0 else grid)
        eye = np.stack([np.full(12, face - 0.006), np.full(12, hinge), np.linspace(z - 0.023, z + 0.023, 12)], 1)
        grid = capped(tube(eye, 0.0115, 20), 0.001)
        iron.sheet(grid + 0.0004 * noise(grid, 0.012, 5)[..., None], True)
        pin = np.stack([np.full(24, face - 0.006), np.full(24, hinge), np.linspace(z - 0.040, z + 0.034, 24)], 1)
        iron.sheet(capped(tube(pin, 0.0068, 14), 0.0015), True)
        hook = np.stack([np.linspace(face - 0.004, -1.37, 14), np.full(14, hinge), np.full(14, z - 0.034)], 1)
        iron.sheet(capped(tube(hook, 0.0075, 12), 0.001), True)
        for k, place in enumerate((0.10, 0.27, 0.46, 0.64, 0.80)):
            nail(iron, face + 0.0055, hinge + inward * (0.86 * span * place), z + (0.006 if k % 2 else -0.006), rng)
    # Clenched nails that hold the ledges on the far side.
    for z in (1.06, 1.555, 2.09):
        for left, right in pairwise(edges):
            for part in (0.22, 0.78):
                nail(
                    iron,
                    face + 0.0008,
                    left + (right - left) * part + rng.uniform(-0.008, 0.008),
                    z + rng.uniform(-0.014, 0.014),
                    rng,
                )


def nail(soup: Soup, x: float, y: float, z: float, rng) -> None:
    """A rose-headed nail: a low dome with four or five hammer facets."""
    angle, r = np.linspace(0, 2 * math.pi, 16, endpoint=False), np.linspace(1, 0.03, 7)[:, None]
    size = rng.uniform(0.0055, 0.0078)
    facets = np.cos((angle + rng.uniform(0, 6)) * rng.choice([4, 5]))
    rise = 0.0034 * (1 - r**2) * (1 + 0.12 * facets * r) - 0.0008
    outline = size * (1 + 0.06 * facets)
    soup.sheet(
        np.stack([x + rise * np.ones(16), y + r * outline * np.cos(angle), z + r * outline * np.sin(angle)], -1), True
    )


# Things left on the sill


def leavings(collection, ground: np.ndarray, iron: Soup) -> None:
    """A crucible, a touchstone, a coil of wire, a wax-tipped stick, a burnisher and grit."""
    rng = np.random.default_rng(77)

    def rest(x: float, y: float, radius: float) -> float:
        near = (ground[:, 0] - x) ** 2 + (ground[:, 1] - y) ** 2 < radius**2
        return float(np.sort(ground[near, 2])[-6:].mean())

    outer = [
        (0.001, 0.0),
        (0.012, 0.0),
        (0.0165, 0.002),
        (0.0200, 0.012),
        (0.0245, 0.028),
        (0.0285, 0.046),
        (0.0305, 0.058),
        (0.0300, 0.0605),
    ]
    inner = [(0.0275, 0.0600), (0.0255, 0.048), (0.0210, 0.028), (0.0160, 0.013), (0.0090, 0.0065), (0.0008, 0.0055)]
    profile = np.array(outer + inner)
    t, fine = np.linspace(0, 1, len(profile)), np.linspace(0, 1, 80)
    profile = np.stack([np.interp(fine, t, profile[:, k]) for k in range(2)], 1)
    profile = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 2, "edge"), np.ones(5) / 5, "valid"), 0, profile)
    pot = lathe(profile, 96)
    around = np.arctan2(pot[..., 1], pot[..., 0])
    up = smooth(pot[..., 2], 0.022, 0.060)
    # Three-cornered mouth, pinched by thumb.
    pot[..., :2] *= (1 + up * (0.13 * np.cos(3 * around) + 0.03 * np.cos(around + 1)))[..., None]
    pot += normals(pot, True) * (0.0006 * fbm(pot, 0.014, 5) + 0.00025 * np.sin(pot[..., 2] * 2600))[..., None]
    clay = Soup()
    x, y = -1.392, 1.515
    clay.sheet(
        turn(pot, 0.5, (x, y, rest(x, y, 0.012) - 0.0004)),
        True,
        height=pot[..., 2] / 0.06,
        inside=np.repeat((fine > 0.56)[:, None], 96, 1),
    )
    clay_material, shader = kit.principled("Crucible clay")
    n = Nodes(clay_material)
    broad, grit = n.noise(0.018, 5), n.noise(0.0009, 3)
    body = n.mix(n.range(grit, 0.4, 0.7), (0.43, 0.29, 0.19), (0.30, 0.20, 0.14))
    scorch = n.range(
        n.math("ADD", n.math("MULTIPLY", n.attribute("height"), 0.55), n.math("MULTIPLY", broad, 0.8)), 0.55, 0.92
    )
    flux = n.math("MULTIPLY", n.attribute("inside"), n.range(broad, 0.35, 0.55))
    n.set(shader.inputs["Base Color"], n.mix(flux, n.mix(scorch, body, (0.05, 0.043, 0.04)), (0.09, 0.035, 0.022)))
    n.set(shader.inputs["Roughness"], n.mix(flux, (0.85, 0.85, 0.85), (0.16, 0.16, 0.16)))
    n.set(shader.inputs["Normal"], n.bump(n.math("ADD", grit, n.math("MULTIPLY", broad, 2)), 0.0003))
    clay.build(collection, "Crucible", clay_material)

    # Touchstone: a black pebble ground flat, with streaks of tried gold and silver.
    outline, _ = fillet(
        [(-0.036, -0.013), (0.028, -0.019), (0.040, 0.007), (0.012, 0.018), (-0.034, 0.013)],
        (0.015, 0.014, 0.018, 0.016, 0.013),
        0.0012,
        close=True,
    )
    rings = [(0.93, 0.0), (0.985, 0.0015), (1.0, 0.0045), (0.995, 0.0100), (0.975, 0.0122), (0.95, 0.0131)] + [
        (v, 0.0134) for v in np.linspace(0.92, 0.01, 42)
    ]
    slab = np.stack([np.concatenate([outline * scale, np.full((len(outline), 1), z)], 1) for scale, z in rings])
    slab += normals(slab, True) * (0.0024 * fbm(slab, 0.030, 9) * (slab[..., 2:3] < 0.0128)[..., 0])[..., None]
    streak, metal = np.zeros(slab.shape[:2]), np.zeros(slab.shape[:2])
    for k, place in enumerate((-0.019, -0.012, -0.0075, 0.006, 0.011)):
        along = np.abs(slab[..., 0] - (place + rng.uniform(-0.25, 0.25) * slab[..., 1]))
        mark = (
            smooth(along, 0.0019, 0.0009)
            * smooth(np.abs(slab[..., 1] + rng.uniform(-0.003, 0.003)), rng.uniform(0.006, 0.0095), 0.0050)
            * (slab[..., 2] > 0.013)
        )
        streak = np.maximum(streak, mark * rng.uniform(0.45, 0.95))
        metal = np.where(mark > 0.1, 1.0 if k in (2, 5) else 0.0, metal)
    x, y = -1.318, 1.268
    touch = Soup()
    touch.sheet(turn(slab, 1.1, (x, y, rest(x, y, 0.03) - 0.0003)), True, streak=streak, silver=metal)
    stone, shader = kit.principled("Touchstone")
    n = Nodes(stone)
    scratch = n.noise(0.0007, 3, 0.6, (1, 0.12, 1))
    rub = n.math("MULTIPLY", n.attribute("streak"), n.range(scratch, 0.38, 0.55))
    n.set(
        shader.inputs["Base Color"],
        n.mix(
            rub,
            n.mix(n.noise(0.02, 4), (0.030, 0.030, 0.034), (0.050, 0.048, 0.047)),
            n.mix(n.attribute("silver"), (0.95, 0.67, 0.30), (0.83, 0.80, 0.74)),
        ),
    )
    n.set(shader.inputs["Metallic"], rub)
    n.set(shader.inputs["Roughness"], n.range(scratch, 0.3, 0.7, 0.36, 0.60))
    touch.build(collection, "Touchstone", stone)

    turns = np.linspace(0, 2 * math.pi * 6.3, 620)
    x, y = -1.334, 1.612
    radius = 0.0235 + 0.0011 * np.sin(turns * 0.83) + 0.0009 * np.sin(turns * 1.31 + 1)
    radius += np.maximum(turns - turns[-1] + 1.3, 0) ** 2 * 0.011
    lift = 0.0009 + 0.0011 * (turns / (2 * math.pi)) * 0.75 + 0.0007 * np.sin(turns * 1.17 + 2) ** 2
    coil = Soup()
    coil.sheet(
        capped(
            tube(
                np.stack([x + radius * np.cos(turns), y + radius * 0.93 * np.sin(turns), rest(x, y, 0.028) + lift], 1),
                0.00065,
                8,
            ),
            0.0001,
        ),
        True,
    )
    coil.build(
        collection,
        "Latten wire",
        surface("Latten wire", (0.78, 0.53, 0.22), (0.42, 0.26, 0.11), 0.012, (0.25, 0.42), 0.00005, 1.0),
    )

    # Burnisher: turned handle, ferrule and a steel tip, lying across the sill.
    shape = np.array(
        [
            (0.0008, 0),
            (0.0062, 0.0015),
            (0.0092, 0.008),
            (0.0098, 0.020),
            (0.0082, 0.040),
            (0.0072, 0.055),
            (0.0080, 0.068),
            (0.0066, 0.080),
            (0.0063, 0.082),
        ]
    )
    long = np.linspace(0, 0.082, 90)
    handle = lathe(np.stack([np.interp(long, shape[:, 1], shape[:, 0]), long], 1), 36)
    ferrule = lathe([(0.0062, 0.078), (0.0067, 0.0785), (0.0066, 0.090), (0.0058, 0.0915), (0.002, 0.0915)], 32)
    steel = lathe(
        [(0.0028, 0.090), (0.0026, 0.112), (0.0034, 0.121), (0.0036, 0.130), (0.0022, 0.138), (0.0002, 0.141)], 20
    )
    x, y, bearing = -1.352, 1.145, 2.45
    height = rest(x, y, 0.02) + 0.0106

    def lay(part: np.ndarray) -> np.ndarray:
        level = np.stack([part[..., 2] - 0.045, part[..., 0], part[..., 1] - 0.0564 * part[..., 2]], -1)
        return turn(level, bearing, (x, y, height))

    box = Soup()
    box.sheet(lay(handle + normals(handle, True) * (0.0002 * fbm(handle, 0.012, 3))[..., None]), True)
    box.build(
        collection,
        "Burnisher handle",
        surface("Boxwood", (0.42, 0.26, 0.12), (0.19, 0.10, 0.045), 0.02, (0.35, 0.55), 0.0002),
    )
    iron.sheet(lay(ferrule), True)
    bright = Soup()
    bright.sheet(lay(steel), True)
    bright.build(
        collection,
        "Burnisher steel",
        surface("Burnished steel", (0.52, 0.51, 0.49), (0.36, 0.34, 0.32), 0.01, (0.12, 0.3), 0.00003, 1.0),
    )

    lump = lathe([(math.sin(v), 1 - math.cos(v)) for v in np.linspace(0.03, math.pi - 0.03, 26)], 40) * np.array(
        [0.0125, 0.0105, 0.0072]
    )
    lump += normals(lump, True) * (0.0024 * fbm(lump, 0.012, 21))[..., None]
    lump[..., 2] = np.maximum(lump[..., 2], 0.0)
    x, y = -1.405, 1.655
    wax = Soup()
    wax.sheet(turn(lump, 0.8, (x, y, rest(x, y, 0.01) - 0.0003)), True)
    wax.build(
        collection, "Beeswax", surface("Beeswax", (0.36, 0.19, 0.060), (0.20, 0.095, 0.032), 0.012, (0.32, 0.5), 0.0003)
    )

    # Grit: mortar crumbs and dirt gather along the glass and in the corners.
    grit = Soup()
    ball = lathe([(math.sin(v), -math.cos(v)) for v in np.linspace(0.05, math.pi - 0.05, 5)], 6)
    choice = ground[rng.integers(0, len(ground), 5200)]
    back = (
        smooth(choice[:, 0], -1.36, -1.485)
        + 0.8 * smooth(choice[:, 1], 1.60, 1.74)
        + 0.8 * smooth(choice[:, 1], 0.60, 0.47)
        + 0.10
    )
    keep = (
        (rng.uniform(0, 1, len(choice)) < back)
        & (choice[:, 0] > -1.492)
        & (choice[:, 1] > 0.47)
        & (choice[:, 1] < 1.73)
    )
    for point in choice[keep][:1500]:
        size = min(rng.lognormal(math.log(0.00038), 0.6), 0.0022)
        grain = ball * size * rng.uniform(0.6, 1.3, 3) * (1 + rng.uniform(-0.25, 0.25, (*ball.shape[:2], 1)))
        grit.sheet(turn(grain, rng.uniform(0, 6), point + np.array([0, 0, size * 0.35])), True)
    grit.build(collection, "Grit", surface("Grit", (0.45, 0.41, 0.34), (0.22, 0.18, 0.135), 0.02, (0.8, 0.95)))


# The street


def facade(
    soups: dict,
    origin,
    along,
    out,
    length: float,
    low: float,
    high: float,
    wall: str,
    door: float | None,
    rng,
    ground: bool,
) -> None:
    """A wall on a vertical plane: plaster or rubble, with framing, windows and perhaps a door at `door` metres."""
    origin, along, out = (np.asarray(v, np.float64) for v in (origin, along, out))
    up = np.array([0.0, 0.0, 1.0])

    def slab(kind: str, s0: float, s1: float, z0: float, z1: float, d0: float, d1: float, lean: float = 0.0) -> None:
        ring = [origin + along * s + out * d + up * z0 for s, d in ((s0, d0), (s1, d0), (s1, d1), (s0, d1))]
        soups[kind].prism(ring + [p + up * (z1 - z0) + along * lean for p in ring])

    slab(wall, 0, length, low, high, -0.2, 0)
    bays = max(2, round(length / 1.35))
    pitch, tall = length / bays, high - low
    if ground:
        slab("timber", 0, length, high - 0.22, high, 0, 0.06)
    else:
        for z0, z1 in ((low, low + 0.20), (low + 0.42 * tall, low + 0.42 * tall + 0.14), (high - 0.18, high)):
            slab("timber", 0, length, z0, z1, 0, 0.045)
        for k in range(bays + 1):
            s = min(max(k * pitch, 0.10), length - 0.10) + rng.uniform(-0.03, 0.03)
            slab("timber", s - 0.10, s + 0.10, low, high, 0, 0.05)
        for s, lean in ((0.22, pitch * 0.62), (length - 0.40, -pitch * 0.62)):
            slab("timber", s, s + 0.17, low + 0.2, high - 0.18, 0, 0.042, lean)
    for k in range(bays):
        middle = (k + 0.5) * pitch
        if door is not None and abs(middle - door) < pitch * 0.75:
            continue
        if rng.uniform() < (0.55 if ground else 0.62):
            half, z0, z1 = pitch * 0.27, low + 0.46 * tall + 0.12, high - 0.32
            slab("dark", middle - half, middle + half, z0, z1, 0.0, 0.012)
            slab("timber", middle - 0.03, middle + 0.03, z0, z1, 0.012, 0.04)
            for s in (middle - half, middle + half):
                slab("timber", s - 0.05, s + 0.05, z0, z1, 0, 0.07)
            slab("timber", middle - half - 0.08, middle + half + 0.08, z0 - 0.09, z0, 0, 0.13)
            slab("snow", middle - half - 0.07, middle + half + 0.07, z0, z0 + rng.uniform(0.02, 0.05), 0.015, 0.12)
            if rng.uniform() < 0.6:
                slab("timber", middle + half + 0.06, middle + half * 2 + 0.06, z0, z1, 0.05, 0.09)
    if door is not None:
        slab("timber", door - 0.62, door + 0.62, low, low + 2.15, 0, 0.09)
        slab("dark", door - 0.46, door + 0.46, low, low + 2.0, 0.09, 0.095)
        slab("snow", door - 0.75, door + 0.75, low - 0.02, low + 0.10, 0, 0.45)


def roof(soups: dict, eave_a, eave_b, ridge_a, ridge_b, rng) -> None:
    """One sagging slope between an eave and a ridge line, 18 cm thick."""
    corners = [np.asarray(p, np.float64) for p in (eave_a, eave_b, ridge_a, ridge_b)]
    s, t = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 24), indexing="ij")
    s, t = s[..., None], t[..., None]
    grid = (1 - t) * ((1 - s) * corners[0] + s * corners[1]) + t * ((1 - s) * corners[2] + s * corners[3])
    grid[..., 2] -= (0.10 * np.sin(math.pi * s) * t)[..., 0] - 0.05 * noise(grid, 1.6, int(rng.integers(1 << 30)))
    if normals(grid)[20, 12, 2] < 0:
        grid = grid[::-1]
    normal = normals(grid)
    soups["roof"].sheet(grid)
    under = grid - normal * 0.18
    soups["timber"].sheet(under[::-1])
    for edge in (np.stack([grid[:, 0], under[:, 0]]), np.stack([grid[0], under[0]]), np.stack([grid[-1], under[-1]])):
        soups["timber"].sheet(edge)


def house(soups: dict, x: float, y0: float, y1: float, depth: float, floors, pitch: float, gable: bool, rng) -> None:
    """A house whose front stands on the street line `x` and faces +X. `floors` lists storey heights."""
    low = STREET - 0.1
    front = x
    for level, tall in enumerate(floors):
        front = x + 0.32 * min(level, 1) + 0.12 * max(level - 1, 0)
        ground = level == 0
        # Tall houses stand on rubble; the low ones opposite are limewashed and send light back.
        wall = "rubble" if ground and len(floors) > 2 else "plaster"
        door = (y1 - y0) * rng.uniform(0.25, 0.75) if ground else None
        size = front - x + depth
        facade(soups, (front, y0, 0), (0, 1, 0), (1, 0, 0), y1 - y0, low, low + tall, wall, door, rng, ground)
        facade(soups, (front - size, y0, 0), (1, 0, 0), (0, -1, 0), size, low, low + tall, wall, None, rng, ground)
        facade(soups, (front, y1, 0), (-1, 0, 0), (0, 1, 0), size, low, low + tall, wall, None, rng, ground)
        if level:
            soups["timber"].box((front - size, y0, low - 0.16), (front + 0.05, y1, low))
        low += tall
    back, over = x - depth, 0.38
    if gable:
        middle, rise = (y0 + y1) / 2, (y1 - y0) / 2 * pitch
        for y, sign in ((y0, -1), (y1, 1)):
            drop = over * pitch
            roof(
                soups,
                (front + over, y + sign * over, low - drop),
                (back - over, y + sign * over, low - drop),
                (front + over, middle, low + rise),
                (back - over, middle, low + rise),
                rng,
            )
        for face, order in ((front, 1), (back, -1)):
            ring = np.array([(face, y0, low), (face, y1, low), (face, middle, low + rise), (face, middle, low + rise)])[
                ::order
            ]
            soups["plaster"].add(ring, [[0, 1, 2, 3]])
        for part in (0.05, 0.45):
            half = (y1 - y0) / 2 * (1 - part)
            soups["timber"].box(
                (front, middle - half, low + rise * part - 0.08),
                (front + 0.05, middle + half, low + rise * part + 0.08),
            )
        soups["timber"].box((front, middle - 0.09, low), (front + 0.045, middle + 0.09, low + rise * 0.96))
        soups["dark"].box((front, middle - 0.9, low + rise * 0.14), (front + 0.02, middle - 0.35, low + rise * 0.36))
        top = low + rise
    else:
        middle, rise = (front + back) / 2, (front - back) / 2 * pitch
        for face, sign in ((front, 1), (back, -1)):
            drop = over * pitch
            roof(
                soups,
                (face + sign * over, y0 - 0.2, low - drop),
                (face + sign * over, y1 + 0.2, low - drop),
                (middle, y0 - 0.2, low + rise),
                (middle, y1 + 0.2, low + rise),
                rng,
            )
        for y, order in ((y0, 1), (y1, -1)):
            ring = np.array([(back, y, low), (front, y, low), (middle, y, low + rise), (middle, y, low + rise)])[
                ::order
            ]
            soups["plaster"].add(ring, [[0, 1, 2, 3]])
        top = low + rise
    chimney = (back + front) / 2 - 0.8, y0 + (y1 - y0) * rng.uniform(0.3, 0.42)
    height = min(top + 0.35, low + 3.6)
    soups["rubble"].box((chimney[0] - 0.35, chimney[1] - 0.35, low), (chimney[0] + 0.35, chimney[1] + 0.35, height))
    soups["snow"].box((chimney[0] - 0.4, chimney[1] - 0.4, height), (chimney[0] + 0.4, chimney[1] + 0.4, height + 0.08))


def street(collection) -> None:
    """The far side of the lane. The low workshops opposite let in the sun and enough sky.

    The hero camera sees only the house front at y 11 to 17 and the shaded snow before it.
    """
    rng = np.random.default_rng(1398)
    soups = {kind: Soup() for kind in ("plaster", "rubble", "timber", "dark", "roof", "snow")}
    house(soups, -9.7, -21.0, -12.6, 9.0, (2.8, 2.6), 1.35, True, rng)
    house(soups, -9.5, -12.2, -4.9, 8.0, (2.7, 2.5, 2.3), 1.40, True, rng)
    house(soups, -9.8, -4.6, 3.4, 5.2, (2.55,), 1.10, False, rng)
    house(soups, -10.2, 4.3, 8.9, 4.6, (2.35,), 1.10, False, rng)
    house(soups, -9.6, 11.3, 17.6, 7.5, (2.7, 2.4), 1.25, True, rng)
    house(soups, -9.4, 17.9, 25.4, 8.0, (2.8, 2.5), 1.20, False, rng)
    house(soups, -9.0, 25.7, 32.0, 8.0, (2.8, 2.6, 2.4), 1.40, True, rng)
    house(soups, -8.2, 32.3, 40.0, 8.0, (2.8, 2.6), 1.30, True, rng)
    house(soups, -6.5, 40.4, 48.5, 9.0, (2.9, 2.7, 2.4), 1.40, True, rng)
    house(soups, -21.0, 2.0, 11.5, 7.0, (2.8, 2.5), 1.20, False, rng)

    x, y = np.meshgrid(
        np.concatenate([np.linspace(-34, -11, 30), np.linspace(-10.8, -1.45, 70)]),
        np.linspace(-26, 56, 440),
        indexing="ij",
    )
    flat = np.stack([x, y, np.zeros_like(x)], -1)
    bend = 0.35 * noise(flat, 9.0, 3)
    ruts = sum(np.exp(-(((x - centre - bend) / 0.13) ** 2)) for centre in (-4.6, -6.05))
    trodden = np.exp(-(((x + 5.3 - bend) / 1.5) ** 2)) * (0.65 + 0.5 * noise(flat, 1.3, 5))
    z = (
        STREET
        + 0.05 * fbm(flat, 1.1, 7)
        + 0.03 * noise(flat, 0.35, 8) * trodden
        - 0.09 * ruts
        + 0.10 * smooth(np.abs(x + 5.4), 2.6, 3.9)
    )
    ground = Soup()
    grid = np.stack([x, y, z], -1)
    ground.sheet(
        grid if normals(grid)[50, 200, 2] > 0 else grid[:, ::-1], mud=np.clip(0.9 * ruts + 0.6 * trodden, 0, 1)
    )

    mist = Soup()
    # Many thin sheets: a shadow edge on any one of them is too faint to draw a line.
    for y in np.arange(3.2, 27.0, 1.5):
        x, z = np.meshgrid(np.linspace(-9.2, -1.7, 40), np.linspace(-0.5, 7.0, 24))
        sheet = np.stack([x, np.full_like(x, y), z], -1)
        fade = smooth(-z, -7.0, -2.0) * smooth(-x, 1.7, 3.0)
        mist.sheet(sheet, density=0.032 * fade * (1 + 0.5 * noise(sheet, 1.7, 13)))
    eye_only(mist.build(collection, "Street mist", mist_material()))

    snow, shader = kit.principled("Street snow", Roughness=0.7)
    n = Nodes(snow)
    slush = n.range(
        n.math("ADD", n.attribute("mud"), n.math("SUBTRACT", n.noise(0.35, 6, 0.65), 0.5)), 0.35, 0.85, 0, 0.9
    )
    n.set(shader.inputs["Base Color"], n.mix(slush, (0.74, 0.75, 0.75), (0.15, 0.115, 0.085)))
    n.set(shader.inputs["Normal"], n.bump(n.noise(0.12, 5), 0.02))
    ground.build(collection, "Street", snow)

    tiles, shader, _ = kit.pbr("Snowy roof tiles", "roof_07", 2.0, "1k", 0.04)
    n = Nodes(tiles)
    relief = source(shader, "Normal").node.inputs["Height"].links[0].from_socket
    drift = n.math("SUBTRACT", n.math("MULTIPLY", n.noise(1.4, 5, 0.6), 1.5), n.math("MULTIPLY", relief, 0.55))
    n.set(
        shader.inputs["Base Color"], n.mix(n.range(drift, 0.12, 0.48), source(shader, "Base Color"), (0.73, 0.74, 0.75))
    )
    rubble = kit.pbr("Street rubble", "old_stone_wall", 2.0, "1k", 0.03)[0]
    looks = {
        "plaster": surface("Street limewash", (0.71, 0.66, 0.57), (0.52, 0.45, 0.35), 1.6, (0.85, 0.95), 0.01),
        "rubble": rubble,
        "timber": surface("Street timber", (0.15, 0.112, 0.080), (0.085, 0.063, 0.045), 0.5, (0.75, 0.9), 0.006),
        "dark": surface("Street openings", (0.085, 0.085, 0.090), (0.070, 0.066, 0.062), 0.4, (0.25, 0.5), 0.002),
        "roof": tiles,
        "snow": snow,
    }
    for kind, soup in soups.items():
        if kind == "snow":
            soup.data["mud"] = [np.zeros(soup.count)]
        soup.build(collection, f"Street {kind}", looks[kind])


def build(collection: bpy.types.Collection) -> None:
    iron, wood = Soup(), Soup()
    ground = stonework(collection, stone_material())
    glazing(collection, iron)
    rng = np.random.default_rng(303)
    shutter(1.832, 2.482, 1.820, rng, wood, iron)
    shutter(-0.282, 0.368, 0.380, rng, wood, iron)
    leavings(collection, ground, iron)
    wood.build(collection, "Shutters", oak_material(), uv="uv")
    iron.build(collection, "Window ironwork", iron_material())
    street(collection)
