"""A wall hearth with a small wood fire, its irons and firewood, and one lit candle on the bench."""

import math
from itertools import pairwise, product

import bpy
import numpy as np
from kit import add, image, maps, principled
from layout import BENCH, CAMERA

FLOOR = 0.32  # top of the raised hearth
FIRE = np.array((0.99, 2.79, 0.50))
CANDLE = (0.70, 0.42)

# Linear Rec.709 colour of light from soot at about 1900 K, and of the redder ember bed.
FLAME_LIGHT, EMBER_LIGHT, CANDLE_LIGHT = (1.0, 0.36, 0.07), (1.0, 0.20, 0.02), (1.0, 0.46, 0.13)
# Watts. If the 14 W/m2 sun is 30 klux, one candela is 0.006 W; the candle has five times that to make its wax glow.
FLAME_POWER, EMBER_POWER, CANDLE_POWER = 10.0, 0.4, 0.03


# Noise ------------------------------------------------------------------------------------------------


def scramble(cell: np.ndarray, seed: int) -> np.ndarray:
    value = cell[..., 0] * 73856093 ^ cell[..., 1] * 19349663 ^ cell[..., 2] * 83492791 ^ (seed + 1) * 40503311
    value = ((value ^ (value >> 13)) & 0xFFFFFFFF) * 1274126177 & 0xFFFFFFFF
    return ((value ^ (value >> 15)) * 668265263 & 0xFFFFFFFF) >> 2


def noise(points: np.ndarray, size, seed: int) -> np.ndarray:
    """Gradient noise, about -1..1, with features of `size` metres (a number or one per axis)."""
    points = np.asarray(points, float) / size
    cell = np.floor(points).astype(np.int64)
    part = points - cell
    fade = part**3 * (part * (part * 6 - 15) + 10)
    total = np.zeros(points.shape[:-1])
    for corner in product((0, 1), repeat=3):
        value = scramble(cell + corner, seed)
        gradient = np.stack([(value >> shift & 1023) / 511.5 - 1 for shift in (0, 10, 20)], -1)
        weight = np.where(corner, fade, 1 - fade).prod(-1)
        total += weight * ((part - corner) * gradient).sum(-1)
    return total * 1.5


def fbm(points: np.ndarray, size, seed: int, octaves: int = 4, gain: float = 0.5) -> np.ndarray:
    size = np.asarray(size, float)
    return sum(gain**i * noise(points, size / 2**i, seed + i) for i in range(octaves))


def cells(points: np.ndarray, size, seed: int) -> np.ndarray:
    """Distance from the cell walls of a Worley pattern: 0 on a wall, about 1 inside."""
    points = np.asarray(points, float) / size
    cell = np.floor(points).astype(np.int64)
    first = np.full(points.shape[:-1], 9.0)
    second = first.copy()
    for offset in product((-1, 0, 1), repeat=3):
        value = scramble(cell + offset, seed)
        centre = np.stack([(value >> shift & 1023) / 1023 for shift in (0, 10, 20)], -1)
        distance = np.linalg.norm(cell + offset + centre - points, axis=-1)
        second = np.minimum(second, np.maximum(first, distance))
        first = np.minimum(first, distance)
    return second - first


def step(low: float, high: float, value: np.ndarray) -> np.ndarray:
    x = np.clip((np.asarray(value, float) - low) / (high - low), 0, 1)
    return x * x * (3 - 2 * x)


# Geometry ---------------------------------------------------------------------------------------------


def grid(rows: int, columns: int, *, ring: bool = False) -> np.ndarray:
    """Quads over points laid out row by row. The normal is row direction x column direction."""
    index = np.arange(rows * columns).reshape(rows, columns)
    if ring:
        index = np.concatenate((index, index[:, :1]), axis=1)
    return np.stack((index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]), -1).reshape(-1, 4)


def mesh(name: str, points: np.ndarray, quads: np.ndarray, *materials, uv=None, **attributes) -> bpy.types.Mesh:
    data = bpy.data.meshes.new(name)
    points = np.asarray(points, np.float32).reshape(-1, 3)
    data.vertices.add(len(points))
    data.vertices.foreach_set("co", points.ravel())
    data.loops.add(quads.size)
    data.loops.foreach_set("vertex_index", quads.astype(np.int32).ravel())
    data.polygons.add(len(quads))
    data.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    data.update(calc_edges=True)
    data.shade_smooth()
    for key, values in attributes.items():
        layer = data.attributes.new(key, "FLOAT", "POINT")
        layer.data.foreach_set("value", np.broadcast_to(values, len(points)).astype(np.float32).ravel())
    if uv is not None:
        layer = data.uv_layers.new(name="UV")
        layer.uv.foreach_set("vector", np.asarray(uv, np.float32).reshape(-1, 2)[quads.ravel()].ravel())
    for material in materials:
        data.materials.append(material)
    return data


def block(size, radius: float, spacing: float):
    """A box with rounded edges, centred on the origin: points, normals, distance to the nearest edge, quads."""
    half = np.array(size) / 2
    axes = []
    for h in half:
        count = max(2, round(2 * (h - radius) / spacing) + 1)
        edge = np.linspace(h - radius, h, 4)
        axes.append(np.concatenate((-edge[:0:-1], np.linspace(-edge[0], edge[0], count), edge[1:])))
    points, quads, total = [], [], 0
    for axis, sign in product(range(3), (-1, 1)):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        a, b = np.meshgrid(axes[u], axes[v], indexing="ij")
        face = np.empty((*a.shape, 3))
        face[..., axis], face[..., u], face[..., v] = sign * half[axis], a, b
        points.append(face.reshape(-1, 3))
        quads.append(grid(*a.shape)[:, ::sign] + total)
        total += a.size
    points = np.concatenate(points)
    _, first, inverse = np.unique(
        np.round(points * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True
    )
    points, quads = points[first], inverse.reshape(-1)[np.concatenate(quads)]
    core = np.clip(points, radius - half, half - radius)
    normal = (points - core) / np.linalg.norm(points - core, axis=1, keepdims=True)
    return core + normal * radius, normal, np.sort(half - np.abs(points), axis=1)[:, 1], quads


def curve(points, count: int) -> np.ndarray:
    """A Catmull-Rom curve through `points`, resampled to even spacing."""
    p = np.asarray(points, float)
    p = np.concatenate((2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]))
    t = np.linspace(0, 1, 24, endpoint=False)[:, None]
    dense = [
        0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
        for a, b, c, d in zip(p, p[1:], p[2:], p[3:], strict=False)
    ]
    dense = np.concatenate((*dense, p[-2:-1]))
    along = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))))
    target = np.linspace(0, along[-1], count)
    return np.stack([np.interp(target, along, dense[:, i]) for i in range(p.shape[1])], -1)


def frames(path: np.ndarray, up=(0.03, 0.02, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors across the path at each point, carried along it without twist."""
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.cross(tangent[0], up)
    if np.linalg.norm(side) < 0.1:
        side = np.cross(tangent[0], (1.0, 0.05, 0.0))
    sides = []
    for direction in tangent:
        side = side - direction * (side @ direction)
        side = side / np.linalg.norm(side)
        sides.append(side)
    sides = np.array(sides)
    return sides, np.cross(sides, tangent)


def tube(
    path, radius, sides: int = 12, square: float = 2.0, twist=0.0, flat: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Points and quads of a capped bar along `path`. `square` 2 is round and 8 nearly square."""
    path = np.asarray(path, float)
    count = len(path)
    radius = np.broadcast_to(radius, count)
    angle = np.arange(sides) / sides * math.tau + np.broadcast_to(twist, count)[:, None]
    plain = np.arange(sides) / sides * math.tau
    shape = (np.abs(np.cos(plain)) ** square + np.abs(np.sin(plain)) ** square) ** (-1 / square)
    across, over = frames(path)
    ring = across[:, None] * np.cos(angle)[..., None] + over[:, None] * (np.sin(angle) * flat)[..., None]
    points = path[:, None] + ring * (shape * radius[:, None])[..., None]
    first, last = points[:1], points[-1:]
    points = np.concatenate(
        (
            *(path[0] + (first - path[0]) * k for k in (0, 0.8)),
            points,
            *(path[-1] + (last - path[-1]) * k for k in (0.8, 0)),
        )
    )
    return points.reshape(-1, 3), grid(count + 4, sides, ring=True)


def lathe(profile: np.ndarray, sides: int) -> tuple[np.ndarray, np.ndarray]:
    """Turn a profile of (radius, height) about Z. Outward normals when the profile runs upwards."""
    angle = np.arange(sides) / sides * math.tau
    ring = np.stack((np.cos(angle), np.sin(angle), np.zeros(sides)), -1)
    points = profile[:, None, :1] * ring + profile[:, None, 1:] * (0, 0, 1)
    return points.reshape(-1, 3), grid(len(profile), sides, ring=True)[:, ::-1]


def merge(parts) -> tuple[np.ndarray, np.ndarray]:
    points, quads, total = [], [], 0
    for p, q in parts:
        points.append(p)
        quads.append(q + total)
        total += len(p)
    return np.concatenate(points), np.concatenate(quads)


def rotation(axis, angle: float) -> np.ndarray:
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    cross = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


# Materials --------------------------------------------------------------------------------------------


class Graph:
    """Terse access to a material's nodes. Inputs take a value or another node's output socket."""

    def __init__(self, name: str, **inputs):
        self.material, self.shader = principled(name)
        self.nodes, self.links = self.material.node_tree.nodes, self.material.node_tree.links
        self.shade(**inputs)

    def set(self, socket, value) -> None:
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        else:
            socket.default_value = (
                (*value, 1) if isinstance(value, tuple) and len(value) == 3 and socket.type == "RGBA" else value
            )

    def shade(self, **inputs) -> None:
        for key, value in inputs.items():
            self.set(self.shader.inputs[key.replace("_", " ")], value)

    def node(self, kind: str, inputs: dict, **settings):
        node = self.nodes.new(f"ShaderNode{kind}")
        for key, value in settings.items():
            setattr(node, key, value)
        for key, value in inputs.items():
            self.set(node.inputs[key], value)
        return node

    def math(self, operation: str, a, b=0.0):
        return self.node("Math", {0: a, 1: b}, operation=operation).outputs[0]

    def mix(self, factor, a, b, blend: str = "MIX"):
        return self.node("Mix", {0: factor, 6: a, 7: b}, data_type="RGBA", blend_type=blend).outputs[2]

    def lerp(self, factor, a, b):
        return self.node("Mix", {0: factor, 2: a, 3: b}).outputs[0]

    def ramp(self, value, low: float, high: float):
        """Smooth step of `value` between two thresholds."""
        return self.node("MapRange", {"Value": value, 1: low, 2: high}, interpolation_type="SMOOTHSTEP").outputs[0]

    def attribute(self, name: str):
        return self.node("Attribute", {}, attribute_name=name).outputs["Fac"]

    def coordinates(self, kind: str = "Object", scale=(1, 1, 1)):
        source = self.node("TexCoord", {}).outputs[kind]
        return self.node("Mapping", {"Vector": source, "Scale": scale}).outputs[0]

    def noise(self, size: float, detail: float = 4, scale=(1, 1, 1), kind: str = "Object"):
        vector = self.coordinates(kind, scale)
        return self.node("TexNoise", {"Vector": vector, "Scale": 1 / size, "Detail": detail, "Roughness": 0.6}).outputs[
            0
        ]

    def texture(self, name: str, kind: str, size: float, uv: bool = False, resolution: str = "2k"):
        vector = self.coordinates("UV" if uv else "Object", (1 / size,) * 3)
        node = self.node("TexImage", {"Vector": vector}, image=image(maps(name, resolution)[kind], kind != "Diffuse"))
        if not uv:
            node.projection, node.projection_blend = "BOX", 0.25
        return node.outputs["Color"]

    def bump(self, height, distance: float, normal=None):
        inputs = {"Height": height, "Distance": distance}
        if normal is not None:
            inputs["Normal"] = normal
        return self.node("Bump", inputs).outputs[0]


def sandstone() -> bpy.types.Material:
    """Buff sandstone, blackened by the `soot` attribute and shifted per block by `tint`."""
    g = Graph("Hearth sandstone")
    rock = g.texture("worn_rock_natural_01", "Diffuse", 0.9)
    rock = g.mix(1.0, rock, g.mix(g.attribute("tint"), (1.15, 1.02, 0.86), (1.35, 1.28, 1.18)), "MULTIPLY")
    grain = g.noise(0.0016, 3)
    rock = g.mix(g.ramp(grain, 0.52, 0.72), rock, g.mix(0.45, rock, (0.09, 0.07, 0.05)))
    grime = g.ramp(g.noise(0.11, 6), 0.45, 0.75)
    rock = g.mix(g.math("MULTIPLY", grime, 0.45), rock, (0.12, 0.09, 0.065))
    soot = g.math("ADD", g.attribute("soot"), g.math("MULTIPLY", g.math("SUBTRACT", g.noise(0.05, 5), 0.5), 0.5))
    soot = g.math("MULTIPLY", g.ramp(soot, 0.12, 0.88), g.ramp(g.attribute("soot"), 0.0, 0.15))
    dust = g.math("MULTIPLY", g.attribute("ash"), g.ramp(g.noise(0.02, 7), 0.34, 0.62))
    rock = g.mix(dust, g.mix(soot, rock, (0.026, 0.023, 0.021)), (0.40, 0.38, 0.35))
    g.shade(Base_Color=rock, Roughness=g.lerp(soot, 0.88, 0.72))
    relief = g.bump(g.texture("worn_rock_natural_01", "Displacement", 0.9), 0.006)
    g.shade(Normal=g.bump(grain, 0.0006, relief))
    return g.material


def brick() -> bpy.types.Material:
    """Fired brick and lime joints under flaking soot, matt in places and tarry in others. `joint` marks the mortar."""
    g = Graph("Firebox brick")
    clay = g.mix(g.attribute("tint"), (0.17, 0.062, 0.036), (0.30, 0.15, 0.088))
    clay = g.mix(g.ramp(g.noise(0.012, 6), 0.4, 0.7), clay, (0.11, 0.05, 0.035))
    clay = g.mix(g.attribute("joint"), clay, (0.22, 0.18, 0.14))
    loss = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(0.045, 8), 0.5), 1.3)
    soot = g.ramp(g.math("ADD", g.attribute("soot"), loss), 0.25, 0.70)
    tar = g.ramp(g.noise(0.09, 5), 0.42, 0.62)
    black = g.mix(tar, (0.040, 0.036, 0.033), (0.020, 0.018, 0.017))
    g.shade(Base_Color=g.mix(soot, clay, black), Roughness=g.lerp(soot, 0.92, g.lerp(tar, 0.92, 0.55)))
    g.shade(Normal=g.bump(g.noise(0.006, 7), 0.003))
    return g.material


def oak() -> bpy.types.Material:
    """The hewn lintel: old smoked oak, charred along `char`."""
    g = Graph("Lintel oak")
    wood = g.texture("oak_veneer_01", "Diffuse", 0.8, uv=True)
    wood = g.mix(1.0, wood, (0.72, 0.58, 0.46), "MULTIPLY")
    fibre = g.noise(0.004, 5, (1, 0.04, 1), "UV")
    wood = g.mix(g.ramp(fibre, 0.45, 0.75), wood, (0.035, 0.022, 0.014))
    wood = g.mix(g.math("MULTIPLY", g.ramp(g.noise(0.16, 5), 0.45, 0.7), 0.6), wood, (0.05, 0.036, 0.026))
    char = g.math("ADD", g.attribute("char"), g.math("MULTIPLY", g.math("SUBTRACT", g.noise(0.04, 5), 0.5), 0.6))
    char = g.ramp(char, 0.25, 0.8)
    g.shade(Base_Color=g.mix(char, wood, (0.017, 0.015, 0.014)), Roughness=g.lerp(char, 0.62, 0.8))
    g.shade(Normal=g.bump(fibre, 0.0012))
    return g.material


def end_grain(g: Graph):
    """Colour and height of a cut end. Its UV map holds metres from the pith, `rim` the share of the log's radius."""
    place = g.coordinates("UV")
    part = g.node("SeparateXYZ", {0: place}).outputs
    radius = g.node("VectorMath", {0: place}, operation="LENGTH").outputs["Value"]
    angle = g.math("ARCTAN2", part[1], part[0])
    own = g.node("ObjectInfo", {}).outputs["Random"]
    phase = g.math("ADD", g.math("MULTIPLY", radius, 1450.0), g.math("MULTIPLY", g.noise(0.035, 3), 16.0))
    ring = g.ramp(g.math("SINE", phase), -0.1, 1.0)
    heart = g.mix(own, (0.21, 0.120, 0.064), (0.27, 0.175, 0.105))
    sap = g.mix(own, (0.45, 0.32, 0.19), (0.36, 0.29, 0.205))
    wood = g.mix(
        g.ramp(g.math("ADD", g.attribute("rim"), g.math("MULTIPLY", g.noise(0.03, 3), 0.2)), 0.72, 0.86), heart, sap
    )
    wood = g.mix(g.math("MULTIPLY", ring, g.lerp(g.noise(0.05, 3), 0.15, 0.62)), wood, (0.095, 0.052, 0.027))
    wood = g.mix(g.math("MULTIPLY", g.ramp(g.noise(0.03, 7), 0.42, 0.68), 0.65), wood, (0.13, 0.108, 0.088))

    def around(frequency: float, layer: float):
        turn = g.node(
            "CombineXYZ",
            {
                0: g.math("MULTIPLY", angle, frequency),
                1: g.math("MULTIPLY", radius, 9.0),
                2: g.math("ADD", g.math("MULTIPLY", own, 40.0), layer),
            },
        )
        return g.node("TexNoise", {"Vector": turn.outputs[0], "Scale": 1.0, "Detail": 1.5}).outputs[0]

    # Drying splits follow the rays from the pith and gape towards the bark.
    line = g.math("ABSOLUTE", g.math("SUBTRACT", around(3.6, 0.0), 0.5))
    split = g.math(
        "MULTIPLY",
        g.node("MapRange", {"Value": line, 1: 0.010, 2: 0.038, 3: 1.0, 4: 0.0}).outputs[0],
        g.ramp(around(2.1, 9.0), 0.52, 0.60),
    )
    wood = g.mix(split, wood, (0.030, 0.019, 0.012))
    rind = g.ramp(g.attribute("rim"), 0.885, 0.915)
    wood = g.mix(rind, wood, g.mix(g.noise(0.006, 4), (0.030, 0.022, 0.017), (0.095, 0.068, 0.048)))
    height = g.math(
        "SUBTRACT", g.math("ADD", g.math("MULTIPLY", ring, 0.06), g.math("MULTIPLY", g.noise(0.005, 5), 0.25)), split
    )
    return wood, height


def firewood() -> bpy.types.Material:
    """Split logs. `bark`, `end`, `char`, `ash` and `glow` are painted on the mesh."""
    g = Graph("Firewood")
    own = g.node("ObjectInfo", {}).outputs["Random"]
    split = g.texture("oak_veneer_01", "Diffuse", 0.5, uv=True, resolution="1k")
    split = g.mix(1.0, split, g.mix(own, (0.95, 0.74, 0.55), (0.72, 0.62, 0.52)), "MULTIPLY")
    fibre = g.noise(0.0035, 5, (1, 0.05, 1), "UV")
    split = g.mix(g.math("MULTIPLY", g.ramp(fibre, 0.45, 0.7), 0.6), split, (0.12, 0.07, 0.04))
    end, end_height = end_grain(g)
    bark = g.texture("bark_brown_01", "Diffuse", 0.5, uv=True, resolution="1k")
    bark = g.mix(1.0, bark, (0.55, 0.50, 0.46), "MULTIPLY")
    wood = g.mix(g.attribute("end"), g.mix(g.attribute("bark"), split, bark), end)
    char = g.attribute("char")
    coal = g.mix(g.ramp(g.noise(0.008, 5), 0.4, 0.7), (0.010, 0.009, 0.009), (0.035, 0.032, 0.031))
    wood = g.mix(char, g.mix(g.ramp(char, 0.0, 0.4), wood, (0.045, 0.024, 0.013)), coal)
    ash = g.math("MULTIPLY", g.attribute("ash"), g.ramp(g.noise(0.022, 8), 0.40, 0.66))
    wood = g.mix(g.math("MULTIPLY", ash, 0.8), wood, (0.42, 0.40, 0.375))
    g.shade(Base_Color=wood, Roughness=g.lerp(ash, g.lerp(char, 0.75, 0.5), 0.95))
    furrows = g.texture("bark_brown_01", "Displacement", 0.5, uv=True, resolution="1k")
    face = g.lerp(g.attribute("end"), g.math("MULTIPLY", fibre, 0.15), end_height)
    g.shade(Normal=g.bump(g.lerp(g.attribute("bark"), face, furrows), 0.008))
    glow(g, g.attribute("glow"), 1.6)
    return g.material


def glow(g: Graph, heat, strength: float) -> None:
    """Emission for coals: deep red where barely hot, orange-yellow at full heat. Lights carry its illumination."""
    colour = g.mix(g.ramp(heat, 0.15, 1.0), (1.0, 0.070, 0.002), (1.0, 0.31, 0.018))
    g.shade(Emission_Color=colour, Emission_Strength=g.math("MULTIPLY", g.math("POWER", heat, 1.6), strength))
    g.material.cycles.emission_sampling = "NONE"


def coal(hot: bool) -> bpy.types.Material:
    g = Graph("Embers" if hot else "Charcoal")
    patch = g.noise(0.012, 5)
    ash = g.ramp(g.math("ADD", patch, g.math("MULTIPLY", g.attribute("top"), 0.25)), 0.5, 0.72)
    g.shade(
        Base_Color=g.mix(ash, (0.014, 0.013, 0.012), (0.17, 0.155, 0.14) if hot else (0.36, 0.34, 0.32)),
        Roughness=g.lerp(ash, 0.5, 0.95),
    )
    g.shade(Normal=g.bump(g.noise(0.004, 5), 0.0015))
    if hot:
        life = g.node("ObjectInfo", {}).outputs["Random"]
        heat = g.math("MULTIPLY", g.ramp(g.noise(0.014, 4), 0.38, 0.62), g.lerp(life, 0.45, 1.1))
        glow(g, g.math("MULTIPLY", heat, g.lerp(ash, 1.0, 0.45)), 0.85)
    return g.material


def cinders() -> bpy.types.Material:
    """The ash bed: pale wood ash, unburnt crumbs and heat from `heat`."""
    g = Graph("Ash bed")
    pale = g.mix(g.ramp(g.noise(0.05, 6), 0.35, 0.7), (0.30, 0.28, 0.26), (0.55, 0.53, 0.50))
    crumbs = g.math("MULTIPLY", g.ramp(g.noise(0.005, 4), 0.53, 0.62), g.ramp(g.noise(0.07, 3), 0.35, 0.6))
    pale = g.mix(crumbs, pale, (0.02, 0.019, 0.018))
    pale = g.mix(g.math("MULTIPLY", g.attribute("heat"), 0.7), pale, (0.08, 0.06, 0.05))
    g.shade(Base_Color=pale, Roughness=0.97, Normal=g.bump(g.noise(0.004, 6), 0.003))
    glow(g, g.math("MULTIPLY", g.attribute("heat"), g.ramp(g.noise(0.013, 5), 0.47, 0.64)), 0.8)
    return g.material


def iron(name: str, soot: float) -> bpy.types.Material:
    """Forged iron with fire scale, a little rust and polish on the raised parts."""
    g = Graph(name, Metallic=1.0)
    scale = g.mix(g.ramp(g.noise(0.03, 6), 0.35, 0.65), (0.055, 0.052, 0.050), (0.135, 0.125, 0.115))
    rust = g.math("MULTIPLY", g.ramp(g.noise(0.018, 7), 0.52, 0.7), 1 - soot)
    wear = g.math("MULTIPLY", g.ramp(g.node("NewGeometry", {}).outputs["Pointiness"], 0.52, 0.62), 1 - soot)
    colour = g.mix(wear, g.mix(rust, scale, (0.12, 0.045, 0.02)), (0.36, 0.34, 0.32))
    g.shade(
        Base_Color=g.mix(soot, colour, (0.02, 0.018, 0.017)),
        Metallic=g.math("SUBTRACT", 1 - soot * 0.8, g.math("MULTIPLY", rust, 0.8)),
    )
    g.shade(
        Roughness=g.lerp(wear, g.lerp(g.noise(0.01, 5), 0.42, 0.75), 0.36), Normal=g.bump(g.noise(0.009, 5), 0.0012)
    )
    return g.material


def brass() -> bpy.types.Material:
    """Latten, handled bright on the edges and brown with tarnish in the turned grooves (`groove`)."""
    g = Graph("Candlestick latten", Metallic=1.0)
    patch = g.noise(0.014, 6)
    tarnish = g.ramp(g.math("ADD", g.math("MULTIPLY", patch, 0.9), g.attribute("groove")), 0.42, 0.95)
    metal = g.mix(tarnish, (0.86, 0.68, 0.35), (0.30, 0.19, 0.08))
    fingers = g.noise(0.0025, 4)
    rough = g.math("ADD", g.lerp(tarnish, 0.24, 0.50), g.math("MULTIPLY", g.math("SUBTRACT", fingers, 0.5), 0.18))
    scratch = g.noise(0.0009, 3, (0.2, 0.2, 3.0))
    g.shade(Base_Color=metal, Roughness=rough, Normal=g.bump(scratch, 0.00006, g.bump(patch, 0.0005)))
    return g.material


def beeswax(name: str = "Beeswax", depth: float = 0.012) -> bpy.types.Material:
    g = Graph(name, Roughness=0.34, IOR=1.44, Subsurface_Weight=1.0, Subsurface_Scale=depth)
    colour = g.mix(g.ramp(g.noise(0.02, 5), 0.3, 0.7), (0.82, 0.40, 0.13), (0.85, 0.47, 0.18))
    dust = g.ramp(g.noise(0.0012, 4), 0.66, 0.74)
    g.shade(Base_Color=g.mix(g.math("MULTIPLY", dust, 0.5), colour, (0.30, 0.17, 0.07)))
    g.shader.inputs["Subsurface Radius"].default_value = (1.0, 0.52, 0.18)
    g.shade(Roughness=g.lerp(g.noise(0.006, 5), 0.24, 0.52), Normal=g.bump(g.noise(0.0035, 4), 0.0004))
    return g.material


# The hearth -------------------------------------------------------------------------------------------


def soot_at(p: np.ndarray) -> np.ndarray:
    """How far smoke has blackened the masonry at world points, 0..1."""
    inside = step(2.60, 2.72, p[..., 1]) * step(0.60 - 0.04, 0.60, p[..., 0]) * step(-1.59, -1.55, -p[..., 0])
    lip = (
        np.exp(-(((p[..., 2] - 1.08) / 0.16) ** 2))
        * np.exp(-((np.minimum(np.abs(p[..., 0] - 0.62), np.abs(p[..., 0] - 1.53)) / 0.07) ** 2))
        * 0.75
    )
    drift = 0.25 * fbm(p, 0.14, 71, 3)
    return np.clip(np.maximum(inside * (0.72 + 0.4 * step(0.4, 0.9, p[..., 2])), lip) + drift * (inside + lip), 0, 1)


def stone(collection, material, name: str, low, high, seed: int, cut=None, spacing: float = 0.005) -> None:
    """One dressed block between two world corners. `cut(points, normals)` reshapes it before weathering."""
    low, high = np.array(low, float), np.array(high, float)
    points, normal, edge, quads = block(high - low, 0.005, spacing)
    points = points + (low + high) / 2
    if cut:
        points = cut(points)
    rng = np.random.default_rng(seed)
    offset = points + rng.uniform(-50, 50, 3)
    strokes = noise(offset @ rotation((0, 1, 0), 0.5) @ rotation((1, 0, 0), 0.5), (0.16, 0.16, 0.009), seed)
    worn = 0.0028 * fbm(offset, 0.10, seed, 4) + 0.0007 * strokes + 0.0006 * fbm(offset, 0.012, seed + 9, 2)
    chips = np.clip(fbm(offset, 0.05, seed + 5, 3) - 0.30, 0, 1) * np.exp(-((edge / 0.013) ** 2)) * 0.030
    points = points + normal * (worn - chips - 0.0025 * np.exp(-((edge / 0.006) ** 2)))[:, None]
    drift = (
        step(2.58, 2.75, points[:, 1] + 0.05 * fbm(points, 0.06, 73, 4))
        * step(0.4, 0.8, normal[:, 2])
        * (points[:, 2] < 0.4)
    )
    data = mesh(name, points, quads, material, soot=soot_at(points) * (1 - drift), ash=drift, tint=rng.random())
    add(collection, name, data)


def masonry(collection) -> None:
    material = sandstone()

    def chamfer(side: float, extra: float = 0.0):
        """Cut the arris beside the opening at 45 degrees, stopped above the hearth and below the corbel."""

        def cut(points):
            depth = 0.036 * step(FLOOR + 0.09, FLOOR + 0.13, points[:, 2]) * step(-0.95, -0.90, -points[:, 2]) + extra
            corner = np.abs(points[:, 0] - side) + (points[:, 1] - 2.60)
            over = np.clip(depth - corner, 0, None) / 2
            points = points.copy()
            points[:, 0] += over * (-1 if side < 1 else 1)
            points[:, 1] += over
            return points

        return cut

    def corbel(side: float):
        """Swell the top block towards the opening as a quarter round that carries the lintel."""

        def cut(points):
            rise = np.clip((points[:, 2] - 0.955) / 0.13, 0, 1)
            swell = (
                0.062
                * np.sqrt(np.clip(1 - (1 - rise) ** 2, 0, 1))
                * step(0.05, 0.12, np.abs(points[:, 0] - (0.45 if side < 1 else 1.70)))
            )
            points = points.copy()
            points[:, 0] += swell * (1 if side < 1 else -1)
            return points

        return cut

    for low, high, side, seed in ((0.45, 0.60, 0.60, 100), (1.55, 1.70, 1.55, 200)):
        heights = (FLOOR, 0.585, 0.80, 0.945, 1.10) if side < 1 else (FLOOR, 0.52, 0.75, 0.945, 1.10)
        for course, (bottom, top) in enumerate(pairwise(heights)):
            shape = corbel(side) if course == 3 else chamfer(side)
            jut = (-0.002, 0.003, 0.0, -0.004)[course]
            stone(
                collection,
                material,
                f"Jamb {seed + course}",
                (low, 2.60 + jut, bottom + 0.003),
                (high, 2.985, top - 0.003),
                seed + course,
                shape,
            )
        stone(collection, material, f"Shoulder {seed}", (low, 2.74, 1.103), (high, 2.985, 1.36), seed + 7)
    # The joints: a lime core set back behind the blocks.
    for low, high, side in ((0.453, 0.597, 0.60), (1.553, 1.697, 1.55)):
        stone(
            collection, material, "Joint core", (low, 2.605, FLOOR), (high, 2.98, 1.09), 17, chamfer(side, 0.014), 0.012
        )
    kerb = ((0.445, 0.86), (0.864, 1.29), (1.294, 1.705))
    for index, (left, right) in enumerate(kerb):
        stone(
            collection,
            material,
            f"Kerb {index}",
            (left, 2.575, 0.232),
            (right, 2.735, FLOOR + (0.0, 0.003, -0.002)[index]),
            300 + index,
        )
    for index, (left, right) in enumerate(((0.45, 0.72), (0.724, 1.13), (1.134, 1.42), (1.424, 1.70))):
        stone(collection, material, f"Plinth {index}", (left, 2.60, 0.0), (right, 2.72, 0.228), 320 + index)
    stone(collection, material, "Mantel shelf", (0.42, 2.555, 1.358), (1.73, 2.99, 1.40), 340)


def brick_relief(u: np.ndarray, v: np.ndarray, seed: int):
    """Hand-made bricks, some of them headers, laid in uneven courses on a plane.

    Arrises are broken, a few faces have spalled and the mortar runs from flush to washed out.
    Returns the height, the mortar mask and a tint per brick.
    """
    rng = np.random.default_rng(seed)
    flat = np.stack((u, v, np.zeros_like(u)), -1)
    u = u + 0.006 * noise(flat, 0.11, seed)
    v = v + 0.007 * noise(flat, 0.16, seed + 1)
    chipped = 0.004 * fbm(flat, 0.025, seed + 2, 3) - 0.013 * step(0.30, 0.55, noise(flat, 0.05, seed + 3))
    rough = noise(flat, 0.075, seed + 4)
    face, body, tint = np.zeros_like(u), np.zeros_like(u), np.zeros_like(u)
    bottom = v.min() - 0.03
    while bottom < v.max():
        tall = rng.uniform(0.064, 0.084)
        left = u.min() - rng.uniform(0.02, 0.22)
        while left < u.max():
            wide = rng.uniform(0.095, 0.120) if rng.random() < 0.3 else rng.uniform(0.195, 0.245)
            inside = (v >= bottom) & (v < bottom + tall) & (u >= left) & (u < left + wide)
            x, y = u[inside] - left, v[inside] - bottom
            edge = np.minimum(np.minimum(x, wide - x), np.minimum(y, tall - y)) - rng.uniform(0.003, 0.007)
            spalled = rng.uniform(0.008, 0.017) if rng.random() < 0.2 else 0.0
            tilt = rng.normal(0, 0.018) * (x - wide / 2) + rng.normal(0, 0.05) * (y - tall / 2)
            face[inside] = step(0, 0.007, edge + chipped[inside])
            body[inside] = (
                0.012
                + rng.normal(0, 0.0025)
                + tilt
                - spalled * step(-0.35, 0.15, rough[inside] + rng.uniform(-0.3, 0.3))
            )
            tint[inside] = rng.random()
            left += wide
        bottom += tall
    mortar = 0.004 + 0.006 * noise(flat, 0.05, seed + 5) - 0.012 * step(0.15, 0.45, noise(flat, 0.10, seed + 6))
    return body * face + mortar * (1 - face) + 0.002 * fbm(flat, 0.022, seed + 7, 3), 1 - face, tint


def firebox(collection) -> None:
    material = brick()
    x, z = np.meshgrid(np.linspace(0.58, 1.57, 330), np.linspace(FLOOR - 0.02, 1.37, 350), indexing="ij")
    height, joint, tint = brick_relief(x, z - FLOOR, 41)
    # The fire keeps the brick behind it burnt clean of soot.
    clean = np.exp(-(((x - 0.99) / 0.20) ** 2) - ((z - 0.52) / 0.19) ** 2)
    points = np.stack((x, 2.975 - height, z), -1)
    soot = np.clip(0.95 - 0.70 * clean + 0.45 * fbm(points, 0.16, 43, 4), 0, 1.2)
    data = mesh(
        "Firebox back", points, grid(*x.shape), material, soot=soot.ravel(), joint=joint.ravel(), tint=tint.ravel()
    )
    add(collection, data.name, data)
    x, y = np.meshgrid(np.linspace(0.58, 1.57, 200), np.linspace(2.70, 2.985, 60), indexing="ij")
    height, joint, tint = brick_relief(y, x, 47)
    points = np.stack((x, y, FLOOR - 0.014 + height), -1)
    data = mesh(
        "Hearth bricks",
        points,
        grid(*x.shape),
        material,
        soot=0.45 + 0.2 * noise(points, 0.1, 5).ravel(),
        joint=joint.ravel(),
        tint=tint.ravel(),
    )
    add(collection, data.name, data)
    # The throat slopes back into the flue and stays black.
    x, t = np.meshgrid(np.linspace(0.58, 1.57, 120), np.linspace(0, 1, 40), indexing="ij")
    points = np.stack(
        (x, 2.79 + 0.19 * t, 1.12 + 0.235 * t + 0.006 * fbm(np.stack((x, t * 0.3, 0 * t), -1), 0.06, 3)), -1
    )
    data = mesh("Throat", points, grid(*x.shape)[:, ::-1], material, soot=1.0, joint=0.0, tint=0.0)
    add(collection, data.name, data)


def lintel(collection) -> None:
    """A hewn oak beam: adze facets, a long drying crack, waney corners and a charred lower edge."""
    size = np.array((1.262, 0.225, 0.258))
    centre = np.array((1.075, 2.70, 1.229))
    points, normal, edge, quads = block(size, 0.009, 0.0045)
    # Each adze stroke leaves a shallow scoop.
    scoop = cells(points * (1, 1.6, 1.6), (0.075, 0.075, 0.075), 61)
    worn = 0.0032 * step(0, 0.55, scoop) + 0.003 * fbm(points, (0.35, 0.09, 0.09), 63, 3)
    worn += 0.0010 * noise(points, (0.10, 0.007, 0.007), 64) + 0.0005 * noise(points, (0.05, 0.003, 0.003), 65)
    along = points * (1, 0, 0)
    waney = np.clip(noise(along, 0.45, 66), 0, 1) * np.exp(-((edge / 0.03) ** 2))
    height = points[:, 2] + size[2] / 2
    burnt = np.clip(fbm(points, 0.09, 67, 3) + 0.15, 0, 1) * np.exp(-((height / 0.03) ** 2))
    worn -= 0.022 * waney + 0.020 * burnt * step(-0.02, 0.02, -points[:, 1])
    # Drying cracks along the front.
    for level, start, stop, depth, seed in (
        (0.028, -0.60, 0.16, 0.030, 1),
        (-0.052, -0.12, 0.61, 0.020, 2),
        (0.075, 0.10, 0.45, 0.012, 3),
    ):
        line = level + 0.010 * noise(along, 0.16, 80 + seed) + 0.0025 * noise(along, 0.03, 90 + seed)
        width = 0.0042 * np.clip(np.minimum(points[:, 0] - start, stop - points[:, 0]) / 0.12, 0, 1) + 1e-6
        worn -= depth * np.exp(-(((points[:, 2] - line) / width) ** 2)) * (normal[:, 1] < -0.7) * (width > 1e-4)
    world = points + normal * worn[:, None] + centre
    char = 0.7 + 0.5 * np.exp(-(((world[:, 0] - 1.02) / 0.36) ** 2))
    char = char * np.exp(-np.clip(world[:, 2] - 1.10, 0, 1) / 0.045)
    char += 0.2 * fbm(world, 0.08, 68, 3) * (char > 0.1)
    char = np.maximum(char, step(2.66, 2.75, world[:, 1]) * (normal[:, 2] < 0.5))
    up = np.abs(normal[:, 2]) > np.abs(normal[:, 1])
    uv = np.stack((np.where(up, points[:, 1] + 0.3, points[:, 2]), points[:, 0]), -1)
    data = mesh("Lintel", world, quads, oak(), uv=uv, char=np.clip(char, 0, 1))
    add(collection, data.name, data)


# Firewood ---------------------------------------------------------------------------------------------


def split_log(length: float, radius: float, wedge: float, seed: int, spacing: float = 0.0025):
    """A split billet along X. Returns points, quads and paint: bark, end, rim, UV and section normal. A `wedge` of pi is a whole round."""
    rng = np.random.default_rng(seed)
    around = np.linspace(-wedge, wedge, 60)
    bulge = 1 + 0.07 * noise(np.stack((np.cos(around), np.sin(around), 0 * around + seed * 0.37), -1), 0.8, seed + 10)
    arc = np.stack((np.cos(around), np.sin(around)), -1) * (radius * bulge)[:, None]
    whole = wedge >= math.pi
    outline = arc if whole else np.concatenate((np.zeros((1, 2)), arc, np.zeros((1, 2))))
    along = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))))
    count = max(24, round(along[-1] / spacing))
    target = np.arange(count) / count * along[-1]
    section = np.stack([np.interp(target, along, outline[:, i]) for i in range(2)], -1)
    skin = step(along[1] - 0.004, along[1] + 0.004, target) * step(-along[-2] - 0.004, -along[-2] + 0.004, -target)
    skin = np.ones(count) if whole else skin
    for _ in range(max(1, round(0.006 / spacing))):
        section = (np.roll(section, 1, 0) + 2 * section + np.roll(section, -1, 0)) / 4
    edge = np.roll(section, -1, 0) - np.roll(section, 1, 0)
    outward = np.stack((edge[:, 1], -edge[:, 0]), -1)
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    middle = section.mean(0)
    rows = max(12, round(length / spacing / 1.4))
    t = np.linspace(-0.5, 0.5, rows) * length
    caps = np.linspace(0, 0.975, 14)
    many = len(caps)
    x = np.concatenate((np.full(many, t[0]), t, np.full(many, t[-1])))
    shrink = np.concatenate((caps, np.ones(rows), caps[::-1]))
    end = np.concatenate((np.ones(many), np.zeros(rows), np.ones(many)))
    taper = 1 + 0.10 * rng.uniform(-1, 1) * x / length
    bend = np.stack([noise(np.stack((x, 0 * x, 0 * x + k), -1), 0.3, seed + k) * 0.012 for k in (1, 2)], -1)
    cross = middle + (section[None] - middle) * (shrink * taper)[:, None, None]  # metres from the pith
    flat = cross + bend[:, None]
    base = np.concatenate((np.broadcast_to(x[:, None, None], (*flat.shape[:2], 1)), flat), -1)
    offset = base + rng.uniform(-40, 40, 3)
    torn = 0.0055 * noise(offset, (0.22, 0.03, 0.03), seed + 3) + 0.0028 * noise(offset, (0.14, 0.009, 0.009), seed + 4)
    torn += 0.0012 * noise(offset, (0.07, 0.004, 0.004), seed + 5)
    ridged = 1 - np.abs(noise(offset, (0.045, 0.013, 0.013), seed + 6)) * 2
    rind = 0.0045 * ridged + 0.003 * noise(offset, (0.10, 0.05, 0.05), seed + 7)
    lift = (skin * rind + (1 - skin) * torn) * (1 - end)[:, None]
    points = base.copy()
    points[..., 1:] += outward[None] * lift[..., None]
    # The axe leaves the ends uneven, some of them with a second, slanting cut.
    chop = np.clip(cross @ (math.cos(seed * 1.7), math.sin(seed * 1.7)) - 0.35 * radius, 0, None) * rng.choice(
        (0.0, 0.5)
    )
    face = (
        0.006 * fbm(offset * (0, 1, 1), 0.05, seed + 9, 4)
        + 0.08 * rng.uniform(-1, 1) * (cross[..., 0] - middle[0])
        + chop
    )
    fade = np.exp(-np.arange(rows) / 3)
    rim = np.concatenate((np.ones(many), fade + fade[::-1], np.ones(many)))
    points[..., 0] += face * (rim * np.sign(-x))[:, None]
    uv = np.stack((np.broadcast_to(target, base.shape[:2]), base[..., 0]), -1) + rng.uniform(0, 5, 2)
    uv = np.where(end[:, None, None] > 0, cross, uv)
    shape = base.shape[:2]
    paint = {
        "bark": skin * (1 - end[:, None]),
        "end": np.broadcast_to(end[:, None], shape),
        "rim": np.linalg.norm(cross, axis=-1) / radius,
    }
    normal = np.concatenate((np.zeros((*shape, 1)), np.broadcast_to(outward, (*shape, 2))), -1)
    normal = np.where(end[:, None, None] > 0, np.sign(x)[:, None, None] * (1.0, 0, 0), normal)
    centre = np.array((0, *middle))
    quads = grid(*shape, ring=True)[:, ::-1]
    return (
        (points - centre).reshape(-1, 3),
        quads,
        uv.reshape(-1, 2),
        normal.reshape(-1, 3),
        {k: np.ravel(v) for k, v in paint.items()},
    )


def burning_logs(collection, material) -> None:
    logs = (
        ((0.67, 2.87, 0.468), (1.29, 2.88, 0.472), 0.088, 0.80, 2.2, 501),
        ((0.72, 2.745, 0.452), (1.27, 2.730, 0.458), 0.072, 0.85, 0.7, 502),
        ((0.76, 2.812, 0.520), (1.23, 2.790, 0.545), 0.074, 0.75, 1.7, 503),
        ((1.315, 2.690, 0.345), (1.055, 2.850, 0.625), 0.060, 0.85, 3.6, 504),
        ((0.83, 2.700, 0.352), (1.03, 2.760, 0.362), 0.046, 1.0, 5.2, 505),
        ((1.02, 2.800, 0.372), (1.21, 2.720, 0.350), 0.040, 0.9, 1.1, 506),
    )
    for start, stop, radius, wedge, roll, seed in logs:
        start, stop = np.array(start), np.array(stop)
        length = float(np.linalg.norm(stop - start))
        points, quads, uv, normal, paint = split_log(length, radius, wedge, seed, 0.002)
        axis = (stop - start) / length
        side = np.cross((0, 0, 1.0), axis)
        side /= np.linalg.norm(side)
        turn = np.stack((axis, side, np.cross(axis, side)), 1) @ rotation((1, 0, 0), roll)
        world = points @ turn.T + (start + stop) / 2
        facing = normal @ turn.T
        reach = np.linalg.norm((world - FIRE - (0, -0.01, -0.02)) * (0.85, 1.0, 0.9), axis=1)
        char = step(-0.265, -0.165, -reach + 0.05 * fbm(world, 0.07, seed, 3))
        # Charcoal checks across the grain; the fire below shines through them.
        warp = np.stack([noise(points, 0.03, seed + 20 + axis) for axis in range(3)], -1) * 0.006
        crack = cells(points + warp, (0.046, 0.019, 0.019), seed + 1)
        groove = np.exp(-((crack / 0.075) ** 2)) * char
        flakes = np.exp(-((cells(points + warp, (0.017, 0.009, 0.009), seed + 7) / 0.12) ** 2)) * char
        hollow = np.clip(fbm(world, 0.06, seed + 2, 3), 0, 1) * char * 0.016
        world = world - facing * (groove * 0.0040 + flakes * 0.0012 + hollow)[:, None]
        under = step(-0.35, 0.65, -facing[:, 2])
        heat = step(-0.22, -0.06, -reach) * step(-0.25, 0.5, fbm(world, 0.06, seed + 3, 3)) * (0.45 + 0.55 * under)
        ember = np.clip(heat * (0.75 * groove + 0.85 * under * step(-0.1, 0.6, fbm(world, 0.035, seed + 4, 3))), 0, 1)
        ash = char * step(0.1, 0.8, facing[:, 2]) * step(-0.2, 0.35, fbm(world, 0.04, seed + 5, 3)) * (1 - ember)
        rim = np.exp(-(((char - 0.6) / 0.25) ** 2)) * step(0, 0.4, noise(world, 0.02, seed + 6)) * 0.6
        data = mesh(
            "Burning log",
            world,
            quads,
            material,
            uv=uv,
            char=char,
            glow=ember,
            ash=np.maximum(ash, rim * char),
            **paint,
        )
        add(collection, data.name, data)


def woodpile(collection, material) -> None:
    """Split billets stacked between the cupboard and the hearth, ends to the room."""
    rng = np.random.default_rng(77)
    kinds = [(rng.uniform(0.066, 0.092), rng.uniform(0.62, 1.05)) for _ in range(9)]
    kinds += [(0.052, 1.45), (0.047, 1.50)] + [(size, math.pi) for size in (0.034, 0.029, 0.023, 0.019)]
    billets = []
    for index, (radius, wedge) in enumerate(kinds):
        points, quads, uv, _, paint = split_log(rng.uniform(0.30, 0.345), radius, wedge, 600 + index, 0.0032)
        points = points @ rotation((0, 0, 1), math.pi / 2).T
        billets.append(mesh(f"Billet {index}", points, quads, material, uv=uv, char=0, glow=0, ash=0, **paint))

    def lay(kind: int, x: float, z: float, roll: float) -> None:
        item = add(collection, "Billet", billets[kind])
        item.location = (x, 2.80 + rng.uniform(-0.035, 0.02), z)
        item.rotation_euler = (rng.uniform(-0.03, 0.03), roll + rng.uniform(-0.45, 0.45), rng.uniform(-0.05, 0.05))

    height = 0.036
    for row in range(10):
        count = 4 if row % 2 == 0 else 3
        for column in range(count):
            x = 0.28 + (column - (count - 1) / 2) * 0.079 + rng.uniform(-0.008, 0.008)
            up = math.pi / 2 if (row + column) % 2 else -math.pi / 2
            lay(int(rng.integers(11)), x, height + rng.uniform(-0.006, 0.006), up)
        # Rounds fill the gaps at the sides of the short rows and between the billets.
        for x in (0.135, 0.425) if count == 3 else (rng.uniform(0.18, 0.38),):
            lay(int(rng.integers(11, 15)), x, height + (0 if count == 3 else 0.034), rng.uniform(0, 6))
        height += 0.066


# Ash, embers ------------------------------------------------------------------------------------------


def ash_height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    flat = np.stack((x, y, 0 * x), -1)
    mound = 0.040 * np.exp(-(((x - 0.99) / 0.23) ** 2) - ((y - 2.81) / 0.10) ** 2)
    heap = 0.045 * np.exp(-(((x - 1.40) / 0.075) ** 2) - ((y - 2.86) / 0.075) ** 2)
    spread = step(0.60, 0.72, x) * step(-1.55, -1.42, -x) * step(2.60, 2.73, y + 0.03 * noise(flat, 0.08, 7))
    lumps = 0.010 * fbm(flat, 0.07, 8, 5) + 0.0025 * fbm(flat, 0.012, 9, 3)
    return FLOOR - 0.012 + spread * (0.012 + mound + heap) + lumps * spread


def ember_bed(collection) -> None:
    x, y = np.meshgrid(np.linspace(0.60, 1.55, 380), np.linspace(2.61, 2.975, 146), indexing="ij")
    points = np.stack((x, y, ash_height(x, y)), -1)
    heat = np.exp(-(((x - 0.99) / 0.17) ** 2) - ((y - 2.79) / 0.085) ** 2)
    data = mesh("Ash bed", points, grid(*x.shape), cinders(), heat=heat.ravel())
    add(collection, data.name, data)
    rng = np.random.default_rng(31)
    lumps = {True: [], False: []}
    for hot, index in product((True, False), range(5)):
        p, n, _, quads = block(rng.uniform((0.9, 0.6, 0.5), (1.7, 1.1, 0.9)) * 0.02, 0.004, 0.0016)
        p = (
            p
            + n
            * (
                0.0035 * noise(p + index, 0.012, 33 + index)
                - 0.0025 * np.exp(-((cells(p + index, 0.010, 35 + index) / 0.10) ** 2))
            )[:, None]
        )
        lumps[hot].append(
            mesh(
                "Ember" if hot else "Charcoal",
                p,
                quads,
                coal(hot) if index == 0 else lumps[hot][0].materials[0],
                top=n[:, 2],
            )
        )
    for index in range(300):
        hot = index < 190
        spread = (0.105, 0.045) if hot else (0.19, 0.075)
        x, y = 0.99 + rng.normal() * spread[0], 2.785 + rng.normal() * spread[1]
        size, turn = rng.uniform(0.45, 1.25) * (1 if hot else 0.7), rng.uniform(0, math.tau, 3)
        if not (0.63 < x < 1.52 and 2.63 < y < 2.95):
            continue
        item = add(collection, "Ember" if hot else "Charcoal", lumps[hot][index % 5])
        ground = max(float(ash_height(np.array(x), np.array(y))), FLOOR + 0.001 if y < 2.735 else 0)
        item.location = (x, y, ground + 0.004 * size + (0.012 * rng.random() if hot else 0))
        item.rotation_euler, item.scale = turn * (0.12, 0.12, 1), (size,) * 3


# Ironwork ---------------------------------------------------------------------------------------------


def hammered(parts, seed: int, depth: float = 0.0006) -> tuple[np.ndarray, np.ndarray]:
    points, quads = merge(parts)
    dents = np.stack(
        [noise(points, 0.022, seed + axis) + 0.4 * noise(points, 0.007, seed + 3 + axis) for axis in range(3)], -1
    )
    return points + dents * depth, quads


def firedog(x: float) -> list:
    """A forged andiron: arched feet, a twisted upright with a curled head, and the bar that carries the logs."""
    bar = curve(
        [
            (x, 2.66, FLOOR + 0.088),
            (x, 2.80, FLOOR + 0.092),
            (x, 2.915, FLOOR + 0.090),
            (x, 2.935, FLOOR + 0.06),
            (x, 2.94, FLOOR),
        ],
        60,
    )
    feet = curve(
        [
            (x - 0.075, 2.645, FLOOR - 0.002),
            (x - 0.055, 2.65, FLOOR + 0.03),
            (x, 2.655, FLOOR + 0.075),
            (x + 0.055, 2.65, FLOOR + 0.03),
            (x + 0.075, 2.645, FLOOR - 0.002),
        ],
        60,
    )
    post = curve([(x, 2.655, FLOOR + 0.07), (x + 0.002, 2.652, FLOOR + 0.18), (x - 0.001, 2.650, FLOOR + 0.275)], 90)
    twist = step(0.2, 0.75, np.linspace(0, 1, 90)) * math.tau * 1.25
    angle = np.linspace(-0.5 * math.pi, 1.35 * math.pi, 60)
    coil = 0.017 * (1 - 0.35 * np.linspace(0, 1, 60))
    head = np.stack((np.full(60, x), 2.650 - coil * np.cos(angle) * 1.0, FLOOR + 0.292 + coil * np.sin(angle)), -1)
    return [
        tube(bar, 0.0085, 16, 6),
        tube(feet, 0.0085, 16, 6),
        tube(post, 0.0078, 20, 7, twist),
        tube(head, np.linspace(0.0072, 0.004, 60), 14, 4),
    ]


def chain(top, bottom, length: float = 0.034, wire: float = 0.0028) -> list:
    """Welded links between two points, each turned a quarter from the last."""
    top, bottom = np.array(top, float), np.array(bottom, float)
    count = max(2, round(np.linalg.norm(top - bottom) / (length - 2 * wire)))
    angle = np.linspace(0, math.tau, 29)
    links = []
    for index in range(count):
        centre = top + (bottom - top) * (index + 0.5) / count
        wide = np.sign(np.cos(angle)) * np.abs(np.cos(angle)) ** 0.8 * length * 0.27
        ring = np.stack((wide, 0 * angle, np.sin(angle) * length / 2), -1)
        links.append(
            tube(ring @ rotation((0, 0, 1), index * math.pi / 2 + 0.5 + 0.1 * math.sin(index * 7)).T + centre, wire, 10)
        )
    return links


def cauldron(centre) -> list:
    """A small three-legged bronze Grapen, about 15 cm wide, hung by an iron bail."""
    outer = curve(
        [
            (0.002, -0.052),
            (0.030, -0.049),
            (0.058, -0.030),
            (0.071, 0.0),
            (0.066, 0.030),
            (0.053, 0.050),
            (0.052, 0.058),
            (0.064, 0.074),
        ],
        90,
    )
    inner = curve(
        [
            (0.060, 0.075),
            (0.048, 0.058),
            (0.049, 0.048),
            (0.062, 0.028),
            (0.066, 0.0),
            (0.050, -0.030),
            (0.002, -0.046),
        ],
        60,
    )
    points, quads = lathe(np.concatenate((outer, inner)), 72)
    parts = [(points, quads)]
    for index in range(3):
        a = 0.5 + index * math.tau / 3
        way = np.array((math.cos(a), math.sin(a), 0))
        leg = curve([way * 0.050 + (0, 0, -0.030), way * 0.060 + (0, 0, -0.060), way * 0.070 + (0, 0, -0.088)], 14)
        parts.append(tube(leg, np.linspace(0.010, 0.0062, 14), 12, 3))
    for sign in (-1, 1):
        lug = curve(
            [(sign * 0.054, 0, 0.040), (sign * 0.078, 0, 0.046), (sign * 0.080, 0, 0.066), (sign * 0.060, 0, 0.071)], 24
        )
        parts.append(tube(lug, 0.0045, 10, 4))
    angle = np.linspace(-0.12, math.pi + 0.12, 60)
    bail = np.stack((np.cos(angle) * 0.076, 0 * angle, 0.062 + np.sin(angle) * 0.082), -1)
    parts.append(tube(bail, 0.0034, 10))
    turn = rotation((0, 0, 1), 0.45) @ rotation((0, 1, 0), 0.03)
    return [(p @ turn.T + centre, q) for p, q in parts]


def ironwork(collection) -> None:
    bright, black = iron("Forged iron", 0.15), iron("Sooted iron", 0.75)
    points, quads = hammered(firedog(0.80) + firedog(1.185), 21)
    add(collection, "Firedogs", mesh("Firedogs", points, quads, bright))
    pot = np.array((0.745, 2.755, 0.785))
    points, quads = hammered(cauldron(pot), 22, 0.0005)
    add(collection, "Cauldron", mesh("Cauldron", points, quads, black))
    hook = pot + (0, 0, 0.144)
    crook = curve(
        [
            hook + (0.012, 0, 0.012),
            hook + (0.008, 0, -0.004),
            hook + (-0.004, 0, -0.006),
            hook + (-0.011, 0, 0.008),
            hook + (0, 0, 0.034),
            hook + (0, 0, 0.05),
        ],
        40,
    )
    points, quads = hammered(
        [tube(crook, 0.0034, 10)] + chain(hook + (0, 0, 0.045), hook + (0.004, 0, 0.36)), 23, 0.0003
    )
    add(collection, "Pot chain", mesh("Pot chain", points, quads, black))
    # Poker and rake lean on the right jamb.
    parts = []
    for foot, head, bend in (
        ((1.455, 2.672, FLOOR + 0.004), (1.532, 2.80, 1.035), 0.030),
        ((1.50, 2.70, FLOOR + 0.004), (1.541, 2.86, 0.98), -0.035),
    ):
        foot, head = np.array(foot), np.array(head)
        rod = curve(
            [
                foot + (bend, 0, 0.002),
                foot + (bend * 0.3, 0, 0.012),
                foot + (0, 0, 0.05),
                foot + (head - foot) * 0.5 + (0.004, 0, 0),
                head,
            ],
            120,
        )
        parts.append(tube(rod, np.linspace(0.0062, 0.0046, 120), 14, 5, step(0.62, 0.86, np.linspace(0, 1, 120)) * 9))
        angle = np.linspace(-math.pi / 2, 1.42 * math.pi, 50)
        ring = head + np.stack((0.017 * np.cos(angle), 0 * angle, 0.017 + 0.017 * np.sin(angle)), -1)
        parts.append(tube(ring, np.linspace(0.0046, 0.0032, 50), 12))
    # A trivet stands on the kerb side of the ash.
    centre = np.array((0.695, 2.682, FLOOR + 0.078))
    angle = np.linspace(0, math.tau, 73)
    parts.append(
        tube(centre + np.stack((np.cos(angle), np.sin(angle), 0 * angle), -1) * 0.058, 0.0050, 14, 5, flat=0.7)
    )
    for index in range(3):
        a = 0.9 + index * math.tau / 3
        way = np.array((math.cos(a), math.sin(a), 0))
        parts.append(
            tube(
                centre
                + curve(
                    [
                        way * 0.054,
                        way * 0.060 + (0, 0, -0.02),
                        way * 0.064 + (0, 0, -0.066),
                        way * 0.078 + (0, 0, -0.076),
                    ],
                    30,
                ),
                0.0046,
                12,
                5,
            )
        )
    points, quads = hammered(parts, 24)
    add(collection, "Fire irons", mesh("Fire irons", points, quads, bright))


# Flames -----------------------------------------------------------------------------------------------

SPAN = (0.62, 1.40, 0.34, 1.06)  # x0, x1, z0, z1 of the flame pictures
PIXEL = 0.0010
LAYERS = (2.700, 2.795, 2.900)


def flame_particles():
    """Soot sheets as swarms of points: start as short lines on the wood, rise, sway, fold and burn out.

    Yields (points, brightness per point times area in square metres).
    """
    rng = np.random.default_rng(12)
    s, t = np.meshgrid(np.linspace(-1, 1, 110), np.linspace(0, 1, 120), indexing="ij")
    fine = (330, 720)
    strand_s, strand_t = np.meshgrid(np.linspace(-1, 1, fine[0]), np.linspace(0, 1, 24), indexing="ij")
    roots = [(rng.normal(0.985, 0.115), rng.choice((2.795, 2.83, 2.885)), 0.505, 0.022, 0.068, 0.66) for _ in range(24)]
    roots += [(rng.uniform(0.80, 1.18), 2.692, 0.430, 0.016, 0.042, 0.25) for _ in range(10)]
    roots += [(rng.uniform(0.84, 1.14), 2.715, 0.360, 0.016, 0.045, 0.15) for _ in range(6)]
    for index, (x, y, bottom, narrow, wide, highest) in enumerate(roots):
        half, turn = rng.uniform(narrow, wide), rng.uniform(-1.3, 1.3)
        bottom += rng.uniform(-0.025, 0.02)
        tall = highest * (0.22 + 0.78 * math.exp(-(((x - 0.985) / 0.13) ** 2))) * rng.uniform(0.45, 1.05)
        line = np.stack((s[:, 0], 0 * s[:, 0] + index * 3.7, 0 * s[:, 0]), -1)
        crown = 0.72 + 0.55 * noise(line, 0.55, 401) + 0.22 * noise(line, 0.2, 402)
        crown = np.clip(np.clip(1 - s * s, 0, 1) ** 0.65 * crown[:, None], 0.02, None)
        rise = tall * crown * t
        gather = 1 + 0.45 * t - 1.12 * t * t
        reach = s * half * gather
        foot = bottom + 0.006 * noise(line, 0.45, 403)[:, None]
        p = np.stack((x + reach * math.cos(turn), y + reach * math.sin(turn), foot + rise), -1)
        # Air drawn in from both sides leans the flames together.
        p[..., 0] -= (p[..., 0] - 0.985) * 0.6 * np.clip(rise / 0.35, 0, 1)
        sway = 0.068 * (rise / 0.35) ** 1.1
        for axis, seed in ((0, 410), (1, 420)):
            large = noise(p + (0, 0, index * 0.013), (0.10, 0.10, 0.17), seed)
            small = noise(p, (0.035, 0.035, 0.075), seed + 1)
            p[..., axis] += sway * large + 0.30 * sway * small + 0.004 * t * small
        out = 0.80 + 0.45 * noise(np.stack((s * 4.0 + index * 9.1, t * 1.4, 0 * s), -1), 1.0, 430)
        torn = 1 - 0.9 * step(
            0.15, 0.55, noise(np.stack((s * 1.5 + index * 2.3, t * 5.0, 0 * s), -1), 1.0, 433)
        ) * step(0.45, 0.8, t)
        bright = (
            step(0, 0.16, t)
            * (1 - step(0, 0.42, t - out + 0.42))
            * (1.35 - 0.85 * t)
            * torn
            * (0.6 + 0.4 * step(0.05, 0.3, t))
            * (1 - s**2) ** 0.6
        )
        area = 2 * half * (0.6 + 0.4 * np.clip(gather, 0, 2)) * tall * crown / math.prod(fine)
        lines = np.stack((strand_s * 9.0 + index * 5.3, strand_t * 0.5, 0 * strand_s), -1)
        strands = np.clip(1 + 0.75 * noise(lines, 1.0, 431) + 0.28 * noise(lines * (3.1, 1.5, 1), 1.0, 432), 0.05, None)
        yield enlarge(p, fine).reshape(-1, 3), (enlarge(bright * area, fine) * enlarge(strands, fine)).ravel()


def enlarge(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resample the first two axes linearly, so costly noise runs on few points."""
    for axis, count in enumerate(shape):
        values = np.moveaxis(values, axis, 0)
        place = np.linspace(0, len(values) - 1, count)
        low = np.minimum(place.astype(int), len(values) - 2)
        part = (place - low).reshape(-1, *[1] * (values.ndim - 1))
        values = np.moveaxis(values[low] * (1 - part) + values[low + 1] * part, 0, axis)
    return values


def blur(picture: np.ndarray, sigma: float, axis: int) -> np.ndarray:
    reach = math.ceil(sigma * 3)
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    return np.apply_along_axis(np.convolve, axis, picture, kernel / kernel.sum(), "same")


def flame_colour(depth: np.ndarray) -> np.ndarray:
    """Radiance of soot of a given optical depth: thin edges are cooler and redder, thick bodies yellow."""
    level = 2.6 * (1 - np.exp(-(depth**1.5) / 2.6))
    stops = (0.0, 0.3, 0.9, 2.0)
    green, blue = np.interp(level, stops, (0.17, 0.27, 0.49, 0.80)), np.interp(
        level, stops, (0.002, 0.006, 0.032, 0.13)
    )
    return np.stack((level, level * green, level * blue), -1)


def picture(name: str, colour: np.ndarray) -> bpy.types.Image:
    """A packed linear image from rows of RGB, bottom row first."""
    height, width = colour.shape[:2]
    result = bpy.data.images.new(name, width, height, alpha=False, float_buffer=True, is_data=True)
    pixels = np.ones((height, width, 4), np.float32)
    pixels[..., :3] = colour
    result.pixels.foreach_set(pixels.ravel())
    result.update()
    result.pack()
    return result


def light_only(name: str, colour_of) -> bpy.types.Material:
    """Adds light to what lies behind it. `colour_of(graph)` returns the radiance socket."""
    g = Graph(name)
    emission = g.node("Emission", {"Color": colour_of(g), "Strength": 1.0}).outputs[0]
    clear = g.node("BsdfTransparent", {}).outputs[0]
    both = g.node("AddShader", {0: emission, 1: clear}).outputs[0]
    g.nodes.remove(g.shader)
    output = next(n for n in g.nodes if n.type == "OUTPUT_MATERIAL")
    g.links.new(both, output.inputs["Surface"])
    g.material.cycles.emission_sampling = "NONE"
    return g.material


def show_only(item: bpy.types.Object) -> None:
    """Seen directly and in reflections. Lights stand in for the light it would cast."""
    item.visible_diffuse = item.visible_shadow = item.visible_volume_scatter = False


def flames(collection) -> None:
    x0, x1, z0, z1 = SPAN
    width, height = round((x1 - x0) / PIXEL), round((z1 - z0) / PIXEL)
    layers = np.zeros((len(LAYERS), height * width))
    eye = np.array(CAMERA["location"])
    for points, weight in flame_particles():
        layer = int(np.argmin(np.abs(np.array(LAYERS) - points[:, 1].mean())))
        # Slide each point along the hero camera's ray onto its card.
        scale = (LAYERS[layer] - eye[1]) / (points[:, 1] - eye[1])
        u = (eye[0] + (points[:, 0] - eye[0]) * scale - x0) / PIXEL
        v = (eye[2] + (points[:, 2] - eye[2]) * scale - z0) / PIXEL
        inside = (u > 1) & (u < width - 2) & (v > 1) & (v < height - 2)
        u, v, weight = u[inside], v[inside], weight[inside] / PIXEL**2
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        for du, dv in product((0, 1), repeat=2):
            share = np.where(du, u - i, 1 - u + i) * np.where(dv, v - j, 1 - v + j)
            layers[layer] += np.bincount((j + dv) * width + i + du, weight * share, height * width)
    for index, (y, depth) in enumerate(zip(LAYERS, layers.reshape(-1, height, width), strict=True)):
        depth = blur(blur(depth, 1.3, 1), 4.0, 0)
        shot = picture(f"Flame {index}", flame_colour(depth * 0.34))
        corners = [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)]
        material = light_only(
            f"Flame {index}", lambda g, shot=shot: g.node("TexImage", {}, image=shot).outputs["Color"]
        )
        item = add(
            collection,
            f"Flame {index}",
            mesh(
                f"Flame {index}",
                np.array(corners),
                np.array([[0, 1, 2, 3]]),
                material,
                uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
            ),
        )
        show_only(item)


def lamp(collection, name: str, location, radius: float, power: float, colour, towards_room: bool = False) -> None:
    light = bpy.data.lights.new(name, "AREA" if towards_room else "POINT")
    light.energy, light.color = power, colour
    item = add(collection, name, light)
    if towards_room:
        light.shape, light.size = "DISK", 2 * radius
        item.rotation_euler = (-math.pi / 2, 0, 0)
    else:
        light.shadow_soft_size = radius
    item.location = location
    item.visible_camera = item.visible_glossy = False


# The candle -------------------------------------------------------------------------------------------

PAN = 0.918 - BENCH  # height of the drip pan above the bench
BASE, RIM = PAN + 0.004, 0.226  # foot and rim of the candle
WAX = 0.0132  # candle radius


def candlestick() -> bpy.types.Mesh:
    """A turned latten pricket stick: spreading foot, ringed stem and a dished pan."""
    outer = [
        (0.0480, 0.0), (0.0492, 0.0012), (0.0490, 0.0034), (0.0465, 0.0046), (0.0440, 0.0052), (0.0432, 0.0075), (0.0405, 0.0092),
        (0.0330, 0.0122), (0.0235, 0.0176), (0.0165, 0.0245), (0.0118, 0.0325), (0.0098, 0.0390), (0.0101, 0.0410), (0.0128, 0.0422),
        (0.0138, 0.0440), (0.0128, 0.0458), (0.0099, 0.0470), (0.0082, 0.0500), (0.0078, 0.0560), (0.0085, 0.0610), (0.0112, 0.0638),
        (0.0158, 0.0668), (0.0172, 0.0700), (0.0158, 0.0732), (0.0112, 0.0762), (0.0085, 0.0790), (0.0078, 0.0850), (0.0082, 0.0920),
        (0.0098, 0.0950), (0.0122, 0.0964), (0.0126, 0.0980), (0.0110, 0.0996), (0.0104, 0.1030), (0.0130, 0.1070), (0.0220, 0.1106),
        (0.0340, 0.1132), (0.0415, 0.1166), (0.0448, 0.1212), (0.0456, 0.1224), (0.0452, 0.1234), (0.0440, 0.1228), (0.0404, 0.1186),
        (0.0330, 0.1158), (0.0200, 0.1146), (0.0080, 0.1150), (0.0010, 0.1155),
    ]  # fmt: skip
    outer = np.array(outer)
    fine = []
    for a, b in pairwise(outer):
        fine.append(
            a + (b - a) * np.linspace(0, 1, max(3, round(np.linalg.norm(b - a) / 0.0007)), endpoint=False)[:, None]
        )
    profile = np.concatenate((*fine, outer[-1:]))
    smooth = profile.copy()
    for _ in range(4):
        smooth[1:-1] = (smooth[:-2] + 2 * smooth[1:-1] + smooth[2:]) / 4
    wide = smooth.copy()
    for _ in range(60):
        wide[1:-1] = (wide[:-2] + 2 * wide[1:-1] + wide[2:]) / 4
    tangent = np.gradient(smooth, axis=0)
    outward = np.stack((tangent[:, 1], -tangent[:, 0]), -1) / (np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-12)
    groove = np.clip(((wide - smooth) * outward).sum(1) / 0.0009, -1, 1)
    sides = 288
    points, quads = lathe(smooth, sides)
    points += np.stack(
        [noise(points, 0.018, 700 + a) * 0.00022 + noise(points, 0.05, 710 + a) * 0.0005 for a in range(3)], -1
    )
    bent = step(0.030, 0.046, np.hypot(points[:, 0], points[:, 1])) * (points[:, 2] > 0.1)
    points[:, 2] += bent * 0.0018 * np.sin(np.arctan2(points[:, 1], points[:, 0]) * 2 + 0.7)
    return mesh("Candlestick", points, quads, brass(), groove=np.repeat(groove, sides))


def candle_wax(material) -> list[bpy.types.Mesh]:
    """The candle as one skin: pooled foot, body with runs, uneven rim and the bowl around the wick."""
    rng = np.random.default_rng(91)
    sides, rows = 420, 420
    angle = np.arange(sides) / sides * math.tau
    ring = np.stack((np.cos(angle), np.sin(angle), 0 * angle), -1)
    rim = (
        RIM
        + 0.0014 * noise(ring, 0.9, 92)
        - 0.0034 * np.exp(-(((angle - 4.1) / 0.45) ** 2))
        - 0.0012 * np.exp(-(((angle - 1.2) / 0.3) ** 2))
    )
    t = np.linspace(0, 1, rows)[:, None]
    z = BASE + (rim - BASE) * t
    around = np.broadcast_to(angle, z.shape)
    grown = np.zeros(z.shape)
    # (angle, half width, thickness, lower end as a fraction of the height, start below the rim)
    runs = [
        (4.10, 0.0026, 0.0025, 0.0),
        (4.42, 0.0019, 0.0019, 0.36),
        (3.70, 0.0017, 0.0016, 0.55),
        (4.95, 0.0021, 0.0021, 0.16),
        (1.20, 0.0021, 0.0020, 0.28),
        (1.52, 0.0014, 0.0013, 0.66),
        (2.65, 0.0016, 0.0014, 0.74),
        (5.75, 0.0018, 0.0017, 0.60),
    ]
    for index, (centre, wide, thick, low) in enumerate(runs):
        drift = 0.10 * noise(np.stack((t[:, 0] * 2, 0 * t[:, 0], 0 * t[:, 0] + index), -1), 0.6, 95)[:, None]
        away = (np.angle(np.exp(1j * (around - centre - drift)))) * WAX
        end = np.sqrt(np.clip((t - low) / 0.022, 0, 1)) if low else 1.0
        bead = (
            1
            + 0.75 * np.exp(-(((t - low - 0.03) / 0.030) ** 2))
            + 0.25 * noise(np.stack((t[:, 0], 0 * t[:, 0] + index, 0 * t[:, 0]), -1), 0.08, 96)[:, None]
        )
        width = wide * (0.75 + 0.25 * bead)
        run = thick * end * bead * np.sqrt(np.clip(1 - (away / width / 1.25) ** 2, 0, 1)) * step(1.02, 0.93, t)
        grown = np.maximum(grown, run) + 0.18 * np.minimum(grown, run)
    for _ in range(3):
        grown = (np.roll(grown, 1, 1) + 2 * grown + np.roll(grown, -1, 1)) / 4
    pool = (
        0.0075
        * np.exp(-((z - BASE) / 0.0026))
        * (1 + 0.35 * noise(ring, 0.7, 97) + 0.8 * np.exp(-(((angle - 4.1) / 0.5) ** 2)))
    )
    lumps = 0.00035 * noise(np.stack((ring[:, 0] * 2 + 0 * z, ring[:, 1] * 2 + 0 * z, z / 0.012), -1), 1.0, 98)
    body = WAX * (1.03 - 0.05 * t) + lumps + grown + pool
    side = np.stack((body * ring[:, 0], body * ring[:, 1], z), -1)
    # Over the rounded rim and down into the bowl.
    lip = np.linspace(0, 1, 60)[:, None]
    top = body[-1]
    inner = np.array(
        [
            (0.0, 0.0),
            (0.02, 0.0006),
            (0.06, 0.0010),
            (0.11, 0.0009),
            (0.17, 0.0002),
            (0.24, -0.0018),
            (0.34, -0.0038),
            (0.60, -0.0056),
            (1.0, -0.0062),
        ]
    )
    shrink = np.interp(lip, np.linspace(0, 1, len(inner)), inner[:, 0])
    drop = np.interp(lip, np.linspace(0, 1, len(inner)), inner[:, 1])
    floor = RIM - 0.0060
    height = np.where(
        drop > -0.0012, rim + drop, floor + (rim - 0.0012 - floor) * np.clip((drop + 0.0062) / 0.005, 0, 1)
    )
    radius = top * (1 - shrink)
    bowl = np.stack((radius * ring[:, 0], radius * ring[:, 1], height), -1)
    points = np.concatenate((side, bowl))
    skin = mesh("Candle", points, grid(len(points), sides, ring=True)[:, ::-1], material)
    drops = []
    for index in range(7):
        a, far = rng.uniform(0, math.tau), rng.uniform(0.020, 0.038)
        size = rng.uniform(0.0014, 0.0034)
        r = np.linspace(1, 0, 14)
        p, q = lathe(np.stack((r * size, 0.55 * size * np.sqrt(1 - r * r)), -1), 28)
        drops.append((p + (far * math.cos(a), far * math.sin(a), PAN - 0.0030 + 0.10 * max(0, far - 0.030)), q))
    for x, y, size in ((0.058, -0.021, 0.0042), (0.064, -0.012, 0.0019), (-0.055, -0.030, 0.0028)):
        r = np.linspace(1, 0, 18)
        p, q = lathe(np.stack((r * size * (1 + 0.1 * np.sin(r * 9)), 0.32 * size * np.sqrt(1 - r * r)), -1), 36)
        drops.append((p + (x, y, 0), q))
    points, quads = merge(drops)
    return [skin, mesh("Wax drops", points, quads, beeswax("Wax drops", 0.0006))]


def molten() -> bpy.types.Material:
    g = Graph(
        "Molten wax",
        Base_Color=(0.80, 0.50, 0.16),
        Roughness=0.03,
        IOR=1.44,
        Subsurface_Weight=1.0,
        Subsurface_Scale=0.010,
    )
    g.shader.inputs["Subsurface Radius"].default_value = (1.0, 0.6, 0.25)
    return g.material


def wick(foot: np.ndarray) -> bpy.types.Mesh:
    """Two twisted linen strands, charred and bent over, with a live coal at the tip."""
    path = foot + np.array(
        curve(
            [
                (0, 0, -0.002),
                (0.0001, 0, 0.003),
                (0.0006, -0.0002, 0.0065),
                (0.0020, -0.0006, 0.0092),
                (0.0040, -0.0010, 0.0104),
            ],
            110,
        )
    )
    t = np.linspace(0, 1, 110)
    across, over = frames(path)
    strands = []
    for phase in (0, math.pi):
        a = phase + t * math.tau * 3.2
        offset = (across * np.cos(a)[:, None] + over * np.sin(a)[:, None]) * 0.00042
        strands.append(tube(path + offset, 0.00055 * (1 - 0.25 * t + 0.12 * np.sin(t * 47)), 12))
    points, quads = merge(strands)
    points += np.stack([noise(points, 0.0007, 750 + a) for a in range(3)], -1) * 0.00012
    g = Graph("Charred wick", Roughness=0.9)
    g.shade(Base_Color=g.mix(g.attribute("clean"), (0.012, 0.010, 0.009), (0.30, 0.21, 0.11)))
    glow(g, g.attribute("glow"), 1.0)
    heat = step(0.83, 0.97, np.concatenate(([0, 0], t, [1, 1])))
    heat = np.tile(np.repeat(heat, 12), 2) * (0.75 + 0.25 * noise(points, 0.0009, 760))
    clean = step(foot[2] + 0.0025, foot[2], points[:, 2])
    return mesh("Wick", points, quads, g.material, glow=heat, clean=clean)


def candle_flame(foot: np.ndarray, tall: float = 0.0290, wide: float = 0.0050) -> bpy.types.Mesh:
    """A turned flame whose shader looks up the glow of each sight line by its distance from the axis."""
    v = np.linspace(0, 1, 260)
    outline = np.interp(
        v,
        [0, 0.03, 0.10, 0.20, 0.32, 0.45, 0.60, 0.75, 0.88, 0.96, 1.0],
        [0.34, 0.52, 0.76, 0.94, 1.0, 0.95, 0.77, 0.52, 0.27, 0.10, 0.0],
    )
    for _ in range(60):
        outline[1:-1] = (outline[:-2] + 2 * outline[1:-1] + outline[2:]) / 4
    sides = 96
    points, quads = lathe(np.stack((outline * wide, v * tall), -1), sides)
    lean = np.repeat(v, sides)
    points[:, 0] += 0.0011 * lean**2 - 0.0005 * np.sin(lean * 5)
    points[:, 1] -= 0.0004 * lean**2
    height, across = np.meshgrid(np.linspace(0, 1, 384), (np.arange(128) + 0.5) / 128, indexing="ij")
    chord = np.sqrt(1 - across**2)
    body = step(0.13, 0.44, height + 0.10 * across**2) * step(1.03, 0.80, height + 0.16 * across**2)
    core = body * chord**1.25 * (0.55 + 0.75 * np.exp(-(((height - 0.52) / 0.24) ** 2)))
    hollow = np.exp(-((across / 0.46) ** 2)) * np.exp(-(((height - 0.17) / 0.13) ** 2))
    core = core * (1 - 0.80 * hollow)
    warm = step(0.05, 0.85, core)[..., None]
    colour = core[..., None] * ((1, 0.38, 0.03) * (1 - warm) + (1, 0.78, 0.15) * warm) * 3.2
    shell = np.exp(-(((across - 0.88) / 0.13) ** 2)) + 0.05 * chord
    blue = shell * step(0.42, 0.05, height) * step(0, 0.04, height)
    colour = colour + blue[..., None] * np.array((0.015, 0.05, 0.22))
    haze = chord**2 * step(0.0, 0.10, height) * step(0.42, 0.18, height)
    colour = colour + haze[..., None] * np.array((0.055, 0.024, 0.006))
    colour[:, -1] = 0
    shot = picture("Candle flame", colour)

    def sight_line(g: Graph):
        geometry = g.node("NewGeometry", {})

        def level(socket):
            flat = g.node("VectorMath", {0: socket, 1: (1, 1, 0)}, operation="MULTIPLY").outputs[0]
            return g.node("VectorMath", {0: flat}, operation="NORMALIZE").outputs[0]

        cross = g.node(
            "VectorMath",
            {0: level(geometry.outputs["Normal"]), 1: level(geometry.outputs["Incoming"])},
            operation="CROSS_PRODUCT",
        ).outputs[0]
        distance = g.node("VectorMath", {0: cross}, operation="LENGTH").outputs["Value"]
        place = g.node("CombineXYZ", {0: distance, 1: g.attribute("height")}).outputs[0]
        glow_colour = g.node("TexImage", {"Vector": place}, image=shot, extension="EXTEND").outputs["Color"]
        return g.mix(geometry.outputs["Backfacing"], glow_colour, (0, 0, 0))

    return mesh("Candle flame", points + foot, quads, light_only("Candle flame", sight_line), height=lean)


def candle(collection) -> None:
    wax = beeswax()
    foot = np.array((0.0003, -0.0002, RIM - 0.0042))
    pieces = [candlestick(), *candle_wax(wax), wick(foot)]
    r = np.linspace(1, 0, 24)
    pool, quads = lathe(
        np.stack((r * 0.0100, RIM - 0.0047 + 0.0005 * r**8 + 0.0012 * np.exp(-((r * 0.0100 / 0.0014) ** 2))), -1), 96
    )
    pieces.append(mesh("Molten wax", pool, quads, molten()))
    for piece in pieces:
        add(collection, piece.name, piece).location = (*CANDLE, BENCH)
    flame = add(collection, "Candle flame", candle_flame(foot + (0.0006, -0.0002, 0.0030)))
    flame.location = (*CANDLE, BENCH)
    show_only(flame)
    lamp(
        collection,
        "Candle light",
        (CANDLE[0] + 0.0005, CANDLE[1], BENCH + RIM + 0.0105),
        0.0030,
        CANDLE_POWER,
        CANDLE_LIGHT,
    )


def build(collection: bpy.types.Collection) -> None:
    masonry(collection)
    firebox(collection)
    lintel(collection)
    wood = firewood()
    burning_logs(collection, wood)
    woodpile(collection, wood)
    ember_bed(collection)
    ironwork(collection)
    flames(collection)
    # Several soft lamps spread the light as the flames do; a single one would scorch what stands beside it.
    lamp(
        collection, "Flames to the room", (0.99, 2.665, 0.60), 0.17, FLAME_POWER * 0.67, FLAME_LIGHT, towards_room=True
    )
    lamp(collection, "Flames above the logs", (1.00, 2.770, 0.67), 0.070, FLAME_POWER * 0.22, FLAME_LIGHT)
    lamp(collection, "Flames in the throat", (0.98, 2.750, 0.82), 0.060, FLAME_POWER * 0.05, FLAME_LIGHT)
    lamp(collection, "Flames before the logs", (0.97, 2.640, 0.47), 0.045, FLAME_POWER * 0.06, FLAME_LIGHT)
    lamp(collection, "Ember light", (1.00, 2.690, 0.43), 0.040, EMBER_POWER, EMBER_LIGHT)
    candle(collection)
