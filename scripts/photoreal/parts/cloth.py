"""Crimson silk velvet under the goldwork and a leather drawstring purse.

data/cloth/velvet.npz holds the settled sheet (settle_velvet.py). The build adds the turned hems, the selvedge and
1.5 mm of cut pile: 3 mm patches of silk filaments, instanced along the sheet and sheared to the lie of the nap.
Against a sheen shader with pile normals the fibres cost the same time and alone kept the soft glow of a fold.
"""

from pathlib import Path

import bpy
import numpy as np
from kit import add, image, maps, principled

DATA = Path(__file__).resolve().parents[1] / "data/cloth"
PILE = 0.0015
PATCH = 0.003
TURNED = 0.25  # radians the nap may turn across a patch before smaller patches follow it
CHALICE, FOOT = np.array((0.10, 0.02)), 0.078
COINS = (0.12, -0.256, 0.344, -0.06)
STRAYS = ((0.079, -0.128), (0.108, -0.106), (0.193, -0.042))
PURSE = np.array((0.460, -0.170))
SELVEDGE = 0.009
# Place, tilt about x and y, heading.
FLORINS = (((0.4335, -0.1890, 0.8545), (24, 7), 40), ((0.4760, -0.2620, 0.8047), (1.6, -2.2), 115))
SILK = 0.000014  # radius of a filament strand


# ---------------------------------------------------------------- fields


def noise(points, scale, seed):
    """Smooth value noise in -1..1 for (..., 2) coordinates; `scale` is the size of one blob in metres."""
    table = np.random.default_rng(seed).uniform(-1, 1, (256, 256))
    p = np.asarray(points, np.float64) / scale + 57.3
    cell = np.floor(p).astype(np.int64)
    f = p - cell
    f = f * f * f * (f * (f * 6 - 15) + 10)
    x, y = cell[..., 0] % 256, cell[..., 1] % 256
    x1, y1 = (x + 1) % 256, (y + 1) % 256
    low = table[x, y] * (1 - f[..., 0]) + table[x1, y] * f[..., 0]
    high = table[x, y1] * (1 - f[..., 0]) + table[x1, y1] * f[..., 0]
    return low * (1 - f[..., 1]) + high * f[..., 1]


def fbm(points, scale, seed, octaves=3):
    return sum(noise(points, scale / 2**k, seed + k) / 2**k for k in range(octaves)) / (2 - 2 ** (1 - octaves))


def ease(low, high, value):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def cubic(count, at):
    """Catmull-Rom weights that read `count` samples at fractional indices `at`."""
    base = np.clip(np.floor(at).astype(int), 0, count - 2)
    t = at - base
    weights = np.zeros((len(at), count))
    rows = np.arange(len(at))
    parts = (
        -0.5 * t + t**2 - 0.5 * t**3,
        1 - 2.5 * t**2 + 1.5 * t**3,
        0.5 * t + 2 * t**2 - 1.5 * t**3,
        -0.5 * t**2 + 0.5 * t**3,
    )
    for shift, part in zip((-1, 0, 1, 2), parts, strict=True):
        np.add.at(weights, (rows, np.clip(base + shift, 0, count - 1)), part)
    return weights


# ---------------------------------------------------------------- the sheet


class Sheet:
    """The settled velvet with its hems: a surface over (u, v), metres along the weft and the warp.

    u runs from the left hem to the selvedge, v from the back hem to the front one.
    """

    TURN = 0.0013  # radius of the fold in a turned hem
    UNDER = 0.010  # width turned under

    def __init__(self):
        stored = np.load(DATA / "velvet.npz")
        steps = np.cumsum(np.cumsum(stored["delta"].astype(np.int64), 0), 1)
        self.grid = stored["low"] + steps * float(stored["unit"])
        self.step = float(stored["step"])
        self.length, self.width = (np.array(self.grid.shape[:2]) - 1) * self.step
        self.dip = self.dips()

    def flat(self, u, v):
        rows, columns = cubic(self.grid.shape[0], v / self.step), cubic(self.grid.shape[1], u / self.step)
        return np.stack([rows @ self.grid[..., k] @ columns.T for k in range(3)], -1)

    def stitches(self):
        """Middle of every prick stitch that holds a hem, (u, v), and whether the hem runs along the warp."""
        random = np.random.default_rng(141)
        side = np.arange(0.012, self.length - 0.010, 0.0052)
        front = np.arange(0.012, self.width - 0.012, 0.0055)
        places = [
            np.stack([np.full(len(side), self.UNDER - 0.0025), side], -1),
            np.stack([front, np.full(len(front), self.length - self.UNDER + 0.0025)], -1),
        ]
        places = [p + random.normal(0, (0.00035, 0.00035), p.shape) for p in places]
        return np.concatenate(places), np.arange(len(side) + len(front)) < len(side)

    def dips(self):
        """Raster of how far the hem stitches pull the velvet down, 0..1, over (v, u)."""
        fine = 0.0004
        raster = np.zeros((round(self.length / fine) + 2, round(self.width / fine) + 2))
        for u, v in self.stitches()[0]:
            i, j = round(u / fine), round(v / fine)
            top, left = max(j - 16, 0), max(i - 16, 0)
            window = raster[top : j + 17, left : i + 17]
            y, x = np.mgrid[top : top + window.shape[0], left : left + window.shape[1]] * fine
            d2 = (x - u) ** 2 + (y - v) ** 2
            window += np.exp(-d2 / 0.0014**2) + 0.35 * np.exp(-d2 / 0.0028**2)
        return np.minimum(raster, 1.3), fine

    def relief(self, uv, points):
        """Height over the settled sheet: slack between the objects, and the pull of the hem stitches."""
        x, y = points[..., 0], points[..., 1]
        free = ease(0.0, 0.03, np.hypot(x - CHALICE[0], y - CHALICE[1]) - FOOT)
        free = free * ease(
            0.0,
            0.03,
            np.hypot(
                np.maximum(np.maximum(COINS[0] - x, x - COINS[2]), 0),
                np.maximum(np.maximum(COINS[1] - y, y - COINS[3]), 0),
            ),
        )
        for stray in STRAYS:
            free = free * ease(0.0, 0.02, np.hypot(x - stray[0], y - stray[1]) - 0.016)
        free = free * ease(0.0, 0.03, np.hypot(x - PURSE[0], y - PURSE[1]) - 0.060)
        height = free * (0.0011 * (noise(uv, 0.055, 151) + 0.4) + 0.0005 * noise(uv, 0.021, 152))
        # The hem lies double, so its inner edge shows as a low step.
        inside = np.minimum(uv[..., 0], self.length - uv[..., 1])
        height = height + 0.0006 * (1 - ease(self.UNDER - 0.001, self.UNDER + 0.0015, inside)) * free
        raster, fine = self.dip
        i = np.clip(np.rint(uv[..., 0] / fine).astype(int), 0, raster.shape[1] - 1)
        j = np.clip(np.rint(uv[..., 1] / fine).astype(int), 0, raster.shape[0] - 1)
        return height - 0.00095 * raster[j, i]

    def frame(self, uv):
        """Position, unit tangents and normal at scattered (n, 2) points."""

        def pick(shift):
            rows = cubic(self.grid.shape[0], np.clip(uv[:, 1] + shift[1], 0, self.length) / self.step)
            columns = cubic(self.grid.shape[1], np.clip(uv[:, 0] + shift[0], 0, self.width) / self.step)
            return np.einsum("ibk,ib->ik", np.einsum("ia,abk->ibk", rows, self.grid), columns)

        e = 0.0005
        du, dv = unit(pick((e, 0)) - pick((-e, 0))), unit(pick((0, e)) - pick((0, -e)))
        normal = unit(np.cross(dv, du))
        points = pick((0, 0))
        return points + normal * self.relief(uv, points)[:, None], du, dv, normal

    def at(self, u, v):
        """Points on the tensor grid v x u, wrapped around the hems. Arguments may run past the edges."""
        inner_u, inner_v = np.clip(u, 0, self.width), np.clip(v, 0, self.length)
        points = self.flat(inner_u, inner_v)
        e = 1e-4
        du = self.flat(np.clip(inner_u + e, 0, self.width), inner_v) - self.flat(
            np.clip(inner_u - e, 0, self.width), inner_v
        )
        dv = self.flat(inner_u, np.clip(inner_v + e, 0, self.length)) - self.flat(
            inner_u, np.clip(inner_v - e, 0, self.length)
        )
        du, dv = unit(du), unit(dv)
        normal = unit(np.cross(dv, du))
        points = points + normal * self.relief(np.stack(np.meshgrid(u, v), -1), points)[..., None]
        for past, outward in (
            (np.broadcast_to((inner_u - u)[None, :], points.shape[:2]), -du),
            (np.broadcast_to((inner_v - v)[:, None], points.shape[:2]), -dv),
            (np.broadcast_to((v - inner_v)[:, None], points.shape[:2]), dv),
        ):
            past = np.maximum(past, 0)
            bend = np.clip(past / self.TURN, 0, np.pi)
            under = np.maximum(past - np.pi * self.TURN, 0)
            out = self.TURN * np.sin(bend) - under
            down = self.TURN * (1 - np.cos(bend))
            points = points + outward * out[..., None] - normal * down[..., None]
        return points


def lie_of_nap(place, uv):
    """Lean of the pile as a (..., 2) vector: x along +u, y against v, length in radians from the normal."""
    lean = np.stack([0.15 * fbm(uv, 0.055, 11), -0.15 + 0.15 * fbm(uv, 0.065, 12)], -1)
    lean += 0.05 * np.stack([fbm(uv, 0.018, 13), fbm(uv, 0.018, 15)], -1)
    # Faint streaks of the brush, most of them along the warp.
    lean[..., 1] += 0.05 * fbm(uv * (1, 0.10), 0.0045, 17)
    askew = uv @ np.array(((0.94, -0.041), (0.34, 0.113)))
    lean[..., 0] += 0.04 * fbm(askew, 0.0040, 18)
    # Where the cloth hangs, the nap hangs too.
    lean[..., 1] -= 0.30 * ease(0.795, 0.76, place[..., 2])
    # Sleeves have parted it along the edge of the bench: above the line it is rubbed back, away from the viewer.
    lean[..., 1] += (
        0.80
        * ease(-0.358, -0.374, place[..., 1] + 0.004 * noise(uv, 0.03, 19))
        * ease(0.778, 0.786, place[..., 2] + 0.003 * noise(uv, 0.02, 20))
    )
    # Strokes of a hand, a few centimetres wide, push the nap their own way: these carry the changes of tone.
    ragged = 0.25 * noise(uv, 0.006, 41)
    random = np.random.default_rng(31)
    for _ in range(34):
        centre = random.uniform((0.0, 0.0), (0.70, 0.80))
        angle, half, reach = random.uniform(0, np.pi), random.uniform(0.009, 0.022), random.uniform(0.04, 0.12)
        swing = random.uniform(-6, 6)
        d = uv - centre
        a = d[..., 0] * np.cos(angle) + d[..., 1] * np.sin(angle)
        b = -d[..., 0] * np.sin(angle) + d[..., 1] * np.cos(angle) + swing * a * a
        weight = np.exp(-(((a / reach) ** 2) ** 2)) * (1 - ease(0.55 * half, 1.35 * half, np.abs(b) + half * ragged))
        push = random.choice((-1, 1)) * random.uniform(0.16, 0.38)
        weight = (weight * random.uniform(0.6, 1.0))[..., None]
        lean = lean * (1 - weight) + weight * push * np.array((np.cos(angle), np.sin(angle)))
    top = place[..., 2] > 0.795
    # The chalice was turned as it was set down, and the purse has slid a little.
    for centre, radius, wide, strength in ((CHALICE, 0.077, 0.006, 0.55), (PURSE, 0.058, 0.009, 0.5)):
        d = place[..., :2] - centre
        r = np.hypot(d[..., 0], d[..., 1]) + 0.004 * noise(uv, 0.02, 55)
        weight = (np.exp(-(((r - radius) / wide) ** 2)) * top * 0.9)[..., None]
        lean = lean * (1 - weight) + weight * strength * unit(d + 0.5 * np.stack([-d[..., 1], d[..., 0]], -1))
    # Coins lay here earlier: the nap only points another way, and the edge has half recovered.
    for cx, cy, radius in ((0.169, -0.279, 0.0105), (0.268, -0.292, 0.0120)):
        d = place[..., :2] - (cx, cy)
        r = np.hypot(d[..., 0], d[..., 1]) + 0.0016 * noise(uv, 0.007, 53)
        weight = (0.6 * (1 - ease(radius - 0.005, radius + 0.002, r)) * top)[..., None]
        turn = noise(uv, 0.012, 51) * 0.7 + cx * 40
        lean = lean * (1 - weight) + weight * 0.30 * np.stack([np.cos(turn), np.sin(turn)], -1)
    lean += 0.02 * np.stack([noise(uv, 0.004, 61), noise(uv, 0.004, 62)], -1)
    size = np.linalg.norm(lean, axis=-1, keepdims=True)
    return lean * np.minimum(1, 1.15 / np.maximum(size, 1e-9))


# ---------------------------------------------------------------- materials


class Nodes:
    """Terse node building for one material."""

    def __init__(self, material):
        self.tree = material.node_tree

    def new(self, kind, *links, **settings):
        """`links` feed the inputs in order (None skips one); numbers and tuples set defaults."""
        node = self.tree.nodes.new(kind)
        for key, value in settings.items():
            setattr(node, key, value)
        for socket, value in zip(node.inputs, links, strict=False):
            self.feed(socket, value)
        return node

    def feed(self, socket, value):
        if value is None:
            return
        if isinstance(value, bpy.types.Node):
            value = value.outputs[0]
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, operation, *values):
        return self.new("ShaderNodeMath", *values, operation=operation).outputs[0]

    def noise(self, vector, scale, detail=3.0, roughness=0.55):
        node = self.new("ShaderNodeTexNoise")
        self.feed(node.inputs["Vector"], vector)
        for key, value in (("Scale", scale), ("Detail", detail), ("Roughness", roughness)):
            node.inputs[key].default_value = value
        return node.outputs[0]

    def span(self, value, low, high, to_low=0.0, to_high=1.0):
        node = self.new("ShaderNodeMapRange", value, low, high, to_low, to_high)
        return node.outputs[0]

    def mix(self, factor, a, b):
        node = self.new("ShaderNodeMix", data_type="RGBA")
        for name, value in (("Factor", factor), ("A", a), ("B", b)):
            socket = next(s for s in node.inputs if s.name == name and s.enabled)
            self.feed(socket, value)
        return next(s for s in node.outputs if s.enabled)


def silk_pile():
    material = bpy.data.materials.new("Silk pile")
    material.use_nodes = True
    n = Nodes(material)
    n.tree.nodes.clear()
    place = n.new("ShaderNodeNewGeometry").outputs["Position"]
    fade = n.new("ShaderNodeAttribute", attribute_name="fade", attribute_type="INSTANCER").outputs["Fac"]
    uneven = n.span(n.noise(place, 26, 4), 0.3, 0.7)
    colour = n.mix(uneven, (0.050, 0.0045, 0.0076, 1), (0.085, 0.0075, 0.0128, 1))
    colour = n.mix(fade, colour, (0.17, 0.038, 0.050, 1))
    # Tone that changes every few tufts.
    tone = n.new("ShaderNodeVectorMath", colour, operation="SCALE")
    n.feed(tone.inputs["Scale"], n.span(n.noise(place, 480, 2), 0.32, 0.68, 0.88, 1.12))
    # Rubbed and dusty filaments among the fresh ones turn the sheen from scarlet to a dull rose.
    info = n.new("ShaderNodeHairInfo").outputs["Random"]
    colour = n.mix(n.span(info, 0.80, 1.0, 0.0, 0.8), tone, (0.13, 0.036, 0.046, 1))
    hair = n.new("ShaderNodeBsdfHairPrincipled", model="CHIANG", parametrization="COLOR")
    n.feed(hair.inputs["Color"], colour)
    for name, value in (
        ("Roughness", 0.36),
        ("Radial Roughness", 0.50),
        ("Coat", 0.0),
        ("IOR", 1.55),
        ("Random Roughness", 0.3),
    ):
        hair.inputs[name].default_value = value
    output = n.new("ShaderNodeOutputMaterial")
    n.feed(output.inputs["Surface"], hair)
    return material


def strand_silk(name, light, dark):
    """Thread and fibre: each strand its own tone between `dark` and `light`."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    n = Nodes(material)
    n.tree.nodes.clear()
    hair = n.new("ShaderNodeBsdfHairPrincipled", model="CHIANG", parametrization="COLOR")
    n.feed(hair.inputs["Color"], n.mix(n.new("ShaderNodeHairInfo").outputs["Random"], dark, light))
    hair.inputs["Roughness"].default_value = 0.4
    n.feed(n.new("ShaderNodeOutputMaterial").inputs["Surface"], hair)
    return material


def selvedge_silk():
    """Green taffeta with two undyed stripes. The UV map counts centimetres from the pile."""
    material, shader = principled("Selvedge silk", Roughness=0.45, Sheen_Weight=0.2)
    n = Nodes(material)
    uv = n.new("ShaderNodeTexCoord").outputs["UV"]
    split = n.new("ShaderNodeSeparateXYZ", uv)
    green = n.mix(n.span(n.noise(uv, 6, 3), 0.3, 0.7), (0.030, 0.048, 0.022, 1), (0.055, 0.080, 0.034, 1))
    pale = n.mix(n.span(n.noise(uv, 9, 3), 0.3, 0.7), (0.30, 0.24, 0.15, 1), (0.42, 0.35, 0.23, 1))
    stripes = 0.0
    for low, high in ((0.30, 0.40), (0.62, 0.78)):
        band = n.math(
            "MULTIPLY", n.math("GREATER_THAN", split.outputs[0], low), n.math("LESS_THAN", split.outputs[0], high)
        )
        stripes = n.math("ADD", band, stripes)
    n.feed(shader.inputs["Base Color"], n.mix(stripes, green, pale))
    picks = n.math("SINE", n.math("MULTIPLY", split.outputs[1], 2 * np.pi / 0.032))
    ends = n.math("SINE", n.math("MULTIPLY", split.outputs[0], 2 * np.pi / 0.021))
    bump = n.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.00004
    n.feed(bump.inputs["Height"], n.math("MULTIPLY", picks, ends))
    n.feed(shader.inputs["Normal"], bump)
    return material


def silk_ground():
    material, _ = principled("Velvet ground", Base_Color=(0.100, 0.006, 0.012, 1), Roughness=0.7)
    return material


# ---------------------------------------------------------------- geometry


def quad_mesh(name, points, quads, material):
    """A smooth mesh. Coordinates are rounded to a micrometre, so every machine stores the same ones."""
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", np.round(points, 6).astype(np.float32).ravel())
    mesh.loops.add(quads.size)
    mesh.loops.foreach_set("vertex_index", quads.ravel().astype(np.int32))
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    mesh.materials.append(material)
    return mesh


def surface(collection, name, points, material, uv=None):
    """A quad mesh from a (rows, columns, 3) array."""
    rows, columns = points.shape[:2]
    index = np.arange(rows * columns).reshape(rows, columns)
    quads = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], -1).reshape(-1, 4)
    mesh = quad_mesh(name, points.reshape(-1, 3), quads, material)
    if uv is not None:
        layer = mesh.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", uv.reshape(-1, 2)[quads.ravel()].astype(np.float32).ravel())
    return add(collection, name, mesh)


def hairs(name, points, radius, material):
    """Curves with equal point counts: `points` is (curves, points, 3), `radius` broadcasts to (curves, points)."""
    count, size = points.shape[:2]
    data = bpy.data.hair_curves.new(name)
    data.add_curves([size] * count)
    data.position_data.foreach_set("vector", points.astype(np.float32).ravel())
    layer = data.attributes.get("radius") or data.attributes.new("radius", "FLOAT", "POINT")
    layer.data.foreach_set("value", np.broadcast_to(radius, (count, size)).astype(np.float32).ravel())
    data.materials.append(material)
    return data


def shares(across, along):
    """Which tufts of a lattice cell go to the patches on its far sides: two (along, across) arrays of booleans.

    A tuft at x goes to the far patch with probability x, so the lie of the nap blends from patch to patch. All
    patches use the same draw: every tuft of a cell belongs to exactly one of the four patches on its corners.
    """
    random = np.random.default_rng(73)
    columns = np.stack([random.permutation(along) for _ in range(across)], -1)
    rows = np.stack([random.permutation(across) for _ in range(along)])
    far_x = (np.arange(across) + 0.5) / across > (columns + 0.5) / along
    far_y = ((np.arange(along) + 0.5) / along)[:, None] > (rows + 0.5) / across
    return far_x, far_y


def pile_patch(seed, size, across, along, cells=15, filaments=14):
    """Cut pile around a lattice point: x and y along the threads, in lattice steps, z in pile heights.

    `size` is the lattice step in metres; a cell holds `across` x `along` tufts. The patch reaches into the four
    cells around its point and keeps its share of each cell named by the bits of `cells` (1: -x-y, 2: +x-y, 4: -x+y,
    8: +x+y).
    """
    random = np.random.default_rng(seed)
    pitch = np.array((1 / across, 1 / along))
    far_x, far_y = shares(across, along)
    keep = np.block(
        [
            [far_x & far_y & bool(cells & 1), ~far_x & far_y & bool(cells & 2)],
            [far_x & ~far_y & bool(cells & 4), ~far_x & ~far_y & bool(cells & 8)],
        ]
    )
    a, b = np.meshgrid((np.arange(2 * across) + 0.5) * pitch[0] - 1, (np.arange(2 * along) + 0.5) * pitch[1] - 1)
    tufts = np.stack([a[keep], b[keep]], -1)
    tufts += random.normal(0, 0.14, tufts.shape) * pitch
    height = random.normal(1.0, 0.010, len(tufts))
    # Neighbouring tufts lean together, only just, over one to three millimetres.
    spot = tufts * size + random.uniform(0, 1, 2)
    clump = np.stack([noise(spot, 0.0013, seed), noise(spot, 0.0013, seed + 500)], -1) * 0.05 * PILE / size
    lean = clump + random.normal(0, 0.16, tufts.shape) * pitch
    angle = random.uniform(0, 2 * np.pi, (len(tufts), filaments))
    out = np.sqrt(random.uniform(0, 1, (len(tufts), filaments)))
    ring = np.stack([np.cos(angle), np.sin(angle)], -1) * out[..., None] * pitch
    root = tufts[:, None] + ring * 0.24
    tip = tufts[:, None] + ring * 0.66 + lean[:, None] + random.normal(0, 0.1, ring.shape) * pitch
    top = height[:, None] * (1.01 - 0.03 * out**2) * (1 + random.normal(0, 0.012, out.shape))
    t = np.array([-0.06, 0.38, 0.75, 1.0])
    flat = root[:, :, None] + (tip - root)[:, :, None] * (np.maximum(t, 0) ** 1.6)[None, None, :, None]
    flat += random.normal(0, 0.06, (*out.shape, 1, 2)) * pitch * (t * (1 - t) * 4)[None, None, :, None]
    points = np.concatenate([flat, (top[..., None] * t)[..., None]], -1)
    return points.reshape(-1, len(t), 3)


def scatter(collection, name, sources, matrices, choice, **values):
    """Instance `sources` with full 4x4 matrices, so an instance may shear. `values` become instance attributes."""
    store = bpy.data.collections.new(f"{name} sources")
    for number, data in enumerate(sources):
        store.objects.link(bpy.data.objects.new(f"{name} {number:02d}", data))
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(matrices))
    mesh.vertices.foreach_set("co", matrices[:, :3, 3].astype(np.float32).ravel())
    layer = mesh.attributes.new("place", "FLOAT4X4", "POINT")
    layer.data.foreach_set("value", matrices.transpose(0, 2, 1).astype(np.float32).ravel())
    layer = mesh.attributes.new("choice", "INT", "POINT")
    layer.data.foreach_set("value", choice.astype(np.int32))
    for key, value in values.items():
        layer = mesh.attributes.new(key, "FLOAT", "POINT")
        layer.data.foreach_set("value", value.astype(np.float32))
    group = bpy.data.node_groups.new(name, "GeometryNodeTree")
    group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, link = group.nodes, group.links.new
    source = nodes.new("GeometryNodeCollectionInfo")
    source.inputs["Collection"].default_value = store
    source.inputs["Separate Children"].default_value = source.inputs["Reset Children"].default_value = True
    pick = nodes.new("GeometryNodeInputNamedAttribute")
    pick.data_type = "INT"
    pick.inputs["Name"].default_value = "choice"
    place = nodes.new("GeometryNodeInputNamedAttribute")
    place.data_type = "FLOAT4X4"
    place.inputs["Name"].default_value = "place"
    stamp = nodes.new("GeometryNodeInstanceOnPoints")
    link(nodes.new("NodeGroupInput").outputs[0], stamp.inputs["Points"])
    link(source.outputs[0], stamp.inputs["Instance"])
    stamp.inputs["Pick Instance"].default_value = True
    link(next(s for s in pick.outputs if s.enabled and s.name == "Attribute"), stamp.inputs["Instance Index"])
    move = nodes.new("GeometryNodeSetInstanceTransform")
    link(stamp.outputs[0], move.inputs["Instances"])
    link(next(s for s in place.outputs if s.enabled and s.name == "Attribute"), move.inputs["Transform"])
    link(move.outputs[0], nodes.new("NodeGroupOutput").inputs[0])
    item = add(collection, name, mesh)
    item.modifiers.new("Scatter", "NODES").node_group = group
    return item


def velvet(collection):
    sheet = Sheet()
    wrap = np.pi * Sheet.TURN + Sheet.UNDER
    # The ground weave. Fine rings around the hems, 2 mm elsewhere.
    ring = np.linspace(0, np.pi * Sheet.TURN, 9)
    u = np.concatenate([[-wrap], -ring[::-1], np.arange(0.002, sheet.width, 0.002)])
    v = np.concatenate(
        [[-wrap], -ring[::-1], np.arange(0.002, sheet.length, 0.002), sheet.length + ring, [sheet.length + wrap]]
    )
    uu, vv = np.meshgrid(u, v)
    surface(collection, "Velvet ground", sheet.at(u, v), silk_ground(), np.stack([uu, vv], -1))

    # Pile patches on the points of a 3 mm lattice that also rounds the hems.
    start = PATCH * np.ceil(np.pi * Sheet.TURN / PATCH)
    u = np.arange(-start, sheet.width - SELVEDGE, PATCH)
    v = np.arange(-start, sheet.length + start, PATCH)
    silk = silk_pile()
    coarse = pile_field(sheet, u, v)
    # Cells across which the nap or the cloth itself turns are filled from a lattice three times as fine.
    lie = np.concatenate([coarse["lean"], coarse["normal"]], -1)
    along_u = np.linalg.norm(np.diff(lie, axis=1), axis=-1)
    along_v = np.linalg.norm(np.diff(lie, axis=0), axis=-1)
    steep = np.maximum(np.maximum(along_u[:-1], along_u[1:]), np.maximum(along_v[:, :-1], along_v[:, 1:])) > TURNED
    steep[:, u[:-1] < Sheet.UNDER + 0.002] = True  # the dimples of the hem stitches
    fine_cells = around(np.repeat(np.repeat(steep, 3, 0), 3, 1))
    fine_u = u[0] + np.arange(fine_cells.shape[1]) * PATCH / 3
    fine_v = v[0] + np.arange(fine_cells.shape[0]) * PATCH / 3
    # In strips, because the full lattice of small patches would need half a gigabyte.
    strips = []
    for row in range(0, len(fine_v), 72):
        field, cells = pile_field(sheet, fine_u, fine_v[row : row + 72]), fine_cells[row : row + 72]
        strips.append((field["matrix"][cells > 0], field["fade"][cells > 0], cells[cells > 0]))
    cells = around(~steep)
    coarse = coarse["matrix"][cells > 0], coarse["fade"][cells > 0], cells[cells > 0]
    fine = tuple(np.concatenate(pieces) for pieces in zip(*strips, strict=True))
    whole, part = 20, 2  # variants of a patch with all four cells, and of each patch with fewer
    kinds = [15] * whole + [kind for kind in range(1, 15) for _ in range(part)]
    for name, (matrix, fade, cells), size, tufts in (
        ("Velvet pile", coarse, PATCH, (12, 11)),
        ("Velvet pile turns", fine, PATCH / 3, (4, 4)),
    ):
        variants = [
            hairs(f"{name} {k:02d}", pile_patch(100 + k, size, *tufts, kind), SILK / size, silk)
            for k, kind in enumerate(kinds)
        ]
        random = np.random.default_rng(72)
        choice = np.where(
            cells == 15,
            random.integers(0, whole, len(cells)),
            whole + (cells - 1) * part + random.integers(0, part, len(cells)),
        )
        scatter(collection, name, variants, matrix, choice, fade=fade)
    return sheet


def around(cells):
    """For every lattice point, which of the four cells around it are set, as the bits `pile_patch` takes."""
    c = np.pad(cells, 1).astype(int)
    return c[:-1, :-1] + 2 * c[:-1, 1:] + 4 * c[1:, :-1] + 8 * c[1:, 1:]


def edges(collection, sheet):
    """The pile-free selvedge on the right with its frayed threads, and the silk that sews the hems."""
    u = sheet.width - SELVEDGE - 0.0012 + np.linspace(0, SELVEDGE + 0.0012, 42)
    v = np.arange(0, sheet.length, 0.0006)
    uv = np.stack(np.meshgrid(u, v), -1)
    points = sheet.at(u, v)
    normal = unit(np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1)))
    out = (uv[..., 0] - u[0]) / (u[-1] - u[0])
    lift = (
        0.0003
        + out**2 * 0.0010 * (0.6 + noise(uv * (0, 1), 0.017, 301))
        + 0.00005 * np.sin(uv[..., 1] * 2 * np.pi / 0.0012)
    )
    points = points + normal * lift[..., None]
    surface(collection, "Selvedge", points, selvedge_silk(), (uv - (u[0], 0)) * 100)
    random = np.random.default_rng(311)
    rim, away, along = points[:, -1], unit(points[:, -1] - points[:, -2]), unit(np.gradient(points[:, -1], axis=0))
    # Weft turns: a small loop at the end of every pick.
    a = np.linspace(0, np.pi, 7)
    size = random.uniform(0.00025, 0.00055, (len(rim), 1))
    loops = (
        rim[:, None]
        + away[:, None] * (np.sin(a) * size)[..., None]
        - along[:, None] * (np.cos(a) * 0.00032)[None, :, None]
    )
    weft = strand_silk("Selvedge weft", (0.30, 0.25, 0.16, 1), (0.055, 0.080, 0.035, 1))
    add(collection, "Selvedge loops", hairs("Selvedge loops", loops, 0.00011, weft))
    loose = []
    for k in random.integers(5, len(rim) - 5, 46):
        steps = 18
        way = (
            away[k] * random.uniform(0.2, 1) + along[k] * random.normal(0, 0.8) + normal[k, -1] * random.uniform(0, 0.4)
        )
        walk = unit(
            way + np.cumsum(random.normal(0, 0.22, (steps, 3)), 0) - np.linspace(0, 1.3, steps)[:, None] * (0, 0, 1)
        )
        path = rim[k] + np.concatenate([[np.zeros(3)], np.cumsum(walk, 0)[:-1]]) * random.uniform(0.0002, 0.0007)
        path[:, 2] = np.where(path[:, 1] > -0.375, np.maximum(path[:, 2], 0.8003), path[:, 2])
        loose.append(path)
    add(collection, "Selvedge frays", hairs("Selvedge frays", np.stack(loose), 0.00007, weft))
    places, warpwise = sheet.stitches()
    at, du, dv, normal = sheet.frame(places)
    way = np.where(warpwise[:, None], dv, du)
    t = np.linspace(-1, 1, 7)
    arch = 0.00045 * (1 - (t * t) ** 2) - 0.00012
    paths = at[:, None] + way[:, None] * (t * 0.0010)[None, :, None] + normal[:, None] * arch[None, :, None]
    add(
        collection,
        "Hem stitches",
        hairs("Hem stitches", paths, 0.00015, strand_silk("Hem silk", (0.34, 0.13, 0.09, 1), (0.26, 0.10, 0.07, 1))),
    )


def lint(collection, sheet):
    """Stray fibres and dust caught on top of the pile."""
    random = np.random.default_rng(321)
    count, size = 900, 9
    uv = random.uniform((0.004, 0.02), (sheet.width - 0.012, sheet.length - 0.05), (count, 2))
    at, du, dv, normal = sheet.frame(uv)
    long = random.lognormal(np.log(0.0024), 0.60, count)
    angle = random.uniform(0, 2 * np.pi, count)[:, None] + np.cumsum(random.normal(0, 0.33, (count, size)), 1)
    step = (long / size)[:, None, None]
    walk = du[:, None] * np.cos(angle)[..., None] + dv[:, None] * np.sin(angle)[..., None]
    lift = np.cumsum(random.normal(0, 0.14, (count, size)), 1)[..., None] * normal[:, None]
    paths = (
        at[:, None]
        + normal[:, None] * PILE * random.uniform(0.92, 1.03, (count, 1, 1))
        + np.cumsum(walk + lift, 1) * step
    )
    pale = strand_silk("Lint", (0.52, 0.49, 0.44, 1), (0.30, 0.28, 0.27, 1))
    add(collection, "Lint", hairs("Lint", paths, random.uniform(0.000012, 0.000026, (count, 1)), pale))
    count = 4200
    uv = random.uniform((0.002, 0.01), (sheet.width - 0.010, sheet.length - 0.05), (count, 2))
    at, du, dv, normal = sheet.frame(uv)
    size = np.minimum(random.lognormal(np.log(0.00004), 0.50, count), 0.00016)
    turn = random.normal(0, 1, (count, 4, 3))
    points = (
        at[:, None]
        + normal[:, None] * PILE * random.uniform(0.85, 0.99, (count, 1, 1))
        + unit(turn) * size[:, None, None]
    )
    faces = (np.arange(count)[:, None, None] * 4 + np.array(((0, 1, 2, 3), (3, 2, 1, 0)))[None, :1]).reshape(-1, 4)
    dust, _ = principled("Dust", Base_Color=(0.33, 0.29, 0.24, 1), Roughness=0.9)
    solid(collection, "Dust", [(points.reshape(-1, 3), faces)], dust)


def pile_field(sheet, u, v):
    """Instance matrices, lean and fading of the pile patches on the points of the even lattice u x v."""
    ends = [np.concatenate([[2 * w[0] - w[1]], w, [2 * w[-1] - w[-2]]]) for w in (u, v)]
    points = sheet.at(*ends)
    place = points[1:-1, 1:-1]
    left, right, back, front = points[1:-1, :-2], points[1:-1, 2:], points[:-2, 1:-1], points[2:, 1:-1]
    du, dv = (right - left) / 2, (front - back) / 2
    # A flat patch touches a bend in the middle; this puts its mean on the cloth.
    place = place + (left + right + back + front - 4 * place) / 12
    uv = np.stack(np.meshgrid(u, v), -1)
    normal = unit(np.cross(dv, du))
    lean = lie_of_nap(place, uv)
    angle = np.linalg.norm(lean, axis=-1, keepdims=True)
    flat = unit(du) * lean[..., :1] - unit(dv) * lean[..., 1:]
    random = np.random.default_rng((71, round(v[0] / PATCH) + 100))
    height = PILE * (1 + 0.03 * noise(uv, 0.008, 81) + random.normal(0, 0.012, angle.shape[:2]))
    up = normal * np.cos(angle) + flat * np.sin(angle) / np.maximum(angle, 1e-9)
    matrix = np.zeros((*angle.shape[:2], 4, 4))
    for column, axis in enumerate((du, dv, up * height[..., None], place)):
        matrix[..., :3, column] = axis
    matrix[..., 3, 3] = 1
    # Light has bleached the crest of the fold over the bench edge.
    crest = np.exp(-(((place[..., 1] + 0.380) / 0.010) ** 2)) * ease(0.772, 0.790, place[..., 2])
    hang = 0.42 * ease(0.790, 0.765, place[..., 2])
    fade = np.clip(np.maximum(crest, hang) * (0.65 + 0.35 * noise(uv, 0.03, 91)) + 0.10 * fbm(uv, 0.08, 93), 0, 1)
    return {"matrix": matrix.astype(np.float32), "lean": lean, "normal": normal, "fade": fade.astype(np.float32)}


def tube(paths, radius, sides=6):
    """Vertices and quads of round tubes: `paths` is (tubes, points, 3), `radius` broadcasts to (tubes, points)."""
    count, size = paths.shape[:2]
    along = unit(np.gradient(paths, axis=1))
    guide = np.array((0.31, 0.17, 0.93))
    side = unit(np.cross(along, guide))
    up = np.cross(side, along)
    angle = 2 * np.pi * np.arange(sides) / sides
    ring = side[:, :, None] * np.cos(angle)[:, None] + up[:, :, None] * np.sin(angle)[:, None]
    points = paths[:, :, None] + ring * np.broadcast_to(radius, (count, size))[..., None, None]
    index = np.arange(count * size * sides).reshape(count, size, sides)
    other = np.roll(index, -1, 2)
    quads = np.stack([index[:, :-1], other[:, :-1], other[:, 1:], index[:, 1:]], -1).reshape(-1, 4)
    return points.reshape(-1, 3), quads


def solid(collection, name, pieces, material, **values):
    """One mesh from (vertices, quads) pieces. `values` become point attributes, one array per piece."""
    starts = np.cumsum([0, *(len(points) for points, _ in pieces[:-1])])
    quads = np.concatenate([faces + start for (_, faces), start in zip(pieces, starts, strict=True)])
    mesh = quad_mesh(name, np.concatenate([points for points, _ in pieces]), quads, material)
    for key, value in values.items():
        layer = mesh.attributes.new(key, "FLOAT", "POINT")
        layer.data.foreach_set("value", np.concatenate(value).astype(np.float32))
    return add(collection, name, mesh)


def resample(path, count):
    """`count` evenly spaced points along a smooth curve through `path`."""
    fine = cubic(len(path), np.linspace(0, len(path) - 1, 40 * len(path))) @ path
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))])
    at = np.linspace(0, length[-1], count)
    return np.stack([np.interp(at, length, fine[:, k]) for k in range(3)], -1), length[-1]


def braid(path, radius, pitch=0.0062):
    """Four strands plaited round: two wind left, two wind right, passing over and under each other."""
    _, length = resample(path, 2)
    count = max(12, round(length / 0.00035))
    line, _ = resample(path, count)
    along = unit(np.gradient(line, axis=0))
    side = unit(np.cross(along, (0.31, 0.17, 0.93)))
    up = np.cross(side, along)
    turn = 2 * np.pi * np.linspace(0, length, count) / pitch
    strands = []
    for hand in (-1, 1):
        for start in (0, np.pi):
            angle = hand * turn + start + (0 if hand > 0 else np.pi / 2)
            out = radius * (0.56 + 0.13 * hand * np.cos(2 * turn + (np.pi / 2 if hand > 0 else -np.pi / 2)))
            strands.append(line + side * (np.cos(angle) * out)[:, None] + up * (np.sin(angle) * out)[:, None])
    return np.stack(strands), radius * 0.46


class Shell:
    """The settled purse, a tube over (around, along) grid indices whose lowest row is sewn shut."""

    THICK = 0.0012
    EVERY = 4  # grid columns between cord holes

    def __init__(self):
        stored = np.load(DATA / "purse.npz")
        self.origin, self.unit = stored["origin"], float(stored["unit"])
        self.grid = self.origin + stored["shell"] * self.unit
        self.cords = self.origin + stored["cords"] * self.unit
        self.threads = self.origin + stored["threads"] * self.unit
        self.hole, self.cord_row = int(stored["hole"]), int(stored["cord_row"])
        self.rows, self.around = self.grid.shape[:2]
        # Continue the leather through the fold at the bottom and round the tube.
        mirror = -np.arange(self.around) % self.around
        below = self.grid[2:0:-1][:, mirror]
        padded = np.concatenate([below, self.grid])
        self.padded = np.concatenate([padded[:, -3:], padded, padded[:, :3]], 1)

    def at(self, c, r):
        """Points and outward normals on the tensor grid r x c, both in grid steps."""
        rows, columns = cubic(self.padded.shape[0], r + 2), cubic(self.padded.shape[1], np.mod(c, self.around) + 3)
        points = np.stack([rows @ self.padded[..., k] @ columns.T for k in range(3)], -1)
        e = 0.05
        ahead = cubic(self.padded.shape[1], np.mod(c, self.around) + 3 + e)
        above = cubic(self.padded.shape[0], r + 2 + e * np.where(r > self.rows - 2, -1, 1))
        dc = np.stack([rows @ self.padded[..., k] @ ahead.T for k in range(3)], -1) - points
        dr = np.stack([above @ self.padded[..., k] @ columns.T for k in range(3)], -1) - points
        dr = dr * np.where(r > self.rows - 2, -1, 1)[:, None, None]
        return points, unit(np.cross(dc, dr))


def blur(field, times):
    """Repeated 1-2-1 smoothing; the second axis wraps."""
    for _ in range(times):
        field = (np.roll(field, 1, 1) + 2 * field + np.roll(field, -1, 1)) / 4
        padded = np.concatenate([field[:1], field, field[-1:]])
        field = (padded[:-2] + 2 * field + padded[2:]) / 4
    return field


def purse(collection):
    shell = Shell()
    step = 0.0025
    half = shell.around // 2
    # Columns: 0.6 mm apart, closer over the two sewn sides, where the edges stand up as a flange.
    seam = np.array((0, 0.10, 0.22, 0.34, 0.42, 0.47, 0.50, 0.54, 0.60, 0.72, 0.9)) * 1.05
    plain = np.linspace(seam[-1], half - seam[-1], 4 * half - 6)[1:-1]
    c = np.concatenate([seam, plain, half - seam[::-1], half + seam[1:], half + plain, 2 * half - seam[:0:-1]])
    top = shell.rows - 1
    r = np.concatenate([np.linspace(0, top - 0.6, 230), top - 0.6 + 0.6 * np.sin(np.linspace(0, np.pi / 2, 8))[1:]])
    points, normal = shell.at(c, r)
    cc, rr = np.meshgrid(c, r)
    metric = np.stack([cc * step, rr * step], -1)
    # Side seams: distance from the seam in metres.
    away = np.minimum(np.minimum(cc, 2 * half - cc), np.abs(cc - half)) * step
    raised = (away < 0.00131) * 1.0
    flange = (
        raised
        * (0.0030 + 0.0003 * noise(metric, 0.006, 201))
        * (1 - 0.13 * np.exp(-((away / 0.00022) ** 2)) - 0.10 * ease(0.0009, 0.0013, away))
    )
    # Fine creases: pleats that run up into the gathered neck, and slack wrinkles across the belly.
    neck = np.exp(-(((rr - shell.cord_row) * step / 0.013) ** 2))
    pleats = noise(np.stack([metric[..., 0], metric[..., 1] * 0.18], -1), 0.0030, 211) * neck * 0.00055
    slack = -np.abs(noise(metric + 0.004 * noise(metric, 0.012, 221)[..., None], 0.011, 222)) ** 0.5
    slack = (slack + 0.65) * 0.00045 * (1 - neck) * ease(0.0, 0.3, noise(metric, 0.03, 223) + 0.3)
    grain = 0.00010 * fbm(metric, 0.0035, 231)
    # The mouth is turned in and sewn 6 mm below the edge.
    below = (top - rr) * step
    hem = 0.0004 * (1 - ease(0.0066, 0.0076, below)) - 0.00028 * np.exp(-(((below - 0.0060) / 0.0009) ** 2))
    dimple = np.zeros_like(cc)
    holes = np.arange(0, shell.around, shell.EVERY)
    for hole in holes:
        dx = (np.mod(cc - hole + half, 2 * half) - half) * step
        dimple += np.exp(-((dx / 0.0019) ** 2) - (((rr - shell.cord_row) * step / 0.0026) ** 2))
    outer = points + normal * (flange + pleats + slack + grain + hem - 0.0009 * dimple)[..., None]
    across = np.linspace(0, np.pi, 7)[1:-1]
    upward = unit(np.gradient(points, axis=0))[-1]
    thick = 0.0021
    rim = (
        outer[-1]
        - normal[-1] * (thick / 2 * (1 - np.cos(across)))[:, None, None]
        + upward * (thick / 2 * np.sin(across))[:, None, None]
    )
    keep = np.flatnonzero(r > 20)[::-1]
    gauge = Shell.THICK + (thick - Shell.THICK) * (1 - ease(0.0066, 0.0076, below))
    inner = (
        points + normal * (pleats + slack - gauge)[..., None] - normal * (0.0016 * raised * (below > 0.004))[..., None]
    )[keep]
    sheet = np.concatenate([outer, rim, inner])
    rows, columns = sheet.shape[:2]
    index = np.arange(rows * columns).reshape(rows, columns)
    other = np.roll(index, -1, 1)
    quads = np.stack([index[:-1], other[:-1], other[1:], index[1:]], -1).reshape(-1, 4)
    # Wear follows the form: ridges are rubbed pale and shiny, hollows keep the dirt.
    height = np.einsum("ijk,ijk->ij", outer - blur(outer, 14), normal)
    ridge = np.clip(height / 0.00030, -1, 1)
    broad = np.clip(np.einsum("ijk,ijk->ij", outer - blur(outer, 90), normal) / 0.0014, -1, 1)
    bend = 0.55 * ridge + 0.45 * broad
    edge = np.concatenate(
        [(raised * ease(0.0022, 0.0028, flange)), np.ones((len(rim), columns)), np.zeros((len(inner), columns))]
    )
    form = np.concatenate([bend, np.ones((len(rim), columns)) * 0.3, np.full((len(inner), columns), -0.4)])
    inside = np.concatenate(
        [np.zeros(cc.shape), np.linspace(0, 1, len(rim))[:, None] * np.ones(columns), np.ones(inner.shape[:2])]
    )
    u = np.concatenate([metric, np.broadcast_to(metric[-1], (len(rim), columns, 2)), metric[keep]])
    solid(
        collection,
        "Purse",
        [(sheet.reshape(-1, 3), quads)],
        calf(),
        form=[form.ravel()],
        cut=[edge.ravel()],
        inside=[inside.ravel()],
        around=[u[..., 0].ravel()],
        along=[u[..., 1].ravel()],
        hole=[np.concatenate([dimple, np.zeros((len(rim), columns)), dimple[keep]]).ravel()],
    )
    sewing(collection, shell, step)
    drawstring(collection, shell)


def sewing(collection, shell, step):
    """Waxed linen: running stitches round the mouth and saddle stitches through both side flanges."""
    random = np.random.default_rng(241)
    paths = []
    row = shell.rows - 1 - 0.0060 / step
    for start in np.arange(0.3, shell.around - 0.8, 1.72):
        a = start + random.normal(0, 0.05)
        c = np.linspace(a, a + 1.02 + random.normal(0, 0.06), 9)
        points, normal = shell.at(c, np.array([row + random.normal(0, 0.05)]))
        arch = np.sin(np.linspace(0, np.pi, 9)) ** 0.6 * 0.00055 - 0.00032
        paths.append(points[0] + normal[0] * arch[:, None])
    for column in (0, shell.around // 2):
        for start in np.arange(1.2, shell.rows - 5, 1.5):
            r = np.linspace(start, start + 0.95, 9) + random.normal(0, 0.03)
            points, normal = shell.at(np.array([float(column)]), r)
            beside, _ = shell.at(np.array([column + 0.2]), r)
            out = unit(beside[:, 0] - points[:, 0])
            for hand in (-1, 1):
                arch = np.sin(np.linspace(0, np.pi, 9)) ** 0.6 * 0.00042 + 0.00115
                paths.append(points[:, 0] + normal[:, 0] * 0.0016 + out * hand * arch[:, None])
    thread, _ = principled("Waxed linen", Base_Color=(0.42, 0.33, 0.20, 1), Roughness=0.55)
    solid(collection, "Purse sewing", [tube(np.stack(paths), 0.00030, 7)], thread)


def drawstring(collection, shell):
    """The braided cord: in and out of the holes round the neck, two ends, a tassel on each."""
    holes = np.arange(shell.EVERY // 2, shell.around + shell.EVERY // 2, 0.5)
    c = np.mod(holes + shell.EVERY * (shell.hole + 1), shell.around)
    points, normal = shell.at(c, np.array([float(shell.cord_row)]))
    wave = np.sin(np.pi * holes / shell.EVERY)
    out = 0.0014 * np.tanh(2.2 * wave) - 0.0004
    ring = points[0] + normal[0] * out[:, None]
    ring = ring[: -int(shell.EVERY * 2)]
    radius = 0.00135
    pieces, tone = [], []
    for path in (ring, *shell.cords):
        strands, thin = braid(path, radius)
        for number, strand in enumerate(strands):
            vertices, quads = tube(strand[None], thin, 7)
            pieces.append((vertices, quads))
            tone.append(np.full(len(vertices), float(number > 1)))
    silk = cord_silk()
    solid(collection, "Purse cord", pieces, silk, tone=tone)
    random = np.random.default_rng(251)
    for number, (path, threads) in enumerate(zip(shell.cords, shell.threads, strict=True)):
        aim = unit(path[-1] - path[-4])
        side = unit(np.cross(aim, (0, 0, 1)))
        up = np.cross(side, aim)
        # The head: threads folded over the cord's end, then bound with a dozen turns of silk.
        s = np.linspace(-0.0016, 0.0080, 26)
        body = 0.0026 * np.sqrt(np.clip(1 - ((s - 0.0022) / 0.0040) ** 2, 0, 1)) + 0.0002
        body = np.where(s > 0.0040, 0.0021 + 0.0003 * ease(0.005, 0.008, s), np.maximum(body, 0.0011))
        head, quads = tube((path[-1] + aim * s[:, None])[None], body[None], 20)
        ribs = 1 + 0.06 * np.cos(np.arange(20) * np.pi)
        centre = np.repeat(path[-1] + aim * s[:, None], 20, 0)
        head = centre + (head - centre) * np.tile(ribs, len(s))[:, None]
        turn = np.linspace(0, 2 * np.pi * 9, 260)
        at = 0.0046 + 0.0026 * turn / turn[-1]
        wrap = path[-1] + aim * at[:, None] + (side * np.cos(turn)[:, None] + up * np.sin(turn)[:, None]) * 0.00235
        wound, faces = tube(wrap[None], 0.00017, 6)
        solid(
            collection,
            f"Tassel head {number}",
            [(head, quads), (wound, faces)],
            silk,
            tone=[np.zeros(len(head)), np.ones(len(wound))],
        )
        copies = []
        for thread in threads:
            for _ in range(5):
                shift = np.cumsum(random.normal(0, 0.00011, thread.shape), 0) + random.normal(0, 0.0003, 3)
                shift[:, 2] = np.abs(shift[:, 2])
                copies.append(resample(thread + shift, 22)[0])
        copies = np.stack(copies)
        ends = random.uniform(0.86, 1.0, len(copies))
        copies = copies[:, :1] + (copies - copies[:, :1]) * ends[:, None, None]
        add(collection, f"Tassel {number}", hairs(f"Tassel {number}", copies, 0.000085, floss()))


def capsules(x, y, pieces):
    """Signed distance to a union of tapered strokes ((x0, y0), (x1, y1), r0, r1)."""
    best = np.full(np.shape(x), 1e3)
    for (x0, y0), (x1, y1), r0, r1 in pieces:
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy + 1e-12), 0, 1)
        best = np.minimum(best, np.hypot(x - x0 - t * dx, y - y0 - t * dy) - (r0 + (r1 - r0) * t))
    return best


def florin(seed):
    """A gold florin, 21 mm across: lily, beaded rings and a worn legend, struck a little off centre. Millimetres."""
    random = np.random.default_rng(seed)
    turn = np.linspace(0, 2 * np.pi, 361)[:-1]
    ring = np.concatenate([np.linspace(0.02, 9.9, 78), [10.1, 10.3, 10.42, 10.5]])
    a, r = np.meshgrid(turn, ring)
    x, y = r * np.cos(a), r * np.sin(a)
    off = random.normal(0, 0.18, 2)
    sx, sy = x - off[0], y - off[1]
    sr, sa = np.hypot(sx, sy), np.arctan2(sy, sx)
    mirror = np.abs(sx)
    lily = [
        ((0, -1.2), (0, 2.2), 0.55, 1.05),
        ((0, 2.2), (0, 5.0), 1.05, 0.10),
        ((0.35, -0.6), (1.6, 1.2), 0.30, 0.55),
        ((1.6, 1.2), (3.1, 2.0), 0.55, 0.62),
        ((3.1, 2.0), (4.0, 1.0), 0.62, 0.42),
        ((4.0, 1.0), (3.4, 0.2), 0.42, 0.28),
        ((0, -1.0), (1.9, -1.0), 0.42, 0.42),
        ((0, -1.4), (0, -4.6), 0.55, 0.20),
        ((0.3, -1.5), (1.7, -3.0), 0.30, 0.34),
        ((1.7, -3.0), (2.5, -2.5), 0.34, 0.26),
        ((0.7, 2.3), (1.7, 4.4), 0.14, 0.24),
    ]
    design = capsules(mirror, sy, lily)
    for radius in (6.35, 9.35):
        beads = round(2 * np.pi * radius / 0.72)
        near = (np.round(sa * beads / (2 * np.pi)) * 2 * np.pi / beads) - sa
        design = np.minimum(design, np.hypot(near * radius, sr - radius) - 0.24)
    # The legend: gothic capitals reduced to uprights, bars and bows.
    letters = 22
    for k in range(letters):
        angle = 2 * np.pi * (k + 0.5) / letters
        lx = (np.mod(sa - angle + np.pi, 2 * np.pi) - np.pi) * 7.85
        ly = sr - 7.85
        close = np.abs(lx) < 1.1
        shape = random.integers(0, 6)
        strokes = [((-0.5, -0.85), (-0.5, 0.85), 0.17, 0.21)]
        strokes += {
            0: [((0.5, -0.85), (0.5, 0.85), 0.17, 0.21), ((-0.5, 0), (0.5, 0), 0.10, 0.10)],
            1: [
                ((-0.5, 0.8), (0.4, 0.45), 0.14, 0.2),
                ((0.4, 0.45), (-0.4, 0.0), 0.2, 0.1),
                ((-0.2, 0.0), (0.55, -0.85), 0.12, 0.2),
            ],
            2: [
                ((-0.5, -0.8), (0.5, -0.75), 0.13, 0.17),
                ((-0.5, 0.8), (0.4, 0.8), 0.13, 0.17),
                ((-0.5, 0), (0.2, 0), 0.1, 0.1),
            ],
            3: [((-0.5, 0.8), (0.5, -0.8), 0.13, 0.16), ((0.5, -0.85), (0.5, 0.85), 0.17, 0.2)],
            4: [],
            5: [((-0.5, 0.8), (0.55, 0.0), 0.15, 0.22), ((0.55, 0.0), (-0.5, -0.8), 0.22, 0.15)],
        }[shape]
        design[close] = np.minimum(design[close], capsules(lx[close], ly[close], strokes))
    relief = 0.17 * (1 - ease(-0.17, 0.10, design)) * (0.86 + 0.14 * noise(np.stack([x, y], -1), 4.0, seed + 1))
    relief *= 1 - 0.55 * ease(0.35, 0.9, noise(np.stack([x, y], -1) + 40, 6.5, seed + 2))
    edge = 0.10 * ease(9.6, 9.9, r) - 0.36 * ease(10.05, 10.5, r) ** 2
    field = 0.015 * fbm(np.stack([x, y], -1), 2.2, seed + 3)
    outline = (
        1
        + (
            0.012 * np.sin(2 * a + random.uniform(0, 6))
            + 0.008 * np.sin(3 * a + random.uniform(0, 6))
            + 0.004 * np.sin(7 * a)
        )
        * (r / 10.5) ** 3
    )
    warp = 0.10 * np.sin(a + 1.0) * (r / 10.5) ** 2 + 0.06 * np.sin(2 * a + seed) * (r / 10.5) ** 2
    face = np.stack([x * outline, y * outline, 0.45 + relief + edge + field + warp], -1)
    back = np.stack([x * outline, y * outline, -0.45 - 0.7 * relief[:, ::-1] - edge - field + warp], -1)
    sheet = np.concatenate([face, back[::-1]])
    rows, columns = sheet.shape[:2]
    index = np.arange(rows * columns).reshape(rows, columns)
    other = np.roll(index, -1, 1)
    quads = np.stack([index[:-1], index[1:], other[1:], other[:-1]], -1).reshape(-1, 4)
    height = np.concatenate([relief, relief[::-1]]) / 0.17
    return sheet.reshape(-1, 3) * 0.001, quads, height.ravel()


def struck_gold():
    """Coin gold of 23 carats and more: bright on the relief, a brown film in the field and round the letters."""
    material, shader = principled("Florin gold", Base_Color=(0.96, 0.66, 0.26, 1), Metallic=1.0)
    n = Nodes(material)
    place = n.new("ShaderNodeTexCoord").outputs["Object"]
    high = attribute(n, "high")
    film = n.math(
        "MULTIPLY", n.span(high, 0.05, 0.75, 1.0, 0.0), n.span(n.noise(place, 420, 4), 0.30, 0.70, 0.15, 0.85)
    )
    n.feed(shader.inputs["Base Color"], n.mix(film, (0.96, 0.67, 0.27, 1), (0.50, 0.29, 0.095, 1)))
    rough = n.span(n.noise(place, 900, 4), 0.3, 0.7, 0.17, 0.33)
    n.feed(shader.inputs["Roughness"], n.math("ADD", rough, n.math("MULTIPLY", film, 0.16)))
    stretched = n.new("ShaderNodeMapping")
    n.feed(stretched.inputs["Vector"], place)
    stretched.inputs["Rotation"].default_value = (0, 0, 0.9)
    stretched.inputs["Scale"].default_value = (300, 7000, 1)
    bump = n.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.00002
    n.feed(bump.inputs["Height"], n.noise(stretched, 1.0, 3))
    n.feed(shader.inputs["Normal"], bump)
    return material


def florins(collection, sheet):
    """One coin caught in the mouth of the purse and one that has dropped out in front of it."""
    gold = struck_gold()
    for number, (place, tilt, heading) in enumerate(FLORINS):
        points, quads, height = florin(400 + number)
        place, tilt = np.array(place), np.radians(tilt)
        if number:
            # Lie on the pile: the plane of the cloth under the coin, sunk by a third of a millimetre.
            u, v = np.arange(0.4, sheet.width, 0.002), np.arange(0.3, 0.5, 0.002)
            under = sheet.at(u, v).reshape(-1, 3)
            under = under[np.hypot(under[:, 0] - place[0], under[:, 1] - place[1]) < 0.011]
            plane, *_ = np.linalg.lstsq(
                np.column_stack([under[:, :2] - place[:2], np.ones(len(under))]), under[:, 2], rcond=None
            )
            place[2] = np.round(plane[2] + PILE + 0.00045 - 0.0003, 6)
            tilt = tilt + np.round((np.arctan(plane[1]), -np.arctan(plane[0])), 5)
        turn = np.radians(heading)
        spun = points @ np.array(((np.cos(turn), np.sin(turn), 0), (-np.sin(turn), np.cos(turn), 0), (0, 0, 1)))
        item = solid(collection, f"Florin {number}", [(spun, quads)], gold, high=[height])
        item.location = place
        item.rotation_euler = (*tilt, 0)


def attribute(n, name):
    return n.new("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]


def calf():
    """Vegetable-tanned calf, handled for years: pale burnished ridges, dark hollows, a suede inside."""
    material, shader = principled("Calf")
    n = Nodes(material)
    form, cut, inside, hole = (attribute(n, name) for name in ("form", "cut", "inside", "hole"))
    metric = n.new("ShaderNodeCombineXYZ", attribute(n, "around"), attribute(n, "along"), 0.0)
    files = maps("brown_leather")
    scaled = n.new("ShaderNodeMapping")
    n.feed(scaled.inputs["Vector"], metric)
    scaled.inputs["Scale"].default_value = (1 / 0.22,) * 3
    scaled.inputs["Rotation"].default_value = (0, 0, 0.9)
    photo = n.new("ShaderNodeTexImage", scaled, image=image(files["Diffuse"]))
    relief = n.new("ShaderNodeTexImage", scaled, image=image(files["Displacement"], True))
    grey = n.new("ShaderNodeRGBToBW", photo).outputs[0]
    broad = n.noise(metric, 38, 4)
    colour = n.mix(n.span(broad, 0.32, 0.68), (0.085, 0.034, 0.013, 1), (0.185, 0.078, 0.028, 1))
    colour = n.mix(n.span(grey, 0.02, 0.20, 0.0, 0.55), n.mix(0.55, colour, (0.05, 0.022, 0.010, 1)), colour)
    broken = n.math("MULTIPLY", n.span(form, 0.10, 0.85), n.span(n.noise(metric, 420, 4), 0.30, 0.62))
    colour = n.mix(n.math("MULTIPLY", broken, 0.75), colour, (0.310, 0.152, 0.062, 1))
    colour = n.mix(n.span(form, -0.10, -0.85, 0.0, 0.80), colour, (0.026, 0.012, 0.007, 1))
    # Drops of water and ink, and the greasy dark of fingers round the mouth.
    stain = n.span(n.noise(metric, 75, 2), 0.63, 0.68, 0.0, 0.45)
    colour = n.mix(stain, colour, (0.050, 0.022, 0.012, 1))
    colour = n.mix(n.math("MULTIPLY", cut, 0.65), colour, (0.290, 0.170, 0.090, 1))
    colour = n.mix(
        inside,
        colour,
        n.mix(n.span(n.noise(metric, 900, 3), 0.3, 0.7), (0.170, 0.095, 0.050, 1), (0.270, 0.165, 0.095, 1)),
    )
    colour = n.mix(n.span(hole, 0.30, 0.70, 0.0, 0.92), colour, (0.015, 0.008, 0.005, 1))
    n.feed(shader.inputs["Base Color"], colour)
    rough = n.span(n.noise(metric, 160, 4), 0.3, 0.7, 0.44, 0.60)
    rough = n.math("SUBTRACT", rough, n.math("MULTIPLY", broken, 0.18))
    rough = n.math("MAXIMUM", rough, n.math("MULTIPLY", inside, 0.9))
    n.feed(shader.inputs["Roughness"], rough)
    shader.inputs["Specular IOR Level"].default_value = 0.42
    scratch = n.new("ShaderNodeTexNoise")
    stretched = n.new("ShaderNodeMapping")
    n.feed(stretched.inputs["Vector"], metric)
    stretched.inputs["Rotation"].default_value = (0, 0, 0.7)
    stretched.inputs["Scale"].default_value = (70, 900, 1)
    n.feed(scratch.inputs["Vector"], stretched)
    scratch.inputs["Scale"].default_value = 1.0
    fine = n.math(
        "ADD",
        n.math("MULTIPLY", relief.outputs["Color"], 0.00030),
        n.math("MULTIPLY", n.span(scratch, 0.73, 0.79), -0.00003),
    )
    pebble = n.new("ShaderNodeTexVoronoi")
    n.feed(pebble.inputs["Vector"], metric)
    pebble.inputs["Scale"].default_value = 1050
    fine = n.math("ADD", fine, n.math("MULTIPLY", pebble, -0.00005))
    # Crackle where the finish has flexed: cell edges, shallow and only here and there.
    cells = n.new("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
    n.feed(cells.inputs["Vector"], metric)
    cells.inputs["Scale"].default_value = 620
    crackle = n.math("MULTIPLY", n.span(cells, 0.0, 0.09, 1.0, 0.0), n.span(n.noise(metric, 120, 3), 0.42, 0.62))
    fine = n.math("ADD", fine, n.math("MULTIPLY", crackle, -0.00006))
    fine = n.math("ADD", fine, n.math("MULTIPLY", n.noise(metric, 2600, 2), n.span(inside, 0, 1, 0.00006, 0.00022)))
    bump = n.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 1.0
    n.feed(bump.inputs["Height"], fine)
    n.feed(shader.inputs["Normal"], bump)
    return material


def cord_silk():
    """Two-colour fingerloop braid: weld yellow gone to straw, and woad."""
    material, shader = principled("Cord silk", Roughness=0.42, Sheen_Weight=0.25, Sheen_Roughness=0.4)
    n = Nodes(material)
    place = n.new("ShaderNodeNewGeometry").outputs["Position"]
    colour = n.mix(attribute(n, "tone"), (0.46, 0.31, 0.12, 1), (0.055, 0.095, 0.125, 1))
    colour = n.mix(n.span(n.noise(place, 300, 3), 0.35, 0.75, 0.0, 0.5), colour, (0.16, 0.11, 0.06, 1))
    n.feed(shader.inputs["Base Color"], colour)
    wave = n.noise(place, 5200, 1)
    bump = n.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.00012
    n.feed(bump.inputs["Height"], wave)
    n.feed(shader.inputs["Normal"], bump)
    return material


def floss():
    known = bpy.data.materials.get("Tassel floss")
    if known:
        return known
    material = bpy.data.materials.new("Tassel floss")
    material.use_nodes = True
    n = Nodes(material)
    n.tree.nodes.clear()
    info = n.new("ShaderNodeHairInfo").outputs["Random"]
    hair = n.new("ShaderNodeBsdfHairPrincipled", model="CHIANG", parametrization="COLOR")
    n.feed(
        hair.inputs["Color"],
        n.mix(
            n.span(info, 0.80, 0.82), n.mix(info, (0.40, 0.26, 0.09, 1), (0.60, 0.44, 0.19, 1)), (0.07, 0.12, 0.16, 1)
        ),
    )
    hair.inputs["Roughness"].default_value = 0.35
    n.feed(n.new("ShaderNodeOutputMaterial").inputs["Surface"], hair)
    return material


def build(collection):
    sheet = velvet(collection)
    edges(collection, sheet)
    lint(collection, sheet)
    purse(collection)
    florins(collection, sheet)
