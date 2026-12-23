"""The guild's account book lying open, with quill, ink, a sealed letter, a penknife and closed books."""

import json
import re
from itertools import pairwise

import bpy
import numpy as np
from kit import HERE, add, principled
from mathutils import Matrix

DATA = HERE / "data/ledger"

# One leaf in millimetres, and the resolution at which it is painted.
LEAF_W, LEAF_H = 206.0, 296.0
DOTS = 10

# --- noise and filters on arrays ---------------------------------------------------------------------------


def noise(
    shape: tuple[int, ...],
    cell,
    rng: np.random.Generator,
    octaves: int = 1,
    gain: float = 0.5,
    rows: slice | None = None,
) -> np.ndarray:
    """Smooth value noise in about -1..1. `cell` is the size of the largest feature in pixels, (rows, columns) or one.
    `rows` limits the result to a part of the field; the random draws stay the same."""
    cells = np.broadcast_to(np.asarray(cell, np.float32), 2)
    start, stop = (rows.start, rows.stop) if rows else (0, shape[0])
    # Broad noise is evaluated on a coarser lattice and enlarged.
    skip = np.maximum((cells / 2 ** (octaves - 1) // 5).astype(int), 1)
    first = (start // skip[0], 0)
    small = (int(np.ceil(stop / skip[0])) + 1 - first[0], int(np.ceil(shape[1] / skip[1])) + 1)
    total, weight = np.zeros(small, np.float32), 0.0
    for octave in range(octaves):
        size = np.maximum(cells / 2**octave, 1.0)
        axes, extent = [], []
        for length, whole, origin, step, k in zip(small, shape, first, size, skip, strict=True):
            offset = np.float32(rng.random())
            at = (np.arange(length, dtype=np.float32) + origin) * k / step + offset
            low = at.astype(np.int32)
            part = at - low
            axes.append((low, part * part * part * (part * (part * 6 - 15) + 10)))
            extent.append(int((whole + 2 * k) / step + 1) + 3)
        (row, fy), (column, fx) = axes
        grid = rng.random(extent, np.float32) * 2 - 1
        total += np.float32(gain**octave) * lattice(grid, row, fy, column, fx)
        weight += gain ** (2 * octave)
    total *= np.float32(1.6 / np.sqrt(weight))
    if max(skip) == 1:
        return total[: stop - start, : shape[1]]
    return enlarge(total, (stop - start, shape[1]), skip, start=start - first[0] * skip[0])


def lattice(grid: np.ndarray, row, fy, column, fx) -> np.ndarray:
    """Interpolate `grid` at the given cells and fractions of rows and columns."""
    used = slice(row[0], row[-1] + 2)
    grid, row = grid[used], row - row[0]
    lines = grid[:, column] * (1 - fx) + grid[:, column + 1] * fx
    fy = fy[:, None]
    return lines[row] * (1 - fy) + lines[row + 1] * fy


def enlarge(small: np.ndarray, shape: tuple[int, ...], step, offset: float = 0.0, start: int = 0) -> np.ndarray:
    parts = []
    for length, limit, k, origin in zip(shape, small.shape, np.broadcast_to(step, 2), (start, 0), strict=True):
        at = np.clip((np.arange(length, dtype=np.float32) + origin + offset) / k - offset, 0, limit - 1.001)
        low = at.astype(np.int32)
        parts += [low, (at - low).astype(np.float32)]
    return lattice(small, *parts)


def blur(field: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur; wide kernels run on a reduced copy."""
    if sigma > 5:
        step = int(sigma // 2.5)
        rows, columns = (length // step * step for length in field.shape)
        small = field[:rows, :columns].reshape(rows // step, step, columns // step, step).mean((1, 3))
        return enlarge(blur(small, sigma / step), field.shape, step, 0.5)
    radius = max(1, int(sigma * 2.5 + 0.5))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2).astype(np.float32)
    kernel /= kernel.sum()
    for _ in range(2):
        padded = np.pad(field, [(radius, radius), (0, 0)], mode="edge")
        total = np.zeros(field.shape, np.float32)
        for i, k in enumerate(kernel):
            total += k * padded[i : i + field.shape[0]]
        field = total.T
    return field


def ramp(low: float, high: float, value):
    part = np.clip((value - low) / (high - low), 0, 1)
    return part * part * (3 - 2 * part)


# --- the scribe --------------------------------------------------------------------------------------------


def curve(points: np.ndarray, step: float) -> np.ndarray:
    """A Catmull-Rom curve through the points, sampled about every `step`."""
    if len(points) < 2:
        return points
    ends = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    pieces = []
    for a, b, c, d in zip(ends[:-3], ends[1:-2], ends[2:-1], ends[3:], strict=True):
        count = max(2, int(np.hypot(*(c - b)) * 1.15 / step))
        t = np.linspace(0, 1, count, endpoint=False)[:, None]
        pieces.append(b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))))
    return np.vstack([*pieces, points[-1:]])


def cursive() -> dict[str, tuple[float, bool, list[list[np.ndarray]]]]:
    """Glyph -> advance, joined, strokes. A stroke is a list of smooth pieces that meet in corners. x-height 1."""
    glyphs = {}
    for line in (DATA / "cursive.txt").read_text().splitlines():
        if not line or line.startswith("# "):
            continue
        name, advance, body = line.split(" ", 2)
        strokes = []
        for stroke in body.split(";"):
            pieces = [[]]
            for token in stroke.split():
                point = [float(v) / 10 for v in token.rstrip("!").split(",")]
                pieces[-1].append(point)
                if token.endswith("!"):
                    pieces.append([point])
            strokes.append([np.array(p) for p in pieces if len(p) > 1])
        glyphs[name] = float(advance.lstrip(">")) / 10, advance.startswith(">"), strokes
    return glyphs


def textura() -> dict[str, tuple[float, bool, list[list[np.ndarray]]]]:
    """The project's own book hand, drawn as SVG paths, in the same form as `cursive`."""
    glyphs = {}
    for name, path in json.loads((DATA / "textura.json").read_text()).items():
        strokes, pen, start = [], np.zeros(2), np.zeros(2)
        for command, numbers in re.findall(r"([MLHVQZ])([^MLHVQZ]*)", path):
            values = [float(v) / 475 for v in re.findall(r"-?[\d.]+", numbers)]
            if command == "M":
                pen = start = np.array(values[:2])
                strokes.append([])
                values = values[2:]
                command = "L"
            if command == "Z":
                strokes[-1].append(np.array([pen, start]))
            elif command in "HV":
                for value in values:
                    end = np.array([value, pen[1]] if command == "H" else [pen[0], value])
                    strokes[-1].append(np.array([pen, end]))
                    pen = end
            else:
                size = 2 if command == "L" else 4
                for i in range(0, len(values), size):
                    chunk = np.array(values[i : i + size]).reshape(-1, 2)
                    t = np.linspace(0, 1, 7)[:, None]
                    line = (
                        [pen, chunk[0]]
                        if size == 2
                        else (1 - t) ** 2 * pen + 2 * t * (1 - t) * chunk[0] + t * t * chunk[1]
                    )
                    strokes[-1].append(np.array(line))
                    pen = chunk[-1]
        right = max(p[:, 0].max() for s in strokes for p in s)
        glyphs[name] = right + 0.16, False, [s for s in strokes if s]
    return glyphs


class Scribe:
    """Writes on a canvas of ink density with a broad nib whose ink runs down between dips."""

    def __init__(self, shape: tuple[int, ...], dots: float, rng: np.random.Generator):
        self.dots, self.rng = dots, rng
        self.black, self.red = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        plain = cursive()
        self.hands = {"cursive": plain, "textura": {"~": plain["~"], "'": plain["'"], **textura()}}
        self.load, self.reach = 1.0, 150.0
        self.strokes: list[tuple] = []

    def pull(self, pieces: list[np.ndarray], nib: float, tone: float, angle: float = 40.0) -> None:
        """One stroke of the pen, in millimetres, along pieces that share their ends."""
        rng, step = self.rng, 0.8 / self.dots * 0.45
        path = np.vstack([curve(p, step) for p in pieces])
        if len(path) < 2:
            return
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        length = run[-1]
        load = np.clip(self.load - run / self.reach, 0.22, 1)
        self.load = load[-1]
        if self.load < 0.4 and rng.random() < 0.2 or self.load < 0.24:
            self.load, self.reach = 1.0, rng.uniform(110, 260)
        pool = np.exp(-(length - run) / 0.35) * 0.25 + np.exp(-run / 0.3) * 0.12
        density = tone * (0.55 + 0.5 * load + pool) * rng.normal(1, 0.05)
        phase = rng.uniform(0, 6.3, 3)
        press = 1 + 0.07 * np.sin(run * 1.1 + phase[0]) + 0.05 * np.sin(run * 2.7 + phase[1])
        press *= 0.72 + 0.28 * ramp(0, 0.5, run) * (0.45 + 0.55 * ramp(0, 0.9, length - run))
        lean = np.radians(angle + rng.normal(0, 2) + 3 * np.sin(run * 0.6 + phase[2]))
        self.strokes.append((path, nib * press * rng.normal(1, 0.03), density, lean))

    def flush(self, red: bool = False) -> None:
        """Lay the pending strokes down as pixels."""
        if not self.strokes:
            return
        canvas = self.red if red else self.black
        strokes = [(path, width, density, np.cos(lean), np.sin(lean)) for path, width, density, lean in self.strokes]
        group: list = []
        for stroke in [*strokes, None]:
            if group and (stroke is None or sum(len(s[0]) for s in group) > 12000):
                self.lay(canvas, *(np.concatenate(part).astype(np.float32) for part in zip(*group, strict=True)))
                group = []
            group.append(stroke)
        self.strokes.clear()

    def lay(self, canvas: np.ndarray, path, width, density, cos, sin) -> None:
        across = np.linspace(-0.5, 0.5, max(3, int(width.max() * self.dots * 2.2)), dtype=np.float32)
        thick = np.array([-0.5, 0, 0.5], np.float32) * np.float32(0.13)
        cos, sin = cos[:, None, None], sin[:, None, None]
        along = width[:, None, None] * across[None, :, None]
        x = (path[:, 0, None, None] + along * cos - thick * sin) * self.dots
        y = (path[:, 1, None, None] + along * sin + thick * cos) * self.dots
        x, y = (v.astype(np.int32).ravel() for v in (x, y))
        shade = np.repeat(density.astype(np.float32), across.size * thick.size)
        inside = (x >= 0) & (x < canvas.shape[1]) & (y >= 0) & (y < canvas.shape[0])
        x, y, shade = x[inside], y[inside], shade[inside]
        if not x.size:
            return
        x0, y0, x1, y1 = x.min(), y.min(), x.max() + 1, y.max() + 1
        size, cells = (y1 - y0, x1 - x0), (y - y0) * (x1 - x0) + x - x0
        count = np.bincount(cells, minlength=size[0] * size[1])
        total = np.bincount(cells, shade, minlength=count.size)
        layer = (total / np.maximum(count, 1) * np.minimum(count / 5, 1)).reshape(size).astype(np.float32)
        view = canvas[y0:y1, x0:x1]
        view[:] = np.maximum(view, layer) + 0.25 * np.minimum(view, layer)

    def write(
        self,
        text: str,
        x: float,
        y: float,
        height: float,
        nib: float,
        tone: float,
        hand: str = "cursive",
        slant: float = 0.1,
        red: bool = False,
        angle: float = 40.0,
        spread: float = 0.0,
    ) -> float:
        """Write one line with its x-height in millimetres and `spread` added to every space. Returns where it ends."""
        rng, glyphs = self.rng, self.hands[hand]
        wave = rng.uniform(0, 6.3, 2)
        exit_point, start = None, x
        words = text.split(" ")
        for word in words:
            size = height * rng.normal(1, 0.025)
            raised = False
            for i, letter in enumerate(word):
                if letter == "^":
                    raised = True
                    continue
                if hand == "cursive":
                    if letter == "s" and i + 1 < len(word) and word[i + 1] not in "~^":
                        letter = "ſ"
                    if letter == "r" and i and word[i - 1] in "obdp":
                        letter = "ꝛ"
                advance, joined, strokes = glyphs[letter]
                scale = size * rng.normal(1, 0.03) * (0.62 if raised else 1)
                wide = scale * rng.normal(1, 0.05)
                drift = height * (
                    0.07 * np.sin((x - start) / 23 + wave[0])
                    + 0.04 * np.sin((x - start) / 7 + wave[1])
                    + rng.normal(0, 0.025)
                )
                base = np.array([x, y + drift + (height * 0.95 if raised else 0)])
                if letter in "~'":
                    base[0] -= height * 0.85
                lean = slant + rng.normal(0, 0.025)
                placed = []
                for stroke in strokes:
                    pieces, last = [], None
                    for piece in stroke:
                        points = piece + rng.normal(0, 0.028 if hand == "cursive" else 0.012, piece.shape)
                        if last is not None:
                            points[0] = last
                        last = points[-1]
                        pieces.append(
                            base
                            + np.column_stack([points[:, 0] * wide + points[:, 1] * scale * lean, points[:, 1] * scale])
                        )
                    placed.append(pieces)
                if joined and exit_point is not None and not raised:
                    entry = placed[0][0][0]
                    gap = entry - exit_point
                    if 0 < gap[0] < height * 0.9 and abs(gap[1]) < height * 1.3:
                        middle = exit_point + gap * [0.55, 0.42]
                        placed[0].insert(0, np.array([exit_point, middle, entry]))
                for pieces in placed:
                    self.pull(pieces, nib * (0.7 if raised else 1), tone, angle)
                exit_point = placed[0][-1][-1] if joined and len(strokes) == 1 else None
                x += advance * wide * (0.0 if letter in "~'" else 1)
                raised = False
            exit_point = None
            x += height * rng.uniform(0.55, 0.85) + spread
        self.flush(red)
        return x

    def measure(self, text: str, height: float, hand: str = "cursive") -> float:
        glyphs = self.hands[hand]
        letters = [c for c in text if c not in "^~' "]
        return height * (sum(glyphs[c][0] for c in letters) + 0.7 * text.count(" "))


# --- the pages ---------------------------------------------------------------------------------------------

LINE, TOP = 7.3, 29.0


def entries(page: str) -> list[tuple[str, list[str]]]:
    section, found = "", []
    for line in (DATA / "entries.txt").read_text().splitlines()[2:]:
        if line.startswith("["):
            section = line.strip("[]")
        elif section == page:
            found.append((line[0], [field.strip() for field in line[2:].split("|")]))
    return found


def written(page: str, inner: float, outer: float, seed: int, dots: float = DOTS) -> Scribe:
    """One page of the ledger. `inner` and `outer` are the left and right margins of the text column."""
    rng = np.random.default_rng(seed)
    scribe = Scribe((int(LEAF_H * dots), int(LEAF_W * dots)), dots, rng)
    column = LEAF_W - outer - 25
    y = LEAF_H - TOP - 6
    for kind, fields in entries(page):
        text, amount, note = [*fields, "", ""][:3]
        if kind == "#":
            size = 5.6
            width = scribe.measure(text, size, "textura")
            size *= min(1, (LEAF_W - inner - outer) / width)
            scribe.write(text, inner, y + 1, size, size * 0.24, 1.6, "textura", 0.0, True, 42)
            y -= LINE * 1.75
            continue
        height, nib = rng.normal(3.2, 0.06), rng.normal(0.86, 0.03)
        tone, slant = rng.uniform(1.05, 1.8), rng.normal(0.11, 0.02)
        first, lines = y, [[]]
        for word in text.split():
            if lines[-1] and inner + scribe.measure(" ".join([*lines[-1], word]), height) > column:
                lines.append([])
            lines[-1].append(word)
        for number, words in enumerate(lines):
            left = inner + (rng.uniform(-0.6, 0.8) if number else rng.uniform(-6.5, -5) if kind != "=" else 34)
            line, last = " ".join(words), number == len(lines) - 1
            spread = 0.0 if last else (column - left - scribe.measure(line, height)) / max(len(words) - 1, 1)
            spread = float(np.clip(spread, -0.2 * height, 0.9 * height))
            end = scribe.write(line, left, y + rng.normal(0, 0.15), height, nib, tone, slant=slant, spread=spread)
            y -= 0 if last else LINE
        if amount:
            size = scribe.measure(amount, height)
            scribe.write(amount, LEAF_W - outer - size - rng.uniform(1, 3), y, height, nib, tone, slant=slant)
            if rng.random() < 0.7 and end + 6 < column:
                xs = np.linspace(end, column - rng.uniform(1, 6), 6)
                rule = np.column_stack([xs, y + 1.2 + rng.normal(0, 0.18, 6)])
                scribe.pull([rule], 0.4, tone * 0.7)
                scribe.flush()
        if note:
            size = scribe.measure(note, height * 0.8)
            scribe.write(
                note,
                max(3, inner - 9 - size) if inner > 30 else LEAF_W - outer + 3,
                y + LINE * 0.4,
                height * 0.8,
                nib * 0.85,
                rng.uniform(0.6, 1),
                slant=0.14,
            )
        if kind == "x":
            cancel(scribe, rng, inner - 3, column - 4, first + 4, y - 0.5)
        if rng.random() < 0.8 and kind != "=":
            x = inner - 4.6
            scribe.pull(
                [np.array([[x, first + 6.4], [x + rng.normal(0, 0.3), first + 3], [x - 0.3, first - 0.4]])],
                0.8,
                0.75,
                10,
            )
            scribe.flush(True)
        y -= LINE * rng.choice([1.1, 1.18, 1.3])
    scribe.flush()
    return scribe


def cancel(scribe: Scribe, rng: np.random.Generator, x0: float, x1: float, top: float, bottom: float) -> None:
    """Strike a settled debt: slanting strokes across the entry, or a line through each row."""
    tone = rng.uniform(0.6, 0.9)
    if rng.random() < 0.6:
        for start in np.linspace(x0 + 4, x1 - 34, rng.integers(2, 4)):
            a = np.array([start + rng.normal(0, 3), bottom - rng.uniform(1, 3)])
            b = np.array([start + rng.uniform(20, 34), top + rng.uniform(1, 3)])
            scribe.pull([np.array([a, (a + b) / 2 + rng.normal(0, 0.9, 2), b])], 0.75, tone, 60)
    else:
        for y in np.arange(top - 2.7, bottom, -LINE):
            xs = np.linspace(x0 + rng.uniform(-2, 2), x1 + rng.uniform(-9, 2), 6)
            scribe.pull([np.column_stack([xs, y + rng.normal(0, 0.35, 6)])], 0.75, tone, 70)
    scribe.flush()


class Band:
    """Some rows of a page. Every band repeats the page's random draws, so bands meet without a seam."""

    def __init__(self, shape: tuple[int, ...], dots: float, seed: int, start: int, stop: int):
        self.shape, self.dots, self.rng = shape, dots, np.random.default_rng(seed)
        self.rows = slice(start, stop)
        self.y = (np.arange(start, stop, dtype=np.float32) / dots)[:, None]
        self.x = (np.arange(shape[1], dtype=np.float32) / dots)[None]

    def cloud(self, millimetres: float, octaves: int = 1) -> np.ndarray:
        return noise(self.shape, millimetres * self.dots, self.rng, octaves, rows=self.rows)

    def mirrored(self, ink: np.ndarray, dots: float, shift: tuple[int, int] = (0, 0)) -> np.ndarray:
        """Writing from the other side of the skin or from the facing page, left to right reversed."""
        ratio = dots / self.dots
        rows = (np.arange(self.rows.start, self.rows.stop) - shift[0]) * ratio
        columns = (self.shape[1] - 1 - np.arange(self.shape[1]) - shift[1]) * ratio
        return ink[np.clip(rows, 0, len(ink) - 1).astype(int)][:, np.clip(columns, 0, ink.shape[1] - 1).astype(int)]


BROWN = np.array([1.75, 2.25, 2.9], np.float32)  # iron-gall ink: absorption of red, green and blue


def parchment(band: Band, bound: np.ndarray, hair: bool):
    """Bare skin: linear albedo, relief and thinness. Hair sides are yellower and keep the follicle pattern."""
    rng, dots, cloud, y = band.rng, band.dots, band.cloud, band.y
    fore = LEAF_W - bound
    broad, fibre = cloud(45, 4), cloud(1.6, 3)
    ragged = 1 + 0.45 * cloud(24, 3)
    age = 0.50 * np.exp(-fore / (6 * ragged)) + 0.38 * np.exp(-y / (6 * ragged))
    age += 0.4 * np.exp(-(LEAF_H - y) / (7 * ragged)) + 0.28 * np.exp(-bound / 6) + 0.22 * ramp(0.2, 1.6, cloud(60, 3))
    thumb = np.exp(-((np.hypot(fore - 4, (y - 14) * 0.7) / 30) ** 2)) * (0.75 + 0.5 * cloud(7, 3))
    base = np.array([0.63, 0.52, 0.355] if hair else [0.685, 0.59, 0.425], np.float32)
    warm = np.array([0.35, 0.65, 1.25], np.float32)
    grey = np.array([0.75, 0.85, 0.95], np.float32)
    shade = 0.055 * broad + 0.03 * fibre + 0.02 * cloud(0.4)
    veins = np.exp(-((np.abs(cloud(70, 3)) / 0.018) ** 2)) * ramp(-0.2, 0.8, cloud(50))
    relief = 0.10 * fibre + 0.16 * cloud(5, 3) + 0.10 * cloud(0.45)
    thin = 0.55 + 0.16 * broad + 0.10 * cloud(9, 3)
    stain = 0.10 * veins + 0.42 * np.clip(thumb, 0, 1.2)
    if hair:
        # Follicles stand in short rows that follow the lie of the coat.
        count = int(LEAF_W * LEAF_H / 0.62)
        across, along = rng.uniform(0, LEAF_W, count), rng.uniform(0, LEAF_H, count)
        across = np.round(across / 1.05) * 1.05 + rng.normal(0, 0.12, count)
        across += 5 * np.sin(along / 47 + 1.3) + 0.8 * np.sin(along / 11)
        i, j = (along * dots).astype(int) - band.rows.start, (across * dots).astype(int)
        rows, columns = shade.shape
        keep = (i >= 0) & (i < rows) & (j >= 0) & (j < columns)
        pores = np.bincount(i[keep] * columns + j[keep], minlength=rows * columns).reshape(rows, columns)
        pores = np.minimum(blur(pores.astype(np.float32), 0.085 * dots) * 6, 1.3) * ramp(-0.7, 0.9, cloud(38, 3))
        stain += 0.20 * pores
        relief -= 0.30 * pores
    albedo = base * (1 + shade)[..., None] * np.exp(-age[..., None] * warm - stain[..., None] * grey)
    return albedo, relief, thin


def tide(band: Band, x: float, y: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """A dried water stain: a faint inside and the dark line where the damp stopped."""
    edge = np.hypot(band.x - x, band.y - y) - radius * (1 + 0.34 * band.cloud(45, 5))
    fringe = np.exp(-(((edge + 0.6) / 0.7) ** 2)) + 0.5 * np.exp(-np.clip(-edge, 0, None) / 3.5) * (edge < 0)
    return ramp(1, -4, edge), fringe


def paint(band: Band, pages: dict, hair: bool, gutter_left: bool, stains, seam) -> tuple[np.ndarray, np.ndarray]:
    """Linear albedo, and relief, roughness and thinness, for the rows of one band."""
    rng, dots, cloud, x, y = band.rng, band.dots, band.cloud, band.x, band.y
    bound = x if gutter_left else LEAF_W - x
    albedo, relief, thin = parchment(band, bound, hair)

    # Distance to the nearest ruled line; a prick in the outer margin guided each one.
    count = 21
    drop = LEAF_H - TOP - 6 - LINE * 1.75 - 0.9 - 0.002 * x - y
    line = np.clip(np.round(drop / LINE), 0, count)
    drop = drop - line * LINE
    ruled = np.exp(-((drop / 0.11) ** 2)) * (bound > 16)
    jitter = rng.normal(0, 0.25, count + 1).astype(np.float32)[line.astype(np.int8)]
    pricks = np.exp(-((np.hypot(LEAF_W - bound - 5 + jitter, drop) / 0.3) ** 4))
    across = bound + 0.3 * np.sin(y / 60)
    for edge in (22.5, 24.5, LEAF_W - 60, LEAF_W - 23, LEAF_W - 21):
        ruled += np.exp(-(((across - edge) / 0.11) ** 2))
    ruled *= 0.55 + 0.35 * cloud(12, 3)

    behind, facing = pages["behind"], pages.get("facing")
    ghosts = (
        0.11 * blur(band.mirrored(behind.black, behind.dots), 0.35 * dots) * (0.7 + 0.5 * ramp(-1, 1, cloud(40, 2)))
    )
    if facing:
        rubbed = 0.09 * blur(band.mirrored(facing.black, facing.dots, (5, 4)), 0.18 * dots)
        rubbed += 0.10 * blur(band.mirrored(facing.red, facing.dots, (5, 4)), 0.2 * dots)
        ghosts += rubbed * ramp(-0.4, 0.9, cloud(30, 3))
    ink, red = pages["page"].black[band.rows], pages["page"].red[band.rows]
    solid = np.minimum(ink, 1)
    flecks = 0.86 + 0.22 * cloud(0.7, 3) - 0.25 * ramp(0.6, 0.0, ink) * (cloud(0.35) > 0.1)
    rim = np.clip(solid - blur(solid, 0.14 * dots), 0, 1)
    ink = np.clip(ink * flecks + 0.35 * rim * (ink > 0.05), 0, 2.4) + 0.05 * blur(solid, 0.4 * dots)
    red = red * (0.9 + 0.2 * cloud(1.2, 3))
    albedo *= np.exp(-((ink * 2.0 + ghosts + 0.10 * ruled + 1.1 * pricks)[..., None]) * BROWN)
    albedo *= np.exp(-red[..., None] * np.array([0.80, 3.3, 3.5], np.float32))
    for sx, sy, radius, strength in stains:
        inside, fringe = tide(band, sx, sy, radius)
        albedo *= np.exp(-strength * (0.12 * inside + 0.5 * fringe)[..., None] * np.array([0.6, 0.9, 1.4], np.float32))
        relief += 0.05 * inside
    if seam:
        slit, thread, pucker = (band_of(part, seam[0], band) for part in seam[1:])
        albedo *= np.exp(-(1.5 * slit + 0.9 * pucker)[..., None] * BROWN)
        linen = np.array([0.34, 0.255, 0.15], np.float32) * (1 + 0.25 * cloud(0.5))[..., None]
        albedo += (linen - albedo) * thread[..., None]
        relief += 1.5 * thread - 1.0 * slit + 1.2 * pucker
    ink = np.minimum(ink, 1)
    relief += 0.22 * ink - 0.25 * np.minimum(ruled, 1) - 1.2 * pricks
    rough = 0.56 + 0.07 * cloud(14, 3) + 0.06 * ink
    return np.clip(albedo, 0.012, 0.75), np.stack(
        [0.5 + 0.28 * relief, rough, thin - 0.45 * np.minimum(ink + red, 1)], -1
    )


def band_of(patch: np.ndarray, corner: tuple[int, int], band: Band) -> np.ndarray:
    """The part of a small patch, placed with its corner on the page, that falls in this band."""
    whole = np.zeros((band.rows.stop - band.rows.start, band.shape[1]), np.float32)
    top = corner[0] - band.rows.start
    low, high = max(top, 0), min(top + patch.shape[0], whole.shape[0])
    if high > low:
        whole[low:high, corner[1] : corner[1] + patch.shape[1]] = patch[low - top : high - top]
    return whole


def leaf(name: str, seed: int, hair: bool, gutter_left: bool, stains=(), cut=(), **pages: Scribe):
    """Paint one page: its colour image, and its map of relief, roughness and thinness.

    `pages` names the writing on the page itself, on the side behind it and on the facing page."""
    dots, shape = pages["page"].dots, pages["page"].black.shape
    seam = mended(dots, np.random.default_rng(seed + 1), np.array(cut, float)) if cut else None
    colour, data = np.empty((*shape, 3), np.uint8), np.empty((*shape, 3), np.uint8)
    margin = int(1.2 * dots) + 1  # wider than the widest blur in `paint`
    for start in range(0, shape[0], 400):
        stop = min(start + 400, shape[0])
        low, high = max(start - margin, 0), min(stop + margin, shape[0])
        skin, maps = paint(Band(shape, dots, seed, low, high), pages, hair, gutter_left, stains, seam)
        inner = slice(start - low, stop - low)
        colour[start:stop] = np.clip(encode(skin[inner]) * 255 + 0.5, 0, 255)
        data[start:stop] = np.clip(maps[inner] * 255 + 0.5, 0, 255)
    return picture(name, colour), picture(f"{name} data", data, True)


def mended(dots: float, rng: np.random.Generator, path: np.ndarray):
    """A flaying cut sewn up while the skin was wet. Returns the patch's corner on the page, the closed slit,
    the slanting stitches over it and the puckered skin around it."""
    corner = tuple(int(v * dots) for v in (path.min(0) - 9)[::-1])
    size = tuple(int(v * dots) for v in (np.ptp(path, 0) + 18)[::-1])
    path = path - np.array(corner[::-1]) / dots
    sewing = Scribe(size, dots, rng)
    line = curve(path, 0.2)
    sewing.pull([path], 0.3, 1.0)
    sewing.flush()
    tangent = np.gradient(line, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    across = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    for i in range(6, len(line) - 6, 13):
        reach = rng.uniform(1.6, 2.4, 2)
        lean = tangent[i] * rng.normal(0.8, 0.2)
        sewing.load = 1.0
        ends = [line[i] - across[i] * reach[0] - lean, line[i], line[i] + across[i] * reach[1] + lean]
        sewing.pull([np.array(ends)], 0.42, 1.0, np.degrees(np.arctan2(*-tangent[i][::-1])))
    sewing.flush(True)
    slit = np.minimum(sewing.black, 1)
    return corner, slit, blur(np.minimum(sewing.red, 1), 0.1 * dots), blur(slit, 1.6 * dots)


def blots(scribe: Scribe, rng: np.random.Generator, spots) -> None:
    """Drops that fell from the quill, each with a ragged edge and a few satellites."""
    for x, y, radius in spots:
        for k in range(rng.integers(3, 7)):
            r = radius if k == 0 else radius * rng.uniform(0.06, 0.3)
            cx, cy = (x, y) if k == 0 else (x, y) + rng.normal(0, radius * 1.7, 2)
            turn = np.linspace(0, 2 * np.pi, 40)
            for scale in np.linspace(0.05, 1, max(3, int(r / 0.12))):
                wobble = r * scale * (1 + 0.09 * np.sin(3 * turn + x) + 0.05 * np.sin(5 * turn + y))
                ring = np.column_stack([cx + wobble * np.cos(turn), cy + wobble * np.sin(turn)])
                scribe.pull([ring], 0.3, 1.35)
    scribe.flush()


def encode(linear: np.ndarray) -> np.ndarray:
    return np.where(linear < 0.0031308, linear * 12.92, 1.055 * np.maximum(linear, 1e-6) ** (1 / 2.4) - 0.055)


def picture(name: str, values: np.ndarray, data: bool = False) -> bpy.types.Image:
    """Store an array (rows from the bottom, 3 channels) as a packed 8-bit image."""
    rows, columns = values.shape[:2]
    pixels = np.ones((rows, columns, 4), np.float32)
    pixels[..., :3] = values / np.float32(255) if values.dtype == np.uint8 else np.clip(values, 0, 1)
    stored = bpy.data.images.new(name, columns, rows, alpha=False, is_data=data)
    stored.pixels.foreach_set(pixels.ravel())
    stored.update()
    stored.pack()
    return stored


# --- meshes ------------------------------------------------------------------------------------------------


def normals(points: np.ndarray) -> np.ndarray:
    normal = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
    return normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)


def field(points: np.ndarray, cell: float, seed: int, octaves: int = 1) -> np.ndarray:
    """Smooth value noise in about -1..1 at points in space; `cell` is the largest feature in their unit."""
    table = np.random.default_rng(seed).uniform(-1, 1, (32, 32, 32))
    total, weight = 0.0, 0.0
    for octave in range(octaves):
        at = points * 2**octave / cell + 97.3 * (octave + 1)
        low = np.floor(at).astype(int)
        f = at - low
        f = f * f * (3 - 2 * f)
        value = 0.0
        for corner in np.ndindex(2, 2, 2):
            share = np.prod(np.where(corner, f, 1 - f), -1)
            value = value + share * table[tuple(np.moveaxis((low + corner) % 32, -1, 0))]
        total, weight = total + value * 0.5**octave, weight + 0.25**octave
    return total * 1.7 / np.sqrt(weight)


class Solid:
    """Collects quad grids in millimetres into one mesh. `mark` is a colour attribute the materials read."""

    def __init__(self):
        self.points, self.uvs, self.marks, self.faces, self.slots, self.count = [], [], [], [], [], 0

    def grid(
        self, points: np.ndarray, uv=None, slot: int = 0, wrap: bool = False, flip: bool = False, mark=(0.5, 0, 0)
    ):
        rows, columns = points.shape[:2]
        index = np.arange(rows * columns).reshape(rows, columns) + self.count
        if wrap:
            index = np.hstack([index, index[:, :1]])
        faces = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], -1).reshape(-1, 4)
        self.points.append(points.reshape(-1, 3))
        self.uvs.append(
            np.zeros((rows * columns, 2)) if uv is None else np.broadcast_to(uv, (rows, columns, 2)).reshape(-1, 2)
        )
        self.marks.append(np.broadcast_to(np.asarray(mark, np.float32), (rows, columns, 3)).reshape(-1, 3))
        self.faces.append(faces[:, ::-1] if flip else faces)
        self.slots.append(np.full(len(faces), slot))
        self.count += rows * columns

    def shell(self, points: np.ndarray, thickness, uv, slots=(0, 0, 0), mark=(0.5, 0, 0), under=None) -> None:
        """A sheet with real thickness: the upper face, the lower face and the cut edges."""
        lower = points - normals(points) * (thickness if np.isscalar(thickness) else thickness[..., None])
        mark = np.broadcast_to(np.asarray(mark, np.float32), (*points.shape[:2], 3))
        uv = np.broadcast_to(uv, (*points.shape[:2], 2))
        self.grid(points, uv, slots[0], mark=mark)
        self.grid(lower, uv if under is None else under, slots[1], flip=True, mark=mark)
        for cut, flip in (
            ((slice(None), 0), True),
            ((slice(None), -1), False),
            ((0, slice(None)), False),
            ((-1, slice(None)), True),
        ):
            strip = np.stack([lower[cut], points[cut]])
            self.grid(strip, np.stack([uv[cut]] * 2), slots[2], flip=flip, mark=np.stack([mark[cut]] * 2))

    def link(self, collection, name: str, materials: list, matrix: Matrix | None = None) -> bpy.types.Object:
        # sin and exp may differ in the last bit between CPUs; rounding gives every worker the same mesh.
        points = (np.round(np.concatenate(self.points).astype(np.float64), 4) * 0.001).astype(np.float32)
        faces = np.concatenate(self.faces).astype(np.int32)
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(points))
        mesh.vertices.foreach_set("co", points.ravel())
        mesh.loops.add(faces.size)
        mesh.loops.foreach_set("vertex_index", faces.ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 4, dtype=np.int32))
        mesh.polygons.foreach_set("material_index", np.concatenate(self.slots).astype(np.int32))
        mesh.uv_layers.new(name="UVMap").data.foreach_set(
            "uv", np.concatenate(self.uvs)[faces.ravel()].astype(np.float32).ravel()
        )
        marks = np.concatenate(self.marks).astype(np.float32)
        mesh.attributes.new("mark", "FLOAT_COLOR", "POINT").data.foreach_set(
            "color", np.hstack([marks, np.ones((len(marks), 1), np.float32)]).ravel()
        )
        for material in materials:
            mesh.materials.append(material)
        mesh.update(calc_edges=True)
        mesh.shade_smooth()
        item = add(collection, name, mesh)
        if matrix is not None:
            item.matrix_world = matrix
        return item


def frames(path: np.ndarray, up=(0, 0, 1)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tangent, side and up vectors along a path."""
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.cross(np.broadcast_to(up, path.shape), tangent)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    return tangent, side, np.cross(tangent, side)


def tube(
    solid: Solid, path: np.ndarray, radius, sides: int = 10, slot: int = 0, mark=(0.5, 0, 0), up=(0, 0, 1)
) -> None:
    """A round cord along a path; the ends taper shut."""
    _, side, over = frames(path, up)
    radius = np.broadcast_to(radius, len(path)).astype(float).copy()
    radius[[0, -1]] *= 0.02
    turn = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rings = path[:, None] + radius[:, None, None] * (
        np.cos(turn)[None, :, None] * side[:, None] + np.sin(turn)[None, :, None] * over[:, None]
    )
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    uv = np.stack(np.broadcast_arrays(run[:, None], turn[None] / (2 * np.pi)), -1)
    solid.grid(rings, uv, slot, wrap=True, mark=mark)


def plate(size: tuple[float, float, float], radius: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Rings of a slab with rounded edges, x and y centred and z from 0. Returns points and uv in millimetres."""
    w, h, t = size
    radius = min(radius, t / 2 - 0.01)
    arc = np.linspace(0, np.pi / 2, 5)
    ends = [(h / 2 - radius + radius * np.sin(a), radius * (1 - np.cos(a))) for a in arc]
    ends += [(h / 2, inset) for inset in np.linspace(radius, t / 2 - 0.02, 4)[1:]]
    ys = np.linspace(-1, 1, max(4, int((h - 2 * radius) / step))) * (h / 2 - radius)
    stations = [(-y, i) for y, i in reversed(ends[1:])] + [(y, 0.0) for y in ys] + ends[1:]
    flat = np.linspace(-1, 1, max(4, int((w - 2 * radius) / step)))
    rings = []
    for y, inset in stations:
        r, a, b = max(radius - inset, 0.0), w / 2 - inset, t / 2 - inset
        corner = [(a - r + r * np.sin(q), b - r + r * np.cos(q)) for q in arc]
        top = [(x * (a - r), b) for x in flat]
        right = [*corner[1:-1], (a, b - r), (a, r - b), *[(x, -z) for x, z in reversed(corner[1:-1])]]
        bottom = [(x, -z) for x, z in reversed(top)]
        rings.append([(x, y, z + t / 2) for x, z in [*top, *right, *bottom, *[(-x, -z) for x, z in right]]])
    rings = np.array(rings)
    return rings, rings[..., :2]


# --- materials ---------------------------------------------------------------------------------------------


class Shade:
    """A Principled material with short names for the nodes this part uses. Colours are linear RGB."""

    def __init__(self, name: str, **inputs):
        self.material, self.shader = principled(name, **inputs)
        self.tree = self.material.node_tree
        self.output = next(n for n in self.tree.nodes if n.type == "OUTPUT_MATERIAL")

    def put(self, socket, value) -> None:
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        elif isinstance(value, tuple) and len(value) == 3 and len(socket.default_value) == 4:
            socket.default_value = (*value, 1)
        else:
            socket.default_value = value

    def node(self, kind: str, settings: dict | None = None, out: int = 0, **inputs):
        node = self.tree.nodes.new(f"ShaderNode{kind}")
        for key, value in (settings or {}).items():
            setattr(node, key, value)
        for key, value in inputs.items():
            self.put(node.inputs[int(key[1:]) if key[0] == "i" and key[1:].isdigit() else key.replace("_", " ")], value)
        return node.outputs[out]

    def set(self, **inputs) -> None:
        for key, value in inputs.items():
            self.put(self.shader.inputs[key.replace("_", " ")], value)

    def mix(self, factor, a, b, blend: str = "MIX"):
        return self.node("Mix", {"data_type": "RGBA", "blend_type": blend}, 2, i0=factor, i6=a, i7=b)

    def math(self, operation: str, a, b=0.0):
        return self.node("Math", {"operation": operation}, i0=a, i1=b)

    def span(self, value, low: float, high: float, to_low: float = 0.0, to_high: float = 1.0):
        return self.node(
            "MapRange", {"interpolation_type": "SMOOTHSTEP"}, i0=value, i1=low, i2=high, i3=to_low, i4=to_high
        )

    def noise(self, millimetres: float, detail: float = 4, rough: float = 0.55, where=None, stretch=None):
        where = where or self.where()
        if stretch:
            where = self.node("Mapping", Vector=where, Scale=stretch)
        return self.node("TexNoise", Vector=where, Scale=1000 / millimetres, Detail=detail, Roughness=rough)

    def where(self):
        return self.node("TexCoord", out=3)

    def uv(self, axis: int | None = None):
        uv = self.node("TexCoord", out=2)
        return uv if axis is None else self.node("SeparateXYZ", out=axis, i0=uv)

    def mark(self, channel: int | None = None):
        colour = self.node("VertexColor", {"layer_name": "mark"})
        return colour if channel is None else self.node("SeparateColor", out=channel, i0=colour)

    def picture(self, picture, vector=None, out: int = 0):
        return self.node("TexImage", {"image": picture, "extension": "EXTEND"}, out, Vector=vector or self.uv())

    def bump(self, height, millimetres: float, normal=None):
        inputs: dict = {"Height": height, "Distance": millimetres / 1000}
        if normal:
            inputs["Normal"] = normal
        return self.node("Bump", **inputs)

    def through(self, share, colour, normal=None) -> None:
        """Let `share` of the light pass, as thin skin, horn and feather do."""
        inputs = {"Color": colour}
        if normal:
            inputs["Normal"] = normal
        sheet = self.node("BsdfTranslucent", **inputs)
        mixed = self.node("MixShader", i0=share, i1=self.shader.outputs[0], i2=sheet)
        self.tree.links.new(mixed, self.output.inputs["Surface"])


def page_material(name: str, colour, data, share: float = 0.42) -> bpy.types.Material:
    s = Shade(name, Specular_IOR_Level=0.22)
    skin, maps_ = s.picture(colour), s.picture(data)
    relief, rough, thin = (s.node("SeparateColor", out=i, i0=maps_) for i in range(3))
    grain = s.bump(s.noise(0.5, 3), 0.010)
    normal = s.bump(relief, 0.10, grain)
    s.set(Base_Color=skin, Roughness=rough, Normal=normal)
    lit = s.mix(1.0, skin, (1.0, 0.84, 0.60), "MULTIPLY")
    s.through(s.math("MULTIPLY", thin, share / 0.55), lit, normal)
    return s.material


def block_material(name: str, low, high) -> bpy.types.Material:
    """Leaves under the open page. Mark: tint, grime; the uv holds millimetres from the gutter and the tail."""
    s = Shade(name, Specular_IOR_Level=0.3)
    tint = s.mix(s.mark(0), low, high)
    cloud = s.span(s.noise(14, 5), 0.3, 0.7)
    tint = s.mix(s.math("MULTIPLY", cloud, 0.35), tint, (0.40, 0.29, 0.16))
    grime = s.math("MULTIPLY", s.mark(1), s.span(s.noise(5, 5), 0.25, 0.7, 0.35, 1.0))
    s.set(Base_Color=s.mix(grime, tint, (0.13, 0.085, 0.045)), Roughness=0.62, Normal=s.bump(s.noise(1.1, 4), 0.03))
    s.through(0.18, s.mix(1.0, tint, (1.0, 0.8, 0.55), "MULTIPLY"))
    return s.material


def leather(name: str, dark, light, tooling=None, depth: float = 0.55) -> bpy.types.Material:
    """Calf or tawed skin over boards. Mark: tint, wear, dirt."""
    s = Shade(name, Specular_IOR_Level=0.22)
    broad, middle, fine = s.noise(60, 5), s.noise(7, 6, 0.6), s.noise(0.9, 4)
    skin = s.mix(s.span(broad, 0.3, 0.7), dark, light)
    skin = s.mix(s.span(middle, 0.35, 0.75, 0, 0.55), skin, tuple(0.45 * c for c in dark))
    pebble = s.node("TexVoronoi", {"feature": "DISTANCE_TO_EDGE"}, Vector=s.where(), Scale=900.0)
    pebble = s.span(pebble, 0.0, 0.25)
    creases = s.span(s.noise(16, 6, 0.7, stretch=(1, 0.35, 1)), 0.47, 0.53)
    height = s.math("ADD", s.math("MULTIPLY", pebble, 0.35), s.math("MULTIPLY", fine, 0.5))
    normal = s.bump(height, 0.05, s.bump(middle, 0.22, s.bump(creases, 0.05)))
    if tooling:
        pressed = s.node("SeparateColor", out=0, i0=s.picture(tooling))
        normal = s.bump(s.math("MULTIPLY", pressed, -1.0), depth, normal)
        skin = s.mix(s.math("MULTIPLY", pressed, 0.85), skin, tuple(0.2 * c for c in dark))
    patches = s.span(s.noise(14, 5, 0.6), 0.36, 0.62, 0.15, 1.0)
    rub = s.math(
        "MULTIPLY", s.math("MULTIPLY", s.mark(1), patches), s.span(s.noise(1.3, 5, 0.7), 0.36, 0.60, 0.35, 1.0)
    )
    scuffs = s.math("MULTIPLY", s.span(s.noise(24, 8, 0.72), 0.60, 0.70), 0.3)
    rub = s.math("MAXIMUM", rub, scuffs)
    if tooling:
        rub = s.math("MULTIPLY", rub, s.math("SUBTRACT", 1.0, s.math("MULTIPLY", pressed, 0.7)))
    skin = s.mix(rub, skin, tuple(1.45 * c + 0.012 for c in light))
    dust = s.math("MULTIPLY", s.mark(2), s.span(s.noise(2.2, 5), 0.3, 0.7, 0.4, 1.0))
    skin = s.mix(s.math("MULTIPLY", dust, 0.6), skin, (0.17, 0.135, 0.095))
    rough = s.mix(rub, s.span(middle, 0.25, 0.75, 0.31, 0.46), (0.5, 0.5, 0.5))
    s.set(Base_Color=skin, Roughness=rough, Normal=normal)
    return s.material


def brass() -> bpy.types.Material:
    s = Shade("Old brass", Metallic=1.0)
    tarnish = s.span(s.noise(6, 7, 0.65), 0.30, 0.62, 0.15, 1.0)
    tarnish = s.math("MAXIMUM", s.math("MULTIPLY", tarnish, 0.75), s.mark(2))
    s.set(
        Base_Color=s.mix(tarnish, (0.70, 0.50, 0.21), (0.11, 0.07, 0.035)), Roughness=s.span(tarnish, 0, 1, 0.27, 0.62)
    )
    s.set(Normal=s.bump(s.noise(0.7, 5), 0.012, s.bump(s.noise(4, 3), 0.12)))
    return s.material


def endband_material() -> bpy.types.Material:
    """Plain linen and faded madder thread, chosen by the mark's first channel."""
    s = Shade("Endband", Roughness=0.75, Specular_IOR_Level=0.3)
    tint = s.mix(s.mark(0), (0.47, 0.39, 0.26), (0.30, 0.065, 0.04))
    tint = s.mix(s.span(s.noise(4, 5), 0.4, 0.75, 0, 0.6), tint, (0.12, 0.08, 0.05))
    s.set(Base_Color=tint, Normal=s.bump(s.noise(0.5, 3), 0.05))
    return s.material


def iron() -> bpy.types.Material:
    """Mark: x is 1 on the whetted edge."""
    s = Shade("Knife steel", Metallic=1.0)
    patina = s.span(s.noise(5, 8, 0.7), 0.3, 0.7)
    dull = s.mix(patina, (0.20, 0.19, 0.18), (0.06, 0.05, 0.045))
    bright = s.mark(0)
    streaks = s.noise(1.2, 3, stretch=(0.08, 1, 1))
    s.set(
        Base_Color=s.mix(bright, dull, (0.52, 0.50, 0.47)),
        Roughness=s.mix(bright, s.span(patina, 0, 1, 0.34, 0.62), s.span(streaks, 0.3, 0.7, 0.18, 0.34)),
    )
    s.set(Normal=s.bump(streaks, 0.008, s.bump(s.noise(2.5, 6), 0.05)))
    return s.material


def plain(
    name: str,
    colour,
    other,
    rough: float,
    cell: float = 6,
    relief: float = 0.05,
    thin: float = 0.0,
    specular: float = 0.45,
    stretch=None,
) -> bpy.types.Material:
    """Two colours clouded together, with dirt from the mark's third channel."""
    s = Shade(name, Specular_IOR_Level=specular)
    cloud = s.span(s.noise(cell, 6, 0.6, stretch=stretch), 0.3, 0.7)
    tint = s.mix(cloud, colour, other)
    tint = s.mix(s.mark(2), tint, tuple(0.12 * c for c in other))
    normal = s.bump(s.noise(cell / 6, 5, stretch=stretch), relief)
    s.set(Base_Color=tint, Roughness=s.span(cloud, 0, 1, rough - 0.06, rough + 0.08), Normal=normal)
    if thin:
        s.through(thin, tint, normal)
    return s.material


def stoneware() -> bpy.types.Material:
    """Siegburg clay with a thin ash glaze flashed brown; the third mark channel is dried ink."""
    s = Shade("Stoneware", Specular_IOR_Level=0.5)
    flash = s.span(s.noise(38, 4), 0.36, 0.62)
    clay = s.mix(flash, (0.185, 0.150, 0.110), (0.150, 0.074, 0.035))
    specks = s.span(s.noise(1.1, 2), 0.66, 0.74)
    clay = s.mix(s.math("MULTIPLY", specks, 0.75), clay, (0.07, 0.04, 0.025))
    ink = s.mark(2)
    clay = s.mix(ink, clay, (0.018, 0.014, 0.013))
    glaze = s.span(s.noise(20, 5), 0.35, 0.65, 0.26, 0.5)
    s.set(Base_Color=clay, Roughness=s.mix(ink, glaze, (0.33, 0.33, 0.33)))
    s.set(Normal=s.bump(s.noise(0.8, 3), 0.03, s.bump(s.noise(6, 4), 0.12)))
    return s.material


def wax() -> bpy.types.Material:
    s = Shade("Sealing wax", Specular_IOR_Level=0.5, Subsurface_Weight=0.25, Subsurface_Scale=0.0012)
    s.set(Subsurface_Radius=(1.0, 0.18, 0.10))
    cloud = s.span(s.noise(5, 6, 0.65), 0.35, 0.7)
    tint = s.mix(cloud, (0.27, 0.020, 0.012), (0.135, 0.012, 0.010))
    tint = s.mix(s.math("MULTIPLY", s.mark(2), 0.75), tint, (0.055, 0.022, 0.016))
    tint = s.mix(s.math("MULTIPLY", s.mark(1), 0.35), tint, (0.40, 0.10, 0.07))
    s.set(Base_Color=tint, Roughness=s.span(s.noise(3, 6), 0.3, 0.7, 0.30, 0.52), Normal=s.bump(s.noise(0.9, 5), 0.03))
    return s.material


def feather(name: str, root, tip) -> bpy.types.Material:
    """Mark: x runs along the barb, y is a random tint per clump."""
    s = Shade(name, Specular_IOR_Level=0.3, Roughness=0.55)
    tint = s.mix(s.mark(0), root, tip)
    tint = s.mix(s.math("MULTIPLY", s.mark(1), 0.4), tint, (0.33, 0.29, 0.24))
    s.set(Base_Color=tint)
    s.through(0.3, tint)
    return s.material


# --- the open book -----------------------------------------------------------------------------------------

PLACE = Matrix.Translation((-0.425, -0.047, 0.80)) @ Matrix.Rotation(np.radians(10), 4, "Z")
BOARD, GUTTER, SKIN = 8.4, 15.6, 0.22
# Samples along the last 8 mm of a leaf, spaced evenly around its rounded corners.
CORNER = LEAF_W - 8 + 8 * np.sin(np.linspace(0, np.pi / 2, 11))


class Side:
    """The leaves on one side of the opening, built from the board up. Heights are functions of s, the
    distance along the leaf from the fold, and y, the distance from the tail."""

    def __init__(self, sign: int, count: int, seed: int):
        self.sign, self.count, self.rng = sign, count, np.random.default_rng(seed)
        self.s = np.concatenate(
            [
                np.linspace(0, 45, 26, endpoint=False),
                np.linspace(45, 180, 14, endpoint=False),
                np.linspace(180, LEAF_W - 8, 6, endpoint=False),
                CORNER,
            ]
        )
        self.y = np.linspace(0, LEAF_H, 84)
        self.thick = count * 0.35
        self.common = self.cockle(self.s, self.y, 2.4)
        self.z = np.full((len(self.y), len(self.s)), BOARD)
        self.solid = Solid()

    def cockle(self, s, y, size: float) -> np.ndarray:
        """Skin keeps the shape of the animal: broad buckles inside, tight ripples along the free edges."""
        rng, shape = self.rng, (len(y), len(s))
        fs, fy = np.linspace(0, LEAF_W, int(LEAF_W)), np.linspace(0, LEAF_H, int(LEAF_H))
        gs, gy = np.meshgrid(fs, fy)
        head, tail, fore = np.exp(-(LEAF_H - gy) / 30), np.exp(-gy / 30), np.exp(-(LEAF_W - gs) / 28)
        wave = (0.30 + 0.5 * (head + tail + fore)) * noise(gs.shape, (75, 55), rng, 2)
        wave += 0.85 * (head + tail) * noise(gs.shape, (80, 27), rng) + 0.8 * fore * noise(gs.shape, (30, 80), rng)
        wave *= ramp(0, 40, gs) * size * 0.6
        rows = np.stack([np.interp(y, fy, wave[:, i]) for i in range(wave.shape[1])], 1)
        return np.stack([np.interp(s, fs, row) for row in rows]).reshape(shape)

    def rest(self, s: np.ndarray, t: float) -> np.ndarray:
        """Height of an ideal leaf at the fraction t of the pile: out of the fold, over the swell, down to the edge."""
        flat = BOARD + self.thick * t
        swell = 5.2 * t * (s / 42) * np.exp(1 - s / 42)
        return flat + swell - (flat - BOARD - (GUTTER - BOARD) * t) * np.exp(-((s / 13) ** 1.2))

    def place(self, s, y, z, outline: int) -> np.ndarray:
        """Turn heights along the leaf into points. The leaf keeps its length, so a buckled leaf reaches less far."""
        rng = np.random.default_rng(outline)
        slope = np.gradient(z, s, axis=1)
        dx = np.sqrt(np.clip(1 - slope**2, 0.04, 1))
        x = np.concatenate([np.zeros((len(y), 1)), np.cumsum((dx[:, 1:] + dx[:, :-1]) / 2 * np.diff(s), axis=1)], 1)

        def edge(length: float, at: np.ndarray, spread: float) -> np.ndarray:
            steps = np.linspace(0, length, int(length))
            wander = noise((1, len(steps)), (9, 45), rng, 5)[0]
            return np.interp(at, steps, wander) * 0.65 + rng.normal(0, spread)

        x = x * (1 + (edge(LEAF_H, y, 1.1)[:, None] - 1.0) / LEAF_W)
        low, high = edge(LEAF_W, s, 1.2), LEAF_H + edge(LEAF_W, s, 1.2)
        radius = rng.uniform(3, 7)
        inset = radius - np.sqrt(np.clip(radius**2 - np.clip(s - (LEAF_W - radius), 0, None) ** 2, 0, None))
        low, high = low + inset * rng.uniform(0.8, 1.5), high - inset
        depth = low + (high - low) * (y[:, None] / LEAF_H) - LEAF_H / 2
        return np.stack([self.sign * x, depth, z], -1)

    def sheet(self, points, s, y, slots, mark, thickness: float = SKIN) -> None:
        uv = np.stack(np.broadcast_arrays(s[None] / LEAF_W, y[:, None] / LEAF_H), -1)
        under = uv
        if self.sign < 0:
            points, uv = points[:, ::-1], uv[:, ::-1] * [-1, 1] + [1, 0]
            under = under[:, ::-1]
        else:
            under = under * [-1, 1] + [1, 0]
        if np.ndim(mark) == 3 and self.sign < 0:
            mark = mark[:, ::-1]
        self.solid.shell(points, thickness, uv, slots, mark, under)

    def grime(self, s, y) -> np.ndarray:
        gs, gy = np.meshgrid(s, y)
        return np.clip(
            0.5 * np.exp(-(LEAF_W - gs) / 4) + 0.35 * np.exp(-gy / 3) + 0.35 * np.exp(-(LEAF_H - gy) / 4), 0, 0.7
        )

    def pile(self) -> None:
        """All leaves below the open page. Each rests on the one before and keeps some of its own shape."""
        for k in range(self.count):
            t = (k + 1) / self.count
            loose = 0.22 + 0.78 * t**3
            own = self.cockle(self.s, self.y, 0.7 + 0.9 * t**6)
            want = self.rest(self.s, t) + loose * self.common + (0.35 + 0.65 * t**4) * own
            self.z = np.maximum(self.z + SKIN * (0.72 + 0.28 * ramp(0, 25, self.s)), want)
            tint = np.clip(self.rng.normal(0.5, 0.27) + (0.12 if k // 2 % 2 else -0.12), 0, 1)
            mark = np.stack([np.full(self.z.shape, tint), self.grime(self.s, self.y), np.zeros(self.z.shape)], -1)
            points = self.place(self.s, self.y, self.z, 1000 * (self.sign + 2) + k)
            self.sheet(points, self.s, self.y, (0, 0, 1), mark)

    def below(self, s, y) -> np.ndarray:
        """Height of the pile on a finer grid."""
        rows = np.stack([np.interp(s, self.s, row) for row in self.z])
        return np.stack([np.interp(y, self.y, rows[:, i]) for i in range(rows.shape[1])], 1)


def fine_axes() -> tuple[np.ndarray, np.ndarray]:
    s = np.concatenate(
        [np.linspace(0, 40, 60, endpoint=False), np.linspace(40, LEAF_W - 8, 143, endpoint=False), CORNER]
    )
    return s, np.linspace(0, LEAF_H, 270)


def open_book(collection, pages: dict[str, bpy.types.Material]):
    """Boards, both piles of leaves, the two open pages and the sewing. Returns the right page's surface."""
    s, y = fine_axes()
    gs, gy = np.meshgrid(s, y)
    rng = np.random.default_rng(77)
    block = block_material("Leaves", (0.42, 0.31, 0.18), (0.67, 0.56, 0.39))
    rim = block_material("Cut skin", (0.25, 0.17, 0.09), (0.64, 0.52, 0.35))

    right = Side(1, 46, 11)
    right.pile()
    curl = 7 * np.exp(-((np.hypot(LEAF_W - gs, gy) / 34) ** 1.6)) + 2.5 * np.exp(
        -((np.hypot(LEAF_W - gs, LEAF_H - gy) / 45) ** 2)
    )
    ripple = right.cockle(s, y, 2.4)
    ripple += (0.16 * noise(gs.shape, (12, 10), rng, 2)) * ramp(4, 40, gs)
    z = np.maximum(right.below(s, y) + 0.3, right.rest(s, 1.0) + 1.1 * ramp(20, 120, gs) + ripple) + curl
    surface = right.place(s, y, z, 501)
    right.sheet(surface, s, y, (2, 0, 1), (0.6, 0.1, 0))
    right.solid.link(collection, "Ledger leaves right", [block, rim, pages["right"]], PLACE)

    left = Side(-1, 34, 12)
    left.pile()
    lift = 9 + 25 * (1 - gy / LEAF_H) ** 1.25 + 2.5 * np.sin(gy / 41)
    reach = 1.22 * gs / LEAF_W - 0.22 * (gs / LEAF_W) ** 3
    coarse, tail = np.meshgrid(left.s, left.y)
    rise = np.interp(tail, y, lift[:, 0]) * np.interp(coarse, s, reach[0])
    for k, share in enumerate((0.10, 0.24, 0.50)):
        left.z = np.maximum(left.z + 0.3, left.rest(left.s, 1.0) + share * rise + left.cockle(left.s, left.y, 1.5))
        left.sheet(left.place(left.s, left.y, left.z, 600 + k), left.s, left.y, (3, 0, 1), (0.5, 0.1, 0))
    z = left.below(s, y)
    ripple = left.cockle(s, y, 2.7) + 0.16 * noise(gs.shape, (12, 10), rng, 2) * ramp(4, 40, gs)
    z = np.maximum(z + 0.3, left.rest(s, 1.0) + lift * reach + ripple)
    left.sheet(left.place(s, y, z, 700), s, y, (2, 4, 1), (0.5, 0.1, 0))
    left.solid.link(
        collection, "Ledger leaves left", [block, rim, pages["left"], pages["under"], pages["under"]], PLACE
    )

    # Oak boards in worn calf, laced to the spine that bends up under the opening.
    calf = leather("Ledger calf", (0.072, 0.035, 0.017), (0.165, 0.088, 0.044))
    for sign in (-1, 1):
        cover = Solid()
        points, uv = plate((206, 304, 7.6), 2.6, 5)
        points = points + field(points, 45, 5 + sign, 3)[..., None] * [0.35, 0.35, 0.25]
        corner = np.exp(-((np.hypot(103 - abs(points[..., 0]), 152 - abs(points[..., 1])) / 16) ** 2))
        edge = np.maximum(ramp(100, 103, abs(points[..., 0])), ramp(148, 151.5, abs(points[..., 1])))
        wear = np.clip(edge * (0.3 + 0.45 * field(points, 22, 8 + sign, 3)) + corner, 0, 1)
        cover.grid(
            points + [sign * 111.5, 0, 0.35], uv, mark=np.stack([wear * 0 + 0.5, wear, 0.3 * (1 - wear)], -1), wrap=True
        )
        cover.link(collection, "Ledger board", [calf], PLACE)
    spine = Solid()
    q = np.linspace(-1, 1, 41)
    ys = np.linspace(-150, 150, 90)
    bands = np.asarray(sum(np.exp(-(((ys - b) / 4.5) ** 2)) for b in (-112, -56, 0, 56, 112)))
    hump = np.stack(
        np.broadcast_arrays(
            q[None] * 14,
            ys[:, None],
            (1.4 + (GUTTER - 8.5) * np.cos(q * np.pi / 2) ** 0.8)[None] - 1.5 * bands[:, None],
        ),
        -1,
    )
    spine.shell(hump, 1.3, (0, 0))
    spine.link(collection, "Ledger spine", [calf], PLACE)

    linen = plain("Linen thread", (0.52, 0.44, 0.31), (0.36, 0.28, 0.18), 0.8, 1.5, 0.04, stretch=(1, 0.3, 1))
    thread = Solid()
    stations = [-122, -112, -56, 0, 56, 112, 122]
    for a, b in pairwise(stations):
        run = np.linspace(a + 0.8, b - 0.8, 30)
        sag = np.clip(np.minimum(run - a - 0.8, b - 0.8 - run) / 2.5, 0, 1)
        path = np.column_stack([0.15 * np.sin(run / 5), run, GUTTER + 0.1 + 0.55 * sag])
        tube(thread, path, 0.36, 8)
    thread.link(collection, "Ledger sewing", [linen], PLACE)
    silk = Solid()
    for end in (-1, 1):
        across = np.linspace(-12, 12, 130)
        height = GUTTER - 1.7 - 6.2 * ramp(0, 12, abs(across))
        endband(silk, np.column_stack([across, np.full(130, end * (LEAF_H / 2 + 0.8)), height]), 1.8)
    silk.link(collection, "Ledger endbands", [endband_material()], PLACE)
    return surface


def endband(solid: Solid, path: np.ndarray, radius: float) -> None:
    """Coloured and plain thread wound by turns over a core."""
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    wound = ramp(-0.25, 0.25, np.sin(run * 2 * np.pi / 3.4))
    mark = np.repeat(np.column_stack([wound, 0 * wound, 0 * wound])[:, None], 12, 1)
    tube(solid, path, radius * (1 + 0.07 * np.sin(run * 2 * np.pi / 0.68)), 12, mark=mark)


def strap(collection) -> None:
    """The closing strap of the lower board lies on the bench, with its brass catch."""
    path = curve(np.array([[206.0, 2.2], [216, 2.6], [224, 1.6], [240, 0.9], [262, 1.1], [283, 0.8], [292, 0.8]]), 1.5)
    t = np.linspace(-1, 1, 15)
    sway = -46 - 14 * ramp(212, 292, path[:, 0]) * ((path[:, 0] - 206) / 80)
    crown = 2.1 - 0.9 * abs(t) ** 4
    points = np.stack(
        np.broadcast_arrays(
            path[:, :1],
            sway[:, None] + 8.5 * t[None] * (1 + 0.04 * np.sin(path[:, :1] / 6)),
            path[:, 1:] + crown[None] - 0.8,
        ),
        -1,
    )
    solid = Solid()
    points = np.swapaxes(points, 0, 1)
    uv = np.zeros((*points.shape[:2], 2))
    wear = np.broadcast_to((abs(t) ** 5)[:, None], points.shape[:2])
    solid.shell(
        points + field(points, 14, 9, 2)[..., None] * [0, 0.2, 0.15],
        1.5,
        uv,
        mark=np.stack([wear, wear, wear * 0 + 0.15], -1),
    )
    solid.link(
        collection, "Ledger strap", [leather("Strap leather", (0.062, 0.028, 0.013), (0.145, 0.074, 0.036))], PLACE
    )
    catch = Solid()
    points, uv = plate((19, 18.5, 1.5), 0.5, 0.5)
    x = points[..., 0] / 9.5
    points[..., 1] *= 1 - 0.55 * ramp(0.35, 1.0, x)
    points[..., 2] += 0.35 * np.cos(points[..., 0] * 1.3) ** 8 * (points[..., 2] > 0.8)
    catch.grid(points + field(points, 6, 4, 2)[..., None] * 0.05, uv, wrap=True)
    matrix = PLACE @ Matrix.Translation((0.290, -0.0608, 0.0018)) @ Matrix.Rotation(-0.2, 4, "Z")
    catch.link(collection, "Strap catch", [brass()], matrix)


# --- quill, ink and knife ----------------------------------------------------------------------------------


def quill(collection, surface: np.ndarray) -> None:
    """A goose feather trimmed for writing: x runs from the nib along the shaft, z up from the page."""
    rng = np.random.default_rng(31)
    length, twist = 262.0, np.radians(30)

    def axis(x):
        return np.stack(
            [x, 10 * (x / length) ** 2 - 3 * (x / length), 5.5 * np.sin(np.pi * x / length) ** 1.5 * (x / length)], -1
        )

    def thickness(x):
        return np.interp(x, [0, 25, 70, 110, 180, 240, length], [2.55, 2.75, 2.6, 1.9, 1.1, 0.5, 0.25])

    shaft = Solid()
    x = np.concatenate([np.linspace(0, 20, 70), np.linspace(20.6, length, 130)])
    centre, radius = axis(x), thickness(x)
    _, side, over = frames(centre)
    # The cut: a long scoop leaves half the barrel, then two shoulders run into the slit nib.
    half = np.interp(x, [0, 0.3, 5.0, 6.5, 9, 14, 18.5, 20], [0.11, 0.17, 0.42, 0.8, 1.25, 1.6, 2.6, np.pi])
    fan = np.linspace(-1, 1, 33)
    angle = half[:, None] * fan[None]
    rim = radius[:, None] * (1 + 0.02 * np.sin(5 * angle + x[:, None] / 40))
    outer = (
        centre[:, None]
        + (rim * np.sin(angle))[..., None] * side[:, None]
        + (rim * np.cos(angle))[..., None] * over[:, None]
    )
    wet = np.clip(ramp(19 + 3 * np.sin(4 * angle), 9, x[:, None]), 0, 1)
    slit = np.exp(-(((angle * radius[:, None]) / 0.09) ** 2)) * (x[:, None] < 11)
    shaft.shell(
        outer,
        np.minimum(0.45, radius * 0.6)[:, None] * np.ones_like(angle),
        (0, 0),
        mark=np.stack([0 * wet, 0 * wet, np.clip(0.93 * wet + slit, 0, 1)], -1),
    )

    vane = Solid()
    # The narrow side is stripped for the hand as far as the page reaches.
    for hand, width, start in ((-1, 9.0, 152.0), (1, 31.0, 82.0)):
        roots = np.arange(start, length - 1, 0.36)
        n = len(roots)
        clump = np.cumsum(rng.random(n) < 0.022)
        gather = rng.normal(0, 1, clump[-1] + 2)
        size = np.bincount(clump)
        place = (np.arange(n) - np.concatenate([[0], np.cumsum(size)])[clump]) / np.maximum(size[clump], 1) - 0.5
        along = (roots - start) / (length - start)
        reach = width * np.minimum(1, (along / 0.16 + 0.35)) * np.clip((1 - along) / 0.32, 0.12, 1) ** 0.6
        reach *= 1 + 0.03 * rng.normal(0, 1, n) + 0.03 * gather[clump]
        broken = rng.random(n) < 0.025
        reach[broken] *= rng.uniform(0.3, 0.8, broken.sum())
        lean = np.radians(np.interp(along, [0, 0.2, 1], [62, 48, 24])) + 0.045 * gather[clump] - 0.05 * place
        u = np.linspace(0, 1, 13)
        at = axis(roots)
        tangent, side, over = frames(at)
        side, over = side * np.cos(twist) + over * np.sin(twist), over * np.cos(twist) - side * np.sin(twist)
        angle = lean[:, None] - 0.42 * u[None] ** 1.5 + 0.02 * np.sin(u[None] * 7 + clump[:, None])
        step = reach[:, None] / 12
        forward = np.cumsum(np.cos(angle) * step, 1) - np.cos(angle[:, :1]) * step
        outward = np.cumsum(np.sin(angle) * step, 1) - np.sin(angle[:, :1]) * step + thickness(roots)[:, None] * 0.75
        rise = (
            -0.055 * outward**2 / 10 * (1 + 0.5 * gather[clump][:, None])
            + 0.15 * rng.normal(0, 1, (n, 1)) * u[None] ** 2
        )
        middle = (
            at[:, None]
            + forward[..., None] * tangent[:, None]
            + hand * outward[..., None] * side[:, None]
            + rise[..., None] * over[:, None]
        )
        half = np.interp(u, [0, 0.6, 0.93, 1], [0.34, 0.42, 0.42, 0.12])[None, :, None]
        blade = half * (tangent[:, None] * 0.93 + over[:, None] * 0.3)
        ribbon = np.stack([middle - blade, middle + blade], 2)
        tint = np.broadcast_to(
            np.clip(0.35 + 0.25 * gather[clump] + rng.normal(0, 0.12, n), 0, 1)[:, None, None], ribbon.shape[:3]
        )
        mark = np.stack([np.broadcast_to(u[None, :, None], tint.shape), tint, 0 * tint], -1)
        for barb, colours in zip(ribbon, mark, strict=True):
            vane.grid(barb, mark=colours)
    # Down left at the foot of the vane.
    for _ in range(70):
        root = axis(np.array([rng.uniform(78, 96)]))[0]
        turn = rng.uniform(0, 2 * np.pi)
        heading = np.array([0.5, np.cos(turn), 0.55 * abs(np.sin(turn))])
        t = np.linspace(0, 1, 12)[:, None]
        curlup = rng.normal(0, 3, 3) * t**2 + rng.normal(0, 1.2, 3) * np.sin(5 * t)
        path = root + heading * t * rng.uniform(5, 13) + curlup
        width = np.array([0, 0.09, 0.04])
        vane.grid(np.stack([path - width, path + width], 1), mark=(0.3, 0.2, 0))

    nib, tail = np.array([60.0, -98.0]), np.array([310.0, -38.0])
    heading = (tail - nib) / np.linalg.norm(tail - nib)
    line = nib + axis(x)[:, :1] * heading + axis(x)[:, 1:2] * [-heading[1], heading[0]]
    ground = np.full(len(x), 0.0)
    inside = (line[:, 0] > 2) & (line[:, 0] < surface[..., 0].max() - 0.5)
    for i in np.flatnonzero(inside):
        row = np.argmin(abs(surface[:, 100, 1] - line[i, 1]))
        ground[i] = np.interp(line[i, 0], surface[row, :, 0], surface[row, :, 2])
    # Lay the shaft on two contacts: the nib on the page and the highest ripple under the barrel.
    low = axis(x)[:, 2] - radius
    start = ground[0] - axis(x)[0, 2] - radius[0] * 0.98
    climb = max((ground[i] - low[i] - start) / x[i] for i in np.flatnonzero(inside & (x > 25)))
    basis = Matrix(
        (
            (heading[0], -heading[1], 0, nib[0] / 1000),
            (heading[1], heading[0], 0, nib[1] / 1000),
            (0, 0, 1, start / 1000),
            (0, 0, 0, 1),
        )
    )
    matrix = PLACE @ basis @ Matrix.Rotation(-np.arctan(climb), 4, "Y") @ Matrix.Rotation(np.radians(20), 4, "X")
    horn = Shade("Quill horn", Specular_IOR_Level=0.5)
    tone = horn.mix(
        horn.span(horn.noise(30, 4, stretch=(0.3, 1, 1)), 0.3, 0.7), (0.62, 0.55, 0.42), (0.47, 0.36, 0.215)
    )
    tone = horn.mix(horn.span(horn.noise(1.4, 4, stretch=(0.03, 1, 1)), 0.45, 0.7, 0, 0.5), tone, (0.30, 0.21, 0.12))
    tone = horn.mix(horn.mark(2), tone, (0.02, 0.015, 0.014))
    horn.set(Base_Color=tone, Roughness=0.33, Normal=horn.bump(horn.noise(1.0, 3, stretch=(0.06, 1, 1)), 0.03))
    horn.through(horn.math("MULTIPLY", horn.math("SUBTRACT", 1.0, horn.mark(2)), 0.38), tone)
    shaft.link(collection, "Quill shaft", [horn.material], matrix)
    vane.link(collection, "Quill vane", [feather("Goose vane", (0.66, 0.62, 0.55), (0.56, 0.52, 0.46))], matrix)


def lathe(profile: np.ndarray, sides: int) -> np.ndarray:
    """Rings (rows along the profile of radius and height) that face outwards when the profile climbs."""
    turn = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    return np.stack(
        np.broadcast_arrays(profile[:, :1] * np.cos(turn), profile[:, :1] * np.sin(turn), profile[:, 1:]), -1
    )


def ink_pot(collection) -> None:
    rng = np.random.default_rng(41)
    outline = [
        [0.1, 1.2],
        [12, 1.0],
        [18.5, 0.4],
        [20.2, 1.4],
        [20.0, 3.0],
        [22.5, 8],
        [25.6, 16],
        [26.2, 22],
        [24.4, 29],
        [20.0, 35],
        [17.0, 38.5],
        [16.6, 42],
        [18.2, 45.6],
        [19.2, 47.4],
        [18.6, 48.6],
        [17.0, 48.3],
        [15.0, 45],
        [13.8, 41],
        [16, 36],
        [21, 29],
        [21, 22],
    ]
    profile = curve(np.array(outline), 0.45)
    sides = 200
    points = lathe(profile, sides)
    turn = np.arctan2(points[..., 1], points[..., 0])
    z = points[..., 2]
    out = points * [1, 1, 0] / np.maximum(np.hypot(points[..., 0], points[..., 1]), 1e-6)[..., None]
    outside = (np.arange(len(profile)) < np.argmax(profile[:, 1]))[:, None]
    rills = 0.13 * np.sin(z * 2.1 + 0.4 * np.sin(turn) + field(points, 20, 3)) * ramp(4, 9, z) * outside
    swell = 0.55 * field(points, 30, 1, 2) + rills
    stain = ramp(44.8, 46.8, z + 0.9 * field(points, 7, 6, 2)) * 1.0 + (~outside) * 1.0
    drip = np.zeros_like(z)
    for heading, foot, width in (
        (-1.9, 17, 1.5),
        (-1.55, 33, 1.1),
        (-0.6, 38, 1.8),
        (-2.6, 40, 1.2),
        (0.4, 28, 1.3),
        (1.9, 36, 1.5),
        (-1.05, 42, 2.4),
    ):
        wander = heading + 0.05 * np.sin(z / 5 + heading * 9)
        across = np.angle(np.exp(1j * (turn - wander))) * np.hypot(points[..., 0], points[..., 1])
        broad = width * (0.62 + 0.5 * np.exp(-(((z - foot) / 2.2) ** 2)) + 0.35 * ramp(41, 46, z))
        body = np.exp(-((across / broad) ** 4)) * ramp(foot - 1.6, foot - 0.2, z) * outside
        drip = np.maximum(drip, body * (0.7 + 0.6 * np.exp(-(((z - foot) / 1.8) ** 2))))
    points = points + out * (swell + 0.40 * drip)[..., None]
    ink = np.clip(np.maximum(stain, ramp(0.25, 0.6, drip)), 0, 1)
    foot = np.exp(-z / 2.5) * outside * 0.35
    mark = np.stack([0 * z, 0 * z, np.maximum(ink * 0.97, foot)], -1)
    pot = Solid()
    pot.grid(points, wrap=True, mark=mark)
    matrix = Matrix.Translation((-0.098, -0.105, 0.7998)) @ Matrix.Rotation(rng.uniform(0, 0.3), 4, "Z")
    pot.link(collection, "Ink pot", [stoneware()], matrix)
    pool = Solid()
    disc = lathe(np.array([[21.4, 31.2], [20.6, 30.4], [15, 30.2], [0.1, 30.2]]), 60)
    pool.grid(disc, wrap=True)
    liquid = Shade("Ink", Base_Color=(0.010, 0.008, 0.009, 1), Roughness=0.08)
    pool.link(collection, "Ink pool", [liquid.material], matrix)


def penknife(collection) -> None:
    """A scribe's knife: short broad blade, brass collar, bone handle."""
    matrix = (
        Matrix.Translation((-0.411, -0.246, 0.8002))
        @ Matrix.Rotation(np.radians(17), 4, "Z")
        @ Matrix.Rotation(np.radians(0.3), 4, "Y")
    )
    x = np.linspace(0, 1, 90)
    back = 5.0 - 6.2 * ramp(0.45, 1.05, x) ** 1.5 + 0.12 * np.sin(x * 23)
    edge = (
        -5.6
        + 4.6 * ramp(0.62, 1.02, x) ** 2.2
        + 0.5 * np.sin(np.pi * np.clip(x / 0.6, 0, 1))
        + 0.10 * np.sin(x * 31 + 1)
    )
    thick = 1.15 * (1 - 0.55 * x)
    ring = [(0.0, 0.0), (0.12, 0.40), (0.55, 0.78), (0.92, 1.0), (1.0, 0.75)]
    ring = ring + [(v, -h) for v, h in reversed(ring[1:])]
    v, h = np.array(ring).T
    points = np.stack(
        np.broadcast_arrays(
            62 * x[:, None], edge[:, None] + (back - edge)[:, None] * v[None], thick[:, None] * h[None] + 3.4
        ),
        -1,
    )
    points[-1] = points[-1].mean(0)
    whet = np.broadcast_to(1 - ramp(0.10, 0.26, v)[None], points.shape[:2])
    blade = Solid()
    blade.grid(points, wrap=True, flip=True, mark=np.stack([whet, 0 * whet, 0 * whet], -1))
    blade.link(collection, "Penknife blade", [iron()], matrix)

    def grip(stations, sides: int = 96, power: float = 2.6) -> np.ndarray:
        turn = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        c, s = np.cos(turn), np.sin(turn)
        rim = (abs(c) ** power + abs(s) ** power) ** (-1 / power)
        if power > 5:
            facet = np.cos(np.pi / 8) / np.cos(turn % (np.pi / 4) - np.pi / 8)
            rim = 0.85 * facet + 0.15
        return np.array(
            [np.column_stack([np.full(sides, px), a * rim * c, 3.6 + b * rim * s]) for px, a, b in stations]
        )

    handle = Solid()
    along = np.linspace(0, 1, 330)
    rings = 0.45 * np.asarray(sum(np.exp(-(((82 * along - at) / 0.35) ** 2)) for at in (4.0, 5.6, 7.2, 74.0, 75.6)))
    taper = 0.35 * np.sin(along * 9 + 1) + 0.9 * np.exp(-(((along - 0.93) / 0.06) ** 2))
    stations = [(-1.0, 0.1, 0.1), (-1.0, 4.4, 3.2)]
    stations += [
        (-1.2 - 82 * t, 4.6 + 0.9 * np.sin(t * 2.6) + 0.5 * t + b - g, 3.3 + 0.35 * np.sin(t * 2.6) + 0.4 * b - g)
        for t, b, g in zip(along, taper, rings, strict=True)
    ]
    stations += [(-84.2, 5.6, 3.4), (-85.2, 4.0, 2.4), (-85.6, 0.1, 0.1)]
    points = grip(stations, power=8)
    points[..., 1] += 1.5 * np.sin((points[..., 0] + 1) / 85 * np.pi)
    points = points + field(points, 22, 8, 3)[..., None] * [0, 0.22, 0.18]
    dirt = (
        np.interp(-points[..., 0] - 1.2, 82 * along, rings) * 1.7
        + np.exp(-abs(points[..., 0] + 1.5) / 2.5) * 0.7
        + 0.25 * np.exp(-abs(points[..., 0] + 84) / 5)
    )
    handle.grid(points, wrap=True, flip=True, mark=np.stack([0 * dirt, 0 * dirt, np.clip(dirt, 0, 1)], -1))
    bone = plain("Bone", (0.62, 0.52, 0.35), (0.47, 0.34, 0.19), 0.36, 9, 0.05, 0.12, stretch=(0.12, 1, 1))
    handle.link(collection, "Penknife handle", [bone], matrix)
    collar = Solid()
    points = grip(
        [
            (2.2, 0.1, 0.1),
            (2.2, 5.0, 2.9),
            (1.8, 5.35, 3.45),
            (0.4, 5.45, 3.6),
            (0.0, 5.1, 3.4),
            (-0.4, 5.5, 3.65),
            (-3.2, 5.55, 3.7),
            (-3.6, 5.2, 3.45),
            (-3.7, 4.4, 3.0),
        ]
    )
    collar.grid(points + field(points, 5, 2, 2)[..., None] * 0.08, wrap=True, flip=True)
    for px in (-24, -62):
        pin = lathe(np.array([[1.35, -0.6], [1.3, 0.12], [0.9, 0.3], [0.05, 0.34]]), 20)
        collar.grid(pin + [px, 0.3, 7.35], wrap=True)
    collar.link(collection, "Penknife collar", [brass()], matrix)


def parings(collection) -> None:
    """Slips of horn from the last time the quill was cut."""
    rng = np.random.default_rng(52)
    horn = plain("Quill paring", (0.60, 0.50, 0.33), (0.47, 0.36, 0.20), 0.4, 4, 0.02, 0.35)
    slips = Solid()
    for px, py in (
        (-0.335, -0.262),
        (-0.318, -0.236),
        (-0.362, -0.287),
        (-0.300, -0.272),
        (-0.442, -0.290),
        (-0.386, -0.212),
    ):
        length, sweep, radius = rng.uniform(4, 11), rng.uniform(0.9, 2.2), rng.uniform(1.8, 2.5)
        a, b = np.linspace(-1, 1, 11), np.linspace(-1, 1, 12)
        width = np.sqrt(np.clip(1.02 - b**2, 0.01, 1))[:, None] * a[None] * sweep / 2
        shape = np.stack(
            [
                np.broadcast_to(b[:, None] * length / 2, width.shape),
                radius * np.sin(width),
                radius * (1 - np.cos(width)) + 0.35,
            ],
            -1,
        )
        turn = rng.uniform(0, 6.3)
        rotate = np.array([[np.cos(turn), np.sin(turn), 0], [-np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
        slips.shell(shape @ rotate + [px * 1000, py * 1000, 800], 0.3, (0, 0))
    slips.link(collection, "Quill parings", [horn])


# --- the sealed letter -------------------------------------------------------------------------------------


def device(size: int = 320) -> np.ndarray:
    """Relief of the goldsmiths' seal in 0..1: a covered cup on a shield inside a beaded legend."""
    rng = np.random.default_rng(61)
    dots = size / 30.0
    scribe = Scribe((size, size), dots, rng)
    middle = np.array([15.0, 15.0])

    def draw(lines, nib: float, angle: float = 20) -> None:
        for line in lines:
            scribe.load = 1.0
            scribe.pull([np.array(line, float) + middle], nib, 1.0, angle)

    shield = [[-5.2, 5.6], [-5.3, 0.5], [-3.9, -3.6], [0, -6.8], [3.9, -3.6], [5.3, 0.5], [5.2, 5.6]]
    draw([shield, [[-5.2, 5.6], [0, 5.3], [5.2, 5.6]]], 0.55)
    draw(
        [
            [[-2.3, 1.6], [-2.1, 0.2], [0, -0.9], [2.1, 0.2], [2.3, 1.6]],
            [[-2.5, 1.7], [2.5, 1.7]],
            [[0, -0.8], [0, -3.4]],
            [[-1.7, -3.7], [0, -3.2], [1.7, -3.7]],
            [[-0.8, -2.0], [0.8, -2.0]],
        ],
        0.85,
    )
    draw([[[-1.9, 2.2], [0, 3.5], [1.9, 2.2]], [[0, 3.5], [0, 4.3]]], 0.6)
    letters = "+ S IOHANNIS LOBNER GOLTSMID "
    glyphs = {**scribe.hands["cursive"], **scribe.hands["textura"]}
    for i, letter in enumerate(letters):
        if letter == " ":
            continue
        turn = np.pi / 2 - 2 * np.pi * i / len(letters)
        out, along = np.array([np.cos(turn), np.sin(turn)]), np.array([np.sin(turn), -np.cos(turn)])
        for stroke in glyphs[letter][2]:
            scribe.load = 1.0
            scribe.pull(
                [middle + out * 8.75 + (p[:, :1] - 0.45) * 1.35 * along + p[:, 1:] * 1.45 * out for p in stroke],
                0.42,
                1.0,
                np.degrees(turn) - 50,
            )
    scribe.flush()
    row, column = np.mgrid[0:size, 0:size] / dots - 15.0
    far, turn = np.hypot(row, column), np.arctan2(row, column)
    relief = np.clip(blur(np.minimum(scribe.black, 1), 1.6), 0, 1)
    beads = (
        np.clip(
            1 - (np.hypot(far - 12.6, 12.6 * (((turn * 64 / (2 * np.pi)) % 1) - 0.5) * 2 * np.pi / 64) / 0.55) ** 2,
            0,
            1,
        )
        ** 0.5
    )
    inner = np.clip(1 - ((far - 8.0) / 0.28) ** 2, 0, 1) ** 0.5
    return np.maximum(np.maximum(relief, 0.8 * beads), 0.7 * inner).astype(np.float32)


def letter_face(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The outside of the letter, 116 by 74 mm: address, old folds and soiling. Returns linear albedo and relief."""
    note = Scribe((592, 928), 8, rng)
    for i, line in enumerate(
        ("Dem ersamen vnd wisen meister", "Hansen Lobner goltsmid", "czu Nurmberg in der pinder gassen")
    ):
        note.write(line, 9 + 4 * i, 62 - 7.2 * i, 2.35, 0.52, 1.25, slant=0.16)
    row, column = np.mgrid[0 : note.black.shape[0], 0 : note.black.shape[1]].astype(np.float32) / 8
    soil = 0.5 + 0.5 * noise(row.shape, 22 * 8, rng, 5)
    folds = (
        np.exp(-(((column - 39 - 0.012 * row) / 0.5) ** 2))
        + np.exp(-(((column - 78 + 0.008 * row) / 0.5) ** 2))
        + 0.6 * np.exp(-(((row - 49 - 0.01 * column) / 0.45) ** 2))
    )
    thumbed = np.exp(-((np.hypot(column - 104, row - 12) / 15) ** 2)) + 0.7 * np.exp(
        -((np.hypot(column - 8, row - 20) / 12) ** 2)
    )
    dirt = (
        0.17 * ramp(-0.5, 1.6, soil)
        + 0.05 * noise(row.shape, 10, rng, 3)
        + 0.20 * thumbed * (0.6 + 0.4 * soil)
        + 0.38 * folds * (0.5 + 0.5 * np.clip(soil, 0, 1))
    )
    linear = np.array([0.63, 0.565, 0.43], np.float32) * np.exp(
        -dirt[..., None] * np.array([0.9, 1.15, 1.5], np.float32)
    )
    linear *= np.exp(
        -(note.black * (0.9 + 0.2 * noise(row.shape, 6, rng, 3)))[..., None] * np.array([1.75, 2.25, 2.9], np.float32)
    )
    relief = 0.5 + 0.12 * noise(row.shape, 5 * 8, rng, 4) - 0.35 * folds
    return linear, relief


def letter(collection) -> None:
    rng = np.random.default_rng(63)
    matrix = Matrix.Translation((-0.142, -0.196, 0.8003)) @ Matrix.Rotation(np.radians(-17), 4, "Z")
    width = 116.0
    linear, relief = letter_face(rng)
    front = picture("Letter front", encode(linear))
    creases = picture("Letter relief", np.repeat(relief[..., None], 3, -1), True)

    def paper(name: str, printed: bool) -> bpy.types.Material:
        s = Shade(name, Specular_IOR_Level=0.2, Roughness=0.8)
        tint = s.picture(front) if printed else (0.55, 0.48, 0.35)
        tint = s.mix(s.math("MULTIPLY", s.span(s.noise(1.6, 6, 0.7), 0.35, 0.75), 0.22), tint, (0.33, 0.26, 0.16))
        specks = s.span(s.noise(0.9, 2, stretch=(1, 0.3, 1)), 0.70, 0.76)
        tint = s.mix(s.math("MULTIPLY", specks, 0.5), tint, (0.20, 0.14, 0.08))
        tint = s.mix(s.mark(2), tint, (0.22, 0.155, 0.085))
        laid = s.node("TexWave", {"bands_direction": "Y"}, Vector=s.where(), Scale=250.0, Distortion=0.4)
        grain = s.bump(s.math("ADD", s.math("MULTIPLY", laid, 0.4), s.noise(0.8, 5)), 0.045)
        if printed:
            grain = s.bump(s.node("SeparateColor", out=0, i0=s.picture(creases)), 0.45, grain)
        s.set(Base_Color=tint, Normal=grain)
        s.through(0.12, tint, grain)
        return s.material

    packet = Solid()
    # One long sheet rolled up in thirds: the flap on top, back fold, under side, front fold, inner end.
    path = [
        [-15.5, 3.0],
        [-9, 2.7],
        [4, 3.0],
        [20, 3.3],
        [35.2, 2.9],
        [37.0, 1.6],
        [35.4, 0.25],
        [20, 0.15],
        [-20, 0.15],
        [-35.4, 0.25],
        [-37.0, 1.1],
        [-35.6, 1.55],
        [-30, 1.6],
        [-15, 1.7],
        [10, 1.5],
    ]
    path = curve(np.array(path, float), 1.0)
    xs = np.linspace(-width / 2, width / 2, 110)
    points = np.stack(np.broadcast_arrays(xs[None], path[:, :1], path[:, 1:]), -1).copy()
    height = ramp(0.2, 3.0, points[..., 2])
    points[..., 2] += height * (
        0.55 * field(points, 40, 1, 3)
        + 0.5 * np.exp(-(((abs(points[..., 0]) - width / 2) / 9) ** 2)) * (1 + field(points, 18, 2))
    )
    points[:9, :, 2] += np.linspace(1, 0, 9)[:, None] ** 2 * (0.7 + 0.9 * field(points[:9], 26, 21, 2))
    points[..., 0] *= 1 + 0.004 * field(points * [0, 1, 1], 14, 5, 3)
    points[..., 1] += 0.5 * field(points * [1, 0, 0], 30, 7, 4)
    dirt = 0.5 * np.exp(-(width / 2 - abs(points[..., 0])) / 1.6) + 0.45 * np.exp(
        -((abs(points[..., 1]) - 37) ** 2) / 1.2
    )
    dirt[:3] += 0.25
    uv = np.stack([points[..., 0] / width + 0.5, points[..., 1] / 74 + 0.5], -1)
    packet.shell(
        points,
        0.2,
        uv,
        mark=np.stack([0 * dirt, 0 * dirt, np.clip(dirt * (0.7 + 0.5 * field(points, 9, 4, 2)), 0, 0.8)], -1),
    )
    for z, w, d, shift in ((0.75, 113, 68, 0.6), (1.15, 114, 60, -2.4), (1.95, 112.5, 66, -1.5)):
        inner, uv = plate((w, d, 0.22), 0.1, 4)
        inner = inner + [shift * 0.3, shift, z]
        inner[..., 2] += 0.25 * field(inner, 30, int(w), 2)
        packet.grid(inner, uv, 1, wrap=True)
    packet.link(collection, "Letter", [paper("Letter outside", True), paper("Letter inside", False)], matrix)

    cord = Solid()
    line = np.linspace(-1, 1, 80)
    hemp = plain("Hemp cord", (0.40, 0.31, 0.19), (0.25, 0.18, 0.10), 0.85, 1.2, 0.08, stretch=(1, 3, 1))
    xs = line * (width / 2 + 0.4)
    # Snug around the folded edges and slack enough to vanish into the wax.
    over = 3.3 * ramp(0.94, 1.0, abs(line)) + 0.8 * ramp(0.3, 0.15, abs(line))
    path = np.column_stack(
        [xs, -9.5 + 0.8 * np.sin(line * 3), 3.95 + 0.25 * np.sin(line * 5) + 0.5 * abs(line) ** 6 - over]
    )
    tube(cord, path, 0.62 + 0.07 * np.sin(np.arange(80) * 1.9), 9)
    path = np.column_stack(
        [
            4 + 0.6 * np.sin(line * 4),
            line * 37.6,
            3.95 - 1.1 * ramp(-0.40, -0.52, line) - over * np.where(line < 0, 0.7, 1),
        ]
    )
    tube(cord, path, 0.60 + 0.07 * np.sin(np.arange(80) * 2.1), 9)
    cord.link(collection, "Letter cord", [hemp], matrix)
    wax_seal(collection, matrix, rng)


def wax_seal(collection, matrix: Matrix, rng: np.random.Generator) -> None:
    """A lump of wax pressed flat by the matrix, which leaves a raised rim, over the cords and the flap."""
    stamp = device()
    turn = np.linspace(0, 2 * np.pi, 420, endpoint=False)
    far = np.concatenate([np.linspace(0.02, 1, 130), 1 + 0.018 * np.arange(1, 12)])
    lobes = (
        16.6
        + 1.0 * np.sin(2 * turn + 0.6)
        + 0.8 * np.sin(3 * turn + 2.0)
        + 0.35 * np.sin(7 * turn)
        + 0.18 * np.sin(13 * turn + 1)
    )
    radius = far[:, None] * lobes[None]
    x, y = radius * np.cos(turn), radius * np.sin(turn)
    disc = 13.7
    column, row = ((v / 15 + 1) * 159.5 for v in (x * 0.98 + 0.9, y * 0.98 + 0.4))
    i, j = (np.clip(v, 0, 318).astype(int) for v in (row, column))
    fi, fj = np.clip(row, 0, 318.99) - i, np.clip(column, 0, 318.99) - j
    relief = (stamp[i, j] * (1 - fi) + stamp[i + 1, j] * fi) * (1 - fj) + (
        stamp[i, j + 1] * (1 - fi) + stamp[i + 1, j + 1] * fi
    ) * fj
    centre = np.hypot(x + 0.9, y + 0.4)
    pressed = ramp(disc + 0.35, disc - 0.25, centre)
    spread = np.clip((lobes[None] - radius) / 2.6, 0, 1)
    points = np.stack([x, y, 0 * x], -1)
    outer = 3.4 * np.sqrt(np.clip(1 - (1 - spread) ** 2, 0, 1)) + 0.35 * field(points, 9, 12, 2) * spread
    faded = 0.55 + 0.45 * ramp(-0.5, 0.4, field(points, 13, 14, 2))
    points[..., 2] = outer * (1 - pressed) + pressed * (
        1.55 + 0.75 * relief * faded + 0.05 * field(points, 3, 13, 2) + 0.03 * x
    )
    points[-11:, :, 2] = 0
    points[-10:, :, 2] -= np.linspace(0, 2.0, 10)[:, None]
    points[-11:, :, :2] = points[-12:-11, :, :2]
    hollow = pressed * (1 - ramp(0.1, 0.6, relief))
    dust = np.clip(0.55 * hollow * (0.6 + 0.5 * field(points, 6, 15, 2)), 0, 1)
    seal = Solid()
    seal.grid(
        points,
        wrap=True,
        flip=True,
        mark=np.stack(
            [0 * dust, ramp(0.6, 1.0, relief * faded) * pressed + (1 - pressed) * ramp(2.4, 3.2, points[..., 2]), dust],
            -1,
        ),
    )
    # Two drops that fell beside the seal.
    for px, py, r in ((25, 9, 2.0), (-23, 8, 1.2), (21.5, 13.5, 0.8)):
        drop = lathe(
            np.array([[r * 1.02, -0.4], [r, 0.1], [r * 0.85, r * 0.3], [r * 0.5, r * 0.42], [0.02, r * 0.45]]), 24
        )
        seal.grid(drop + [px, py, 0], wrap=True)
    place = (
        matrix
        @ Matrix.Translation((0.004, -0.0095, 0.0033))
        @ Matrix.Rotation(0.35 + rng.uniform(-0.1, 0.1), 4, "Z")
        @ Matrix.Rotation(0.02, 4, "X")
    )
    seal.link(collection, "Wax seal", [wax()], place)


# --- the closed books --------------------------------------------------------------------------------------


def tooling(
    name: str, w: float, h: float, t: float, seed: int, stamps: bool = True, dots: float = 5
) -> bpy.types.Image:
    """Blind tooling over the opened-out cover: lower board, spine, upper board. White is pressed in."""
    rng = np.random.default_rng(seed)
    length = 2 * w + t
    scribe = Scribe((int(h * dots), int(length * dots)), dots, rng)

    def fillet(a, b, gaps=(-1.1, 0, 1.1)) -> None:
        a, b = np.array(a, float), np.array(b, float)
        across = np.array([a[1] - b[1], b[0] - a[0]]) / np.hypot(*(b - a))
        for gap in gaps:
            wobble = rng.normal(0, 0.18, (5, 2))
            line = a + (b - a) * np.linspace(0, 1, 5)[:, None] + across * gap + wobble
            scribe.load = 1.0
            scribe.pull([line], 0.72, 0.95, 45)

    row, column = np.mgrid[0 : int(h * dots), 0 : int(length * dots)].astype(np.float32) / dots
    flowers = np.zeros(row.shape, np.float32)

    def rosette(x: float, y: float, size: float) -> None:
        x, y, turn, force = x + rng.normal(0, 0.3), y + rng.normal(0, 0.3), rng.normal(0, 0.12), rng.uniform(0.65, 1)
        window = (
            slice(max(0, int((y - size) * dots)), int((y + size) * dots) + 1),
            slice(max(0, int((x - size) * dots)), int((x + size) * dots) + 1),
        )
        dx, dy = column[window] - x, row[window] - y
        far, angle = np.hypot(dx, dy) / size, np.arctan2(dy, dx) + turn
        petals = 0.62 + 0.24 * abs(np.cos(2.5 * angle))
        shape = ramp(0.95, 0.88, far) * (1 - 0.85 * ramp(petals + 0.05, petals - 0.05, far) * ramp(0.20, 0.27, far))
        flowers[window] = np.maximum(flowers[window], force * shape)

    for x0 in (0.0, w + t):
        for inset in (7, 24):
            box = [(x0 + inset, inset), (x0 + w - inset, inset), (x0 + w - inset, h - inset), (x0 + inset, h - inset)]
            for a, b in zip(box, box[1:] + box[:1], strict=True):
                fillet(a, b)
        if stamps:
            for along in np.arange(15.5, h - 8, 13):
                rosette(x0 + 15.5, along, 5)
                rosette(x0 + w - 15.5, along, 5)
            for along in np.arange(28.5, w - 24, 13):
                rosette(x0 + along, 15.5, 5)
                rosette(x0 + along, h - 15.5, 5)
        # A lattice of lozenges inside the frame with a stamp in each.
        inner_w, inner_h = w - 48, h - 48
        n = max(2, round(inner_w / 30))
        m = max(2, round(inner_h / 40))
        for i in range(-m, n):
            clip = []
            for flip in (False, True):
                a, b = np.array([i * inner_w / n, 0.0]), np.array([(i + m) * inner_w / n, inner_h])
                lo, hi = max(0, -a[0] / (b[0] - a[0])), min(1, (inner_w - a[0]) / (b[0] - a[0]))
                if hi - lo < 0.02:
                    continue
                p, q = a + (b - a) * lo, a + (b - a) * hi
                if flip:
                    p, q = p * [1, -1] + [0, inner_h], q * [1, -1] + [0, inner_h]
                clip.append((p, q))
            for p, q in clip:
                fillet(p + [x0 + 24, 24], q + [x0 + 24, 24], (-0.6, 0.6))
        for i in range(2 * n + 1):
            for j in range(2 * m + 1):
                if (i + j) % 2 and 0 < i < 2 * n and 0 < j < 2 * m:
                    rosette(x0 + 24 + i * inner_w / n / 2, 24 + j * inner_h / m / 2, 4.2)
    bands = [h * f for f in (0.18, 0.39, 0.61, 0.82)]
    for band in bands:
        for off in (-6.5, 6.5):
            fillet((w - 4, band + off), (w + t + 4, band + off), (0,))
    scribe.flush()
    pressed = np.clip(np.maximum(np.minimum(scribe.black, 1), flowers), 0, 1)
    pressed *= 0.72 + 0.35 * noise(pressed.shape, 30 * dots, rng, 3)
    return picture(name, np.repeat(blur(pressed, 0.8)[..., None], 3, -1), True)


def label_material(name: str, lines: tuple[str, ...], seed: int) -> bpy.types.Material:
    """A strip of skin glued to a spine, with a title in book hand and a line below in cursive."""
    rng, dots = np.random.default_rng(seed + 40), 10
    pen = Scribe((22 * dots, 40 * dots), dots, rng)
    size = 5.6 * min(1, 34 / pen.measure(lines[0], 5.6, "textura"))
    pen.write(lines[0], 3, 11.5, size, size * 0.2, 1.1, "textura", 0.0, False, 42)
    for i, line in enumerate(lines[1:]):
        pen.write(line, 4, 4.5 - 5 * i, 2.5, 0.55, 1.1)
    worn = 0.75 + 0.35 * noise(pen.black.shape, 5 * dots, rng, 4)
    skin = np.array([0.50, 0.395, 0.25], np.float32) * (1 + 0.12 * noise(pen.black.shape, 9 * dots, rng, 5))[..., None]
    skin = skin * np.exp(-(1.7 * pen.black * worn)[..., None] * np.array([1.75, 2.25, 2.9], np.float32))
    s = Shade(name, Specular_IOR_Level=0.3, Roughness=0.6)
    s.set(Base_Color=s.mix(s.mark(2), s.picture(picture(name, encode(skin))), (0.10, 0.06, 0.03)))
    s.set(Normal=s.bump(s.noise(1.0, 5), 0.05, s.bump(s.noise(6, 3), 0.25)))
    return s.material


def spine_label(collection, name: str, lines, matrix: Matrix, seed: int, patch: np.ndarray, lift: np.ndarray) -> None:
    """Glue a titled strip over `patch`, a piece of the cover's grid; `lift` points away from the book."""
    inner = [np.minimum(np.arange(n), np.arange(n)[::-1]) for n in patch.shape[:2]]
    rim = np.minimum(inner[0][:, None], inner[1][None])
    soil = np.clip((0.75 * np.exp(-rim / 1.3) + 0.25) * (0.6 + 0.4 * field(patch, 12, seed + 30, 3)), 0, 0.85)
    across, up = (np.linspace(0, 1, n) for n in patch.shape[:2])
    uv = np.stack(np.broadcast_arrays(1 - across[:, None], up[None]), -1)
    # Cut by eye: the edges wander and one corner has come off.
    wander = 0.9 * field(patch * [0, 1, 1], 14, seed + 31, 3) * np.exp(-rim / 3)
    patch = patch + np.stack([0 * wander, wander, 0.5 * wander], -1)
    torn = np.hypot(across[:, None] * 40, (1 - up[None]) * 22)
    patch[..., 1] += np.clip(5 - torn, 0, None) * 0.8
    glued = Solid()
    glued.shell(patch + lift * 0.35, 0.35, uv, mark=np.stack([0 * soil, 0 * soil, soil], -1))
    glued.link(collection, f"{name} label", [label_material(f"{name} label", lines, seed)], matrix)


def book_leaves(collection, name: str, size, board: float, joint: float, matrix: Matrix, seed: int, rng) -> None:
    """The boards, the leaves that show on three sides, and the endbands."""
    w, h, t = size
    # Each leaf is cut a little differently; the boards have skin pasted down inside.
    block = Solid()
    for z in (1.6, t - board + 0.2):  # deep enough that the dented skin never sinks below them
        slab, _ = plate((w - joint - 4.5, h - 4.5, board - 1.8), 1.6, 9)
        block.grid(slab + [(w + joint) / 2, 0, z], wrap=True, mark=(0.35, 0.3, 0))
    leaves = int((t - 2 * board) / 0.42)
    walk = np.concatenate([np.linspace(0, 1, 26), 1 + np.linspace(0, 1, 40)[1:], 2 + np.linspace(0, 1, 26)[1:]])
    waves = [field(np.column_stack([walk * 60, 0 * walk, 0 * walk + k]), 24, seed + 9, 2) for k in range(3)]
    for k in range(leaves):
        level = k / max(leaves - 1, 1)
        gx, gy = w - 4.5 + rng.normal(0, 0.45) - 2.2 * np.sin(np.pi * level), h / 2 - 4.2 + rng.normal(0, 0.45)
        back = 1.5 - 6.0 * np.sqrt(max(0.0, 1 - (2 * level - 1) ** 2))
        px = np.where(walk < 1, back + (gx - back) * walk, np.where(walk < 2, gx, back + (gx - back) * (3 - walk)))
        py = np.where(walk < 1, -gy, np.where(walk < 2, -gy + 2 * gy * (walk - 1), gy))
        away = np.column_stack(
            [
                np.where((walk >= 1) & (walk <= 2), 1.0, 0.0),
                np.where(walk <= 1, -1.0, 0.0) + np.where(walk >= 2, 1.0, 0.0),
            ]
        )
        jitter = 0.35 * noise((1, len(walk)), (3, 14), rng, 3)[0]
        z = (
            board
            + 0.25
            + (t - 2 * board - 0.6) * level
            + 0.16 * waves[k % 3]
            + 0.10 * noise((1, len(walk)), (3, 9), rng)[0]
        )
        rim = np.column_stack([px + away[:, 0] * jitter, py + away[:, 1] * jitter])
        inside = rim - away * 12
        loops = [np.column_stack([p, z + dz]) for p, dz in ((inside, 0.14), (rim, 0.13), (rim, -0.13), (inside, -0.14))]
        tint = np.clip(rng.normal(0.45, 0.22), 0, 1)
        block.grid(np.array(loops), mark=(tint, 0.45, 0), flip=True)
    block.link(collection, f"{name} leaves", [bpy.data.materials["Leaves"]], matrix)
    silk = Solid()
    q = np.linspace(-1.35, 1.35, 150)
    for end in (-1, 1):
        across = np.column_stack(
            [0.6 - 5.6 * np.cos(q), np.full(150, end * (h / 2 - 3.4)), t / 2 + (t / 2 - 4.5) * np.sin(q) / np.sin(1.35)]
        )
        endband(silk, across, 1.9)
    silk.link(collection, f"{name} endbands", [bpy.data.materials["Endband"]], matrix)


def book_clasps(collection, name: str, size, matrix: Matrix, seed: int, places, metal) -> None:
    """Straps from the lower board that hook over pins on the upper one."""
    w, _, t = size
    for along in places:
        band = Solid()
        around = curve(
            np.array(
                [
                    [w - 14, -0.2],
                    [w - 2, -0.6],
                    [w + 1.6, 2],
                    [w + 2.6, t / 2],
                    [w + 1.6, t - 1],
                    [w - 2, t + 1.6],
                    [w - 15, t + 1.3],
                ],
                float,
            ),
            1.2,
        )
        q = np.linspace(-1, 1, 11)
        slab = np.stack(np.broadcast_arrays(around[None, :, 0], along + 6.5 * q[:, None], around[None, :, 1]), -1)
        slab = slab + field(slab, 9, seed + 20, 2)[..., None] * 0.15
        band.shell(
            slab,
            1.4,
            (0, 0),
            mark=np.stack(np.broadcast_arrays(0 * q[:, None], abs(q[:, None]) ** 4, 0.1 + 0 * around[None, :, 0]), -1),
        )
        band.link(
            collection, f"{name} strap", [leather(f"{name} strap", (0.045, 0.019, 0.009), (0.11, 0.050, 0.023))], matrix
        )
        catch = Solid()
        for x, long, z in ((w - 19, 17, t + 1.4), (w - 33, 13, t + 0.35)):
            points, uv2 = plate((long, 14.5, 1.3), 0.45, 1.2)
            q = points[..., 0] / long * 2
            points[..., 1] *= 1 - 0.4 * ramp(0.2, 1.0, -q) + 0.05 * np.cos(q * 8)
            points[..., 2] += 0.3 * np.cos(points[..., 0] * 1.1) ** 10 * (points[..., 2] > 0.7)
            catch.grid(points + field(points, 6, seed + 7, 2)[..., None] * 0.1 + [x, along, z], uv2, wrap=True)
        pin = lathe(np.array([[2.0, 0], [1.9, 3.0], [2.4, 3.6], [2.2, 4.6], [1.2, 5.2], [0.05, 5.3]]), 24)
        catch.grid(pin + [w - 27.5, along, t + 0.6], wrap=True)
        catch.link(collection, f"{name} clasp", [metal], matrix)


def book_bosses(collection, name: str, size, matrix: Matrix, seed: int, rng, metal) -> None:
    """Five domed bosses on the upper board, one mesh turned differently each time."""
    w, h, t = size
    knob = Solid()
    shape = curve(
        np.array(
            [
                [9.6, -0.8],
                [9.4, 0.5],
                [8.4, 0.9],
                [7.4, 1.0],
                [6.9, 1.6],
                [6.7, 3.0],
                [5.6, 5.4],
                [3.6, 6.9],
                [1.6, 7.4],
                [1.3, 7.9],
                [0.7, 8.2],
                [0.03, 8.3],
            ],
            float,
        ),
        0.35,
    )
    points = lathe(shape, 72)
    turn = np.arctan2(points[..., 1], points[..., 0])
    scallop = 1 + 0.07 * np.cos(8 * turn) * ramp(6.8, 9.4, np.hypot(points[..., 0], points[..., 1]))
    points = points * scallop[..., None] ** [1, 1, 0]
    points = (points + field(points, 5, seed + 11, 2)[..., None] * 0.17) * [0.74, 0.74, 0.62]
    grime = 0.9 * np.exp(-(((points[..., 2] - 0.7) / 0.35) ** 2))
    knob.grid(points, wrap=True, mark=np.stack([0 * grime, 0 * grime, grime], -1))
    for i, (x, y0) in enumerate(
        ((15.5, 15.5), (w - 15.5, 15.5), (15.5, h - 15.5), (w - 15.5, h - 15.5), (w / 2, h / 2))
    ):
        at = (
            matrix
            @ Matrix.Translation((x / 1000, (y0 - h / 2) / 1000, (t + 0.25) / 1000))
            @ Matrix.Rotation(rng.uniform(0, 6.3), 4, "Z")
            @ Matrix.Rotation(rng.normal(0, 0.03), 4, "X")
        )
        if i == 0:
            first = knob.link(collection, f"{name} boss", [metal], at)
        else:
            add(collection, f"{name} boss", first.data).matrix_world = at


def closed_book(
    collection,
    name: str,
    size,
    matrix: Matrix,
    seed: int,
    colours,
    tooled: bool,
    clasps=(),
    bosses: bool = False,
    label: tuple[str, ...] = (),
) -> None:
    """A bound book lying on its lower board. x runs from the spine to the fore-edge, y along the height."""
    w, h, t = size
    rng = np.random.default_rng(seed)
    board, round_, joint = 6.5, 2.4, 6.0
    # The skin's outline around the book, seen from the tail.
    arc = np.linspace(0, np.pi / 2, 7)[1:]
    fore_low = [
        (w - 7, board),
        (w - round_, board),
        *[(w - round_ + round_ * np.sin(a), board - round_ + round_ * np.cos(a)) for a in arc],
    ]
    fore_low += [(w - round_ + round_ * np.cos(a), round_ - round_ * np.sin(a)) for a in arc]
    lower = [(x, 0.0) for x in np.linspace(w - round_, joint, int(w / 3.5))[1:]]
    turn = np.linspace(-np.pi / 2, np.pi / 2, 41)[1:-1]
    spine = [
        (-2.0 - 6.5 * np.cos(a) ** 0.8 + joint * abs(np.sin(a)) ** 6, t / 2 + (t / 2 - 0.2) * np.sin(a)) for a in turn
    ]
    upper = [(x, t - z) for x, z in reversed(lower)]
    path = np.array([*fore_low, *lower, *spine, *upper, *[(x, t - z) for x, z in reversed(fore_low)]])
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    start, end = run[len(fore_low) - 1], run[-len(fore_low)]
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    outward = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    ends = [(h / 2 - round_ + round_ * np.sin(a), round_ * (1 - np.cos(a))) for a in np.linspace(0, np.pi / 2, 7)] + [
        (h / 2, inset) for inset in (3.4, 4.6, 5.8)
    ]
    ys = np.linspace(-1, 1, int(h / 1.6)) * (h / 2 - round_)
    stations = [(-y, i) for y, i in reversed(ends[1:])] + [(y, 0.0) for y in ys] + ends[1:]
    y, inset = np.array(stations).T
    points = np.stack(
        np.broadcast_arrays(
            path[None, :, 0] - inset[:, None] * outward[None, :, 0],
            y[:, None],
            path[None, :, 1] - inset[:, None] * outward[None, :, 1],
        ),
        -1,
    )
    direction = np.stack(np.broadcast_arrays(outward[None, :, 0], 0 * y[:, None], outward[None, :, 1]), -1)
    # Sewing supports stand under the skin of the spine and run a little way into the boards.
    on_spine = np.exp(-((np.clip(abs(run - (start + end) / 2) - t / 2 - 1, 0, None) / 6) ** 2))
    bands = sum(np.exp(-(((y - h * (f - 0.5)) / 3.4) ** 4)) for f in (0.18, 0.39, 0.61, 0.82))
    bulge = 3.4 * bands[:, None] * on_spine[None] * ramp(0, 7, points[..., 2])
    rough = 0.55 * field(points, 60, seed, 3) + 0.16 * field(points, 9, seed + 1, 2)
    corner = np.exp(-((np.hypot(w - points[..., 0], h / 2 - abs(points[..., 1])) / 7) ** 2))
    points = points + direction * (bulge + rough - 0.8 * corner * (1 + field(points, 5, seed + 2, 2)))[..., None]
    points[..., 1] -= np.sign(points[..., 1]) * corner * 0.9
    points[..., 2] = np.maximum(points[..., 2], 0)  # its weight presses the skin flat underneath
    uv = np.stack(np.broadcast_arrays((run[None] - start) / (end - start), y[:, None] / h + 0.5), -1)
    edges = np.clip(
        ramp(h / 2 - 3.5, h / 2 - 0.5, abs(points[..., 1]))
        + np.exp(-(((run - start) / 2.5) ** 2))
        + np.exp(-(((run - end) / 2.5) ** 2)),
        0,
        1,
    )
    wear = np.clip(0.75 * edges + 0.95 * bands[:, None] * on_spine[None] + 0.28 * on_spine[None] + 0.8 * corner, 0, 1)
    dust = (
        0.15 * ramp(t - 1.5, t, points[..., 2]) * (1 - wear)
        + 0.3 * np.exp(-((((bulge / 3.4) - 0.35) / 0.2) ** 2)) * on_spine[None]
    )
    cover = Solid()
    cover.grid(points, uv, mark=np.stack([0 * wear, wear, np.clip(dust, 0, 1)], -1), flip=False)
    tools = tooling(f"{name} tooling", w, h, end - start - 2 * w, seed + 5) if tooled else None
    cover.link(collection, name, [leather(name, *colours, tooling=tools)], matrix)
    if label:
        near, level = abs(run - (start + end) / 2) < 11, abs(y) < 20
        spine_label(collection, name, label, matrix, seed, points[level][:, near], direction[level][:, near])
    book_leaves(collection, name, size, board, joint, matrix, seed, rng)
    if clasps:
        book_clasps(collection, name, size, matrix, seed, clasps, brass())
    if bosses:
        book_bosses(collection, name, size, matrix, seed, rng, brass())


def closed_books(collection) -> None:
    def lay(x: float, y: float, z: float, turn: float, tip: float = 0.0, roll: float = 0.0) -> Matrix:
        return (
            Matrix.Translation((x, y, z))
            @ Matrix.Rotation(np.radians(turn), 4, "Z")
            @ Matrix.Rotation(np.radians(tip), 4, "Y")
            @ Matrix.Rotation(np.radians(roll), 4, "X")
        )

    # Spine towards the camera, fore-edge towards the camera, spine to the right.
    closed_book(
        collection,
        "Statutes",
        (168, 238, 52),
        lay(-0.752, 0.200, 0.8, 82),
        201,
        ((0.042, 0.017, 0.008), (0.105, 0.045, 0.020)),
        True,
        label=("Statuta", "der goltsmid"),
    )
    closed_book(
        collection,
        "Letter book",
        (142, 200, 40),
        lay(-0.775, 0.372, 0.8528, -97, 0.3, -0.4),
        202,
        ((0.050, 0.026, 0.012), (0.125, 0.066, 0.030)),
        True,
        clasps=(-52, 50),
    )
    closed_book(
        collection,
        "Prayer book",
        (92, 128, 30),
        lay(-0.705, 0.338, 0.8935, 208, 0.2, 0.5),
        203,
        ((0.026, 0.010, 0.008), (0.070, 0.024, 0.016)),
        True,
        bosses=True,
    )


def painted_pages() -> dict[str, bpy.types.Material]:
    """Write and paint the open left and right pages, and one more that shows under and through them."""
    left, right, under = written("left", 24, 26, 3), written("right", 30, 22, 4), written("under", 26, 24, 5, 5)
    rng = np.random.default_rng(8)
    blots(right, rng, ((118, 44, 1.5), (171, 71, 0.8), (64, 27, 0.6)))
    blots(left, rng, ((52, 33, 1.0), (148, 26, 0.7)))
    damp, flaw = ((212, 306, 56, 0.9),), ((140, 38), (149, 33), (158, 31.5), (169, 25))
    skins = {
        "left": leaf("Ledger left", 21, False, False, ((-14, 6, 52, 0.75),), page=left, behind=under, facing=right),
        "right": leaf("Ledger right", 22, True, True, damp, flaw, page=right, behind=under, facing=left),
        "under": leaf("Ledger under", 23, True, True, page=under, behind=under),
    }
    return {side: page_material(f"Ledger {side}", *maps) for side, maps in skins.items()}


def build(collection: bpy.types.Collection) -> None:
    surface = open_book(collection, painted_pages())
    strap(collection)
    quill(collection, surface)
    ink_pot(collection)
    penknife(collection)
    parings(collection)
    letter(collection)
    closed_books(collection)
