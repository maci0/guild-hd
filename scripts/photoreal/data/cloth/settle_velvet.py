"""Settle the velvet on the bench once and store the sheet for parts/cloth.py.

    python settle_velvet.py velvet.npz        (needs numpy, numba and scipy; one core, under a minute)

An XPBD sheet: warp and weft threads barely stretch, shear is soft, bending resists curvature. The areas where the
chalice, the coins and the purse stand are pinned flat. The sheet starts with more cloth than room between
them, so gravity and the surplus raise the rucks.
"""

import sys
import time

import numpy as np
from numba import njit
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

BACK, FRONT, LEFT = 0.12, -0.38, -0.04
WIDTH, LENGTH = 0.712, 0.840
GROUND = 0.8035  # the woven ground: 1.5 mm of pile brings the surface to 0.805
REST = 0.8030
WEIGHT = 0.42  # kilograms per square metre
BEND = 1.5e-5  # newton metres

# Where objects stand: distance function, then the shift and turn between sheet and bench.
ZONES: list[tuple[str, tuple[float, ...], tuple[float, float], float]] = [
    ("disc", (0.10, 0.02, 0.081), (0.000, 0.000), -2.0),
    ("box", (0.12, -0.256, 0.344, -0.06), (0.008, -0.010), 1.5),
    ("disc", (0.460, -0.170, 0.060), (0.026, -0.004), 2.5),
    # Coins that rolled out of the heap; the cloth under them moves with the heap's.
    ("disc", (0.079, -0.128, 0.017), (0.0086, -0.0060), 1.5),
    ("disc", (0.108, -0.106, 0.017), (0.0092, -0.0068), 1.5),
    ("disc", (0.193, -0.042, 0.025), (0.0108, -0.0090), 1.5),
    ("disc", (-0.05, -0.12, 0.004), (-0.016, -0.004), 0.0),
    ("disc", (-0.03, -0.42, 0.004), (-0.036, -0.046), 0.0),
    ("disc", (0.10, -0.42, 0.004), (-0.014, -0.050), 0.0),
    ("disc", (0.25, -0.45, 0.004), (0.014, -0.044), 0.0),
    ("disc", (0.42, -0.44, 0.004), (0.034, -0.026), 0.0),
    ("disc", (0.61, -0.40, 0.004), (0.036, -0.018), 0.0),
    ("disc", (0.60, -0.20, 0.004), (0.052, -0.007), 0.0),
    ("disc", (0.58, -0.04, 0.004), (0.070, -0.001), 0.0),
    ("disc", (0.60, 0.11, 0.004), (0.040, 0.004), 0.0),
    ("disc", (0.30, 0.13, 0.004), (0.020, 0.006), 0.0),
    ("disc", (-0.04, 0.10, 0.004), (-0.010, 0.004), 0.0),
]
PINNED = 6
# Seeds for the rucks: start and end on the bench, height, half width.
RUCKS = [
    ((0.17, 0.045), (0.44, 0.085), 0.014, 0.018),
    ((0.372, 0.02), (0.362, -0.30), 0.010, 0.013),
    ((0.535, 0.06), (0.575, -0.34), 0.018, 0.020),
]

# Soft forms under the sheet hold the broad folds up. Each is a path of (x, depth, height, reach). Below y = -0.37 the
# depth runs on down the front of the bench.
FORMS = [
    [
        (-0.12, -0.165, 0.010, 0.034),
        (-0.01, -0.212, 0.016, 0.038),
        (0.09, -0.275, 0.0200, 0.041),
        (0.20, -0.318, 0.0205, 0.040),
        (0.31, -0.345, 0.0155, 0.037),
        (0.38, -0.420, 0.008, 0.030),
    ],
    [(0.034, -0.090, 0.008, 0.022), (0.012, -0.140, 0.012, 0.028), (0.005, -0.215, 0.012, 0.034)],
    [(0.535, 0.085, 0.004, 0.026), (0.585, 0.062, 0.013, 0.030), (0.70, 0.020, 0.015, 0.030)],
    [(0.02, -0.34, 0.006, 0.030), (0.00, -0.42, 0.010, 0.034), (-0.03, -0.52, 0.010, 0.036)],
    [(0.50, -0.31, 0.003, 0.030), (0.52, -0.37, 0.010, 0.032), (0.54, -0.44, 0.007, 0.032)],
]
CELL, CORNER = 0.002, (-0.16, -0.62)


def heights():
    """Raster of the forms, over (depth, x) from CORNER."""
    x, s = np.meshgrid(CORNER[0] + np.arange(440) * CELL, CORNER[1] + np.arange(420) * CELL)
    high = np.zeros_like(x)
    for path in FORMS:
        path = np.array(path)
        smooth = PchipInterpolator(np.arange(len(path)), path)(np.linspace(0, len(path) - 1, 120))
        for px, ps, height, reach in smooth:
            high = np.maximum(high, height * np.maximum(0, 1 - ((x - px) ** 2 + (s - ps) ** 2) / reach**2) ** 2)
    return gaussian_filter(high, 2.5)


def distance(kind, shape, x, y):
    if kind == "disc":
        return np.maximum(np.hypot(x - shape[0], y - shape[1]) - shape[2], 0)
    dx = np.maximum(np.maximum(shape[0] - x, x - shape[2]), 0)
    dy = np.maximum(np.maximum(shape[1] - y, y - shape[3]), 0)
    return np.hypot(dx, dy)


def start(step):
    """World positions of the grid before it settles, and the pinned vertices."""
    nx, ny = round(WIDTH / step) + 1, round(LENGTH / step) + 1
    u = LEFT - 0.026 + np.arange(nx) * step
    v = BACK + 0.004 - np.arange(ny) * step
    mx, my = np.meshgrid(u, v)
    # Fixed-point search for the bench position whose blended shift lands on each sheet point.
    wx, wy = mx.copy(), my.copy()
    for _ in range(60):
        total, sx, sy = 0.0, 0.0, 0.0
        for kind, shape, shift, turn in ZONES:
            weight = 1 / (distance(kind, shape, wx, wy) + 1e-4) ** 2.2
            cx = shape[0] if kind == "disc" else (shape[0] + shape[2]) / 2
            cy = shape[1] if kind == "disc" else (shape[1] + shape[3]) / 2
            a = np.radians(turn)
            tx, ty = mx - cx - shift[0], my - cy - shift[1]
            sx = sx + weight * (cx + np.cos(a) * tx - np.sin(a) * ty)
            sy = sy + weight * (cy + np.sin(a) * tx + np.cos(a) * ty)
            total = total + weight
        wx, wy = 0.5 * wx + 0.5 * sx / total, 0.5 * wy + 0.5 * sy / total
    z = np.full_like(wx, GROUND)
    for (x0, y0), (x1, y1), height, half in RUCKS:
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((wx - x0) * dx + (wy - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        away = np.hypot(wx - x0 - t * dx, wy - y0 - t * dy)
        z += height * np.exp(-((away / half) ** 2)) * np.minimum(1, 4 * np.minimum(t, 1 - t) + 0.4)
    rows, columns = np.clip(np.rint((wy - CORNER[1]) / CELL).astype(int), 0, 419), np.clip(
        np.rint((wx - CORNER[0]) / CELL).astype(int), 0, 439
    )
    z = np.maximum(z, GROUND + heights()[rows, columns])
    random = np.random.default_rng(1400)
    z += random.uniform(0, 0.0006, z.shape)
    pins = np.zeros(z.shape, bool)
    for kind, shape, _, _ in ZONES[:PINNED]:
        pins |= distance(kind, shape, wx, wy) <= 0
    z[pins] = GROUND
    return np.stack([wx, wy, z], -1), pins


@njit(cache=True, fastmath=True)
def stretch(p, w, ax, ay, bx, by, rest, soft):
    d = p[ay, ax] - p[by, bx]
    wa, wb = w[ay, ax], w[by, bx]
    length = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    if length < 1e-9 or wa + wb == 0:
        return
    push = (length - rest) / (length * (wa + wb + soft))
    for k in range(3):
        p[ay, ax, k] -= wa * push * d[k]
        p[by, bx, k] += wb * push * d[k]


@njit(cache=True, fastmath=True)
def bend(p, w, ay, ax, by, bx, cy, cx, soft):
    wa, wb, wc = w[ay, ax], w[by, bx], w[cy, cx]
    total = wa + 4 * wb + wc
    if total == 0:
        return
    for k in range(3):
        c = (p[ay, ax, k] - 2 * p[by, bx, k] + p[cy, cx, k]) / (total + soft)
        p[ay, ax, k] -= wa * c
        p[by, bx, k] += 2 * wb * c
        p[cy, cx, k] -= wc * c


@njit(cache=True, fastmath=True)
def pairs(p, reach, skip, out):
    """Grid points that touch although they are not neighbours in the weave."""
    ny, nx = p.shape[:2]
    size, buckets = reach, 1 << 17
    head = np.full(buckets, -1, np.int32)
    link = np.full(ny * nx, -1, np.int32)
    cell = np.empty((ny * nx, 3), np.int64)
    for i in range(ny * nx):
        y, x = divmod(i, nx)
        for k in range(3):
            cell[i, k] = int(np.floor(p[y, x, k] / size))
        key = (cell[i, 0] * 73856093 ^ cell[i, 1] * 19349663 ^ cell[i, 2] * 83492791) & (buckets - 1)
        link[i] = head[key]
        head[key] = i
    count = 0
    for i in range(ny * nx):
        y, x = divmod(i, nx)
        for a in range(-1, 2):
            for b in range(-1, 2):
                for c in range(-1, 2):
                    key = ((cell[i, 0] + a) * 73856093 ^ (cell[i, 1] + b) * 19349663 ^ (cell[i, 2] + c) * 83492791) & (
                        buckets - 1
                    )
                    j = head[key]
                    while j >= 0:
                        if (
                            j > i
                            and cell[j, 0] == cell[i, 0] + a
                            and cell[j, 1] == cell[i, 1] + b
                            and cell[j, 2] == cell[i, 2] + c
                        ):
                            yy, xx = divmod(j, nx)
                            if max(abs(yy - y), abs(xx - x)) > skip and count < len(out):
                                d = (
                                    (p[y, x, 0] - p[yy, xx, 0]) ** 2
                                    + (p[y, x, 1] - p[yy, xx, 1]) ** 2
                                    + (p[y, x, 2] - p[yy, xx, 2]) ** 2
                                )
                                if d < reach * reach:
                                    out[count, 0], out[count, 1] = i, j
                                    count += 1
                        j = link[j]
    return count


@njit(cache=True, fastmath=True)
def form(raster, x, s):
    """Height of the forms under the sheet at x and unrolled depth s."""
    gx, gy = (x - CORNER[0]) / CELL, (s - CORNER[1]) / CELL
    a, b = int(gx), int(gy)
    if a < 0 or b < 0 or a >= raster.shape[1] - 1 or b >= raster.shape[0] - 1:
        return 0.0
    fx, fy = gx - a, gy - b
    return (raster[b, a] * (1 - fx) + raster[b, a + 1] * fx) * (1 - fy) + (
        raster[b + 1, a] * (1 - fx) + raster[b + 1, a + 1] * fx
    ) * fy


@njit(cache=True, fastmath=True)
def simulate(p, w, steps, dt, step, bend_soft, shear_soft, damping, near, limit, forms):
    ny, nx = p.shape[:2]
    v = np.zeros_like(p)
    q = p.copy()
    diagonal = step * np.sqrt(2.0)
    touching, count = np.zeros((400000, 2), np.int32), 0
    for n in range(steps):
        if n % 12 == 0:
            count = pairs(p, near * 1.5, 3, touching)
        for y in range(ny):
            for x in range(nx):
                for k in range(3):
                    q[y, x, k] = p[y, x, k]
                    if w[y, x] > 0:
                        if k == 2:
                            v[y, x, k] -= 9.81 * dt
                        p[y, x, k] += v[y, x, k] * dt
        for y in range(ny):
            for x in range(nx):
                if x + 1 < nx:
                    stretch(p, w, x, y, x + 1, y, step, 0.0)
                if y + 1 < ny:
                    stretch(p, w, x, y, x, y + 1, step, 0.0)
                if x + 1 < nx and y + 1 < ny:
                    stretch(p, w, x, y, x + 1, y + 1, diagonal, shear_soft)
                    stretch(p, w, x + 1, y, x, y + 1, diagonal, shear_soft)
        for y in range(ny):
            for x in range(nx):
                if 0 < x < nx - 1:
                    bend(p, w, y, x - 1, y, x, y, x + 1, bend_soft)
                if 0 < y < ny - 1:
                    bend(p, w, y - 1, x, y, x, y + 1, x, bend_soft)
        for m in range(count):
            ya, xa = divmod(touching[m, 0], nx)
            yb, xb = divmod(touching[m, 1], nx)
            d = p[ya, xa] - p[yb, xb]
            length = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
            total = w[ya, xa] + w[yb, xb]
            if 1e-9 < length < near and total > 0:
                push = 0.5 * (length - near) / (length * total)
                for k in range(3):
                    p[ya, xa, k] -= w[ya, xa] * push * d[k]
                    p[yb, xb, k] += w[yb, xb] * push * d[k]
        for y in range(ny):
            for x in range(nx):
                if w[y, x] == 0:
                    continue
                # The bench: a slab with its front edge rounded by 1 cm, grown by the cloth's thickness and the forms.
                cy, cz = FRONT + 0.010, 0.790
                depth, nx_, ny_, nz_ = 0.0, 0.0, 0.0, 0.0
                px, py, pz = p[y, x, 0], p[y, x, 1], p[y, x, 2]
                if pz > 0.70 and py > FRONT - 0.030:
                    if py >= cy:
                        high = form(forms, px, py)
                        depth, nz_ = REST + high - pz, 1.0
                        if high > 0 and depth > 0:
                            nx_ = -(form(forms, px + 0.001, py) - high) / 0.001
                            ny_ = -(form(forms, px, py + 0.001) - high) / 0.001
                            size = np.sqrt(nx_ * nx_ + ny_ * ny_ + 1)
                            nx_, ny_, nz_ = nx_ / size, ny_ / size, 1 / size
                            depth *= nz_
                    elif pz <= cz:
                        high = form(forms, px, cy - 0.016 - (cz - pz))
                        if pz > 0.74 or high > 0:
                            depth, ny_ = py - (FRONT - (REST - 0.80) - high), -1.0
                    else:
                        r = np.sqrt((py - cy) ** 2 + (pz - cz) ** 2)
                        high = form(forms, px, cy - 0.010 * np.arctan2(cy - py, pz - cz))
                        depth, ny_, nz_ = 0.010 + REST - 0.80 + high - r, (py - cy) / r, (pz - cz) / r
                if depth > 0:
                    p[y, x, 0] += depth * nx_
                    p[y, x, 1] += depth * ny_
                    p[y, x, 2] += depth * nz_
                    mx = p[y, x, 0] - q[y, x, 0]
                    my = p[y, x, 1] - q[y, x, 1]
                    mz = p[y, x, 2] - q[y, x, 2]
                    along = mx * nx_ + my * ny_ + mz * nz_
                    mx, my, mz = mx - along * nx_, my - along * ny_, mz - along * nz_
                    slide = np.sqrt(mx * mx + my * my + mz * mz)
                    hold = 1.0 if slide < 0.75 * depth else 0.45 * depth / slide
                    p[y, x, 0] -= hold * mx
                    p[y, x, 1] -= hold * my
                    p[y, x, 2] -= hold * mz
        fade = 1 - damping * dt
        for y in range(ny):
            for x in range(nx):
                speed = (
                    np.sqrt(
                        (p[y, x, 0] - q[y, x, 0]) ** 2 + (p[y, x, 1] - q[y, x, 1]) ** 2 + (p[y, x, 2] - q[y, x, 2]) ** 2
                    )
                    / dt
                )
                keep = fade * min(1.0, limit / max(speed, 1e-9))
                for k in range(3):
                    v[y, x, k] = (p[y, x, k] - q[y, x, k]) / dt * keep
    return np.sqrt((v**2).sum() / (nx * ny))


def finer(p):
    """Twice as many threads, by cubic midpoints."""
    for axis in (0, 1):
        q = np.moveaxis(p, axis, 0)
        padded = np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]])
        middle = (9 * (padded[1:-2] + padded[2:-1]) - padded[:-3] - padded[3:]) / 16
        out = np.empty((2 * len(q) - 1, *q.shape[1:]))
        out[::2], out[1::2] = q, middle
        p = np.moveaxis(out, 0, axis)
    return p


def settle(p, pins, step, stages):
    rate = 5 / step  # substeps per second
    w = np.where(pins, 0.0, 1 / (WEIGHT * step * step))
    bend_soft, shear_soft = step * step / BEND * rate**2, 1 / 60.0 * rate**2
    for damping, span, limit in stages:
        clock = time.time()
        speed = simulate(
            p, w, round(span * rate), 1 / rate, step, bend_soft, shear_soft, damping, 0.0045, limit, heights()
        )
        print(
            f"{step * 1000:.0f} mm, damping {damping}: rms speed {speed:.4f} m/s, {time.time() - clock:.0f} s",
            flush=True,
        )
    return p


if __name__ == "__main__":
    sheet, pins = start(0.008)
    # Fingers hold the back corners and two spots on the right edge until the rucks have formed.
    edge = [int(np.argmin(np.abs(sheet[:, -1, 1] - y))) for y in (-0.05, -0.20)]
    for spot in (np.s_[:4, :4], np.s_[:4, -4:], *(np.s_[row - 1 : row + 2, -4:] for row in edge)):
        pins[spot] = True
        sheet[spot][..., 2] = GROUND
    sheet = settle(sheet, pins, 0.008, [(20.0, 0.1, 0.1), (1.5, 1.2, 2.5), (6.0, 1.0, 1.0), (25.0, 0.5, 0.5)])
    fine, pins = start(0.004)
    sheet = finer(sheet)
    sheet[pins] = fine[pins]
    sheet = settle(sheet, pins, 0.004, [(25.0, 0.15, 0.3), (60.0, 0.1, 0.1)])
    # The free right edge was tugged in and out; the slack there is flat enough to take it.
    x, y = sheet[..., 0], sheet[..., 1]
    free = np.clip((x - 0.525) / 0.075, 0, 1)
    tug = (
        0.018 * np.exp(-(((y + 0.055) / 0.060) ** 2))
        - 0.012 * np.exp(-(((y + 0.215) / 0.065) ** 2))
        + 0.006 * np.exp(-(((y + 0.34) / 0.05) ** 2))
    )
    sheet[..., 0] = x - free * free * (3 - 2 * free) * tug * (sheet[..., 2] > 0.80)
    low = sheet.min((0, 1))
    steps = np.round((sheet - low) / 2e-5).astype(np.int32)
    print("range", low, sheet.max((0, 1)), "largest step", steps.max())
    # Second differences along both threads compress to a fraction of the raw size.
    delta = np.diff(np.diff(steps, axis=0, prepend=0), axis=1, prepend=0)
    np.savez_compressed(sys.argv[1], delta=delta.astype(np.int32), low=low, unit=2e-5, step=0.004)
