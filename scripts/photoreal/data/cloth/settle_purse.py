"""Settle the drawstring purse once and store its shell for parts/cloth.py.

    python settle_purse.py purse.npz        (needs numpy, numba and scipy; one core, a few seconds)

The purse is one strip of calf folded at the bottom and sewn up both sides: a tube whose lowest row is zipped shut.
Balls stand for the money inside, a shortening cord gathers the neck, then the empty upper half falls over. The two
cord ends and the threads of their tassels come last and drop onto the finished purse and velvet.npz.
"""

import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import griddata
from settle_velvet import pairs

STEP = 0.0025
AROUND, ROWS = 96, 55  # 12 cm wide lying flat, 13.5 cm tall
CORD_ROW = ROWS - 10
FLOOR = 0.8048  # leather mid-surface when the purse has pressed the pile down
WEIGHT, BEND = 0.95, 1.6e-4
RATE = 2000
TURN = -138
CENTRE = np.array((0.465, -0.172))


def weave():
    """Particles, stretch edges (i, j, rest, compliance) and bending triples of the tube."""
    index = np.arange(ROWS * AROUND).reshape(ROWS, AROUND)
    # The bottom row is folded: column c meets column -c.
    bottom = index[0].copy()
    for c in range(1, AROUND // 2):
        bottom[AROUND - c] = bottom[c]
    index[0] = bottom
    edges, bends = [], []
    for r in range(ROWS):
        for c in range(AROUND):
            e, n = (c + 1) % AROUND, r + 1
            if r or c < AROUND // 2:
                edges.append((index[r, c], index[r, e], STEP, 0.0))
                if r:
                    bends.append((index[r, c - 1], index[r, c], index[r, e]))
            if n < ROWS:
                edges.append((index[r, c], index[n, c], STEP, 0.0))
                for a, b in ((index[r, c], index[n, e]), (index[r, e], index[n, c])):
                    edges.append((a, b, STEP * 2**0.5, 1 / 400.0))
            if 0 < r < ROWS - 1:
                bends.append((index[r - 1, c], index[r, c], index[n, c]))
    # Over the fold: the row above on one side, the fold, the row above on the other.
    for c in range(1, AROUND // 2):
        bends.append((index[1, c], index[0, c], index[1, AROUND - c]))
    angle = 2 * np.pi * np.arange(AROUND) / AROUND
    points = np.zeros((ROWS, AROUND, 3))
    for r in range(ROWS):
        open_ = min(1.0, r / 14)
        wide, deep = 0.058 - 0.018 * open_, 0.001 + 0.036 * open_
        points[r] = np.stack([wide * np.cos(angle), deep * np.sin(angle), np.full(AROUND, r * STEP + 0.0005)], -1)
    turn = np.radians(-22)
    x, y = points[..., 0].copy(), points[..., 1].copy()
    points[..., 0] = CENTRE[0] + np.cos(turn) * x - np.sin(turn) * y
    points[..., 1] = CENTRE[1] + np.sin(turn) * x + np.cos(turn) * y
    points[..., 2] += FLOOR
    cord = index[CORD_ROW, ::4]
    return index, points.reshape(-1, 3), edges, bends, cord


@njit(cache=True, fastmath=True)
def simulate(
    p,
    v,
    w,
    ends,
    rests,
    softs,
    bends,
    bend_soft,
    cord,
    reach0,
    reach1,
    balls,
    ball_v,
    radii,
    ball_w,
    force,
    steps,
    dt,
    damping,
    limit,
    grid,
):
    count = len(p)
    q, bq = p.copy(), balls.copy()
    touching, near = np.zeros((200000, 2), np.int32), 0.0021
    found = 0
    for n in range(steps):
        t = n / max(1, steps - 1)
        reach = reach0 + (reach1 - reach0) * t
        if n % 6 == 0:
            found = pairs(p.reshape(grid[0], grid[1], 3), near * 1.6, 2, touching)
        for i in range(count):
            for k in range(3):
                q[i, k] = p[i, k]
                v[i, k] += dt * force[i, k]
                p[i, k] += dt * v[i, k]
        for i in range(len(balls)):
            ball_v[i, 2] -= 9.81 * dt
            for k in range(3):
                bq[i, k] = balls[i, k]
                balls[i, k] += dt * ball_v[i, k]
        for m in range(len(ends)):
            a, b = ends[m]
            d = p[a] - p[b]
            length = np.sqrt((d * d).sum())
            if length < 1e-9:
                continue
            push = (length - rests[m]) / (length * (w[a] + w[b] + softs[m] / dt**2))
            for k in range(3):
                p[a, k] -= w[a] * push * d[k]
                p[b, k] += w[b] * push * d[k]
        for m in range(len(bends)):
            a, b, c = bends[m]
            total = w[a] + 4 * w[b] + w[c] + bend_soft / dt**2
            for k in range(3):
                pull = (p[a, k] - 2 * p[b, k] + p[c, k]) / total
                p[a, k] -= w[a] * pull
                p[b, k] += 2 * w[b] * pull
                p[c, k] -= w[c] * pull
        for m in range(len(cord)):
            a, b = cord[m], cord[(m + 1) % len(cord)]
            d = p[a] - p[b]
            length = np.sqrt((d * d).sum())
            if length > reach:
                push = 0.5 * (length - reach) / length
                for k in range(3):
                    p[a, k] -= push * d[k]
                    p[b, k] += push * d[k]
        for m in range(found):
            a, b = touching[m]
            d = p[a] - p[b]
            length = np.sqrt((d * d).sum())
            if 1e-9 < length < near:
                push = 0.4 * (length - near) / length
                for k in range(3):
                    p[a, k] -= push * d[k] * 0.5
                    p[b, k] += push * d[k] * 0.5
        for i in range(len(balls)):
            for j in range(i + 1, len(balls)):
                d = balls[i] - balls[j]
                gap = np.sqrt((d * d).sum())
                need = radii[i] + radii[j]
                if 1e-9 < gap < need:
                    push = 0.5 * (gap - need) / gap
                    for k in range(3):
                        balls[i, k] -= push * d[k]
                        balls[j, k] += push * d[k]
            need = radii[i] + 0.0008
            for m in range(count):
                dx = p[m, 0] - balls[i, 0]
                dy = p[m, 1] - balls[i, 1]
                dz = p[m, 2] - balls[i, 2]
                gap2 = dx * dx + dy * dy + dz * dz
                if gap2 < need * need:
                    gap = np.sqrt(gap2) + 1e-12
                    push = (gap - need) / (gap * (w[m] + ball_w))
                    p[m, 0] -= w[m] * push * dx
                    p[m, 1] -= w[m] * push * dy
                    p[m, 2] -= w[m] * push * dz
                    balls[i, 0] += ball_w * push * dx
                    balls[i, 1] += ball_w * push * dy
                    balls[i, 2] += ball_w * push * dz
            low = FLOOR + radii[i] + 0.0008
            if balls[i, 2] < low:
                balls[i, 2] = low
                balls[i, 0] += 0.5 * (bq[i, 0] - balls[i, 0])
                balls[i, 1] += 0.5 * (bq[i, 1] - balls[i, 1])
        for i in range(count):
            if p[i, 2] < FLOOR:
                depth = FLOOR - p[i, 2]
                p[i, 2] = FLOOR
                sx, sy = p[i, 0] - q[i, 0], p[i, 1] - q[i, 1]
                slide = np.sqrt(sx * sx + sy * sy)
                hold = 1.0 if slide < 0.8 * depth else 0.6 * depth / slide
                p[i, 0] -= hold * sx
                p[i, 1] -= hold * sy
        fade = 1 - damping * dt
        for i in range(count):
            speed = np.sqrt((p[i, 0] - q[i, 0]) ** 2 + (p[i, 1] - q[i, 1]) ** 2 + (p[i, 2] - q[i, 2]) ** 2) / dt
            keep = fade * min(1.0, limit / max(speed, 1e-9)) / dt
            for k in range(3):
                v[i, k] = (p[i, k] - q[i, k]) * keep
        for i in range(len(balls)):
            speed = np.sqrt(((balls[i] - bq[i]) ** 2).sum()) / dt
            keep = fade * min(1.0, limit / max(speed, 1e-9)) / dt
            for k in range(3):
                ball_v[i, k] = (balls[i, k] - bq[i, k]) * keep
    return np.sqrt((v**2).sum() / count)


def settle():
    index, p, edges, bends, cord = weave()
    ends = np.array([e[:2] for e in edges], np.int32)
    rests, softs = np.array([e[2] for e in edges]), np.array([e[3] for e in edges])
    bends, cord = np.array(bends, np.int32), np.array(cord, np.int32)
    random = np.random.default_rng(1407)
    order = random.permutation(len(ends))
    ends, rests, softs = ends[order], rests[order], softs[order]
    p += random.normal(0, 0.0002, p.shape)
    # The zipped copies of the bottom row are idle; park them on their twins at the end.
    w = np.full(len(p), 1 / (WEIGHT * STEP * STEP))
    radii = random.uniform(0.0065, 0.0095, 40)
    layer = np.arange(len(radii))
    spin = layer * 2.39996
    out = 0.026 * np.sqrt((layer % 10 + 0.5) / 10)
    balls = np.stack(
        [CENTRE[0] + out * np.cos(spin), CENTRE[1] + 0.8 * out * np.sin(spin), FLOOR + 0.020 + 0.015 * (layer // 10)],
        -1,
    )
    v, ball_v = np.zeros_like(p), np.zeros_like(balls)
    up = np.repeat(np.arange(ROWS), AROUND) / (ROWS - 1)
    idle = np.setdiff1d(np.arange(AROUND), index[0])
    down = np.zeros_like(p)
    down[:, 2] = -9.81
    # Held by the mouth, then let go with a push to the left and towards the viewer.
    held = down.copy()
    held[:, 2] += np.where(up > 0.8, 34.0, 0)
    lean = down.copy()
    lean[:, 0] += np.where(up > 0.5, -10.0, 0)
    lean[:, 1] += np.where(up > 0.5, -18.5, 0)
    stages = [
        (held, 0.0100, 0.0100, 0.35, 8.0, 0.6),
        (held, 0.0100, 0.0054, 0.50, 6.0, 0.8),
        (lean, 0.0054, 0.0054, 0.55, 4.0, 1.0),
        (down, 0.0054, 0.0057, 0.60, 6.0, 1.0),
        (down, 0.0057, 0.0057, 0.25, 40.0, 0.2),
    ]
    for force, reach0, reach1, seconds, damping, limit in stages:
        p[idle] = p[AROUND - idle] + (0, 0, 1.0)  # out of reach of the contact search
        v[idle] = 0
        force = force.copy()
        force[idle] = 0
        speed = simulate(
            p,
            v,
            w,
            ends,
            rests,
            softs,
            bends,
            STEP**2 / BEND,
            cord,
            reach0,
            reach1,
            balls,
            ball_v,
            radii,
            1 / 0.002,
            force,
            round(seconds * RATE),
            1 / RATE,
            damping,
            limit,
            np.array((ROWS, AROUND)),
        )
        shell = p.reshape(ROWS, AROUND, 3)[1:]
        print(f"rms speed {speed:.3f}, bounds {shell.min((0, 1)).round(3)} {shell.max((0, 1)).round(3)}", flush=True)
    return p[index]


@njit(cache=True, fastmath=True)
def drop(p, anchor, tied, spacing, thick, weight, shell, skin, ground, low, cell, steps, dt, stiff):
    """Chains of particles, (chains, points, 3), fall onto the shell's vertices and a height map of the velvet.

    Point 0 of a chain stays at `anchor`, or follows the last point of chain `tied` (with an offset) if that is >= 0.
    """
    chains, size = p.shape[:2]
    v, q = np.zeros_like(p), p.copy()
    for n in range(steps):
        damping = 3.0 if n < 0.6 * steps else 25.0
        for c in range(chains):
            for i in range(size):
                v[c, i, 2] -= 9.81 * dt
                for k in range(3):
                    q[c, i, k] = p[c, i, k]
                    p[c, i, k] += dt * v[c, i, k]
        for _ in range(4):
            for c in range(chains):
                for k in range(3):
                    p[c, 0, k] = anchor[c, k] + (p[tied[c], size - 1, k] if tied[c] >= 0 else 0.0)
                for i in range(size - 1):
                    d = p[c, i] - p[c, i + 1]
                    length = np.sqrt((d * d).sum()) + 1e-12
                    share = 0.0 if i == 0 else 0.5
                    push = (length - spacing[c]) / length
                    for k in range(3):
                        p[c, i, k] -= share * push * d[k]
                        p[c, i + 1, k] += (1 - share) * push * d[k]
                for i in range(1, size - 1):
                    for k in range(3):
                        pull = stiff[c] * (p[c, i - 1, k] - 2 * p[c, i, k] + p[c, i + 1, k])
                        p[c, i, k] += 0.5 * pull
                        p[c, i + 1, k] -= 0.25 * pull
                        if i > 1:
                            p[c, i - 1, k] -= 0.25 * pull
        for c in range(chains):
            for i in range(1, size):
                hit = 0.0
                need = thick[c] + skin
                for m in range(len(shell)):
                    dx, dy, dz = p[c, i, 0] - shell[m, 0], p[c, i, 1] - shell[m, 1], p[c, i, 2] - shell[m, 2]
                    gap2 = dx * dx + dy * dy + dz * dz
                    if gap2 < need * need:
                        push = need / (np.sqrt(gap2) + 1e-12) - 1
                        p[c, i, 0] += push * dx
                        p[c, i, 1] += push * dy
                        p[c, i, 2] += push * dz
                        hit = 1.0
                gx, gy = (p[c, i, 0] - low[0]) / cell, (p[c, i, 1] - low[1]) / cell
                a, b = int(gx), int(gy)
                if 0 <= a < ground.shape[1] - 1 and 0 <= b < ground.shape[0] - 1:
                    fx, fy = gx - a, gy - b
                    top = (
                        (ground[b, a] * (1 - fx) + ground[b, a + 1] * fx) * (1 - fy)
                        + (ground[b + 1, a] * (1 - fx) + ground[b + 1, a + 1] * fx) * fy
                        + thick[c]
                    )
                    if p[c, i, 2] < top:
                        p[c, i, 2] = top
                        hit = 1.0
                for k in range(3):
                    p[c, i, k] -= 0.75 * hit * (p[c, i, k] - q[c, i, k])
                    v[c, i, k] = max(-0.8, min(0.8, (p[c, i, k] - q[c, i, k]) / dt)) * (1 - damping * dt)
    return p


def cords(shell):
    """The two free cord ends and their tassels, from neighbouring holes on the side that faces the viewer."""
    sheet = np.load(Path(__file__).with_name("velvet.npz"))
    velvet = sheet["low"] + np.cumsum(np.cumsum(sheet["delta"], 0), 1) * sheet["unit"]
    velvet = velvet[velvet[..., 2] > 0.795]
    low, cell = np.array((0.30, -0.38)), 0.002
    gx, gy = np.meshgrid(np.arange(0.30, 0.60, cell), np.arange(-0.38, 0.05, cell))
    ground = griddata(velvet[:, :2], velvet[:, 2], (gx, gy), "linear", fill_value=0.8035) + 0.0011
    ring = shell[CORD_ROW]
    middle = ring.mean(0)
    out = ring[::4] - middle
    first = int(np.argmin(out[:, 1] + 0.35 * out[:, 0]))
    random = np.random.default_rng(1411)
    ends, points = [], 44
    for hole, spacing, side in ((first, 0.0021, -1), ((first + 1) % 24, 0.0027, 1)):
        n = out[hole] / np.linalg.norm(out[hole])
        root = ring[4 * hole] + n * 0.0018
        s = np.arange(points)[:, None] * spacing
        aim = n + (0.25 * side, -0.3, 0.55)
        ends.append((root, root + s * aim / np.linalg.norm(aim), spacing))
    paths = np.stack([e[1] for e in ends])
    solid = shell.reshape(-1, 3)
    paths = drop(
        paths,
        np.stack([e[0] for e in ends]),
        np.array((-1, -1)),
        np.array([e[2] for e in ends]),
        np.full(2, 0.0014),
        1.0,
        solid,
        0.0016,
        ground,
        low,
        cell,
        2600,
        1 / 1500,
        np.full(2, 0.25),
    )
    threads = []
    for path in paths:
        aim = path[-1] - path[-4]
        aim /= np.linalg.norm(aim)
        side = np.cross(aim, (0, 0, 1))
        side /= np.linalg.norm(side)
        up = np.cross(side, aim)
        count, size = 64, 13
        angle, radius = random.uniform(0, 2 * np.pi, count), 0.0021 * np.sqrt(random.uniform(0.1, 1, count))
        cross = np.cos(angle)[:, None] * side + np.sin(angle)[:, None] * up
        anchor = path[-1] + aim * 0.0075 + cross * radius[:, None]
        spread = aim + cross * random.uniform(0.05, 0.30, (count, 1)) + random.normal(0, 0.05, (count, 3))
        spacing = random.normal(0.00185, 0.00005, count)
        start = anchor[:, None] + spread[:, None] * (np.arange(size)[None, :, None] * spacing[:, None, None])
        # Threads pile up: each gets its own clearance from the velvet.
        thick = random.uniform(0.0002, 0.0024, count)
        threads.append(
            drop(
                start,
                anchor,
                np.full(count, -1),
                spacing,
                thick,
                1.0,
                solid,
                0.0010,
                ground,
                low,
                cell,
                700,
                1 / 1500,
                np.full(count, 0.12),
            )
        )
    return first, paths, np.stack(threads)


if __name__ == "__main__":
    shell = settle()
    # Turn the finished purse so that its mouth faces the camera, a little to the left.
    pivot, turn = np.array((0.460, -0.170)), np.radians(TURN)
    flat = shell[..., :2] - pivot
    shell[..., 0] = pivot[0] + np.cos(turn) * flat[..., 0] - np.sin(turn) * flat[..., 1]
    shell[..., 1] = pivot[1] + np.sin(turn) * flat[..., 0] + np.cos(turn) * flat[..., 1]
    first, paths, threads = cords(shell)
    print("cord from hole", first, "ends", paths[:, -1].round(3).tolist())

    def pack(points):
        return np.round((points - (0.45, -0.20, 0.8)) / 1e-5).astype(np.int16)

    np.savez_compressed(
        sys.argv[1],
        shell=pack(shell),
        cords=pack(paths),
        threads=pack(threads),
        hole=first,
        origin=(0.45, -0.20, 0.8),
        unit=1e-5,
        cord_row=CORD_ROW,
    )
