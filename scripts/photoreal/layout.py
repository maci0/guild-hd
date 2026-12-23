"""The shared set: a goldsmith's bench by a leaded window on a winter morning, about 1400.

Metres, Z up. X runs right and Y away from the camera. The floor is z=0 and the bench top z=BENCH.
Light enters through the left wall. Every part stays inside its boxes; blockout.py fills the boxes
of parts that are missing from a preview.
"""

BENCH = 0.80

# The hero camera stands level, so verticals stay vertical; the lens shift lowers the frame onto the bench.
# Focus lies on the front rim of the chalice. `shift` is in frame widths, up positive.
CAMERA = {
    "location": (0.07, -1.50, 1.27),
    "target": (-0.045, 0.30, 1.27),
    "shift": -0.172,
    "lens": 33.5,
    "fstop": 5.6,
    "focus": (0.10, -0.02, 0.98),
}

# part -> boxes (x0, y0, z0, x1, y1, z1)
BOXES = {
    # Shell: floor, ceiling beams, timber frame and plaster. The window opening belongs to `window`.
    "room": [
        (-1.60, -2.4, -0.05, 2.0, 3.25, 0.0),
        (-1.60, 3.0, 0.0, 2.0, 3.25, 2.6),
        (1.75, -2.4, 0.0, 2.0, 3.0, 2.6),
        (-1.60, -2.4, 2.45, 2.0, 3.25, 2.7),
    ],
    # Reveal, sill, leaded glazing, shutters, and the town outside. The clear opening in the left wall
    # (inner face x=-1.35, outer face x=-1.60) is y 0.40..1.80, z 0.95..2.20.
    "window": [
        (-1.60, 0.40, 0.90, -1.35, 0.46, 2.25),
        (-1.60, 1.74, 0.90, -1.35, 1.80, 2.25),
        (-1.60, 0.40, 0.90, -1.25, 1.80, 0.95),
    ],
    # The bench (top x -1.05..1.05, y -0.38..0.48), a stool, and the cupboard with its load on the back wall.
    "bench": [
        (-1.05, -0.38, 0.74, 1.05, 0.48, 0.80),
        (-0.95, -0.30, 0.0, -0.85, 0.40, 0.74),
        (0.85, -0.30, 0.0, 0.95, 0.40, 0.74),
        (-1.15, 2.55, 0.0, 0.10, 3.0, 1.95),
    ],
    # Gilt chalice (hero), coins and a paten.
    "gold": [(0.02, -0.06, 0.80, 0.18, 0.10, 1.06), (0.12, -0.24, 0.80, 0.34, -0.06, 0.83)],
    # Hanging balance on a stand, nested weights, cut and cabochon stones, rings.
    "scales": [(0.28, 0.12, 0.80, 0.64, 0.38, 1.22)],
    # Open manuscript ledger, closed books, quill, ink, letter and seal.
    "ledger": [(-0.70, -0.24, 0.80, -0.14, 0.16, 0.86), (-0.92, 0.18, 0.80, -0.60, 0.42, 1.00)],
    # Forest-glass flask, prunted beaker of wine, hourglass.
    "glass": [(-0.52, 0.18, 0.80, -0.06, 0.42, 1.12)],
    # Crimson velvet under the goldwork, over the front edge; leather purse.
    "cloth": [
        (-0.04, -0.40, 0.80, 0.60, 0.12, 0.806),
        (-0.04, -0.41, 0.52, 0.60, -0.39, 0.80),
        (0.38, -0.26, 0.80, 0.52, -0.12, 0.90),
    ],
    # Bench stake or small anvil, hammers, files, punches, tongs.
    "tools": [(0.68, -0.28, 0.80, 0.98, 0.36, 1.02)],
    # Hearth on the back wall with a wood fire, and one lit candle on the bench.
    "fire": [
        (0.45, 2.6, 0.0, 0.60, 3.0, 1.25),
        (1.55, 2.6, 0.0, 1.70, 3.0, 1.25),
        (0.45, 2.6, 1.10, 1.70, 3.0, 1.40),
        (0.64, 0.36, 0.80, 0.76, 0.48, 1.10),
    ],
}
