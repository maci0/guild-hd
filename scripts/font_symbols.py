"""Vector masters for the inline symbols on the six GILDE_ADD_ON_ENGLISH font sheets."""

import math

import pathops
from fontTools.svgLib.path import parse_path

PRIVATE = 0xE000
TOKENS = "KTGDLFMPUS"
# Palette entries after the four standard gold layers.
SILVER, PEARL, COPPER, ROSE, BLUE, SKY, RED, CRIMSON, INK, IVORY = range(4, 14)
COLOURS = ["747583", "e3e7ec", "984523", "f7ab71", "122452", "3659a3", "c23127", "761614", "291914", "fff1ab"]
Layer = tuple[pathops.Path, int]


def shape(d: str) -> pathops.Path:
    p = pathops.Path()
    parse_path(d, p.getPen())
    return p


def disc(x: float, r: float) -> pathops.Path:
    return shape(
        "M0 1C.5523 1 1 .5523 1 0C1 -.5523 .5523 -1 0 -1C-.5523 -1 -1 -.5523 -1 0C-1 .5523 -.5523 1 0 1Z"
    ).transform(scaleX=r, scaleY=r, translateX=x, translateY=350)


def fit(p: pathops.Path, x: float, y: float, w: float, h: float) -> pathops.Path:
    left, bottom, right, top = p.bounds
    sx, sy = w / (right - left), h / (top - bottom)
    return p.transform(scaleX=sx, scaleY=sy, translateX=x - left * sx, translateY=y - bottom * sy)


def symbols(letters: dict[str, pathops.Path]) -> dict[int, tuple[pathops.Path, list[Layer]]]:
    """Slot -> monochrome fallback and ordered COLR layers."""
    result = {}
    diff = pathops.PathOp.DIFFERENCE
    union = pathops.PathOp.UNION
    # Two concentric stamped rims, distinct mint marks and a beaded border.
    beads = pathops.Path()
    for i in range(20):
        theta = math.tau * i / 20
        beads.addPath(disc(350 + 279 * math.cos(theta), 14).transform(translateY=279 * math.sin(theta)))
    lily = shape(
        "M350 579Q454 470 382 362C527 515 600 290 462 293Q480 342 399 313L432 266H382L399 211L350 137L301 211L318 266H268L301 313Q220 342 238 293C100 290 173 515 318 362Q246 470 350 579Z"
    )
    key = pathops.op(disc(350, 106).transform(translateY=95), disc(350, 45).transform(translateY=95), diff)
    key = pathops.op(key, shape("M314 373H380V247H454V176H314ZM301 317H393V280H301Z"), union)
    wheat = shape("M329 157H371V464Q434 511 350 561Q266 511 329 464Z")
    for y in (265, 360, 455):
        leaf = shape("M350 0Q256 -2 225 99Q322 103 350 0Z").transform(translateY=y - 56)
        for side in (leaf, leaf.transform(scaleX=-1, translateX=700)):
            wheat = pathops.op(wheat, side, union)
    rim = pathops.op(disc(350, 350), disc(350, 291), diff)
    for slot, shade, light, stamp in [(17, 1, 3, lily), (18, SILVER, PEARL, key), (19, COPPER, ROSE, wheat)]:
        shine = pathops.op(stamp, stamp.transform(translateX=10, translateY=-13), diff)
        layers = [
            (disc(350, 350), INK),
            (disc(350, 332), shade),
            (disc(350, 310), light),
            (disc(350, 300), shade),
            (beads, light),
            (disc(350, 247), light),
            (disc(350, 224), shade),
            (stamp.transform(translateX=7, translateY=-11), INK),
            (stamp, light),
            (shine, IVORY),
        ]
        result[slot] = (pathops.op(rim, stamp, union), layers)

    panel = shape("M0 58L58 0H918L976 58V642L918 700H58L0 642Z")
    inset = fit(panel, 62, 62, 852, 576)
    ap = pathops.op(fit(letters["A"], 84, 132, 415, 436), fit(letters["P"], 526, 132, 360, 436), union)
    result[20] = (
        pathops.op(pathops.op(panel, inset, diff), ap, union),
        [
            (panel, INK),
            (fit(panel, 15, 15, 946, 670), 1),
            (fit(panel, 23, 32, 930, 648), 3),
            (inset, BLUE),
            (shape("M84 376V604H870Z"), SKY),
            (ap, IVORY),
        ],
    )
    box = shape("M0 107L107 0H593L700 107V593L593 700H107L0 593Z")
    cross = fit(letters["×"], 145, 145, 410, 410)
    outline = pathops.op(box, fit(box, 69, 69, 562, 562), diff)
    result[91] = (pathops.op(outline, cross, union), [(box, INK), (fit(outline, 22, 22, 656, 656), 3), (cross, IVORY)])
    for code in range(92, 96):
        tri = shape("M0 0L545 350L0 700Z")
        if code % 2:
            tri = tri.transform(scaleX=-1, translateX=545)
        centre = fit(tri, 59, 109, 340, 482) if code % 2 == 0 else fit(tri, 146, 109, 340, 482)
        shade = shape("M59 109L399 350H59Z" if code % 2 == 0 else "M486 109L146 350H486Z")
        result[code] = (
            tri,
            [
                (tri, INK),
                (fit(tri, 16, 31, 513, 638), 3),
                (centre, RED if code < 94 else SKY),
                (shade, CRIMSON if code < 94 else BLUE),
            ],
        )
    for code, width, height in [(123, 300, 700), (139, 620, 95)]:
        bar = shape(f"M0 0H{width}V{height}H0Z")
        result[code] = (bar, [(bar, IVORY)])
    tm = pathops.Path()
    for char, x, w in [("(", 0, 188), ("T", 237, 425), ("M", 687, 565), (")", 1300, 188)]:
        tm.addPath(fit(letters[char], x, 0, w, 700))
    result[64] = (tm, [(tm, IVORY)])

    for stack in range(3):
        layers = []
        mono = pathops.Path()
        for j in range(stack + 1):
            x = 350 + 311 * j
            outer = disc(x, 350)
            mono = pathops.op(pathops.op(mono, outer, union), disc(x, 274), diff)
            layers.extend([(outer, INK), (disc(x, 328), 1), (disc(x, 308), 3), (disc(x, 282), IVORY)])
        for offset, char in enumerate(TOKENS + " "):
            slot = 128 + 16 * stack + offset
            if char == " ":
                result[slot] = (mono, layers)
                continue
            initial = fit(letters[char], x - 185, 145, 370, 410)
            result[slot] = (pathops.op(mono, initial, union), [*layers, (initial, INK)])
    return result
