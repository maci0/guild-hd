"""Inline enamel and status symbols fitted to the source sprite cells."""

import math
from pathlib import Path

from cards import legend
from PIL import Image

BANKS = {"_ROUTE_BLUE", "_ROUTE_SMALL", "_FRAGEZEICHEN", "_LUPE", "_INFOZEICHEN", "_SPIELERINFOS"}


def route(i: int, small: bool) -> str:
    digit = legend(str(i + 1), 31, 20, 38, 59)
    if small:
        return (
            f'<circle cx="50" cy="50" r="50" fill="#110f0e"/><g fill="#fff" stroke="#fff" stroke-width="4">{digit}</g>'
        )
    marks = "".join(f'<path transform="rotate({a} 50 50)" d="M48 6L50 3L52 6L50 9Z"/>' for a in range(0, 360, 15))
    return f"""<circle cx="50" cy="50" r="49" stroke="#35180b" stroke-width="2" fill="url(#gold)"/>
    <g fill="#6f380e" stroke="#ffedac" stroke-width=".55">{marks}</g>
    <circle cx="50" cy="50" r="39" fill="url(#blue)" stroke="#462313" stroke-width="2"/>
    <path d="M18 39Q46 -5 81 34Q50 19 18 39" fill="#c8f5ff" opacity=".39"/>
    <g transform="translate(1 2)" stroke="#160c15" stroke-width="11">{digit}</g>
    <g fill="url(#gold)" stroke="#ffde97" stroke-width="2.4">{digit}</g>"""


LENS = """<path d="M49 56L55 49L98 89Q103 100 89 99Z" fill="#512508" stroke="#180e0a" stroke-width="2"/>
<path d="M54 54L94 94" stroke="#c47834" stroke-width="3.5"/>
<path d="M58 66L66 58M64 72L72 64M84 93L93 84M89 97L97 89" stroke="url(#gold)" stroke-width="4"/>
<circle cx="32" cy="32" r="31" fill="url(#gold)" stroke="#291605" stroke-width="2"/>
<circle cx="32" cy="32" r="25" fill="url(#blue)" stroke="#4b2409" stroke-width="2"/>
<circle cx="32" cy="32" r="22" fill="#99dbff" opacity=".28"/>
<path d="M12 30Q18 4 43 14Q23 14 12 30Z" fill="#efffff"/>
<path d="M21 49Q46 56 51 26Q54 62 21 49Z" fill="#8bc5ff"/>
<path d="M19 39L39 19M25 42L42 25" stroke="#deffff" opacity=".32" stroke-width="3"/>"""


def question(i: int) -> str:
    # Side faces enter from opposite edges as the original token turns through two profiles.
    if i in (7, 19):
        return """<path d="M1 1H99V69H1ZM1 76H99V99H1Z" fill="url(#gold)" stroke="#582909" stroke-width="2"/>
        <path d="M14 2V68M14 77V98" stroke="#ffe797" stroke-width="5"/>
        <path d="M86 2V68M86 77V98" stroke="#602908" stroke-width="8"/>"""
    theta = (i - 1) * math.tau / 24
    depth = abs(math.sin(theta)) * 26
    width = max(1, 100 * abs(math.cos(theta)))
    shift = depth if math.sin(theta) > 0 else 0
    mark = "M0 40C0 -12 100 -13 100 36C100 70 64 71 60 98H38C29 67 70 59 70 33C70 13 30 12 30 37L17 51ZM49 106L66 123L49 140L32 123Z"

    def face(x: float, paint: str) -> str:
        direction = -1 if math.cos(theta) < 0 else 1
        return f'<path transform="translate({x + (width if direction < 0 else 0)} 0) scale({direction * width / 100} 1)" d="{mark}" fill="{paint}" stroke="#602a08" stroke-width="1.5"/>'

    wall = "".join(face(depth * n / 16, "url(#bronze)") for n in range(17))
    return f"""<defs><linearGradient id="bronze" x2="0" y2="1"><stop stop-color="#713112"/><stop offset=".29" stop-color="#d59332"/><stop offset=".6" stop-color="#5c270a"/><stop offset="1" stop-color="#b37018"/></linearGradient></defs>
    <g transform="scale({100 / (width + depth)} {100 / 140})">{wall}{face(shift, "url(#gold)")}</g>"""


def status(i: int) -> str:
    if i == 0:
        return """<g fill="none" stroke="#54220b" stroke-width="11">
        <circle cx="33" cy="34" r="27"/><circle cx="33" cy="34" r="27" stroke="url(#gold)" stroke-width="8"/>
        <circle cx="67" cy="66" r="27"/><circle cx="67" cy="66" r="27" stroke="url(#gold)" stroke-width="8"/>
        <path d="M60 33A27 27 0 0 1 52 53"/><path d="M60 33A27 27 0 0 1 52 53" stroke="#d99c43" stroke-width="8"/>
        <path d="M13 20Q27 -1 48 13M54 89Q76 99 91 78" stroke="#fff4c7" stroke-width="3"/></g>"""
    if i in (1, 2):
        path = (
            "M43 2H57V24H95V39H57V99H43V39H5V24H43Z"
            if i == 1
            else "M24 2H76L62 32L97 23V60L62 49L72 98H28L38 49L3 60V23L38 32Z"
        )
        return f'<path d="{path}" stroke="#251808" stroke-width="3" fill="url(#{"silver" if i == 1 else "gold"})"/><use xlink:href="#rosette" transform="translate(50 35) scale(2)"/>'
    if i == 3:
        return """<path d="M23 40V34A27 27 0 0 1 77 34V40" fill="none" stroke="url(#silver)" stroke-width="13"/>
        <rect x="3" y="35" width="94" height="63" rx="12" fill="url(#silver)" stroke="#211723" stroke-width="4"/>
        <path d="M42 68A12 12 0 1 1 58 68L64 88H36Z" fill="#100e15" stroke="#edd7a7" stroke-width="2"/>"""
    if i == 4:
        return """<path d="M50 98L8 52C-12 21 20 -21 50 19C80 -21 112 21 92 52Z" stroke="#640b15" stroke-width="3" fill="url(#red)"/>
        <path d="M9 34Q16 -5 39 17Q19 14 9 34Z" fill="#ffbea4"/><path d="M45 84L15 45" stroke="#ed6451" stroke-width="5"/>"""
    if i in (5, 6):
        colour = "gold" if i == 5 else "silver"
        return f"""<g fill="url(#{colour})" stroke="#48200b" stroke-width="3" stroke-linejoin="round">
        <path d="M55 2L80 13L56 24L31 13Z"/>
        <path d="M5 39L68 30L63 84L96 91V98H3V91L31 84L35 45L5 47Z"/>
        </g><path d="M43 47L39 80M37 92H78" fill="none" stroke="#ffeda8" stroke-width="3"/>"""
    if i <= 10:
        line = [24, 30, 43, 59][i - 7]
        return f"""<path d="M2 {line + 3}H98V98H2Z" fill="url(#ivory)" stroke="#642810" stroke-width="4"/>
        <path d="M4 {line + 6}Q23 {line + 18} 36 {line + 9}T96 {line + 12}" stroke="#fff9c7" stroke-width="5" fill="none"/>
        <path d="M50 0Q105 {line} 50 {line + 4}Q-2 {line} 50 0Z" fill="url(#red)"/>
        <path d="M49 {line * 0.23}L62 {line}H36Z" fill="#ffeb74"/>"""
    return """<circle cx="50" cy="50" r="48" fill="url(#blue)" stroke="#392d68" stroke-width="4"/>
    <ellipse cx="50" cy="50" rx="28" ry="46" fill="none" stroke="#8ccdea" stroke-width="3"/>
    <path d="M4 50H96M14 24Q50 40 86 24M14 76Q50 60 86 76" stroke="#8ccdea" fill="none" stroke-width="3"/>
    <path d="M19 18L81 82M19 82L81 18" stroke="#832139" stroke-width="10"/>"""


def draw(original: Path, i: int) -> tuple[str, str]:
    name = original.parent.name
    # Individual frames were cropped differently. Keep their on-screen origin and travel.
    with Image.open(original) as im:
        bounds = im.getchannel("A").getbbox()
        if not bounds:
            raise ValueError(f"empty source icon {original}")
        x, y, r, b = bounds
        box = f"0 0 {im.width * 100} {im.height * 100}"
    if name.startswith("_ROUTE"):
        art = route(i, name == "_ROUTE_SMALL")
    elif name == "_LUPE":
        art = LENS
    elif name == "_FRAGEZEICHEN":
        art = question(i)
    else:
        art = status(5 if name == "_INFOZEICHEN" else i)
    return (
        (
            '<defs><clipPath id="cell"><rect width="100" height="100"/></clipPath></defs>'
            f'<g transform="translate({100 * x} {100 * y}) scale({r - x} {b - y})">'
            f'<g clip-path="url(#cell)">{art}</g></g>'
        ),
        box,
    )
