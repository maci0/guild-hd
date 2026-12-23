"""Gilded bindings, manuscript leaves and the rolling parchment."""

import math
import random
from functools import cache

from cards import legend, wheel
from fontTools.pens.svgPathPen import SVGPathPen

from fonts import alphabet

BANKS = {"_BUCH", "_BUCH_OEFFNEN", "_BUCH_BUTTONS", "_PERGAMENT_ROLLE", "_PERGAMENT_TILE"}


@cache
def vellum() -> str:
    rng = random.Random(1400)
    grain = ""
    for colour, radius, count in [("#874315", 0.29, 430), ("#fff9ca", 0.56, 320), ("#b46321", 0.82, 100)]:
        marks = "".join(
            f"M{rng.uniform(2, 61):.2f} {rng.uniform(2, 61):.2f}l{rng.uniform(-1, 1) * radius:.2f} {rng.uniform(0.1, 0.8) * radius:.2f}"
            for _ in range(count)
        )
        grain += f'<path d="{marks}" stroke="{colour}" stroke-width="{radius}" stroke-linecap="round" opacity=".13"/>'
    return f"""<defs>
    <pattern id="fibres" width="63" height="63" patternUnits="userSpaceOnUse">{grain}</pattern>
    <linearGradient id="leaf">
    <stop stop-color="#9d6328"/><stop offset=".018" stop-color="#d7a75c"/><stop offset=".055" stop-color="#ebcd8b"/>
    <stop offset=".3" stop-color="#f8e4ad"/><stop offset=".69" stop-color="#fae8b9"/><stop offset=".89" stop-color="#e3c380"/>
    <stop offset=".976" stop-color="#ba8740"/><stop offset="1" stop-color="#6c3b13"/></linearGradient>
    <radialGradient id="hide" r=".7"><stop stop-color="#943825"/><stop offset=".61" stop-color="#581b15"/><stop offset="1" stop-color="#260e0c"/></radialGradient>
    <linearGradient id="turn" x2="0" y2="1">
    <stop stop-color="#321305"/><stop offset=".055" stop-color="#88421a"/><stop offset=".23" stop-color="#da883a"/>
    <stop offset=".34" stop-color="#ffcf72"/><stop offset=".39" stop-color="#f9a948"/><stop offset=".52" stop-color="#b65f1a"/>
    <stop offset=".8" stop-color="#6c250c"/><stop offset=".91" stop-color="#b3581d"/><stop offset="1" stop-color="#321303"/></linearGradient>
    <linearGradient id="curl" x2="0" y2="1">
    <stop stop-color="#532603" stop-opacity=".66"/><stop offset=".32" stop-color="#ffe09d" stop-opacity=".04"/>
    <stop offset=".46" stop-color="#fff6ce" stop-opacity=".5"/><stop offset=".67" stop-color="#f9d990" stop-opacity=".06"/>
    <stop offset="1" stop-color="#512002" stop-opacity=".58"/></linearGradient></defs>"""


def scroll(i: int) -> str:
    # Keep the rolls centred. A full revolution lasts twelve frames.
    angle = math.tau * i / 12
    facets = ""
    for n in range(7):
        a = angle + n * math.tau / 7 + 0.13
        if math.cos(a) > 0:
            y = 41.5 + 39 * math.sin(a)
            facets += f'<path transform="translate(47 {y}) scale(1 {math.cos(a)})" d="M-5 0L0 -8L5 0L0 8Z" fill="#793313" stroke="#ffe6a4"/><circle cx="47" cy="{y}" r="1.9" fill="url(#gold)"/>'
    # The burned edge and small grain inclusions move with the paper, independently of the turnings.
    weather = "".join(
        f'<path d="M0 {y}q11 -6 31 0t34 0" fill="none" stroke="#723607" opacity=".18" stroke-width="{0.6 + n % 3 * 0.5}"/>'
        for n in range(8)
        for y in [41 + 30 * math.sin(angle + n * 2.4)]
    )
    return f"""<rect x="48" y="11" width="636" height="61" fill="url(#leaf)"/>
    <svg x="50" y="11" width="632" height="61" overflow="hidden">
    <rect y="{-i * 5.25}" width="632" height="125" fill="url(#fibres)"/></svg>
    <rect x="48" y="11" width="636" height="61" fill="url(#curl)"/>
    <g id="finial">
    <svg x="60" y="11" width="75" height="61" viewBox="0 11 75 61" overflow="hidden">{weather}</svg>
    <path d="M60 12L72 18L68 26L76 34L70 39L72 55L66 61L78 71H51Z" fill="#984d15" opacity=".35"/>
    <path d="M67 33Q92 33 88 19C88 14 79 17 82 21Q84 24 86 20M67 54Q92 54 88 66C88 70 79 69 82 65Q84 62 86 66" fill="none" stroke="#956222" stroke-width="1.1"/>
    <path d="M70 41L77 33L89 41L77 49Z" fill="#72431a" stroke="#fee095"/>
    <use xlink:href="#rosette" transform="translate(78 41) scale(1.2)"/>
    <g stroke="#401906" stroke-width=".9" fill="url(#turn)" stroke-linejoin="round">
    <path d="M.5 31L13 26H20L28 30H34V53H28L20 57H13L.5 52Z"/>
    <path d="M32 8H35L40 .5H55L60 8H63V75H60L55 82.5H40L35 75H32Z"/>
    <rect x="39" y="1" width="16" height="81" rx="2" fill="url(#gold)"/>
    <path d="M34 8V75M37 6V77M57 6V77M60 8V75M21 28V55M12 28V55"/>
    <path d="M6 31V52M23 30V53M41 3V80M53 3V80M62 10V73" stroke="#ffe4a2"/>
    <path d="M9 31V52M16 28V55M36 9V74M58 9V74" stroke="#ffcc84" stroke-linecap="round" stroke-width="1.7" stroke-dasharray=".3 3"/>
    <path d="M25 33L30 41L25 50L21 41Z" fill="url(#red)" stroke="#f1bb66"/>
    {facets}</g></g><use xlink:href="#finial" transform="translate(732) scale(-1 1)"/>"""


def spread() -> str:
    return """<path d="M2 18L17 3H244L262 13H285L303 3H529L545 18V398L528 413H301L285 405H261L245 413H17L2 398Z" fill="url(#hide)"/>
    <path d="M266 14H282V405H266Z" fill="#240b08"/>
    <g id="folio">
    <path d="M12 16H250V401H12Z" fill="none" stroke="#240b08" stroke-width="4" stroke-linejoin="round"/>
    <rect x="10" y="10" width="244" height="396" rx="13" fill="none" stroke="#200b04" stroke-width="3.6" stroke-dasharray=".1 4.9" stroke-linecap="round"/>
    <g id="hinge">
    <path d="M2 126H20L27 133V149L20 156H2Z" fill="url(#gold)" stroke="#230e06"/>
    <path d="M5 129V153M8 129V153M12 129L20 141L12 153" fill="none" stroke="#59250b"/>
    <use xlink:href="#rosette" transform="translate(14 141) scale(1.2)"/></g>
    <use xlink:href="#hinge" transform="translate(0 135)"/>
    <rect x="10" y="10" width="244" height="396" rx="13" fill="none" stroke="#d98b44" stroke-width="1.5" stroke-dasharray="3 2"/>
    <g id="cap"><path d="M4 20L20 5H74Q46 11 44 23Q19 18 19 44Q10 45 4 78Z" fill="url(#gold)" stroke="#331608"/>
    <path d="M7 57V25L25 8H55M10 39L17 28L27 27L28 18L41 12M22 12L47 10M6 44L11 26" fill="none" stroke="#663011" stroke-width=".9"/>
    <circle cx="32" cy="15" r="2" fill="#fff4bc"/><circle cx="13" cy="32" r="2" fill="#fff4bc"/></g>
    <use xlink:href="#cap" transform="translate(0 416) scale(1 -1)"/>
    <use xlink:href="#rosette" transform="translate(17 17) scale(1.6)"/>
    <use xlink:href="#rosette" transform="translate(17 399) scale(1.6)"/>
    <path d="M22 28Q176 14 273 28V393Q175 407 22 393Z" fill="#b47a30" stroke="#381606" stroke-width="2"/>
    <path d="M24 29V391M27 31V389M30 32V387M23 391Q175 405 271 391M24 388Q175 401 271 388" fill="none" stroke="#ffe29b"/>
    <defs><path id="page" d="M30 29Q205 15 273.5 31V391Q166 401 30 386Z"/></defs><use xlink:href="#page" fill="url(#leaf)"/>
    <use xlink:href="#page" fill="url(#fibres)"/>
    <path d="M31 45V375M33 63V360M25 325V221M25 212V157M25 150V39M22 26Q150 17 241 24" stroke="#723b16" stroke-width=".7" fill="none"/>
    <path d="M29 50V378M32 59V268M32 272V344M45 387Q93 393 170 392" stroke="#fff0b2" stroke-width=".9" fill="none"/>
    <path d="M39 40Q180 27 251 38M39 376Q187 388 251 381M39 40V376" stroke="#943a12" opacity=".51" fill="none"/>
    <g id="sprig">
    <path d="M35 98C33 67 54 64 38 43C60 56 57 31 112 33M38 77C28 60 61 61 49 46Q38 34 71 35" fill="none" stroke="#8d4221" stroke-width="1.2"/>
    <path d="M40 75Q46 59 34 61Q32 69 40 75M54 41Q64 27 76 33Q64 43 54 41M81 34Q92 23 101 33Q92 38 81 34" fill="#315c46" stroke="#986723"/>
    <path d="M36 129C36 103 47 95 36 80Q32 76 35 76M69 36Q102 41 120 33L144 33M92 33L106 34M39 75L36 65M58 39L69 34M82 33L95 32" stroke="#ba8939" fill="none"/>
    <path d="M38 99Q29 92 36 86Q41 92 38 99M37 112Q37 105 43 100Q46 107 37 112M113 35Q123 25 133 31Q125 38 113 35" fill="#234769" stroke="#ac7537" stroke-width=".7"/>
    <path d="M37 51Q50 64 54 53Q60 43 49 46M76 33Q75 40 79 38T78 34" stroke="#902718" fill="none"/>
    <circle cx="35" cy="124" r="1.55" fill="#a32414"/><circle cx="144" cy="33" r="1.6" fill="#a32414"/>
    <path d="M42 34L49 41L42 48L35 41Z" fill="#a22918" stroke="#fff1c2"/>
    <use xlink:href="#rosette" transform="translate(42 41) scale(.73)"/></g>
    <use xlink:href="#sprig" transform="translate(0 416) scale(1 -1)"/>
    </g><use xlink:href="#folio" transform="translate(547) scale(-1 1)"/>"""


@cache
def script(line: str, width: float, y: float) -> str:
    face = alphabet(0)
    pen = SVGPathPen(None)
    x = 0
    for c in line:
        if c == " ":
            x += 320
            continue
        glyph = face[c]
        left, _, right, _ = glyph.bounds
        glyph.transform(translateX=x - left).draw(pen)
        x += right - left + 76
    return f'<path transform="translate({(55 - width) / 2} {y}) scale({width / x} -.0042)" d="{pen.getCommands()}"/>'


@cache
def leaf(right: bool) -> str:
    # New ornamental verse. Use outlines so exported pages are independent of installed fonts.
    lines = (
        [
            "Das Handwerk",
            "Am Morgen ruft",
            "die Glocke hell,",
            "der Meister eilt",
            "zur Werkstatt schnell.",
            "Das Rad sich dreht,",
            "der Hammer klingt",
            "und durch die Stadt",
            "ein Lied erklingt.",
        ]
        if right
        else [
            "Die Gilde",
            "Im Jahre 1400",
            "am alten Markt",
            "wo Stein an Stein",
            "die Gasse säumt,",
            "führt Meister Hans",
            "mit Federkiel",
            "das goldne Buch",
            "der Zunft.",
        ]
    )
    words = "".join(
        script(line, min(40, len(line) * 2.45), 11 + n * 5.9 + (5 if n > 0 else 0) + (4 if n > 4 else 0))
        for n, line in enumerate(lines)
    )
    return f"""<rect width="55" height="77" fill="url(#leaf)" transform="{"translate(55 0) scale(-1 1)" if right else ""}"/>
    <rect width="55" height="77" fill="url(#fibres)"/>
    <path d="M5 6H50V71H5Z M6 7H49V70H6Z" fill="none" stroke="#a55725" stroke-width=".25"/>
    <path d="M3.4 11V66M51.6 11V66M10 4H45M10 73H45" stroke="#844110" stroke-width=".48" stroke-dasharray="1 .65"/>
    <path d="M7 11L8 9L9 11L8 13ZM46 11L47 9L48 11L47 13Z" fill="#942d19"/>
    <g fill="#421c10">{words}</g>
    <path d="M12 14H43M19 42.7H36M18 69H37" stroke="#b62e16" stroke-width=".48"/>
    <use xlink:href="#rosette" transform="translate(27.5 42.7) scale(.42)"/>
    <use xlink:href="#rosette" transform="translate(5 6) scale(.42)"/>
    <use xlink:href="#rosette" transform="translate(50 71) scale(.42)"/>"""


def opening(i: int) -> str:
    # Source left edge at row 14 of each _BUCH_OEFFNEN cell, adjusted to the top of the binding.
    x = (68, 68, 68, 68, 66, 59, 52, 45, 38, 32, 26, 21, 16, 14)[i]
    y = 10 if i < 5 else 10 - (69 - x) * 0.17
    art = """<path d="M0 88H108V95H0Z" fill="url(#turn)"/>
    <path d="M102 0H108V95L89 92Z" fill="url(#hide)"/>
    <path d="M103 0L101 14H108V0" fill="url(#gold)"/>
    <path d="M74 10L106 15L93 95L61 89Z" fill="url(#turn)" stroke="#1b0c06" stroke-width=".6"/>"""
    art += f'<g transform="matrix(.49 .079 -.17 1 74 11)">{leaf(True)}</g>'
    if i < 4:
        face = f"""<rect width="55" height="77" rx="1" fill="url(#hide)"/>
        <path d="M7 8L48 69M48 8L7 69M28 6L48 38L28 71L6 38Z" fill="none" stroke="#cd7941" stroke-width=".4"/>
        <rect x="3" y="3" width="49" height="71" rx="1" fill="none" stroke="url(#gold)" stroke-width=".75"/>
        <rect x="5" y="5" width="45" height="67" rx="1" fill="none" stroke="#d7983b" stroke-width=".5" stroke-dasharray="1 .7"/>
        <g transform="translate(-4.5 -8) scale(.2)">{wheel(87, "#ffd277", 0.96)}</g>
        <circle cx="27.5" cy="38.5" r="11" fill="url(#blue)" stroke="#f7c569" stroke-width=".8"/>
        <g fill="url(#gold)">{legend("G", 21, 31, 13, 15)}</g>
        <use xlink:href="#rosette" transform="translate(27.5 14) scale(.7)"/>
        <use xlink:href="#rosette" transform="translate(27.5 63) scale(.7)"/>"""
        width = [33, 23, 13, 5][i]
    else:
        face = leaf(False)
        width = 72 - x
    return art + f"""<g transform="matrix({width / 55} {width * 0.003} -.17 1 {x} {y})">
    <rect width="58" height="78" fill="#35150a"/>
    <rect x="2" width="55" height="78" fill="url(#gold)"/>
    <g transform="translate(1.5 0) scale(.995 1)">{face}</g></g>"""


def draw(name: str, i: int) -> tuple[str, str]:
    if name == "_BUCH_BUTTONS":
        arrow = """<path d="M1.5 7V1.5H10M16 1.5H24.5V7M1.5 10V15.5H10M16 15.5H24.5V10" fill="none" stroke="#b88d44"/>
        <path d="M5 3L14 8.5L5 14L8.5 8.5ZM11 3L22 8.5L11 14L15 8.5Z" fill="url(#gold)" stroke="#331404" stroke-width=".7"/>"""
        if i:
            arrow = f'<g transform="translate(26) scale(-1 1)">{arrow}</g>'
        return arrow, "0 0 25 16"
    if name == "_BUCH":
        return vellum() + spread(), "0 0 547 415"
    if name == "_BUCH_OEFFNEN":
        return vellum() + opening(i), "0 0 108 95"
    if name == "_PERGAMENT_ROLLE":
        return vellum() + scroll(i), "0 0 732 83"
    return (
        vellum()
        + """<rect width="400" height="126" fill="url(#leaf)"/><rect width="400" height="126" fill="url(#fibres)"/>""",
        "0 0 400 126",
    )
