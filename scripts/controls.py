"""Scalable game artwork for the fixed-size interface sprite banks."""

from pathlib import Path

import cairosvg
import cards
import gauges
import insignia
import joinery
import manuscript

from models import project_root

GOLD = """
<linearGradient id="gold" x2=".26" y2="1">
 <stop stop-color="#fff4b7"/><stop offset=".16" stop-color="#d39132"/>
 <stop offset=".38" stop-color="#885117"/><stop offset=".48" stop-color="#ffe895"/>
 <stop offset=".59" stop-color="#b57828"/><stop offset=".88" stop-color="#f8cf69"/>
 <stop offset="1" stop-color="#713409"/>
</linearGradient>
<radialGradient id="blue" cx=".37" cy=".18" r=".85">
 <stop stop-color="#618ed3"/><stop offset=".32" stop-color="#194d95"/>
 <stop offset=".74" stop-color="#082858"/><stop offset="1" stop-color="#040e24"/>
</radialGradient>
<linearGradient id="red" x2="0" y2="1">
 <stop stop-color="#3c0d09"/><stop offset=".22" stop-color="#a93124"/>
 <stop offset=".61" stop-color="#832014"/><stop offset="1" stop-color="#440808"/>
</linearGradient>
"""


BANKS = {
    *gauges.BANKS,
    *insignia.BANKS,
    *joinery.BANKS,
    *manuscript.BANKS,
    "_POKERKARTEN",
    "_WUERFELSEITE",
    "_SYSTEM_ICONS",
    "_BUTTON_RED",
    "_BUTTON_RED_SMALL",
    "_F_TASTEN",
    "_MAIN_MENU_RAHMEN",
    "_OPTIONS_RAHMEN",
    "_PANEL_KOMPASS",
    "_PANEL_MINUTEN",
    "_PANEL_STUNDEN",
    "_ORNAMENTS_BLACK",
    "_HEADLINE_GOLD_SMALL",
    "_HEADLINE_GOLD_BIG",
    "_HEADLINE_BLACK_SMALL",
    "_HEADLINE_BLACK_BIG",
}

ENAMEL = """
<linearGradient id="ivory" x2=".34" y2="1">
<stop stop-color="#fff9d5"/><stop offset=".13" stop-color="#eddebc"/><stop offset=".66" stop-color="#c0ae8e"/>
<stop offset=".88" stop-color="#eadfbc"/><stop offset="1" stop-color="#fff5ce"/></linearGradient>
<linearGradient id="silver" x2=".92" y2=".18">
<stop stop-color="#35323b"/><stop offset=".24" stop-color="#fff7db"/><stop offset=".47" stop-color="#bfbac2"/>
<stop offset=".5" stop-color="#57576a"/><stop offset="1" stop-color="#161729"/></linearGradient>
<radialGradient id="cabochon" cx=".27" cy=".19" r=".84">
<stop stop-color="#fffad6"/><stop offset=".2" stop-color="#749ecc"/><stop offset=".56" stop-color="#163c71"/>
<stop offset=".91" stop-color="#020e28"/><stop offset="1" stop-color="#3470ab"/></radialGradient>
<g id="rosette">
<circle r="5.4" fill="#190e09"/><circle r="4.8" fill="url(#gold)"/>
<path d="M0 -4L1 -1L4 0L1 1L0 4L-1 1L-4 0L-1 -1Z" fill="#673817"/>
<circle r="2.6" fill="url(#cabochon)" stroke="#ffe6a1" stroke-width=".43"/>
</g>
"""


def flourish(black: bool, i: int) -> str:
    colour = "#2a190d" if black else "url(#gold)"
    glint = "#9c702e" if black else "#fff9c1"
    transform = "translate(288 0) scale(-1 1)" if i else ""
    return f"""<g transform="{transform}" stroke-linejoin="round">
    <g stroke="#4a240b" stroke-width="2" fill="{colour}">
    <path d="M3 50L42 43L68 25L96 44H165L182 32L194 45H233L240 21L247 45H288V55H247L240 79L233 55H194L182 68L165 56H96L68 75L42 57Z"/>
    <path id="sprig" d="M77 45C112 43 106 6 142 4Q171 1 171 25Q157 7 143 19Q134 27 153 33Q135 41 128 28L105 46Q124 34 147 46Z"/>
    <use xlink:href="#sprig" transform="translate(0 100) scale(1 -1)"/>
    </g>
    <path d="M7 50L51 47L68 35L88 50L68 60L52 51ZM99 49H285L239 52L182 58L176 51Z" fill="{glint}"/>
    <path d="M93 46C122 33 118 -1 157 10M93 54C122 67 118 101 157 90M240 32V65"
    fill="none" stroke="{glint}" stroke-width="2"/>
    <use xlink:href="#rosette" transform="translate(182 50) scale(1.65)"/></g>"""


def corner(i: int) -> str:
    return f"""<g transform="translate({100 if i % 2 else 0} {100 if i >= 2 else 0}) scale({-1 if i % 2 else 1} {-1 if i >= 2 else 1})">
    <g stroke="#9a7134" stroke-width=".85" fill="#291307">
    <path id="vine" d="M8 16C27 7 35 27 45 14Q54 1 66 13Q77 23 89 5L98 11L90 19L81 16Q69 25 61 16C47 6 49 31 62 24C59 36 43 28 44 20C34 34 23 17 19 26L10 32Z"/>
    <use xlink:href="#vine" transform="matrix(0 1 1 0 0 0)"/>
    <path d="M3 3L28 10L14 14L10 28Z"/><path d="M11 12L27 18L39 39L18 27Z"/>
    </g><use xlink:href="#rosette" transform="translate(18 18)"/></g>"""


def frame(w: int, h: int, thick: int) -> str:
    # Stay within the original five- or seven-pixel ring, including the corner stones.
    rails = "".join(
        f'<rect x="{k * thick}" y="{k * thick}" width="{w - 2 * k * thick}" height="{h - 2 * k * thick}" stroke="{col}" stroke-width="{weight * thick}"/>'
        for k, weight, col in [
            (0.5, 1, "#180d08"),
            (0.5, 0.82, "url(#gold)"),
            (0.5, 0.62, "#482712"),
            (0.5, 0.51, "#251612"),
            (0.5, 0.13, "url(#gold)"),
        ]
    )
    stones = ""
    for x in (thick / 2, w - thick / 2):
        for y in (thick / 2, h - thick / 2):
            stones += f'<use xlink:href="#rosette" transform="translate({x} {y}) scale({thick / 11})"/>'
    for edge in range(4):
        length = (w if edge % 2 == 0 else h) - 2 * thick
        count = round(length / thick)
        row = "".join(
            f'<path d="M{thick + length * (j + 0.5) / count} 0l{-thick * 0.36} {-thick * 0.2}l{-thick * 0.36} {thick * 0.2}l{thick * 0.36} {thick * 0.2}Z"/>'
            for j in range(1, count)
        )
        x, y = ((0, thick / 2), (w - thick / 2, 0), (w, h - thick / 2), (thick / 2, h))[edge]
        stones += f'<g transform="translate({x} {y}) rotate({edge * 90})" fill="#8d5027" stroke="#f4cc74" stroke-width="1.5">{row}</g>'
    return f'<g fill="none">{rails}</g>' + stones


def keycap(i: int) -> str:
    from font_symbols import fit
    from fontTools.pens.svgPathPen import SVGPathPen

    from fonts import alphabet

    letters = alphabet(1)
    legend = ""
    label = f"F{i + 1}"
    for j, c in enumerate(label):
        pen = SVGPathPen(None)
        cell = 61 if len(label) == 2 else 46
        width = (cell - 7) * (0.68 if c == "1" else 1)
        fit(letters[c], 162 + cell * (j + 0.5 - len(label) / 2) - width / 2, 0, width, 78).draw(pen)
        legend += f'<path d="{pen.getCommands()}"/>'
    return f"""<path d="M41 284L54 59L81 28H247L282 65V284Z" fill="url(#silver)" stroke="#21180e" stroke-width="5"/>
    <path d="M41 284L79 226H249L282 284Z" fill="#85745b" stroke="#473325" stroke-width="4"/>
    <path d="M60 275L81 238H247L268 275" fill="none" stroke="#e4c488" stroke-width="3"/>
    <rect x="63" y="26" width="201" height="205" rx="19" fill="url(#ivory)" stroke="#482a10" stroke-width="5"/>
    <rect x="74" y="36" width="179" height="182" rx="14" fill="none" stroke="#866137" stroke-width="2"/>
    <path d="M94 49H230M94 205H230" stroke="#fff8d3" stroke-width="3"/>
    <use xlink:href="#rosette" transform="translate(163 56) scale(1.6)"/>
    <g transform="translate(0 170) scale(1 -1)" fill="#2e190c" stroke="#fff3cb" stroke-width="1">{legend}</g>"""


def dial(name: str, i: int) -> str:
    # All 48 original frames keep their pivot in the top-left anchored cell.
    if name == "_PANEL_KOMPASS":
        pivot = 128
        tip = """<g transform="scale(.91)"><path d="M0 -83L51 79L0 41L-51 79Z" fill="url(#silver)" stroke="#271b13" stroke-width="4"/>
        <path d="M0 -78L-44 69L0 22Z" fill="#fff4d0"/>
        <path d="M0 -73L44 68L0 22Z" fill="#47404a"/>
        <path d="M0 -84L-11 -46L0 -54L11 -46Z" fill="#c32519" stroke="#610b05" stroke-width="2"/>
        <path d="M0 -45V37" stroke="#bb8847" stroke-width="3"/></g>"""
    else:
        pivot = 184
        length = 169 if name == "_PANEL_MINUTEN" else 110
        tip = f"""<g transform="scale(1 {length / 170})">
        <path d="M0 -170L11 -112L7 -62L12 -32L7 -5H-7L-12 -32L-7 -62L-11 -112Z"
            stroke="#261205" stroke-width="3" fill="url(#gold)"/>
        <path d="M0 -155L6 -112L0 -48L-6 -112Z" fill="#152139" stroke="#ffe9a4" stroke-width="1.8"/>
        <path d="M0 -143V-70" stroke="#95b9e9" stroke-width="1.4"/>
        <use xlink:href="#rosette" transform="translate(0 -31) scale(1.48)"/></g>"""
    return f'<g transform="translate({pivot} {pivot}) rotate({7.5 * i})">{tip}<use xlink:href="#rosette" transform="scale(1.21)"/></g>'


def system(i: int) -> str:
    if i in (3, 4):
        rotate = 180 if i == 4 else 0
        return f"""<g transform="rotate({rotate} 50 50)">
        <path d="M50 2L97 86 50 98 3 86Z" fill="url(#gold)" stroke="#351805" stroke-width="3"/>
        <path d="M50 15L86 81 50 89 14 81Z" fill="url(#blue)" stroke="#472909" stroke-width="2"/>
        <path d="M50 20L22 77 50 58Z" fill="#a4d8ff" opacity=".42"/></g>"""
    if i == 8:
        frame = '<ellipse cx="50" cy="50" rx="47" ry="45"/>'
        symbol = "M33 32C15 30 12 76 29 73C49 69 50 25 29 41M58 29L51 72M54 57Q68 55 79 26M56 56Q71 81 82 57"
    else:
        frame = '<rect x="4" y="4" width="92" height="92" rx="5"/>'
        symbol = {0: "M21 52L41 71 79 27", 1: "M24 24L76 76M76 24L24 76", 6: "M23 50H77", 7: "M23 50H77M50 23V77"}.get(
            i, ""
        )
    width = 3.4 if i == 8 else 7
    pins = (
        ""
        if i == 8
        else "".join(
            f'<circle cx="{x}" cy="{y}" r="2.2" fill="#ffeb9d" stroke="#64340b"/>' for x in (6, 94) for y in (6, 94)
        )
    )
    inset = (
        ""
        if i == 8
        else "".join(
            f'<g transform="rotate({a} 50 50)"><path d="M12 25V12H25L17 17Z" fill="url(#gold)"/><use xlink:href="#rosette" transform="translate(14 14) scale(.68)"/></g>'
            for a in range(0, 360, 90)
        )
    )
    rays = "".join(f'<path transform="rotate({a} 50 50)" d="M50 14L51.2 33H48.8Z"/>' for a in range(0, 360, 10))
    return f"""
    <g fill="url(#blue)" stroke="#321804" stroke-width="8">{frame}</g>
    <g fill="none" stroke="url(#gold)" stroke-width="6">{frame}</g>
    <g fill="none" transform="translate(10 10) scale(.8)" stroke="#ebc878" stroke-width=".8">{frame}</g>
    <g fill="#98cfff" opacity=".13">{rays}</g>
    <path d="M22 30Q50 7 78 30Q52 20 22 30Z" fill="#fff5b8" opacity=".23"/>
    {inset}{pins}<g fill="none" stroke-linejoin="round" stroke-linecap="round">
    <path d="{symbol}" stroke="#030c22" stroke-width="{width + 2}" transform="translate(0 1.2)"/>
    <path d="{symbol}" stroke="#de932d" stroke-width="{width}"/>
    <path d="{symbol}" stroke="#ffeb9d" stroke-width="{width * 0.54}" transform="translate(0 -.8)"/>
    </g>"""


def button(i: int, w: int, h: int) -> str:
    # Rails have only a vertical gradient so left, repeating centre and right join exactly.
    body = f"""<rect width="{w}" height="{h}" fill="#301309"/>
    <rect y="3" width="{w}" height="{h - 6}" fill="url(#gold)"/>
    <rect y="10" width="{w}" height="{h - 20}" fill="#3e100a"/>
    <rect y="13" width="{w}" height="{h - 26}" fill="url(#red)"/>
    <path d="M0 16H{w}M0 {h - 16}H{w}" stroke="#f7bc66" opacity=".55"/>"""
    # A repeating gilt braid on each rail. The enamel centre stays clear for text.
    braid = "".join(f'<path d="M{x - 5} 0L{x} -2L{x + 5} 0L{x} 2Z"/>' for x in range(8, w - 5, 12))
    for y in (6.5, h - 6.5):
        body += f'<g transform="translate(0 {y})" fill="#793414" stroke="#ffdc88" stroke-width=".7">{braid}</g>'
    if i >= 3:
        body += f'<rect y="13" width="{w}" height="{h - 26}" fill="#ff5424" opacity=".22"/>'
    if i % 3 != 2:
        body += f"""<rect width="14" height="{h}" fill="url(#gold)" stroke="#361503" stroke-width="2"/>
        <path d="M7 5V{h - 5}" stroke="#ffe590" stroke-width="1.5"/>
        <g transform="translate(11 {h / 2})">
        <path d="M0 -24Q3 -10 14 0Q3 10 0 24L-10 0Z" fill="url(#gold)" stroke="#552209" stroke-width="2"/>
        <path d="M0 -11L7 0 0 11 -6 0Z" fill="url(#blue)" stroke="#ffe482"/>
        <path d="M0 -7L-3 0H1Z" fill="#bceeff"/></g>"""
        for sign in (-1, 1):
            body += f"""<g transform="translate(8 {h / 2}) scale({min(1, (w - 18) / 54)} {sign * h / 264})">
            <path d="M4 22C7 67 54 49 36 31C21 23 21 47 32 38C37 64 53 62 60 43C61 84 31 72 26 57Q6 50 5 98Z"
            fill="url(#gold)" stroke="#661a0d" stroke-width="1.8"/>
            <path d="M6 31Q18 57 39 54" stroke="#ffdc88" fill="none" stroke-width="1.3"/>
            <use xlink:href="#rosette" transform="translate(5 103) scale(1.35)"/></g>"""
    if i % 3 == 1:
        body = f'<g transform="translate({w} 0) scale(-1 1)">{body}</g>'
    return body


def draw(dest: Path, size: tuple[int, int]) -> None:
    w, h = size
    i = int(dest.stem.rsplit("_", 1)[1])
    name = dest.parent.name
    box = f"0 0 {w} {h}"
    if name in joinery.BANKS:
        content, box = joinery.draw(name, i)
    elif name in manuscript.BANKS:
        content, box = manuscript.draw(name, i)
    elif name in insignia.BANKS:
        original = project_root() / "original/gfx/GILDE_ADD_ON_ENGLISH" / name / dest.name
        content, box = insignia.draw(original, i)
    elif name == "_POKERKARTEN":
        content = cards.card(i)
        box = "0 0 320 480"
    elif name == "_WUERFELSEITE":
        content = gauges.die(i)
        box = "0 0 100 100"
    elif name == "_BUTTON_PULLDOWN":
        if i % 3 != 1:
            content = button(i, w, h)
        else:
            content = button(2 if i == 1 else 5, w, h) + f"""<g transform="translate({w - 88} {h / 2})">
            <path d="M-85 -70H60L82 -42V42L60 70H-85L-94 52V-52Z" fill="url(#gold)" stroke="#411d09" stroke-width="4"/>
            <path d="M-78 -62H56L73 -39V39L56 62H-78Z" fill="url(#blue)" stroke="#ffdf87" stroke-width="2"/>
            <path d="M-58 -31H49L-5 35Z" fill="url(#gold)" stroke="#25130a" stroke-width="4"/>
            <path d="M-45 -25H36L-6 -14Z" fill="#fff4b1"/>
            <use xlink:href="#rosette" transform="translate(-5 48) scale(1.6)"/></g>"""
        if i % 3 != 2:
            radius = 21 if i % 3 == 0 else 12
            x = 0 if i % 3 == 0 else -radius
            content = f"""<defs><clipPath id="cap"><rect x="{x}" width="{w + radius}" height="{h}" rx="{radius}"/></clipPath></defs>
            <g clip-path="url(#cap)">{content}</g>"""
    elif name in gauges.BANKS:
        content = gauges.gauge(name, i, w, h)
    elif name.startswith("_HEADLINE"):
        content = flourish("BLACK" in name, i)
        box = "0 0 288 100"
    elif name == "_ORNAMENTS_BLACK":
        content = corner(i)
        box = "0 0 100 100"
    elif name in ("_MAIN_MENU_RAHMEN", "_OPTIONS_RAHMEN"):
        content = frame(w, h, 40 if name == "_MAIN_MENU_RAHMEN" else 56)
    elif name == "_F_TASTEN":
        content = keycap(i)
        box = "0 0 288 288"
    elif name.startswith("_PANEL_"):
        content = dial(name, i)
    elif name == "_SYSTEM_ICONS":
        content = system(i)
        box = "0 0 100 100"
    elif name in ("_BUTTON_RED", "_BUTTON_RED_SMALL"):
        content = button(i, w, h)
    else:
        raise ValueError(name)
    gold = GOLD if dest.parent.name == "_SYSTEM_ICONS" else GOLD.replace('x2=".26"', 'x2="0"')
    svg = f"""<svg xmlns:xlink="http://www.w3.org/1999/xlink" xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="{box}"
    preserveAspectRatio="none"><defs>{gold}{ENAMEL}</defs>{content}</svg>"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.with_suffix(".svg").write_text(svg)
    part = dest.with_suffix(".part")
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(part))
    part.replace(dest)
