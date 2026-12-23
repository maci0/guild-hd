"""Scalable slider parts and window trim, in original sprite coordinates at 8×."""

PLAYERS = {
    "BLAU": ("11195e", "3447c6", "afcaff"),
    "GELB": ("735407", "efb91c", "fff897"),
    "GRUEN": ("034425", "17a94a", "baf89a"),
    "LILA": ("4e145f", "b440cf", "fac4ff"),
    "ROT": ("660b1e", "c5282e", "ffb789"),
    "SCHWARZ": ("100e11", "4e3b33", "c2a789"),
    "TUERKIS": ("074549", "1aaa9f", "affff5"),
    "WEISS": ("5c5c67", "d8d8de", "fffef4"),
}
BANKS = {
    *("_SLIDER_PLAYER_" + c for c in PLAYERS),
    "_SLIDER_INPUT",
    "_SLIDER_GOLD_WAAGERECHT",
    "_SLIDER_LOADING",
    "_SLIDER_WAAGERECHT_BLACK",
    "_SLIDER_WAAGERECHT_BLACK_SMALL",
    "_ZUSTANDSBALKEN_SENKRECHT",
    "_ZUSTANDSBALKEN_WAAGERECHT",
    "_WIN_BORDER",
    "_WIN_BORDER_PERGA",
    "_BUTTON_PULLDOWN",
}


def glass(colour: str) -> str:
    low, mid, high = PLAYERS[colour] if colour else ("03030a", "151a20", "586070")
    return f"""<defs><linearGradient id="glass" x2="0" y2="1">
    <stop stop-color="#{low}"/><stop offset=".23" stop-color="#{mid}"/>
    <stop offset=".39" stop-color="#{high}"/><stop offset=".49" stop-color="#{mid}"/>
    <stop offset=".86" stop-color="#{low}"/><stop offset="1" stop-color="#{mid}"/>
    </linearGradient></defs>"""


def rail(w: int, h: int, colour: str, *, open_centre: bool = False) -> str:
    # Both ends must meet a copy of the rail without a step in the highlight.
    edge = max(2, h * 0.095)
    shell = f"""<rect width="{w}" height="{h}" fill="#221308"/>
    <rect y="1" width="{w}" height="{h - 2}" fill="url(#gold)"/>
    <path d="M0 2H{w}M0 {h - 3}H{w}" stroke="#fff6b2" stroke-width="1.2"/>"""
    if open_centre:
        return f'<defs><clipPath id="edge"><path d="M0 0H{w}V{edge}H0ZM0 {h}H{w}V{h - edge}H0Z"/></clipPath></defs><g clip-path="url(#edge)">{shell}</g>'
    body = f"""<rect y="{edge}" width="{w}" height="{h - 2 * edge}" fill="#110c0a"/>
    <rect y="{edge + 1}" width="{w}" height="{h - 2 * edge - 2}" fill="url(#glass)"/>"""
    count = max(1, round(w / (h * 0.6)))
    step = w / count
    cut = "".join(
        f"M{step * (j + 0.5)} {h * 0.2}l{step * 0.32} {h * 0.3}l{-step * 0.32} {h * 0.3}l{-step * 0.32} {-h * 0.3}Z"
        for j in range(count)
    )
    return (
        glass(colour)
        + shell
        + body
        + f"""<path d="{cut}" fill="none" stroke="#fff7c1" stroke-width="{h * 0.012}" opacity=".2"/>
    <path d="M0 {h * 0.407}H{w}" stroke="#fff" opacity=".38" stroke-width="{h * 0.014}"/>"""
    )


def jewel(x: float, y: float, r: float, sign: str = "") -> str:
    facets = "".join(f'<path transform="rotate({a})" d="M-5 -42L0 -46L5 -42L0 -38Z"/>' for a in range(0, 360, 15))
    if sign:
        line = "M-24 0H24" + ("M0 -24V24" if sign == "+" else "")
        mark = f"""<path d="{line}" stroke="#1d100b" stroke-width="11" stroke-linecap="round"/>
        <path d="{line}" stroke="#ffce61" stroke-width="8" stroke-linecap="round"/>
        <path d="{line}" stroke="#fff7c1" stroke-width="3" transform="translate(0 -2)"/>"""
    else:
        mark = '<ellipse cx="-10" cy="-20" rx="14" ry="5" fill="#d7faff" opacity=".55" transform="rotate(-23)"/>'
    return f"""<g transform="translate({x} {y}) scale({r / 50})">
    <circle r="49" stroke="#241000" stroke-width="2" fill="url(#gold)"/>
    <circle r="42" fill="none" stroke="#79420c" stroke-width="6"/>
    <g fill="#ffe69c">{facets}</g>
    <circle r="37" stroke="#492513" stroke-width="2" fill="url(#cabochon)"/>
    <path d="M-30 14Q-9 48 22 24Q-10 40 -30 14" fill="#63a4e8"/>
    {mark}</g>"""


def handle(w: int, h: int) -> str:
    return f"""<g transform="scale({w / 300} {h / 100})">
    <path d="M1 50L33 2H267L299 50L267 98H33Z" fill="url(#gold)" stroke="#321904" stroke-width="3"/>
    <path d="M13 50L39 11H261L287 50L261 89H39Z" fill="url(#blue)" stroke="#62320c" stroke-width="3"/>
    <path d="M30 50L49 21H251L270 50L251 79H49Z" stroke="#fff2a4" opacity=".55" fill="none"/>
    <path d="M41 38L50 24H246Z" fill="#b3edff" opacity=".33"/>
    <use xlink:href="#rosette" transform="translate(34 50) scale(1.45)"/>
    <use xlink:href="#rosette" transform="translate(266 50) scale(1.45)"/></g>"""


def brass_end(w: int, h: int, arrow: bool) -> str:
    start = w * 0.49 if arrow else 0
    head = (
        f"""<path d="M2 {h / 2}L{start + 7} 4V{h - 4}Z" fill="url(#gold)" stroke="#28170a" stroke-width="3"/>
    <path d="M19 {h / 2}L{start - 3} 17V{h - 17}Z" fill="url(#cabochon)"/>
    <path d="M28 {h / 2}L{start - 8} 25L{start - 13} {h * 0.4}Z" fill="#a0cced" opacity=".6"/>"""
        if arrow
        else ""
    )
    return head + f"""<g transform="translate({start} 0) scale({(w - start) / 100} {h / 100})">
    <path d="M100 1H43L30 17H20L15 34L1 43V57L15 66L20 83H30L43 99H100Z" fill="url(#gold)" stroke="#321906" stroke-width="2"/>
    <path d="M16 34V66M30 17V83M48 3V97M86 3V97" stroke="#491f05" stroke-width="4"/>
    <path d="M20 30V70M34 14V86M52 5V95M90 5V95" stroke="#fff1a8" stroke-width="2"/>
    <path d="M68 9L81 50L68 91L55 50Z" fill="#622e0c" stroke="#ffe492"/>
    <use xlink:href="#rosette" transform="translate(68 50) scale(2.22)"/></g>"""


def border(i: int, w: int, h: int, parchment: bool) -> str:
    # Window frames store short strips at different offsets, including a padded last column.
    low, mid, high = ("#270e04", "#6b2814", "#cb8650") if parchment else ("#381a06", "#b87822", "#ffeb94")

    def strip(length: int) -> str:
        cuts = "".join(f"M{x} 8l6 -3l6 3l-6 3Z" for x in range(2, length - 10, 16))
        return f"""<rect width="{length}" height="16" fill="{low}"/>
        <rect y="1" width="{length}" height="14" fill="{mid}"/>
        <path d="M0 2H{length}M0 13H{length}" stroke="{high}" stroke-width="2"/>
        <path d="{cuts}" fill="{low}" stroke="{high}" stroke-width=".8"/>"""

    if i >= 9:
        return f'<g transform="translate({w} 0) rotate(90)">{strip(h)}</g>'
    if i >= 4:
        return f'<g transform="translate(0 {h - 16})">{strip(w)}</g>'
    return f"""<g transform="translate({w if i % 2 else 0} {h if i >= 2 else 0}) scale({-1 if i % 2 else 1} {-1 if i >= 2 else 1})">
    {strip(w)}<g transform="translate(16 0) rotate(90)">{strip(h)}</g>
    <path d="M1 1H36Q17 17 1 36Z" fill="{mid}" stroke="{low}"/>
    <path d="M3 32V3H32L11 11Z" stroke="{high}" fill="none"/>
    <use xlink:href="#rosette" transform="translate(11 11) scale(1.72)"/></g>"""


def gauge(name: str, i: int, w: int, h: int) -> str:
    if name.startswith("_WIN_BORDER"):
        return border(i, w, h, name.endswith("PERGA"))
    if name.startswith("_ZUSTANDSBALKEN"):
        if i in (0, 3):
            return '<circle cx="24" cy="24" r="23" stroke="#351e08" stroke-width="2" fill="url(#gold)"/><use xlink:href="#rosette" transform="translate(24 24) scale(3)"/>'
        col = {1: "GRUEN", 2: "GELB", 4: "ROT"}[i]
        if w > h:
            return rail(w, h, col)
        width = w - 8 if i == 1 else w
        return f'<g transform="translate({w} 0) rotate(90)">{rail(h, width, col)}</g>'
    if name == "_SLIDER_INPUT":
        if i == 3:
            return handle(w, h)
        if i == 2:
            return f'<g transform="translate({w} 0) rotate(90)">{rail(h, 48, "")}</g>'
        content = f'<g transform="translate({w} 104) rotate(90)">{rail(h - 104, 48, "")}</g>' + jewel(
            68, 62, 60, "+" if i == 0 else "-"
        )
        return content if i == 0 else f'<g transform="translate(0 {h}) scale(1 -1)">{content}</g>'
    if name == "_SLIDER_GOLD_WAAGERECHT":
        if i in (1, 2, 4):
            return rail(w, h, "")
        if i == 3:
            return handle(w, h)
        right = i in (5, 7)
        x = 184 if right else 192
        track = f'<g transform="translate({x + 52} 52)">{rail(w - x - 52, 48, "")}</g>' if i < 6 else ""
        wing = """<g transform="translate(0 76)" fill="url(#gold)" stroke="#51290e" stroke-width="2">
        <path id="curl" d="M3 0L36 -14L57 -36Q45 -9 94 -10C120 -79 167 -55 149 -33Q132 -23 135 -42C109 -46 102 3 151 -4L150 2H45L30 -3Z"/>
        <use xlink:href="#curl" transform="scale(1 -1)"/><use xlink:href="#rosette" transform="translate(54 0) scale(2.45)"/></g>"""
        content = track + wing + jewel(x, 76, 68, "+" if right else "-")
        return f'<g transform="translate({w} 0) scale(-1 1)">{content}</g>' if right else content
    if i in (1, 2, 4):
        if i == 1:
            return rail(w, h, "", open_centre=name.endswith("_SMALL"))
        col = name.removeprefix("_SLIDER_PLAYER_") if name.startswith("_SLIDER_PLAYER_") else "GRUEN"
        if name == "_SLIDER_WAAGERECHT_BLACK" and i == 4:
            col = "GELB"
        return rail(w, h, col)
    if name == "_SLIDER_LOADING" or name.endswith("_SMALL"):
        return f"""<rect width="{w}" height="{h}" fill="#311609"/>
        <rect x="2" y="1" width="{w - 4}" height="{h - 2}" fill="url(#gold)"/>
        <rect x="5" y="5" width="{w - 10}" height="{h - 10}" fill="none" stroke="#64330d" stroke-width="2"/>
        <use xlink:href="#rosette" transform="translate({w / 2} {h / 2}) scale({w / 14})"/>"""
    if i == 3:
        backing = f'<rect width="{w}" height="{h}" fill="black"/>' if "_PLAYER_" in name else ""
        return backing + jewel(w / 2, h / 2, h / 2)
    end = brass_end(w, h, name == "_SLIDER_WAAGERECHT_BLACK")
    return f'<g transform="translate({w} 0) scale(-1 1)">{end}</g>' if i == 5 else end


def die(i: int) -> str:
    """Three engraved faces in the orientation of the seven _WUERFELSEITE sprites."""

    def pips(n: int) -> str:
        coords = []
        if n % 2:
            coords.append((50, 50))
        if n >= 2:
            coords.extend([(74, 26), (26, 74)])
        if n >= 4:
            coords.extend([(26, 26), (74, 74)])
        if n == 6:
            coords.extend([(26, 50), (74, 50)])
        return "".join(f'<use xlink:href="#pip" x="{x}" y="{y}"/>' for x, y in coords)

    top = (
        pips(i + 1)
        if i < 6
        else """<path d="M32 34Q31 15 50 15C79 15 76 40 59 50L50 56V62" stroke="#251610" stroke-width="12" fill="none" stroke-linecap="round"/>
    <use xlink:href="#pip" x="50" y="80"/>"""
    )
    front = [4, 1, 4, 5, 2, 5, 4][i]
    side = [2, 4, 1, 1, 1, 3, 2][i]
    dots = "".join(f'<circle cx="{x}" cy="10" r=".9"/>' for x in range(20, 81, 4))
    return f"""<defs>
    <radialGradient id="pipWell" cx=".65" cy=".84" r=".68">
    <stop stop-color="#563c28"/><stop offset=".45" stop-color="#241b17"/><stop offset="1" stop-color="#090707"/>
    </radialGradient>
    <g id="pip"><circle r="9.4" fill="#fff6d1"/><circle cy="-.9" r="8.8" fill="#634727"/>
    <circle cy="-.5" r="7.5" fill="url(#pipWell)"/>
    <path d="M-5 4Q0 9 5 4Q1 6 -5 4Z" fill="#b39868"/></g>
    <g id="beading" fill="#926634">{dots}
    <path d="M11 11L18 8L15 15L8 18Z" fill="#875729"/></g>
    <g id="carving"><rect x="6" y="6" width="88" height="88" rx="10" fill="none" stroke="#886135" stroke-width=".8"/>
    <rect x="7" y="7" width="86" height="86" rx="9" fill="none" stroke="#fff6cf" stroke-width=".8"/>
    <use xlink:href="#beading"/><use xlink:href="#beading" transform="rotate(90 50 50)"/>
    <use xlink:href="#beading" transform="rotate(180 50 50)"/><use xlink:href="#beading" transform="rotate(270 50 50)"/></g>
    </defs>
    <path d="M6 23Q6 19 11 17L58 3Q65 1 69 7L91 44Q94 47 92 55L88 77Q87 82 81 84L41 98Q33 100 29 94L11 58Z" fill="#714f2e" stroke="#26180f" stroke-width="1.2"/>
    <g transform="matrix(.595 -.206 -.021 .308 32.8 68.6)">
    <rect width="100" height="100" rx="10" fill="url(#ivory)"/><use xlink:href="#carving"/>
    {pips(front)}<rect width="100" height="100" rx="10" fill="#402610" opacity=".45"/></g>
    <g transform="matrix(.243 .452 .004 .31 7.3 22)">
    <rect width="100" height="100" rx="11" fill="url(#ivory)"/><use xlink:href="#carving"/>
    {pips(side)}<rect width="100" height="100" rx="11" fill="#382414" opacity=".65"/></g>
    <g transform="matrix(.592 -.198 .272 .485 5.8 20.5)">
    <rect x="1" y="1" width="98" height="98" rx="11" fill="url(#ivory)" stroke="#fff5ce" stroke-width="2"/>
    <use xlink:href="#carving"/>{top}</g>"""
