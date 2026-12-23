"""Carved wooden window pieces and inset controls, in original pixel coordinates."""

BANKS = {"_HOLZ_RAHMEN", "_FORM_RAHMEN", "_WIN_ICONS"}

WALNUT = """<defs>
<linearGradient id="pressed" x2="0" y2="1"><stop stop-color="#54210b"/><stop offset=".6" stop-color="#b6772e"/><stop offset="1" stop-color="#f6cd7b"/></linearGradient>
<linearGradient id="walnut" x2="0" y2="1">
<stop stop-color="#1e0e0b"/><stop offset=".05" stop-color="#8c4927"/>
<stop offset=".16" stop-color="#381a10"/><stop offset=".22" stop-color="#39180b"/>
<stop offset=".52" stop-color="#834123"/><stop offset=".78" stop-color="#34130a"/>
<stop offset=".88" stop-color="#140904"/><stop offset=".94" stop-color="#70331b"/><stop offset="1" stop-color="#160905"/>
</linearGradient>
<g id="knot" fill="none">
<path d="M0 15C14 15 14 5 25 5S36 15 50 15M0 15C14 15 14 25 25 25S36 15 50 15" stroke="#170904" stroke-width="5"/>
<path d="M0 15C14 15 14 5 25 5S36 15 50 15M0 15C14 15 14 25 25 25S36 15 50 15" stroke="#aa6033" stroke-width="2.6"/>
<path d="M0 14C14 14 14 4 25 4S36 14 50 14M0 14C14 14 14 24 25 24S36 14 50 14" stroke="#f4be6d" stroke-width=".65"/>
<path d="M0 7C22 7 28 23 50 23M0 23C22 23 28 7 50 7" stroke="#200c06" stroke-width="4.8"/>
<path d="M0 7C22 7 28 23 50 23M0 23C22 23 28 7 50 7" stroke="url(#gold)" stroke-width="2.4"/>
<path d="M1 7C22 7 28 23 49 23M1 23C22 23 28 7 49 7" stroke="#612a0d" stroke-width=".57" stroke-dasharray=".57 1.03"/>
<path d="M0 12Q10 12 14 9M50 12Q40 12 36 9M0 18Q10 18 14 21M50 18Q40 18 36 21" stroke="#6c361f" stroke-width=".49"/>
<path d="M20 18L30 12" stroke="#2e1105" stroke-width="4"/>
<path d="M20 18L30 12" stroke="#f5c56d" stroke-width="2.3"/>
<path d="M25 7L28 9L25 11L22 9ZM25 19L28 21L25 23L22 21Z" fill="#1e0b07" stroke="#b7773f" stroke-width=".55"/>
</g></defs>"""


def rail(length: int, thickness: int, vertical: bool = False, variant: int = 0) -> str:
    count = max(1, round(length / (35 if vertical else 50)))
    width = 50 * count
    turn = "matrix(0 1 1 0 0 0)" if vertical else ""
    cells = "".join(f'<use xlink:href="#knot" x="{n * 50}"/>' for n in range(count))
    grain = "".join(
        f'<path d="M0 {y}q{width * 0.22} {a} {width * 0.5} 0T{width} {y}"/>'
        for y, a in [(4, 1.4), (8, -2.2), (10, 1), (12, 2), (15, -1), (18, 1.6), (21, -2), (25, 1.8)]
    )
    if variant:
        cells += f'<use xlink:href="#rosette" transform="translate({width / 2} 15) scale({0.6 + variant * 0.14})"/>'
    return f"""<g transform="{turn} scale({length / width} {thickness / 30})">
    <rect width="{width}" height="30" fill="url(#walnut)"/>
    <g stroke="#321008" fill="none" stroke-width=".6" opacity=".6">{grain}</g>
    <path d="M0 2H{width}M0 28H{width}" stroke="#df9945" stroke-width=".9"/>
    <path d="M0 3H{width}M0 29H{width}" stroke="#230d05" stroke-width=".75"/>
    {cells}</g>"""


def joint(x: int, y: int, thick: int) -> str:
    cx, cy = x + 8.5, y + thick / 2
    return f"""<g transform="translate({cx} {cy}) scale(1 {thick / 28})">
    <path d="M-14 -11L-8 -20Q9 -20 15 -16C29 -10 43 -11 53 -11Q26 -8 12 5L-9 18L-14 12Z" fill="url(#walnut)" stroke="#1d100c"/>
    <path d="M6 24Q11 12 50 14Q21 11 11 -5M-7 23Q0 7 26 -1T50 -13" fill="none" stroke="#1c0e07" stroke-width="4"/>
    <path d="M6 24Q11 12 50 14Q21 11 11 -5M-7 23Q0 7 26 -1T50 -13" fill="none" stroke="url(#gold)" stroke-width="1.65"/>
    <path d="M0 -20Q6 -6 20 0Q7 4 0 20Q-5 6 -15 0Q-4 -7 0 -20Z" fill="url(#gold)" stroke="#220b08"/>
    <path d="M19 11Q32 8 41 14Q30 14 19 11M20 -15Q33 -10 41 -12Q24 -7 20 -15" fill="#814016" stroke="#e4b56c" stroke-width=".8"/>
    <path d="M-6 -8L0 -17L7 -7M-6 8L0 17L7 7M-12 0L0 -16L15 0L0 16Z" stroke="#61290b" stroke-width=".73" fill="none" stroke-dasharray=".9 1"/>
    <path d="M0 -14L12 0L0 14L-11 0Z" fill="url(#red)" stroke="#441704"/>
    <path d="M0 -13L2 -8L0 -6L-2 -8ZM0 13L2 8L0 6L-2 8Z" fill="#ead482"/>
    <path d="M-8 0L0 -9L8 0L0 9Z" fill="#451015" stroke="#dda047" stroke-width=".6"/>
    <use xlink:href="#rosette" transform="scale(1.23)"/>
    </g>"""


def control(i: int) -> tuple[str, str]:
    if i >= 10:
        mark = '<path d="M2 2L6 6M2 6L6 2" stroke="#301507" stroke-width="1.3"/>' if i == 11 else ""
        return (
            f'<rect width="8" height="10" fill="url(#gold)"/><rect x="1" y="1" width="6" height="6" fill="#dc9e35" stroke="#72330c" stroke-width=".6"/>{mark}',
            "0 0 8 10",
        )
    if i >= 8:
        return (
            '<path d="M0 0H8V11H10V13H0Z" fill="url(#gold)"/><path d="M1 1H7V10H1Z" fill="url(#walnut)"/><use xlink:href="#rosette" transform="translate(4 5.6) scale(.55)"/>',
            "0 0 10 13",
        )
    if i >= 6:
        art = """<path d="M0 0H24V13H0ZM6 2V11L11 6.5ZM15 2V11L20 6.5Z" fill-rule="evenodd" fill="url(#gold)"/>
        <path d="M2 1V12M22 1V12M13 1V12" stroke="#7c401e" stroke-width=".5" stroke-dasharray=".9 .8"/>
        <path d="M6 2V11L11 6.5ZM15 2V11L20 6.5Z" fill="none" stroke="#592207" stroke-width=".8"/>"""
        return art, "0 0 24 13"
    arrow = ["M2 2L6 6M2 6L6 2", "M1.4 4L4 1.4L6.6 4M4 2V6.6", "M1.4 4L4 6.6L6.6 4M4 6V1.4"][i // 2]
    return (
        f"""<rect width="8" height="8" fill="url(#gold)"/>
    <rect x=".8" y=".8" width="6.4" height="6.4" rx=".6" fill="url(#walnut)" stroke="#371306" stroke-width=".38"/>
    <path d="M1 1H7M1 1V7" stroke="#f3bc67" stroke-width=".23"/>
    <path d="{arrow}" transform="translate(.1 .32)" stroke="#240d05" fill="none" stroke-width="1.65"/>
    <path d="{arrow}" fill="none" stroke="#fff0ae" stroke-linejoin="round" stroke-width="1.25"/>""",
        "0 0 8 8",
    )


def draw(name: str, i: int) -> tuple[str, str]:
    if name == "_WIN_ICONS":
        art, box = control(i)
        if i < 10 and i % 2:
            art = art.replace("url(#gold)", "url(#pressed)").replace("#fff0ae", "#e5af5b")
        return WALNUT + art, box
    form = name == "_FORM_RAHMEN"
    if i < 4 or form and i in (6, 7):
        if not form:
            w, h, x, y, t = 85, 50, 9, 11, 28
        elif i >= 6:
            w, h, x, y, t = 84, 29, 8, 5, 19
        else:
            w, h, x, y, t = 87 - 2 * (i % 2), 53 - 2 * (i // 2), 8, 7 if i < 2 else 5, 28
        flip = f"translate({w} 0) scale(-1 1)" if i % 2 else ""
        if i in (2, 3):
            flip += f" translate(0 {h}) scale(1 -1)"
        # Mirror the ornaments alone. The long adjoining rails share one light direction.
        left = w - x - 17 if i % 2 else x
        top = h - y - t if i in (2, 3) else y
        art = f"""<g transform="translate(0 {top})">{rail(w, t)}</g>
        <g transform="translate({left} 0)">{rail(h, 17, True)}</g>
        <g transform="{flip}">{joint(x, y, t)}</g>"""
    elif form:
        if i == 4:
            w, h, art = 17, 324, rail(324, 17, True)
        elif i == 5:
            w, h, art = 448, 29, f'<g transform="translate(0 1)">{rail(448, 28)}</g>'
        elif i == 8:
            w, h, art = (
                22,
                44,
                f'<g transform="translate(3 0)">{rail(44, 17, True)}</g><rect y="39" width="22" height="5" fill="url(#gold)"/>',
            )
        else:
            w, h, art = 452, 19, rail(452, 19)
    elif i < 8:
        w, h, art = 50, 30, f'<g transform="translate(0 1)">{rail(50, 28, variant=i - 4)}</g>'
    else:
        w, h, art = 17, 50, rail(50, 17, True, 1 + (i // 2 - 4))
        if i % 2:
            art = f'<g transform="translate(17 0) scale(-1 1)">{art}</g>'
    bg = "" if form else f'<rect width="{w}" height="{h}" fill="black"/>'
    return WALNUT + bg + art, f"0 0 {w} {h}"
