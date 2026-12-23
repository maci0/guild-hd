"""The 24 suit/rank combinations and single back in the _POKERKARTEN sprite bank."""

from functools import lru_cache

from font_symbols import fit
from fontTools.pens.svgPathPen import SVGPathPen

from fonts import alphabet


@lru_cache
def letter(c: str) -> str:
    pen = SVGPathPen(None)
    fit(alphabet(0)[c], 0, 0, 100, 100).draw(pen)
    return pen.getCommands()


def legend(text: str, x: float, y: float, w: float, h: float) -> str:
    return "".join(
        f'<path d="{letter(c)}" transform="translate({x + w * i / len(text)} {y + h}) scale({w / len(text) / 100} {-h / 100})"/>'
        for i, c in enumerate(text)
    )


SUITS = (
    """<path d="M0 23C-6 15 -29 0 -23 -14Q-16 -30 0 -16Q16 -30 23 -14C29 0 6 15 0 23Z" fill="url(#ruby)"/>
    <path d="M-18 -4Q-20 -18 -6 -17Q-13 -15 -18 -4Z" fill="#ffe4aa" stroke="none"/>""",
    """<circle r="23" fill="url(#blue)"/><path d="M-22 -7Q0 -1 22 -7V7Q0 13 -22 7Z" fill="#bd2025" stroke="#ffdb77"/>
    <path d="M-15 -12Q-8 -21 3 -19" stroke="#fff4c5" fill="none"/>""",
    """<path d="M-3 14Q-31 19 -19 0L-23 -5L-13 -14L-9 -13L0 -26L10 -14L15 -15L22 -4L18 1Q30 19 3 14L2 26H-3Z" fill="#124d36"/>
    <path d="M0 -20V16M-14 -7L0 3L14 -7M-16 4L0 11L16 4" fill="none" stroke="#a9bf70" stroke-width="1.6"/>""",
    """<path d="M-14 3V-9Q-12 -21 0 -25Q14 -18 14 -9V3Z" fill="url(#ruby)"/>
    <path d="M-19 5Q0 -6 19 5L13 10H-13Z M-2 10L-13 20L-16 16L-8 10H8L16 16L13 20L2 10V25H-2Z" fill="#244e32"/>
    <path d="M-8 -1V-11L-4 -16" stroke="#ffcca4" fill="none"/>""",
)


def pip(x: int, y: int, scale: float = 1, angle: int = 0) -> str:
    return f'<use xlink:href="#pip" transform="translate({x} {y}) rotate({angle}) scale({scale})"/>'


def field(rank: str, suit: int) -> str:
    if rank == "A":
        return wheel(95, "#b68945", 0.53) + pip(160, 240, 2.55)
    if rank == "9":
        return "".join(pip(x, y, 1.06) for x in (85, 160, 235) for y in (114, 240, 366))
    if rank == "10":
        if suit == 0:
            return "".join(pip(x, y, 1.08, 180 if y > 240 else 0) for x in (98, 222) for y in (88, 164, 240, 316, 392))
        return (
            pip(160, 70, 1.08)
            + pip(160, 410, 1.08, 180)
            + "".join(pip(x, y, 1.1, a) for x, a in [(88, -90), (232, 90)] for y in (125, 201, 279, 355))
        )
    return court(rank, suit)


def wheel(radius: int, ink: str, opacity: float) -> str:
    petals = "".join(
        f'<ellipse rx="17" ry="50" transform="rotate({degrees}) translate(0 -46)"/>' for degrees in range(0, 180, 10)
    )
    return f"""<g transform="translate(160 240) scale({radius / 100})" fill="none" stroke="{ink}" stroke-width=".9" opacity="{opacity}">
    <circle r="100"/><circle r="97"/>{petals}<g transform="rotate(180)">{petals}</g>
    <circle r="61"/><circle r="65" stroke-dasharray="1 3"/></g>"""


def court(rank: str, suit: int) -> str:
    # Watchman's pennant, lady's falcon and king's sceptre follow the three source poses.
    cloth = ["#bd2934", "#234985", "#377048", "#915328"][(suit + {"J": 3, "D": 0, "K": 2}[rank]) % 4]
    contrast = ["#234985", "#aa2030", "#226448", "#9c381f"][suit]
    hair = "#b56a20" if rank == "D" else "#45261a"
    queen = rank == "D"
    train = "M130 125Q77 151 92 269L64 389L118 373L211 406L258 390Q239 325 244 202Q241 143 184 122Z"
    robe = "M135 120Q95 144 118 219L84 403Q155 426 232 405L193 215Q221 138 183 120Z"
    if rank == "J":
        robe = "M135 120Q88 151 112 211L90 370Q145 393 226 368L199 213Q219 141 184 120Z"
    embroidery = "".join(
        f'<path transform="translate({x} {y})" d="M0 -7L4 0L0 7L-4 0ZM-7 0H7"/>'
        for x in (116, 185)
        for y in range(280, 354, 18)
    )
    stitching = "".join(
        f'<path d="M{79 + n * 4} 376L{98 + n * 4} 262M{239 - n * 4} 382L{222 - n * 4} 255"/>' for n in range(4)
    )
    features = "" if queen else "M126 79Q135 74 145 80M130 85L139 85M128 106L141 104"
    pupil = "" if queen else '<circle cx="134" cy="85" r="2"/>'
    art = f"""<path d="{train}" fill="{contrast}"/><path d="{train}" fill="none" stroke="#f6c255" stroke-width="5"/>
    <path d="M116 351L110 392L79 414Q88 428 135 411L147 366M166 361L182 415L226 420L223 408L197 393L194 347" fill="#362014"/>
    <path d="M79 367L105 186M236 369L220 150" stroke="#f6c366" stroke-width="4"/>
    <g stroke="#fff6b5" stroke-width=".9" opacity=".56">{stitching}</g>
    <path d="{robe}" fill="{cloth}"/>
    <g fill="none" stroke="#f6cc73" stroke-width="1.1">{embroidery}</g>
    <path d="M122 240L99 365L132 267L128 368L154 241L166 359L173 252L209 367L185 241Z" opacity=".3" stroke="none"/>
    <path d="M131 241L111 351M153 247L145 349M186 244L201 346" stroke="#ffdd97" opacity=".7"/>
    <path d="M139 97L135 134L159 157L186 128L173 97Z" fill="#edb27d"/>
    <path d="M123 130L157 162L193 129L186 154L157 180L127 151Z" fill="url(#gold)"/>
    <path d="M112 208L199 213L200 230L111 225Z" fill="url(#gold)"/>
    <use xlink:href="#rosette" transform="translate(153 218) scale(2.35)"/>
    <path d="M109 77Q114 29 162 39Q214 42 196 114L209 134L182 142L128 114L107 130L116 105Z" fill="{hair}"/>
    <path d="M125 65Q121 90 115 96L123 100Q127 133 148 123Q166 120 175 98Q195 91 180 79L171 85L160 59Z" fill="#f5c88e"/>
    <path d="M116 75Q126 41 158 46Q196 51 176 78Q164 75 156 61Q141 75 116 75Z" fill="{hair}"/>
    <path d="{features}M128 88L125 96L131 97M162 91Q170 103 154 114" fill="none"/>
    <path d="M119 111Q108 121 112 130M182 97Q180 112 195 122M190 86Q192 111 202 114M128 68L151 56M139 70L155 58" stroke="#c38345" stroke-width="1.5" fill="none"/>
    <path d="M126 88L134 89M154 83L145 100L154 95M153 102L144 106" fill="none" stroke="#ba7251" stroke-width="1.5"/>
    {pupil}<circle cx="173" cy="99" r="4" fill="#ffe37c"/>"""
    if rank == "J":
        art += f"""<path d="M113 65L98 58Q112 27 171 32L205 52L181 68L159 49Z" fill="{contrast}"/>
        <path d="M164 46Q185 2 247 31Q231 56 190 40L172 51Z" fill="#fff3cd"/>
        <path d="M165 51L225 29" fill="none"/>
        <path d="M47 64L108 42L99 75L50 91Z" fill="#fff2cf"/>
        <path d="M56 70L105 51L101 65L58 82Z" fill="{cloth}" stroke="none"/>
        <path d="M48 47L208 357" stroke="#392314" stroke-width="9"/><path d="M47 47L207 357" stroke="#e5a652" stroke-width="4"/>
        <path d="M198 151Q255 171 218 243L149 217L168 189L189 196Z" fill="#f4e3c9"/>
        <path d="M158 196L142 185L127 195L142 214L157 212Z" fill="#f8ca8f"/>
        <path d="M179 193L171 222M195 198L191 229M207 207L218 191" fill="none"/>"""
    else:
        art += """<path d="M114 64L97 28L126 43L141 18L159 42L184 24L177 60Z" fill="url(#gold)"/>
        <path d="M112 55L176 51" stroke="#fff5b9"/>
        <use xlink:href="#rosette" transform="translate(143 49) scale(1.6)"/>"""
        if queen:
            art += f"""<path d="M185 56Q229 97 219 166Q200 135 187 128Q205 105 185 56Z" fill="#fff6cf"/>
            <path d="M125 84Q136 90 143 81L149 78M129 78Q136 75 144 79" fill="none" stroke-width="2"/>
            <path d="M126 104Q135 103 139 105Q133 111 126 104Z" fill="#98251c" stroke="#98251c" stroke-width="1"/>
            <path d="M116 85C91 123 128 135 94 152Q97 137 92 122Q87 104 116 85Z" fill="{hair}"/>
            <path d="M100 127Q120 115 109 103M98 121L107 101M209 114L215 143" fill="none" stroke="#f9c571" stroke-width="2"/>
            <path d="M101 150Q55 206 107 228L157 209L151 185L114 192Z" fill="{contrast}"/>
            <path d="M146 188L182 190L165 203L147 203Z" fill="#f3c28b"/>
            <path d="M205 152L218 182L243 173L243 204L204 221L187 192Z" fill="{cloth}"/>
            <path d="M226 165L260 157L246 178L223 181Z" fill="#f5c589"/>
            <path d="M245 166Q222 140 246 112Q240 88 256 86L270 98L256 99Q254 114 261 127L267 185Z" fill="#fcf0ce"/>
            <path d="M248 109Q258 111 259 119M250 122L249 138M254 127L258 143M256 163L261 169M237 134L247 152" stroke="#966035" fill="none" stroke-width="1.4"/>
            <path d="M251 115Q234 141 258 155L251 129M251 93H255" fill="none"/>"""
        else:
            art += f"""<path d="M122 101Q136 117 163 99Q154 137 137 143L124 129Z" fill="{hair}"/>
            <path d="M130 117L136 133M138 117L140 129M145 114L148 124M153 108L153 116" fill="none" stroke="#ca8759" stroke-width="1.5"/>
            <path d="M109 130L190 225L205 207L124 123Z" fill="#f8dc9c"/>
            <path d="M107 351L231 112" stroke="#442613" stroke-width="9"/><path d="M107 351L231 112" stroke="#efbb58" stroke-width="4"/>
            <path d="M215 123L216 90L229 105L253 76L247 111L265 109L234 133Z" fill="url(#gold)"/>
            <path d="M197 148Q238 164 225 224L174 234L163 208L197 196Z" fill="{contrast}"/>
            <path d="M171 209L155 195L142 211L159 228L178 224Z" fill="#f8cc91"/>"""
    y = 357 if rank == "J" else 391
    return f"""<g transform="translate(32 37) scale(.8 .91)" fill="#331e18" stroke="#392016" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round">
    {art}
    <path d="M124 259L143 243M124 266L147 245M124 273L148 251M175 246L185 260M173 252L187 267M169 255L186 274" stroke="#fff1ad" stroke-width="1.2" opacity=".64"/>
    <path d="M94 {y}Q159 {y + 19} 221 {y}" fill="none" stroke="#eab153" stroke-width="8"/>
    <path d="M94 {y}Q159 {y + 19} 221 {y}" fill="none" stroke="#692b17" stroke-dasharray="2 7"/>
    {pip(159, 177, 0.46)}</g>"""


def card(i: int) -> str:
    back = i == 24
    suit = i % 4
    colour = "#7f1921" if back else "#fff2cf"
    edge = "#310b16" if back else "#d6a75b"
    beads = "".join(f'<circle cx="{x}" cy="14" r="2.1"/>' for x in range(24, 300, 8))
    beads += "".join(f'<circle cx="14" cy="{y}" r="2.1"/>' for y in range(24, 460, 8))
    art = f"""<defs>
    <radialGradient id="vellum" r=".67"><stop stop-color="{colour}"/><stop offset=".75" stop-color="{colour}"/><stop offset="1" stop-color="{edge}"/></radialGradient>
    <linearGradient id="ruby" x2=".8" y2="1"><stop stop-color="#ee5743"/><stop offset=".4" stop-color="#c91723"/><stop offset="1" stop-color="#580d21"/></linearGradient>
    <g id="pip" stroke="#432315" stroke-width="1.5" stroke-linejoin="round">{SUITS[suit]}</g></defs>
    <rect width="320" height="480" fill="url(#vellum)"/>
    <rect x="4" y="4" width="312" height="472" fill="none" stroke="#48241b" stroke-width="7"/>
    <path d="M22 11H298L309 22V458L298 469H22L11 458V22Z" fill="none" stroke="url(#gold)" stroke-width="9"/>
    <g id="pearls" fill="{"#ffdd8c" if back else "#9b561b"}">{beads}</g><use xlink:href="#pearls" transform="rotate(180 160 240)"/>
    <rect x="20" y="20" width="280" height="440" rx="12" stroke="#b07d37" stroke-width="1.2" fill="none"/>"""
    if back:
        # Rotational symmetry keeps the reverse indistinguishable in either direction.
        return (
            art
            + wheel(133, "#edb66a", 0.84)
            + """<g id="rose">
        <path d="M35 212Q95 107 280 81Q135 77 55 153Q102 96 144 87L160 34L176 87Q230 93 282 158" fill="none" stroke="#e5aa50" stroke-width="3"/>
        <use xlink:href="#rosette" transform="translate(160 72) scale(4)"/>
        <use xlink:href="#rosette" transform="translate(55 55) scale(4.3)"/>
        <use xlink:href="#rosette" transform="translate(265 55) scale(4.3)"/></g>
        <use xlink:href="#rose" transform="rotate(180 160 240)"/><use xlink:href="#rosette" transform="translate(160 240) scale(11)"/>"""
        )
    rank = ("9", "10", "J", "D", "K", "A")[i // 4]
    corners = "".join(
        f'<g transform="translate({x} 0)">{pip(0, 42, 0.64)}{legend(rank, -16, 62, 32, 35)}</g>' for x in (42, 278)
    )
    vine = '<path d="M36 112Q21 153 38 193T36 269T38 345L36 368" fill="none" stroke="#b57d36"/>'
    vine += "".join(
        f'<path d="M36 {y}q-13 -9 -7 -19q11 5 7 19q12 9 7 19q-11 -6 -7 -19Z"/>' for y in (135, 187, 240, 293, 345)
    )
    art += f'<g fill="#ac7136" opacity=".62"><g id="vine">{vine}</g><use xlink:href="#vine" transform="translate(320 0) scale(-1 1)"/></g>'
    lower = "".join(
        f'<g transform="translate({x} 0)">{pip(0, 438, 0.64)}{legend(rank, -16, 383, 32, 35)}</g>' for x in (42, 278)
    )
    return art + f'<g id="rank" fill="#361b12">{corners}{lower}</g>' + field(rank, suit)
