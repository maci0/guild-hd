"""Fittings for the game's fixed-layout windows, storage panels and seals."""

import numpy as np
from blender_inlay import boss, braid, circle, rule, surround, wires


def edging(w, h, width, stone, metal="Gold"):
    for inset, factor, material in [(1.0, 0.21, "Oxide"), (1.0, 0.115, metal), (1.48, 0.06, metal)]:
        path = rule(0, 0, 0.038, w - inset * width, h - inset * width, width * 0.74)
        wires("Chased lip", material, [path], factor * width, True)
    surround(w - width, h - width, width * 0.74, stone)


def mounts(bank, i, w, h, rgba):
    if bank.startswith("_TOOL_TIP"):
        # The existing engine lays text over the centre of each panel.
        stone = "Jade" if "GREEN" in bank else "Garnet"
        for sy in (-1, 1):
            a = rgba if sy < 0 else rgba[::-1]
            strip = a[: round(0.16 * len(a)), : round(0.12 * a.shape[1])]
            y, x = np.unravel_index((strip[..., 0] * strip[..., 1] * strip[..., 3]).argmax(), strip.shape[:2])
            dx, dy = w * (1 - 2 * (x + 0.5) / a.shape[1]), h * (1 - 2 * (y + 0.5) / len(a))
            r = min(0.023, w - dx, h - dy)
            if r > 0.006:
                for sx in (-1, 1):
                    boss(sx * dx, sy * dy, 0.033, r, stone)
                braid((-dx + r, sy * dy), (dx - r, sy * dy), 0.0027, 0.032, 48)
    elif bank.startswith(("_PANEL_HOLZ", "_PANEL_STEIN", "_PANEL_MAMOR")):
        for x in (-0.962, 0.617):
            for y in (0.635, 0.718):
                boss(x, y, 0.029, 0.011, "Bronze")
        for y in (0.124, 0.411):
            for x in (0.722, 0.976):
                boss(x, y, 0.029, 0.012, "Garnet")
    elif bank in ("_PERGA_AUFTRAG", "_METALL_PRODUKTION") and i:
        stone = ["Jade", "Gold", "Garnet"][(i - 1) % 3]
        edging(w, h, 0.072 if i < 4 else 0.035, stone, stone)
    elif bank == "_CHARACTER_RAHMEN_PERGA" or bank == "_EXTRA_SYMBOLS" and i in (7, 9):
        edging(w, h, 0.043, "Bronze", "Silver" if i == 7 else "Gold")
    elif bank == "_KAMMERN" and 8 <= i < 16 or bank in ("_CANNON_BUTTONS", "_MESSAGEFILTER"):
        edging(w, h, 0.046, "Bronze", "Silver")
    elif bank == "_COMBAT_TAKTIK":
        edging(w, h, 0.062, "Garnet")
    elif bank == "_INFOPANEL_BUTTONS":
        if i < 2:
            for s in [-1, 1]:
                boss(s * 0.883, 0, 0.042, h * 0.48, "Cobalt" if i else "Oxide")
        elif i in (2, 3, 4, 5, 6, 9, 10, 11, 12, 13):
            edging(w, h, min(w, h) * 0.048, "Bronze", "Silver")
    elif bank == "_TRANSPORT_ICONS":
        if i < 6:
            for x in (-0.616, 0.693):
                boss(x, -0.273, 0.03, 0.04, "Bronze")
            boss(0, -0.338, 0.04, 0.035)
        else:
            edging(w, h, 0.052, "Garnet")
    elif bank == "_LAGERSLOTS" and i < 3:
        for x in np.linspace(-0.97, 0.97, i + 3):
            for s in (-1, 1):
                boss(x, s * (h - 0.026), 0.03, 0.018, "Bronze")
    elif bank == "_ROHSTOFF_SUCHEN" and i:
        cx, cy = (-0.028, 0.091) if i == 1 else (-0.036, 0.088)
        wires("Magnifier rim", "Gold", [circle(cx, cy, 0.048, 0.637, 240)], 0.034, True)
        wires("Lens lip", "Bronze", [circle(cx, cy, 0.048, 0.606, 240)], 0.013, True)
    elif bank == "_LOADSAVE":
        for x in [-0.77, 0.77]:
            for y in np.arange(-0.869, 0.16, 0.166):
                boss(x, y, 0.036, 0.035, "Bronze")
    elif bank == "_INVENTORY" and i == 0:
        for x in [-0.307, 0.306]:
            for y in [-0.731, -0.308, 0.113]:
                boss(x, y, 0.035, 0.029, "Bronze")
    elif bank == "_EXTRA_SYMBOLS" and i == 6:
        from blender_emblems import bar, letter, metal

        bar("Inset enamel", metal("Cobalt"), (0, 0, 0.045), (1.94, 1.385, 0.085), 0.031)
        edging(w, h, 0.061, "Garnet")
        letter("AP", "Ivory", 0.79, 0.135)
    elif bank == "_MOUSE_CURSOR":
        if 1 <= i <= 8:
            angle = np.deg2rad([0, 180, 0, -90, 90, 45, -45, 135, -135][i])
            # Follow the centre of the shaft even on off-axis, asymmetrically padded cursors.
            rows, cols = rgba.shape[:2]
            v, u = np.nonzero(rgba[..., 0] > 0.085)
            x, y = w * (2 * u / (cols - 1) - 1), h * (2 * v / (rows - 1) - 1)
            co, si = np.cos(angle), np.sin(angle)
            along = y * co - x * si
            across = x * co + y * si

            def centre(t):
                section = across[np.abs(along - t) < 0.034]
                assert len(section)
                c = np.median(section)
                return (c * co - t * si, c * si + t * co)

            a, b = centre(-0.61), centre(0.13)
            braid(a, b, 0.055, 0.069, 8)
            boss(*b, 0.08, 0.096, "Garnet")
        if i in (15, 18):
            for x in [-0.48, 0.48]:
                boss(x, -0.035, 0.071, 0.046, "Cobalt")
