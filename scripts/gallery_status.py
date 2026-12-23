"""Build a public catalogue snapshot with searchable game references and names, without source media."""

import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from collection_packages import headroom

KINDS = {
    "inventory": "Inventory cells",
    "portraits": "Portraits",
    "screens": "Screens & maps",
    "ui": "Interface sprites",
    "bitmap": "UI bitmaps",
    "glyph": "Font cells",
    "texture": "Textures",
    "model": "3D models",
    "motion": "Animation clips",
    "speech": "Speech",
    "effects": "Sound effects",
    "music": "Music",
    "video": "Movies",
    "group": "Group files",
    "forms": "Forms",
    "scripts": "Scripts",
    "strings": "Resource tables",
    "data": "Other data & decoded copies",
    "absent": "Missing texture references",
}
PLANS = {
    "glyph": "Font",
    "model": "3D",
    "motion": "3D",
    "texture": "2D",
    "absent": "2D",
    "speech": "Audio",
    "effects": "Audio",
    "music": "Audio",
    "video": "Video",
    "group": "Data",
    "forms": "Data",
    "strings": "Data",
    "scripts": "Data",
    "data": "Data",
}


def read(name):
    with Path(name).open() as fp:
        return list(csv.DictReader(fp, delimiter="\t"))


def classify(kind, action, path):
    p = Path(path)
    if kind == "texture_missing":
        return "absent"
    if kind == "data":
        return {".baf": "motion", ".form": "forms", ".esc": "scripts", ".res": "strings", ".ogr": "group"}.get(
            p.suffix.lower(), "data"
        )
    if kind == "sound":
        return "speech" if "/sprache_english/" in path.lower() else "effects"
    if kind == "ui_bitmap":
        return "bitmap"
    if kind == "sprite":
        if action == "font":
            return "glyph"
        if p.stem.startswith("OBJ"):
            return "inventory"
        if p.stem.startswith("_CHARACTER_ICONS"):
            return "portraits"
        if p.parent.name.startswith(
            (
                "_OPTIONEN_PIC",
                "_MENUE_BACKGROUND",
                "_ZWISCHENRUNDE",
                "_CREDITS_BACKGROUND",
                "_LOADSAVE",
                "_LOADING_PIC",
                "_LOBBY_BACKGROUND",
            )
        ):
            return "screens"
        return "ui"
    return kind


def needs_placeholder(scope: str, state: str, public: bool) -> bool:
    """Track missing independent replacements separately from local file availability."""
    if public:
        return False
    if scope == "Data":
        return state == "review"
    return scope == "Audio" or state != "kept"


def catalogue_reference(path: str) -> str:
    """Allow only relative catalogue identifiers, never host paths or URLs."""
    ref = path.removeprefix("<missing>/")
    parts = ref.split("/")
    if (
        not ref.isprintable()
        or any(c in ref for c in ":\\<>")
        or any(part in ("", ".", "..") for part in parts)
        or parts[0] not in {"Data", "Movie", "gfx", "msx", "resources", "sfx"}
        and ref
        not in {
            "ai_method_addon.ini",
            "alchemy_data.ini",
            "die_gilde_add_on_text.def",
            "dxwrapper.ini",
            "include_sfx.ini",
            "unins000.ini",
        }
    ):
        raise ValueError(f"Unexpected catalogue reference {path!r}")
    return ref


def table_name(path: Path, objects: list, buildings: list) -> str:
    # extract.py uses AObjConverter and AGebConverter. Bank suffixes are
    # offsets in the decoded object and building tables (see masters.sprite_scene).
    bank, _, offset = path.parent.name.partition("+")
    if bank not in ("OBJ", "GEB", "MAP") or not path.stem.startswith(path.parent.name + "_"):
        return ""
    idx = int(offset or 0) + int(path.stem.rsplit("_", 1)[1])
    table = objects if bank == "OBJ" else buildings
    if not 0 < idx < len(table):
        return ""
    name = table[idx]["name"] or ""
    if not name.isprintable() or any(c in name for c in "/\\:<>"):
        raise ValueError(f"Invalid object name at {idx}")
    return name


def compile_report(root):
    headroom(root)
    reports = Path("reports")
    files = json.loads((root / "coverage/files.json").read_text())
    assets = json.loads((reports / "browser-index.json").read_text())["assets"]
    with (reports / "catalog.csv").open() as fp:
        catalog = {r["path"]: r for r in csv.DictReader(fp)}
    if len(catalog) != len(assets) or set(catalog) != {r["p"] for r in assets}:
        raise ValueError("Inconsistent index")
    master = {r["source"]: r["method"] for r in read(reports / "8k-masters.tsv")}
    remaining = {r["source"]: r["category"] for r in read(reports / "Gilde-remaining.tsv")}
    collection = {r["source"]: r for r in read(reports / "Gilde-Collection.tsv")}
    # Select only the name field by index. The decoded tables also contain
    # local filenames and binary metadata which must never enter the site.
    objects = json.loads(Path("original/Data/A_Obj.json").read_text())["objects"]
    buildings = json.loads(Path("original/Data/A_Geb.json").read_text())["buildings"]
    art_ids = {path: num for path, (num, _) in json.loads((root / "coverage/extra.json").read_text()).items()}
    ids = {int(r.split("\t")[0]) for r in Path("gallery/catalog.tsv").read_text().splitlines()}
    inventory = {
        r[0]: int(r[2])
        for r in csv.reader(Path("scripts/collection.tsv").read_text().splitlines(), delimiter="\t")
        if r[1] in ("solid", "model")
    }
    art_ids.update({p: n for p, n in inventory.items() if n in ids})
    references = []
    subs = read(reports / "material-substitutes.tsv")
    sub_models = {str(Path(r["model"]).with_suffix(".bgf")) for r in subs}
    replaced = {r["material"].lower() for r in subs}
    failures = {r["path"] for r in read(reports / "extract-failures.tsv")}
    props = {r["path"]: r for r in read(reports / "props3d.tsv")}
    refined = {
        str(Path(r["path"]).with_suffix(".bgf")) for r in read(reports / "refine3d.tsv") if r["status"] == "installed"
    }
    prop_scores = {r["id"]: r["verdict"] for r in read("archive/2026-12-08-props3d-bad-verdict/all-verdicts.tsv")}
    repaints = {r["path"]: r["status"] for r in read(reports / "repaint.tsv")}
    paint_scores = {r["path"]: r["verdict"] for r in read("archive/2026-12-08-repaint-rereview/verdicts.tsv")}
    for row in read("archive/2026-12-09-wood-detail/verdicts.tsv"):
        paint_scores[row["path"]] = row["verdict"]
    for row in read(reports / "animations.tsv"):
        if row["clip"] not in catalog:
            raise ValueError(row)
    results = []
    reasons = []
    findings = Counter()
    ledger = []
    lengths = defaultdict(float)
    for slot, r in enumerate(assets, 1):
        p = r["p"]
        a = catalog[p]
        typ = classify(r["k"], r["a"], p)
        scope = PLANS.get(typ, "2D")
        if typ != "absent" and not files.get(r["o"]) and (int(a["bytes"]) or Path(r["o"]).stat().st_size):
            raise ValueError("Source inventory changed")
        dest = {k: files.get(v) for k, v in r["out"].items()}
        flags = []
        links = []
        state = "ready"
        note = ""
        public = False
        alias = collection.get(p, {}).get("shared_with", "") or p
        number = 0
        if typ == "inventory":
            path = Path(p)
            number = int(path.parent.name.partition("+")[2] or 0) + int(path.stem.rsplit("_", 1)[-1])
        if typ == "absent":
            state = "absent"
            note = (
                "Static substitute in use"
                if Path(p).name.lower() in replaced
                else (
                    "Rebuilt coin stack with embedded maps" if Path(p).name == "muenztextur2" else "Unresolved material"
                )
            )
        elif typ == "motion":
            if "Vertex cache" in dest:
                links = ["Vertex cache"]
                flags.append("Needs a compatible mesh")
            else:
                links = ["Motion", "Blender"]
                note = "Playable motion preview"
        elif scope == "Data":
            state = "kept"
            note = "Preserved data"
            if typ in ("forms", "scripts", "strings"):
                flags.append("Raw format awaiting a decoder")
            if p in failures:
                flags.append("Unsupported group element")
        elif typ == "model":
            links = ["HD glb", "Ultra glb"]
            if a["action"] == "recreate":
                flags.append(
                    "Rebuild vegetation" if a["reason"].startswith("vegetation") else "Rebuild character or animal"
                )
            if p in sub_models:
                flags.append("Check substitute material")
            if p in refined:
                note = "Refined model"
            elif p in props:
                row = props[p]
                if row["status"] in ("rejected", "review-rejected"):
                    flags.append("Prop kept on subdivision")
                elif prop_scores[row["id"]] == "fair":
                    flags.append("Fair model review")
                else:
                    note = "Reviewed prop"
            else:
                note = "Subdivided model"
        elif scope in ("Audio", "Video"):
            if a["action"] == "keep_hd":
                state = "kept"
                note = "Original full-band recording"
            else:
                links = ["HD"]
                meta = dest.get("HD")
                if meta and scope == "Audio":
                    if meta[:2] != [48000, 24] or meta[2] <= 0:
                        raise ValueError("Unexpected FLAC")
                    lengths[typ] += meta[2] / meta[0]
                    note = "48 kHz FLAC"
                elif meta:
                    streams = meta["streams"]
                    if not any(
                        v.get("codec_name") == "h264" and v["width"] == 1280 and v["height"] == 960 for v in streams
                    ) or not any(v["codec_type"] == "audio" for v in streams):
                        raise ValueError("Unexpected movie")
                    lengths[typ] += float(meta["format"]["duration"])
                    note = "1280 × 960 film"
        else:
            if typ == "texture":
                links = ["HD", "8K", "Ultra normal", "Ultra height", "Ultra orm"]
                if a["action"] == "recreate":
                    flags.append(
                        "Rebuild character skin"
                        if a["reason"].startswith("character")
                        else "Rebuild particle effect" if a["reason"].startswith("effect") else "Redraw small texture"
                    )
                if a["action"] == "data":
                    state = "kept"
                    note = "Editor colour marker"
                else:
                    note = "8K material set"
            else:
                links = ["HD", "8× UI", "8K master"]
                if master[p] == "blender":
                    links.append("Blender")
                if p in remaining or master[p] in ("marker", "blank"):
                    state = "kept"
                    note = remaining.get(p, master[p]).capitalize()
                elif typ == "glyph":
                    note = "Redrawn glyph"
                    public = True
                elif alias in art_ids:
                    note = "Shared gallery design" if alias != p else "Gallery artwork"
                    public = True
                elif typ == "inventory":
                    note = "Source-based miniature"
                elif master[p] == "blender":
                    note = "Source-based render"
                else:
                    note = "Existing raster"
            if master[p] in ("texture", "existing"):
                if paint_scores.get(p) == "fair":
                    flags.append("Fair paint review")
                elif repaints.get(p) in ("rejected", "review-rejected") and paint_scores.get(p) not in (
                    "good",
                    "bad, replaced",
                ):
                    flags.append("Repaint not accepted")
        if flags:
            state = "review"
            findings.update(flags)
        if any(not dest.get(k) for k in links):
            state = "missing"
            flags.insert(0, "Output not found")
        ref = catalogue_reference(p)
        name = table_name(Path(ref), objects, buildings)
        art_id = art_ids.get(alias) if public else None
        references.append([ref, name, art_id])
        placeholder = needs_placeholder(scope, state, public)
        reason = " · ".join(flags) or note or "HD output"
        if reason not in reasons:
            reasons.append(reason)
        results.append([list(KINDS).index(typ), state, reasons.index(reason), int(placeholder), number])
        ledger.append(f"{slot}\t{p}\t{typ}\t{state}\t{reason}\n")
    (root / "coverage/slots.tsv").write_text("slot\tpath\ttype\tstate\treason\n" + "".join(ledger))
    return {
        "date": datetime.now().astimezone().date().isoformat(),
        "types": [[name, PLANS.get(k, "2D")] for k, name in KINDS.items()],
        "items": results,
        "references": references,
        "reasons": reasons,
        "findings": findings,
        "seconds": {k: round(v) for k, v in lengths.items()},
        "materials": [len(subs), len(replaced), len(sub_models)],
        "methods": Counter(master.values()),
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = compile_report(root)
    (root / "site/status.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    print(Counter(row[1] for row in data["items"]), sum(row[3] for row in data["items"]))
    print(data["findings"])
    for j, (label, _) in enumerate(data["types"]):
        print(label, Counter(r[1] for r in data["items"] if r[0] == j))
