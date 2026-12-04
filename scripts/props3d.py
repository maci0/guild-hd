"""Regenerate the catalog's coarse props as HD models: render -> Qwen edit -> TRELLIS.2 -> align.

Stages (run in order; each resumes, skipping finished items):

  render   local: uv run scripts/props3d.py render
           renders every catalog prop marked for image-to-3D (original glb, Blender EEVEE)
           to .scratch/props/in/<id>.png and writes .scratch/props/manifest.tsv (id, path).
  remote   on the GPU host, from a ComfyUI checkout's parent dir with stdlib python3:
           python3 scripts/props3d.py remote --inputs props-in --out props-out
           for each <id>.png: Qwen-Image-Edit-2511 re-renders it as a detailed asset
           (qwen_edit.PROP_PROMPT, shape kept), then the Comfy-Org TRELLIS.2/Pixal3D template
           (scripts/workflows/trellis2_pixal3d.json, converted by comfy_workflow.py) builds
           a textured mesh, decimated to DECIMATE_FACES with 4096 px PBR maps baked from the
           full remesh.
           Writes <out>/<id>.glb, <out>/<id>.edit.png and a <id>.done marker (or
           <id>.failed with the error); removes the files it made in ComfyUI's output and
           input dirs. --follow keeps polling for new inputs until <inputs>/.complete exists.
  install  local: uv run scripts/props3d.py install --host maci@192.168.0.211 --remote-out DIR
           rsyncs finished glbs back (removing them remotely), aligns each onto its original
           (blender_align.py) and writes hd/<path>.glb, replacing the subdivided version,
           unless the fit is worse than MAX_ALIGN_DISTANCE or fails prop_check's outline and
           colour gate on a render from the input's camera (rejects kept in
           .scratch/props/rejected; hd/ keeps the subdivided model).
           Alignment distance per model goes to reports/props3d.tsv.
  sync     local: install, after pushing new renders to --remote-in and creating its
           .complete marker once every prop is rendered (run from a timer).
"""

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import time
import urllib.error
from pathlib import Path

from comfy import Comfy
from comfy_workflow import ui_to_api
from qwen_edit import PROP_PROMPT, edit
from qwen_edit import SEED as QWEN_SEED

# Results fitting worse than this (mean surface distance / largest extent) are not installed;
# good fits measured 0.01-0.06, failed edits (dirt mound turned into panelled metal) 0.16-0.17.
MAX_ALIGN_DISTANCE = 0.10
# then the outline/colour gate of prop_check.py, measured on a render from the input's camera
REPORT_HEADER = "id\tpath\tstatus\tdistance_of_extent\textent\tprecision\trecall\tcolour\n"
DECIMATE_FACES = 50000  # final face count; 4096 px normal/AO maps carry the remeshed detail
WORKFLOW = "workflows/trellis2_pixal3d.json"  # Comfy-Org 3d_pixal3d_trellis2_image_to_model
NODE_LOAD, NODE_DECIMATE, NODE_SAVE = "122", "186", "322"
BLENDER_TIMEOUT_S = 6 * 3600
COMPLETE_MARKER = ".complete"  # the render side creates it once every input is uploaded
FOLLOW_POLL_S = 60


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def clean_env() -> dict[str, str]:
    """Blender's embedded Python must not see venv or user-level interpreters (see models.py)."""
    home = str(Path.home())
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH")}
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if not p.startswith(home))
    return env


def run_blender(script: str, manifest: list[list[str]], work: Path) -> list[list[str]]:
    blender = shutil.which("blender")
    if blender is None:
        raise SystemExit("blender not on PATH")
    work.mkdir(parents=True, exist_ok=True)
    mf = work / f"{script}.json"
    mf.write_text(json.dumps(manifest))
    proc = subprocess.run(
        [blender, "-b", "--factory-startup", "-P", str(Path(__file__).with_name(script)), "--", str(mf)],
        capture_output=True,
        text=True,
        env=clean_env(),
        timeout=BLENDER_TIMEOUT_S,
        check=False,
    )
    return [line.split("\t") for line in proc.stdout.splitlines() if line.startswith(("OK\t", "FAIL\t"))]


def stage_render(root: Path) -> None:
    rows = (
        sqlite3.connect(root / "reports/catalog.sqlite")
        .execute("select path from assets where kind = 'model' and action = 'ai_regen' order by path")
        .fetchall()
    )
    work = root / ".scratch/props"
    (work / "in").mkdir(parents=True, exist_ok=True)
    ids = {f"p{i:04d}": rel for i, (rel,) in enumerate(rows)}
    (work / "manifest.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in ids.items()))
    todo = [
        [str(root / "original" / Path(rel).with_suffix(".glb")), str(work / "in" / f"{k}.png")]
        for k, rel in ids.items()
        if not (work / "in" / f"{k}.png").exists()
    ]
    results = run_blender("blender_render_input.py", todo, work) if todo else []
    fails = [r for r in results if r[0] == "FAIL"]
    print(f"{len(ids)} props, {len(todo)} rendered now, {len(fails)} failed")
    for r in fails:
        print("  " + "\t".join(r[1:]))


def stage_remote(args: argparse.Namespace) -> None:
    here = Path(__file__).resolve().parent
    template = ui_to_api(json.loads((here / WORKFLOW).read_text()), json.loads(args.object_info.read_text()))
    comfy = Comfy(args.url)
    comfy_out, comfy_in = args.comfy / "output", args.comfy / "input"
    args.out.mkdir(parents=True, exist_ok=True)
    while True:
        pending = [
            p
            for p in sorted(args.inputs.glob("*.png"))
            if not (args.out / f"{p.stem}.done").exists() and not (args.out / f"{p.stem}.failed").exists()
        ]
        if pending:
            png = pending[0]
            try:
                process(comfy, template, png, args.out, comfy_in, comfy_out, args.seed_offset)
            except (RuntimeError, TimeoutError, OSError) as exc:  # one prop's failure must not stop the run
                if isinstance(exc, urllib.error.URLError) and not isinstance(exc, urllib.error.HTTPError):
                    raise  # server unreachable, not a bad prop: exit so the service restarts and waits
                (args.out / f"{png.stem}.failed").write_text(f"{type(exc).__name__}: {exc}\n")
                print(f"{png.stem}\tFAILED {type(exc).__name__}", flush=True)
        elif args.follow and not (args.inputs / COMPLETE_MARKER).exists():
            time.sleep(FOLLOW_POLL_S)
        else:
            return


def process(
    comfy: Comfy,
    template: dict[str, dict[str, object]],
    png: Path,
    out: Path,
    comfy_in: Path,
    comfy_out: Path,
    seed_offset: int = 0,
) -> None:
    dest = out / f"{png.stem}.glb"
    t0 = time.monotonic()
    edited = out / f"{png.stem}.edit.png"
    if not edited.exists():
        edited.write_bytes(edit(comfy, png, PROP_PROMPT, QWEN_SEED + seed_offset))
    graph = json.loads(json.dumps(template))
    for node in graph.values():  # a retry draws new samples in every stage
        if node["class_type"] == "KSampler":
            node["inputs"]["seed"] += seed_offset
    graph[NODE_LOAD]["inputs"]["image"] = comfy.upload(edited)
    graph[NODE_DECIMATE]["inputs"]["target_face_count"] = DECIMATE_FACES
    graph[NODE_SAVE]["inputs"]["filename_prefix"] = f"3d/{png.stem}"
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(comfy.run(graph, NODE_SAVE, output_key="3d"))
    tmp.replace(dest)
    (out / f"{png.stem}.done").touch()  # install moves the glb away; this marks the prop finished
    for made in [
        *comfy_out.glob(f"3d/{png.stem}_*"),
        *comfy_out.glob("qwen_edit_*.png"),
        comfy_in / edited.name,
        comfy_in / png.name,
    ]:
        made.unlink(missing_ok=True)
    print(f"{png.stem}\t{time.monotonic() - t0:.0f}s", flush=True)


def stage_install(root: Path, args: argparse.Namespace) -> None:
    work = root / ".scratch/props"
    gen = work / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    # rsync is the transport to the GPU host; no in-process equivalent is installed
    subprocess.run(
        [
            "rsync",
            "-a",
            "--remove-source-files",
            "--include=*.glb",
            "--include=*.edit.png",
            "--exclude=*",
            f"{args.host}:{args.remote_out}/",
            f"{gen}/",
        ],
        check=True,
    )
    ids = dict(line.split("\t") for line in (work / "manifest.tsv").read_text().splitlines())
    todo = []
    for glb in sorted(gen.glob("*.glb")):
        rel = Path(ids[glb.stem])
        dest = root / "hd" / rel.with_suffix(".glb")
        todo.append(
            [str(glb), str(root / "original" / rel.with_suffix(".glb")), str(dest.with_suffix(".part.glb"))]
        )  # Blender appends .glb otherwise
    results = run_blender("blender_align.py", todo, work) if todo else []
    by_gen = {r[1]: r for r in results}
    fitted = [t for t in todo if by_gen.get(t[0], ["FAIL"])[0] == "OK" and float(by_gen[t[0]][2]) <= MAX_ALIGN_DISTANCE]
    check = work / "check"
    check.mkdir(exist_ok=True)
    # each fit rendered from the camera of its input render (framed by the original model)
    rendered = (
        run_blender(
            "blender_render_input.py",
            [[part, str(check / f"{Path(g).stem}.png"), orig] for g, orig, part in fitted],
            work,
        )
        if fitted
        else []
    )
    rendered_ok = {r[1] for r in rendered if r[0] == "OK"}
    from prop_check import measure, passes  # numpy/PIL: the remote stage runs on stdlib python3

    report = root / "reports/props3d.tsv"
    new = not report.exists()
    with report.open("a") as fh:
        if new:
            fh.write(REPORT_HEADER)
        for g, _, part in todo:
            pid = Path(g).stem
            r = by_gen.get(g, ["FAIL", g, "blender did not report"])
            source = ids[pid]
            if r[0] != "OK":
                fh.write(f"{pid}\t{source}\tfail\t{r[2]}\t\t\t\t\n")
                continue
            scores = ""
            ok = float(r[2]) <= MAX_ALIGN_DISTANCE and part in rendered_ok
            if ok:
                m = measure(work / "in" / f"{pid}.png", check / f"{pid}.png")
                scores = "\t".join(f"{v:.3f}" for v in m)
                ok = passes(*m)
            else:
                scores = "\t\t"
            if ok:
                Path(part).replace(part.removesuffix(".part.glb") + ".glb")
            else:  # keep for review; hd/ keeps the subdivided model
                rejected = work / "rejected"
                rejected.mkdir(exist_ok=True)
                Path(part).replace(rejected / f"{pid}.glb")
            Path(g).unlink()
            fh.write(f"{pid}\t{source}\t{'ok' if ok else 'rejected'}\t{r[2]}\t{r[3]}\t{scores}\n")
    print(f"{len(todo)} aligned this run; see {report.relative_to(root)}")


def stage_sync(root: Path, args: argparse.Namespace) -> None:
    """Push new renders, mark inputs complete once every prop is rendered, then install."""
    work = root / ".scratch/props"
    # rsync/ssh are the transport to the GPU host; no in-process equivalent is installed
    subprocess.run(["rsync", "-a", f"{work / 'in'}/", f"{args.host}:{args.remote_in}/"], check=True)
    ids = [line.split("\t")[0] for line in (work / "manifest.tsv").read_text().splitlines()]
    if all((work / "in" / f"{k}.png").exists() for k in ids):
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", args.host, "touch", f"{args.remote_in}/{COMPLETE_MARKER}"],
            check=True,
            stdin=subprocess.DEVNULL,
        )
    stage_install(root, args)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("render")
    r = sub.add_parser("remote")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--comfy", type=Path, default=Path("comfyui"), help="ComfyUI checkout (output/ and input/)")
    r.add_argument("--object-info", type=Path, required=True, help="saved /object_info JSON of that server")
    r.add_argument("--url", default="http://127.0.0.1:8188")
    r.add_argument("--seed-offset", type=int, default=0, help="added to every sampler seed (retry rejects)")
    r.add_argument("--follow", action="store_true", help=f"keep polling for new inputs until {COMPLETE_MARKER} exists")
    for name in ("install", "sync"):
        i = sub.add_parser(name)
        i.add_argument("--host", required=True)
        i.add_argument("--remote-out", required=True)
        if name == "sync":
            i.add_argument("--remote-in", required=True)
    args = ap.parse_args()
    if args.stage == "render":
        stage_render(project_root())
    elif args.stage == "remote":
        stage_remote(args)
    elif args.stage == "install":
        stage_install(project_root(), args)
    else:
        stage_sync(project_root(), args)


if __name__ == "__main__":
    main()
