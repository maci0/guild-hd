"""Blender batch step of scripts/props3d.py: place a generated model where the game's model is.

Run: blender -b --factory-startup -P scripts/blender_align.py -- MANIFEST.json
MANIFEST is [[generated_glb, original_glb, out_glb(, "sx,sy,sz")], ...]; the optional fourth
field scales the generated model per Blender world axis before fitting (refine3d.py: undo a
stretched input). Image-to-3D output is normalised
and in its own orientation; the game needs the original's size, position and orientation.
Both surfaces are sampled; the generated one is centred and scaled to the original's RMS
radius. Each PCA frame alignment (48 signed axis permutations, rotations only) gets
COARSE_ITERS of ICP (Umeyama: rotation, translation, uniform scale), the best KEEP get
FINE_ITERS more, and the lowest symmetric mean surface distance wins. The transform is
applied and the model exported with its textures. Prints "OK\tgen\tdistance\textent" (distance as a
fraction of the original's largest extent) or "FAIL\tgen\terror".
"""

import itertools
import json
import sys
import traceback

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

Arr = npt.NDArray[np.float64]
Fit = tuple[float, float, Arr, Arr]  # distance, scale, rotation, translation

SAMPLES = 1500
COARSE_ITERS = 4
FINE_ITERS = 30
KEEP = 4
SEED = 7


def surface_points(objs: list[bpy.types.Object], n: int, rng: np.random.Generator) -> Arr:
    tris = []
    for o in objs:
        m = np.array(o.matrix_world)
        v = np.array([(m @ np.array([*p.co, 1.0]))[:3] for p in o.data.vertices])
        o.data.calc_loop_triangles()
        f = np.array([t.vertices[:] for t in o.data.loop_triangles], dtype=np.int64)
        if len(f):
            tris.append(v[f])
    t = np.concatenate(tris)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    pick = rng.choice(len(t), n, p=area / area.sum())
    a, b = rng.random((2, n, 1))
    flip = (a + b) > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    tt = t[pick]
    return np.asarray(tt[:, 0] + a * (tt[:, 1] - tt[:, 0]) + b * (tt[:, 2] - tt[:, 0]), np.float64)


def nearest(a: Arr, b: Arr) -> tuple[Arr, Arr]:
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    i = d.argmin(1)
    return i, np.sqrt(d[np.arange(len(a)), i])


def umeyama(src: Arr, dst: Arr) -> tuple[float, Arr, Arr]:
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    u, sig, vt = np.linalg.svd(xd.T @ xs / len(src))
    s_fix = np.eye(3)
    s_fix[2, 2] = np.sign(np.linalg.det(u @ vt))
    r = u @ s_fix @ vt
    scale = float(np.trace(np.diag(sig) @ s_fix) / xs.var(0).sum())
    return scale, r, mu_d - scale * r @ mu_s


def icp(src: Arr, dst: Arr, s: float, r: Arr, t: Arr, iters: int) -> Fit:
    for _ in range(iters):
        moved = s * src @ r.T + t
        i, _ = nearest(moved, dst)
        s, r, t = umeyama(src, dst[i])
    moved = s * src @ r.T + t
    dist = (nearest(moved, dst)[1].mean() + nearest(dst, moved)[1].mean()) / 2
    return float(dist), s, r, t


def signed_permutations() -> list[Arr]:
    rots = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for row, (col, sg) in enumerate(zip(perm, signs)):
                m[row, col] = sg
            rots.append(m)  # reflections too: PCA frames may differ in handedness; align() keeps det +1
    return rots


def align(gen_path: str, orig_path: str, out_path: str, prescale: str = "") -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=orig_path)
    orig = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    dst = surface_points(orig, SAMPLES, rng)
    for o in list(bpy.context.scene.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.import_scene.gltf(filepath=gen_path)
    if prescale:
        pre = Matrix.Diagonal((*(float(v) for v in prescale.split(",")), 1.0))
        for o in [o for o in bpy.context.scene.objects if o.parent is None]:
            o.matrix_world = pre @ o.matrix_world
        bpy.context.view_layer.update()
    gen = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    src = surface_points(gen, SAMPLES, rng)

    def frame(p: Arr) -> tuple[Arr, Arr, float]:
        c = p.mean(0)
        _, _, vt = np.linalg.svd(p - c, full_matrices=False)
        return c, vt, float(np.sqrt(((p - c) ** 2).sum(1).mean()))

    cs, fs, rs = frame(src)
    cd, fd, rd = frame(dst)
    s0 = rd / rs
    candidates = []
    for q in signed_permutations():
        r0 = fd.T @ q @ fs
        if np.linalg.det(r0) < 0:
            continue
        candidates.append(icp(src, dst, s0, r0, cd - s0 * r0 @ cs, COARSE_ITERS))
    candidates.sort(key=lambda c: c[0])
    best = min((icp(src, dst, s, r, t, FINE_ITERS) for _, s, r, t in candidates[:KEEP]), key=lambda c: c[0])
    dist, s, r, t = best
    m = np.eye(4)
    m[:3, :3] = s * r
    m[:3, 3] = t
    mm = Matrix(m.tolist())
    roots = [o for o in bpy.context.scene.objects if o.parent is None]
    for o in roots:
        o.matrix_world = mm @ o.matrix_world
    bpy.ops.export_scene.gltf(filepath=out_path, export_format="GLB", export_yup=True)
    extent = float((dst.max(0) - dst.min(0)).max())
    return dist / extent if extent else float("nan"), extent


def main() -> None:
    with open(sys.argv[sys.argv.index("--") + 1]) as fh:
        manifest = json.load(fh)
    for gen, orig, out, *prescale in manifest:
        try:
            dist, extent = align(gen, orig, out, *prescale)
            print(f"OK\t{gen}\t{dist:.4f}\t{extent:.3f}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad model must not stop the batch; reported
            print(f"FAIL\t{gen}\t{type(exc).__name__}: {exc}".replace("\n", " "), flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
