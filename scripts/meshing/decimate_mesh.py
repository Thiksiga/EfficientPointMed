"""Reduce a mesh's triangle count with vertex-clustering simplification (Open3D).

Usage (from repo root):
    python scripts/meshing/decimate_mesh.py --in output/3d/alpha_mesh/point_cloud_3d_20_alpha3_mesh.ply \
        --target 1000000

Writes <name>_dec<target>.ply and .glb next to the input and into rendering/web/ (use
--web-dir '' to skip). The original mesh is never modified.
"""
import argparse
import time
from pathlib import Path

import open3d as o3d

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--target", type=int, default=1_000_000, help="target triangle count")
ap.add_argument("--web-dir", default="rendering/web", help="also write here ('' to skip)")
args = ap.parse_args()

src = Path(args.inp)
t0 = time.time()
mesh = o3d.io.read_triangle_mesh(str(src))
n0 = len(mesh.triangles)
print(f"loaded {src.name}: {len(mesh.vertices):,} vertices, {n0:,} triangles ({time.time()-t0:.0f}s)")
if args.target >= n0:
    raise SystemExit(f"target {args.target:,} >= current {n0:,}; nothing to do")

mesh.remove_degenerate_triangles()
mesh.remove_duplicated_triangles()
mesh.remove_unreferenced_vertices()

# Alpha-shape meshes are non-manifold, which makes quadric decimation stall
# (it barely reduced a 15M-triangle mesh). Vertex clustering has no such limit, so
# bisect the voxel size until the triangle count is within 5% of the target.
extent = mesh.get_axis_aligned_bounding_box().get_extent().max()
lo, hi = 0.0, extent / 10
best = None
for it in range(10):
    vs = (lo + hi) / 2 if lo > 0 or it else hi / 2
    cand = mesh.simplify_vertex_clustering(
        voxel_size=vs, contraction=o3d.geometry.SimplificationContraction.Average)
    n = len(cand.triangles)
    print(f"  voxel {vs:.3f}: {n:,} triangles", flush=True)
    if best is None or abs(n - args.target) < abs(len(best.triangles) - args.target):
        best = cand
    if abs(n - args.target) <= 0.05 * args.target:
        break
    if n > args.target:
        lo = vs          # too many triangles -> coarser voxels
    else:
        hi = vs          # too few -> finer voxels
dec = best
dec.remove_degenerate_triangles()
dec.remove_unreferenced_vertices()
dec.compute_vertex_normals()
print(f"decimated: {len(dec.vertices):,} vertices, {len(dec.triangles):,} triangles "
      f"({len(dec.triangles)/n0:.1%} of original, {time.time()-t0:.0f}s)")

name = f"{src.stem}_dec{args.target // 1000}k"
dirs = [src.parent] + ([Path(args.web_dir)] if args.web_dir else [])
for d in dirs:
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("ply", "glb"):
        o3d.io.write_triangle_mesh(str(d / f"{name}.{ext}"), dec)
    print("wrote", d / f"{name}.ply", "and .glb")
