"""Alpha-shape mesh of the ENTIRE 3D point cloud (all labels), built in z-slabs.

A single alpha shape over ~3M points needs far more RAM than is available, so the
cloud is cut into z-slabs. Each slab is padded with an overlap margin (so the
alpha shape sees the true neighbourhood at the slab boundary), meshed on its own,
and only triangles whose centroid lies inside the slab's core z-range are kept.
The kept triangles of all slabs are concatenated into one mesh.

Usage (from repo root):
    python scripts/meshing/surface_reconstruction_full_slabs.py \
        --npy output/3d/3d/point_cloud_3d_20.npy --alpha 3
"""
import argparse
import time
from pathlib import Path

import numpy as np
import open3d as o3d

ap = argparse.ArgumentParser()
ap.add_argument("--npy", default="output/3d/3d/point_cloud_3d_20.npy")
ap.add_argument("--alpha", type=float, default=3.0)
ap.add_argument("--slab", type=float, default=20.0, help="core slab thickness along z")
ap.add_argument("--overlap", type=float, default=6.0, help="padding on each side (>= 2*alpha)")
ap.add_argument("--out-dir", default="output/3d/alpha_mesh")
ap.add_argument("--name", default=None)
ap.add_argument("--web-dir", default="rendering/web", help="also copy .ply/.glb here ('' to skip)")
args = ap.parse_args()

if args.overlap < 2 * args.alpha:
    print(f"warning: overlap {args.overlap} < 2*alpha; seams may show")

data = np.load(args.npy)                      # x y z grad label
pts = data[:, :3].astype(np.float64)
print(f"loaded {len(pts):,} points  (label0={np.sum(data[:,4]==0):,}, label1={np.sum(data[:,4]==1):,})")

zmin, zmax = pts[:, 2].min(), pts[:, 2].max()
edges = np.arange(zmin, zmax + args.slab, args.slab)

all_v, all_t, voff = [], [], 0
t0 = time.time()
for i in range(len(edges) - 1):
    lo, hi = edges[i], edges[i + 1]
    last = i == len(edges) - 2
    sel = (pts[:, 2] >= lo - args.overlap) & (pts[:, 2] < hi + args.overlap)
    if sel.sum() < 4:
        continue
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts[sel])
    m = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, args.alpha)
    v, t = np.asarray(m.vertices), np.asarray(m.triangles)
    if len(t) == 0:
        continue
    cz = v[t][:, :, 2].mean(axis=1)           # triangle centroid z
    keep = (cz >= lo) & ((cz < hi) | last)
    t = t[keep]
    # re-index to only used vertices
    used, inv = np.unique(t, return_inverse=True)
    all_v.append(v[used])
    all_t.append(inv.reshape(-1, 3) + voff)
    voff += len(used)
    print(f"slab {i+1}/{len(edges)-1} z[{lo:.0f},{hi:.0f}) pts={sel.sum():,} tris={len(t):,} "
          f"elapsed={time.time()-t0:.0f}s", flush=True)

mesh = o3d.geometry.TriangleMesh()
mesh.vertices = o3d.utility.Vector3dVector(np.vstack(all_v))
mesh.triangles = o3d.utility.Vector3iVector(np.vstack(all_t))
mesh.merge_close_vertices(1e-6)               # weld duplicate vertices along slab seams
mesh.remove_degenerate_triangles()
mesh.remove_duplicated_triangles()
mesh.compute_vertex_normals()
print(mesh)

name = args.name or f"{Path(args.npy).stem}_alpha{args.alpha:g}_mesh"
out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
targets = [out]
if args.web_dir:
    Path(args.web_dir).mkdir(parents=True, exist_ok=True); targets.append(Path(args.web_dir))
for d in targets:
    o3d.io.write_triangle_mesh(str(d / f"{name}.ply"), mesh)
    o3d.io.write_triangle_mesh(str(d / f"{name}.glb"), mesh)
    print("wrote", d / f"{name}.ply", "and .glb")
