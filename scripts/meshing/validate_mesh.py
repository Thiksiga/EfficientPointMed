"""Check that a reconstructed mesh preserves the structures in its source point cloud.

1. Cloud-to-mesh (C2M) distance for every label-1 (canal) point and a random sample of
   label-0 points, via Open3D's RaycastingScene (same measure CloudCompare reports).
2. Cross-section figures: the mesh/plane intersection contour drawn over the points in a
   thin slab, so you can see whether canal walls are present in the cut.

Usage (from repo root):
    python scripts/meshing/validate_mesh.py \
        --npy output/3d/3d/point_cloud_3d_20.npy \
        --mesh output/3d/alpha_mesh/point_cloud_3d_20_alpha3_mesh_dec2500k.ply
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

ap = argparse.ArgumentParser()
ap.add_argument("--npy", required=True)
ap.add_argument("--mesh", required=True)
ap.add_argument("--out", default="output/3d/alpha_mesh/validation")
ap.add_argument("--n-label0", type=int, default=300_000, help="label-0 points to sample")
ap.add_argument("--slab", type=float, default=1.5, help="half thickness of point slab in plots")
ap.add_argument("--cuts", default="1:90,1:290,2:150",
                help="axis:position pairs, e.g. 1:90 = plane y=90")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

data = np.load(args.npy)
pts, lab = data[:, :3].astype(np.float32), data[:, 4]
mesh = o3d.io.read_triangle_mesh(args.mesh)
print(f"mesh: {len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles")

# ---------------- 1. cloud-to-mesh distances ----------------
scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

def c2m(p):
    return scene.compute_distance(o3d.core.Tensor(p, dtype=o3d.core.Dtype.Float32)).numpy()

rng = np.random.default_rng(0)
i1 = np.where(lab == 1)[0]
i0 = np.where(lab == 0)[0]
i0 = rng.choice(i0, min(args.n_label0, len(i0)), replace=False)
rows = []
print(f"\n{'subset':<18}{'n':>10}{'mean':>8}{'median':>8}{'p95':>8}{'max':>8}{'<=1':>8}{'<=2':>8}")
for name, idx in (("label 1 (canal)", i1), ("label 0 (sample)", i0)):
    d = c2m(pts[idx])
    rows.append((name, d))
    print(f"{name:<18}{len(d):>10,}{d.mean():>8.2f}{np.median(d):>8.2f}{np.percentile(d,95):>8.2f}"
          f"{d.max():>8.2f}{(d<=1).mean():>8.1%}{(d<=2).mean():>8.1%}")

fig, ax = plt.subplots(figsize=(7, 4))
for name, d in rows:
    ax.hist(np.clip(d, 0, 8), bins=80, alpha=0.6, density=True, label=name)
ax.set_xlabel("point-to-mesh distance (voxel units, clipped at 8)"); ax.set_ylabel("density")
ax.legend(); ax.set_title("Cloud-to-mesh distance")
fig.tight_layout(); fig.savefig(out / "c2m_histogram.png", dpi=110); plt.close(fig)

# ---------------- 2. cross-sections ----------------
tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
names = "xyz"
cuts = [(int(a), float(p)) for a, p in (c.split(":") for c in args.cuts.split(","))]
fig, axes = plt.subplots(1, len(cuts), figsize=(6 * len(cuts), 6), squeeze=False)
for ax, (a, pos) in zip(axes[0], cuts):
    normal = np.zeros(3, np.float32); normal[a] = 1
    origin = np.zeros(3, np.float32); origin[a] = pos
    ls = tmesh.slice_plane(o3d.core.Tensor(origin), o3d.core.Tensor(normal))
    P = ls.point.positions.numpy(); L = ls.line.indices.numpy()
    keep = [i for i in range(3) if i != a]            # in-plane axes
    slab = np.abs(pts[:, a] - pos) <= args.slab
    for lbl, col, s in ((0, "0.6", 2), (1, "red", 4)):
        m = slab & (lab == lbl)
        ax.scatter(pts[m, keep[0]], pts[m, keep[1]], s=s, c=col, label=f"label {lbl} points ({m.sum():,})", lw=0)
    for i, j in L:                                    # mesh contour segments
        ax.plot([P[i, keep[0]], P[j, keep[0]]], [P[i, keep[1]], P[j, keep[1]]], c="tab:blue", lw=0.6)
    ax.plot([], [], c="tab:blue", label=f"mesh contour ({len(L):,} segments)")
    ax.set_aspect("equal"); ax.set_xlabel(names[keep[0]]); ax.set_ylabel(names[keep[1]])
    ax.set_title(f"plane {names[a]} = {pos:g}  (slab ±{args.slab})"); ax.legend(loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig(out / "cross_sections.png", dpi=110); plt.close(fig)
print("\nwrote", out / "c2m_histogram.png", "and", out / "cross_sections.png")
