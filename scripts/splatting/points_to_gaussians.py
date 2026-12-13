"""Turn a labelled point cloud into an UNTRAINED 3D Gaussian Splatting scene.

=====================================================================================================
THIS IS NOT A TRAINED 3D GAUSSIAN SPLATTING RECONSTRUCTION
=====================================================================================================
Real 3D Gaussian Splatting (Kerbl et al., 2023) works in two stages:
    1. initialise Gaussians from a point cloud            <- this script does ONLY this
    2. optimise their position, shape, colour and opacity so that differentiable renders match many
       photographs taken from known camera poses          <- NOT done here
There are no camera images in this project (the source is a CBCT volume), so stage 2 is skipped. Every
Gaussian parameter below is set by a fixed rule (a heuristic), not fitted to any data. The result is a
point-based splat rendering of the extracted point cloud, not a reconstruction that was learned.

What the script does
--------------------
Reads the (N, 5) point cloud written by the pipeline, picks which points to keep, builds one anisotropic
3D Gaussian per kept point, and writes a standard 3DGS `.ply` (any splat viewer can open it; see
rendering/web/splat_viewer.html) plus a small `.meta.json` with the scene centre/extent for the viewer.

Input columns (as stored by the pipeline):  c0, c1, c2, grad, label
    c0, c1, c2   coordinates stored in (x, z, y) order of the volume's native (x, y, z)
    grad         Prewitt gradient magnitude of the point
    label        1 = annotated mandibular canal, anything else = bone / background

How each Gaussian is built
--------------------------
    position     the point itself, columns reordered to native (x, y, z) and multiplied by --unit-scale
    shape        PCA of the point's k nearest neighbours (found only among points of the SAME label):
                 covariance = R diag(s^2) R^T, with R the eigenvectors and s = sqrt(eigenvalue) * scale-mult.
                 On a surface the smallest eigenvalue is along the surface normal, so the Gaussian becomes a
                 flat disc lying in the surface. Each scale is floored at min-scale-frac * the point's mean
                 neighbour spacing so no axis collapses to zero.
    colour       label 1 -> red, label 0 -> pale bone colour. Bone colour is dimmed by gradient magnitude
                 (factor 0.7 to 1.0). The colours are artificial; they are NOT sampled from the CT intensity.
    opacity      label 1 -> --opacity-canal (nearly opaque), label 0 -> --opacity-bone (translucent), so the
                 canals show through the bone. Fixed values, not learned.

Assumptions
-----------
 1. The stored column order is (x, z, y); by default it is swapped to native (x, y, z) (--order native),
    the same swap the other web viewers apply.
 2. Label 1 is the canal and every other label value is treated as bone.
 3. The points lie on surfaces (they are gradient-edge points), so a flat disc is a sensible Gaussian shape.
    Inside dense interior regions this is only approximately true.
 4. The Gaussian size depends on the point spacing, so randomly thinning the bone points (--max-points)
    makes the remaining Gaussians larger. That is intended: it keeps the surface covered.
 5. Neighbours are searched separately per label, because the canal points and the bone points have
    different spacing and are not neighbours of each other in any meaningful sense.
 6. Colour is view-independent (spherical-harmonics degree 0, no `f_rest_*` coefficients) and set by label.
 7. The point cloud carries no surface normals and no per-point colour, so the 3DGS `nx ny nz` fields are
    written as 0 (viewers ignore them).
 8. Coordinates are multiplied by --unit-scale (0.05) because splat viewers struggle with scenes thousands of
    units wide. All Gaussian scales get the same factor, so the shape of the scene is unchanged.
 9. The random subsample is reproducible (--seed 0), so the same inputs always give the same file.

Parameters (defaults)
---------------------
    --npy              output/3d/3d/pointcloud_sampled_20_kn5.npy   input cloud (N, 5)
    --out              rendering/web/gaussians_sampled_20_kn5.ply   output scene
    --max-points       400000    cap on label-0 points; ALL label-1 points are always kept
    --k                8         neighbours used for each Gaussian's covariance
    --scale-mult       1.2       multiplier on the PCA standard deviations
    --min-scale-frac   0.35      scale floor, as a fraction of the mean neighbour spacing
    --opacity-bone     0.25
    --opacity-canal    0.95
    --unit-scale       0.05
    --order            native    native = swap (x, z, y) to (x, y, z); file = keep the stored order
    --seed             0
  Fixed in the code: BONE colour (0.85, 0.79, 0.66), CANAL colour (0.91, 0.26, 0.23), gradient shading =
  0.7 + 0.3 * clip(grad / 99th-percentile positive grad, 0, 1), covariance computed in chunks of 200,000
  points to bound memory. None of these values were tuned against any data; they are starting choices.

Output encoding (the 3DGS .ply convention)
    colour    stored as a spherical-harmonics DC coefficient:  f_dc = (rgb - 0.5) / 0.28209479
    opacity   stored as a logit:                                log(a / (1 - a))
    scale     stored as a natural log:                          log(s)
    rotation  stored as a unit quaternion in (w, x, y, z) order

Usage (from the repo root):
    python scripts/splatting/points_to_gaussians.py \
        --npy output/3d/3d/pointcloud_sampled_20_kn5.npy --max-points 400000
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Constant of the zeroth-order spherical harmonic. 3DGS stores colour as
# f_dc = (rgb - 0.5) / C0, and viewers decode it back with rgb = 0.5 + C0 * f_dc.
C0 = 0.28209479177387814

# ------------------------------------------------------------------------------------------------
# Command-line options (all defaults are heuristics, see the module docstring)
# ------------------------------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--npy", default="output/3d/3d/pointcloud_sampled_20_kn5.npy", help="(N,5): c0 c1 c2 grad label")
ap.add_argument("--out", default="rendering/web/gaussians_sampled_20_kn5.ply")
ap.add_argument("--max-points", type=int, default=400_000, help="cap on label-0 points (all label-1 points are kept)")
ap.add_argument("--k", type=int, default=8, help="neighbours used for each Gaussian's covariance")
ap.add_argument("--scale-mult", type=float, default=1.2, help="multiplier on the PCA standard deviations")
ap.add_argument("--min-scale-frac", type=float, default=0.35, help="floor of each scale, as a fraction of the mean neighbour spacing")
ap.add_argument("--opacity-bone", type=float, default=0.25)
ap.add_argument("--opacity-canal", type=float, default=0.95)
ap.add_argument("--unit-scale", type=float, default=0.05, help="multiply all coordinates and scales (viewers dislike scenes thousands of units wide)")
ap.add_argument("--order", choices=["native", "file"], default="native",
                help="native: swap the stored (x, z, y) columns to (x, y, z), like the other web viewers")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

# ------------------------------------------------------------------------------------------------
# 1. Load the cloud and put the coordinates in the requested axis order
# ------------------------------------------------------------------------------------------------
data = np.load(args.npy).astype(np.float64)
xyz, grad, label = data[:, :3], data[:, 3], data[:, 4]
if args.order == "native":
    xyz = xyz[:, [0, 2, 1]]          # stored (x, z, y) -> native (x, y, z)
rng = np.random.default_rng(args.seed)

# ------------------------------------------------------------------------------------------------
# 2. Choose which points become Gaussians: every canal point, and a random subset of the bone points
# ------------------------------------------------------------------------------------------------
keep1 = np.where(label == 1)[0]      # canal
keep0 = np.where(label != 1)[0]      # bone / everything else
if len(keep0) > args.max_points:
    keep0 = np.sort(rng.choice(keep0, args.max_points, replace=False))
print(f"input {len(data):,} points -> using {len(keep0):,} bone (label 0) + {len(keep1):,} canal (label 1)")

BONE = np.array([0.85, 0.79, 0.66])      # pale bone colour (RGB, 0..1)
CANAL = np.array([0.91, 0.26, 0.23])     # red canal colour (RGB, 0..1)
# Normaliser for the gradient shading: the 99th percentile of the positive gradients, so a few extreme
# values do not make every other point look dark.
gmax = np.percentile(grad[grad > 0], 99) if np.any(grad > 0) else 1.0


def gaussians_for(idx, rgb_base, opacity, shade):
    """Build the Gaussians for one group of points (one label).

    Returns positions, per-axis scales, quaternions (w, x, y, z), colours, opacities and the per-point
    mean neighbour spacing, all as arrays with one row per point in `idx`.
    """
    p = xyz[idx]
    k = min(args.k, len(p) - 1)
    tree = cKDTree(p)
    # k+1 because the nearest neighbour of a point is the point itself (distance 0)
    dist, nn = tree.query(p, k=k + 1, workers=-1)
    spacing = dist[:, 1:].mean(axis=1)                        # per-point mean distance to its neighbours
    scales = np.empty((len(p), 3)); quats = np.empty((len(p), 4))
    step = 200_000                                            # process in chunks to bound memory
    for a in range(0, len(p), step):
        nb = p[nn[a:a + step]]                                # neighbour coordinates, shape (n, k+1, 3)
        c = nb - nb.mean(axis=1, keepdims=True)               # centre each neighbourhood
        cov = np.einsum("nki,nkj->nij", c, c) / (k + 1)       # 3x3 covariance of each neighbourhood
        w, v = np.linalg.eigh(cov)                            # eigenvalues ascending: smallest = surface normal
        det = np.linalg.det(v)
        v[det < 0, :, 0] *= -1                                # flip an axis where needed: a proper rotation has det +1
        s = np.sqrt(np.clip(w, 0, None)) * args.scale_mult    # standard deviation along each principal axis
        s = np.maximum(s, args.min_scale_frac * spacing[a:a + step, None])   # never collapse to a zero-width axis
        scales[a:a + step] = s
        xyzw = Rotation.from_matrix(v).as_quat()              # scipy order: x, y, z, w
        quats[a:a + step] = xyzw[:, [3, 0, 1, 2]]             # 3DGS order: w, x, y, z
    rgb = np.tile(rgb_base, (len(p), 1))
    if shade:                                                 # dim by gradient magnitude, factor 0.7 .. 1.0
        rgb = rgb * (0.7 + 0.3 * np.clip(grad[idx] / gmax, 0, 1))[:, None]
    return p, scales, quats, rgb, np.full(len(p), opacity), spacing


# ------------------------------------------------------------------------------------------------
# 3. Build the Gaussians per label and stack them. Bone first, canal after.
# ------------------------------------------------------------------------------------------------
parts = [gaussians_for(keep0, BONE, args.opacity_bone, True)]
if len(keep1):
    parts.append(gaussians_for(keep1, CANAL, args.opacity_canal, False))
pos = np.vstack([q[0] for q in parts]) * args.unit_scale      # shrink the scene to viewer-friendly units
scl = np.vstack([q[1] for q in parts]) * args.unit_scale      # scales shrink by the same factor
rot = np.vstack([q[2] for q in parts])
rgb = np.vstack([q[3] for q in parts])
opa = np.concatenate([q[4] for q in parts])
n = len(pos)

# ------------------------------------------------------------------------------------------------
# 4. Encode in the 3DGS .ply convention (see "Output encoding" in the module docstring)
# ------------------------------------------------------------------------------------------------
names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
          "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
arr = np.zeros(n, dtype=[(m, "<f4") for m in names])          # nx, ny, nz stay 0 (no normals available)
arr["x"], arr["y"], arr["z"] = pos.T
for i in range(3):
    arr[f"f_dc_{i}"] = (rgb[:, i] - 0.5) / C0                 # colour as an SH DC coefficient
arr["opacity"] = np.log(opa / (1 - opa))                      # stored as a logit
for i in range(3):
    arr[f"scale_{i}"] = np.log(scl[:, i])                     # stored as log-scale
for i in range(4):
    arr[f"rot_{i}"] = rot[:, i]

# ------------------------------------------------------------------------------------------------
# 5. Write the binary little-endian .ply and the viewer's meta file
# ------------------------------------------------------------------------------------------------
out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
header = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {n}\n"
          + "".join(f"property float {m}\n" for m in names) + "end_header\n")
with open(out, "wb") as f:
    f.write(header.encode("ascii")); f.write(arr.tobytes())

lo, hi = pos.min(0), pos.max(0)
# The viewer reads this to place its start camera; it also records how the scene was built.
meta = {"count": int(n), "unit_scale": args.unit_scale, "order": args.order,
        "center": ((lo + hi) / 2).tolist(), "extent": (hi - lo).tolist(),
        "canal_gaussians": int(len(keep1)), "bone_gaussians": int(len(keep0))}
out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB, {n:,} Gaussians)")
print("scene extent (scaled units):", np.round(hi - lo, 1))
print("median scale (scaled units): ", np.round(np.exp(np.median(arr['scale_0'])), 3),
      np.round(np.exp(np.median(arr['scale_1'])), 3), np.round(np.exp(np.median(arr['scale_2'])), 3))
print("NOTE: untrained scene - Gaussians were initialised from the point cloud by fixed rules, not optimised.")
