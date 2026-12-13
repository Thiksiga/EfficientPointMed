"""Export the sampled point cloud and its alpha-shape mesh for the web viewers.

Usage (from repo root):
    python rendering/web/export_for_web.py --npy output/3d/3d/pointcloud_sampled_20_kn5.npy --alpha 7

Writes rendering/web/points.ply (coloured by label) and rendering/web/mesh.ply / mesh.glb.
"""
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

ap = argparse.ArgumentParser()
ap.add_argument("--npy", required=True)
ap.add_argument("--alpha", type=float, default=7.0)
ap.add_argument("--out", default=str(Path(__file__).parent))
args = ap.parse_args()
out = Path(args.out)

data = np.load(args.npy)                       # columns: x y z ? label
fg = data[data[:, 4] == 1, :3]

# point cloud: foreground = cyan, background = grey
pcd_all = o3d.geometry.PointCloud()
pcd_all.points = o3d.utility.Vector3dVector(data[:, :3])
colors = np.where((data[:, 4] == 1)[:, None], [0.31, 0.76, 0.97], [0.5, 0.5, 0.5])
pcd_all.colors = o3d.utility.Vector3dVector(colors)
o3d.io.write_point_cloud(str(out / "points.ply"), pcd_all)

# mesh: same alpha-shape call as scripts/meshing/surface_reconstruction_alpha.py
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(fg)
mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, args.alpha)
mesh.compute_vertex_normals()
o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh)
o3d.io.write_triangle_mesh(str(out / "mesh.glb"), mesh)
print(f"wrote {out/'points.ply'}, {out/'mesh.ply'}, {out/'mesh.glb'}")
