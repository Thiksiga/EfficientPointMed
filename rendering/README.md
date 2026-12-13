# rendering/

Everything that draws the pipeline's results. These scripts read point clouds and meshes; they do not create them.

| Folder | Contents |
|---|---|
| `web/` | Three.js viewers: `pointcloud_viewer.html`, `mesh_viewer.html`, `layers_viewer.html` (bone + canal layers, cross-sections). `export_for_web.py` writes `points.ply`, `mesh.ply` and `mesh.glb` for them. Serve with `python -m http.server 8000 --directory rendering/web`. |
| `desktop/` | Open3D desktop viewers (slice-wise point clouds, gradient maps, 3D view) and `export_volume_slices.py`. Run these from their own folder: they use `../../output` relative paths. |

Mesh generation itself lives in `scripts/meshing/`. See the main README, section 3, for the viewer links and controls.
