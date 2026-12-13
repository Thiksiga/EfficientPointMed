# EfficientPointMed

Utilities for denoising 3D CBCT volumes, converting them into labelled point clouds,
reconstructing meshes from those point clouds, viewing the results in the browser, and
modelling the image noise.

![Overview: the mesh reconstructed from the extracted point cloud, with the canal layer inside the translucent bone](docs/images/layers_bone_canal_oblique.png)

*Overview of the output: the mesh reconstructed from the extracted 3D point cloud (translucent bone layer, 1,039,673
triangles) with the canal layer (red, 33,332 triangles) inside it, in the layers viewer.*

| Section | What it covers |
|---|---|
| [1. Point cloud conversion pipeline](#1-point-cloud-conversion-pipeline) | CBCT volume to labelled point cloud (`.npy` + `.ply`) |
| [2. Mesh reconstruction](#2-mesh-reconstruction) | Alpha-shape meshes, full-cloud mesh, decimation, validation |
| [3. Web visualisation (Three.js)](#3-web-visualisation-threejs) | Point cloud, mesh and layered bone + canal viewers, with rendering links |
| [4. Findings and limitations](#4-findings-and-limitations) | What the meshes do and do not preserve |
| [5. Noise modelling](#5-noise-modelling) | Poisson + uniform noise model, KL / JS divergence analysis |

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Main libraries: `numpy`, `scipy`, `opencv-python-headless`, `numba`, `PyWavelets`, `open3d` (0.19),
`nibabel`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `plotly`. The web viewers use
Three.js r170, loaded from the jsDelivr CDN, so they need an internet connection.

---

## Repository layout

```
efficientpointmed/            importable package: shared library code
  preprocessing/
    denoise_utilities.py        Denoise class and BasicPointCloud (filters, Prewitt edges, sampling)
    pointcloud_pipeline.py      CBCT volume -> labelled point cloud (.npy + .ply)
    slice_denoise_flow.py       denoise one slice and build its point cloud
scripts/                      command-line scripts, one folder per topic
  meshing/                      alpha-shape meshes, decimation, validation, 2D alpha-shape prototype
  noise/                        noise model, per-patch analysis, JS-divergence averaging, patch extraction
  analysis/                     wavelet analysis, histograms, dataset statistics
  preprocessing/                gauss_grad_edge_detect.py
  splatting/                    points_to_gaussians.py: point cloud -> 3D Gaussian splat scene (.ply)
rendering/                    everything that draws the results
  web/                          Three.js viewers (point cloud, mesh, layers) and export_for_web.py
  desktop/                      Open3D desktop viewers (slice-wise, gradient maps, 3D) and slice export
docs/                         images/ (README screenshots) and figures/noise/ (JS-divergence plots)
notebooks/                    2D_cbct_pc.ipynb
archive/                      empty and overlapping scripts, with an index (archive/README.md)
Dockerfile, docker-compose.yml, requirements.txt
dataset/, output/, output_3d_denoise/, logs/   data and generated output (git-ignored)
```

Run the package modules from the repository root (`python -m efficientpointmed....`). Scripts under `scripts/`
are run as `python scripts/<topic>/<name>.py`. A few older scripts (`rendering/desktop/*`, `scripts/analysis/npy_print.py`)
use `../../output` style relative paths, so run those from their own folder. `rendering/web/*.ply` and `rendering/web/*.glb` are
generated exports and are git-ignored.

---

## 1. Point cloud conversion pipeline

**Entry point:** `efficientpointmed/preprocessing/pointcloud_pipeline.py` (function `three_d_denoising`).

### Stages (per slice)

For every slice `cbct_data[:, slice_index, :]` the pipeline does the following:

1. **Denoise:** adaptive median filter, then log transform, denoising of the log image, and inverse log transform (`efficientpointmed/preprocessing/denoise_utilities.py`, class `Denoise`).
2. **Bone region:** threshold the denoised slice (`lower_threshold_mask`), find external contours with `cv2.findContours`, keep the largest one or two, and fill them to get a mask.
3. **Edges:** apply the mask and run a Prewitt gradient (`Denoise.prewitt_2d`). Pixels with gradient above `high_threshold` become points.
4. **Labels:** each point gets its label from the ground-truth mask (`gt_alpha.npy`): `label = mask_2d[x, y]`. Label 1 is the annotated mandibular canal, label 0 is everything else. The labelling happens at extraction time, before any meshing.
5. **Sampling:** `Denoise.curvature_preserving_sampling` keeps a fraction (`sampling_fraction`) of each slice's points, using `k_neighbors` nearest neighbours.

### Coordinates

Each point is stored as five columns `(c0, c1, c2, grad, label)`:
- `c0`: pixel index within the slice, volume axis 0 (the native **x**).
- `c1`: pixel index within the slice, volume axis 2 (the native **z**).
- `c2`: the slice index, volume axis 1 (the native **y**).
- `grad`: Prewitt gradient magnitude.
- `label`: 0 or 1.

So the files hold the coordinates in `(x, z, y)` order relative to the volume's native `(x, y, z)`. The web viewers
([section 3](#3-web-visualisation-threejs)) swap the last two columns on load to display native order. The mesh
scripts and `validate_mesh.py` work on the stored order, so any position they report (for example `--cuts 1:90`)
is in file coordinates, not native ones.

### Running

Run it from the repository root:

```
.venv\Scripts\python.exe -m efficientpointmed.preprocessing.pointcloud_pipeline
```

Output paths are resolved from the repository root (`OUTPUT_DIR` in the module), so the working directory no longer
matters. Input paths and parameters are set in the `__main__` block at the bottom of the script.
The current settings are `lower_threshold_mask=300`, `k_neighbors=5`, `sampling_fraction=0.5`.

### Outputs (written to `output/3d/3d/`)

| File | Contents | Points |
|---|---|---|
| `pointcloud_sampled_20_kn5.npy` / `.ply` | Sampled cloud | 1,558,246 |
| `point_cloud_3d_20.npy` / `.ply` | Full unsampled cloud | about 3.12M (29,331 are label 1) |

The `_20` in the names is the file version, not a sampling percentage.

- **`.npy`:** the `(N, 5)` array described above.
- **`.ply`:** binary little-endian, written by `save_point_cloud_ply()`. Properties are `x y z`, `red green blue` (cyan for label 1, grey for label 0), `grad` and `label`.

Per-slice intermediates (denoised slices, edge maps, sampled points) are also saved under
`output/3d/pc_test_slice/`.

---

## 2. Mesh reconstruction

### Algorithm

Meshes are built with Open3D's **alpha shape**: `TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)`.
Open3D builds a Delaunay tetrahedralisation of the points, keeps the tetrahedra whose circumscribed
sphere has radius below `alpha`, and returns the outer faces. `alpha` acts like the radius of a ball
that carves away empty space: large values fill gaps (at 7 the two canals merged), small values
hug the points and can fragment.

`scripts/meshing/spline_slicewise.py` is a 2D version written by hand with `scipy.spatial.Delaunay`. It uses
`R < 1/alpha`, so its alpha is an inverse radius and does not carry over to the 3D script.

### Scripts

| Script | Purpose |
|---|---|
| `scripts/meshing/surface_reconstruction_alpha.py` | Mesh of the label-1 (canal) points from the sampled cloud. Saves `output/3d/alpha_mesh/alpha_mesh_20_kn5_alpha<A>.ply`. Add `--show` to open an Open3D window. |
| `scripts/meshing/surface_reconstruction_full_slabs.py` | Mesh of the **entire** cloud (all labels). A single alpha shape over 3.1M points runs out of memory, so it meshes overlapping z-slabs and merges them. |
| `scripts/meshing/decimate_mesh.py` | Reduces triangle count by vertex clustering. Bisects the voxel size to hit `--target` within 5%. |
| `scripts/meshing/validate_mesh.py` | Cloud-to-mesh distances and cross-section figures. |
| `rendering/web/export_for_web.py` | Writes `points.ply`, `mesh.ply` and `mesh.glb` for the viewers. |

```
python scripts/meshing/surface_reconstruction_alpha.py
python scripts/meshing/surface_reconstruction_full_slabs.py --alpha 3
python scripts/meshing/decimate_mesh.py --in output/3d/alpha_mesh/point_cloud_3d_20_alpha3_mesh.ply --target 1000000
python scripts/meshing/validate_mesh.py --npy output/3d/3d/point_cloud_3d_20.npy --mesh output/3d/alpha_mesh/point_cloud_3d_20_alpha3_mesh_dec2500k.ply
```

### Results

**Canal mesh (label-1 points, 16,068 points in the sampled cloud), alpha sweep:**

| alpha | vertices | triangles | pieces | largest pieces (triangles) |
|---|---|---|---|---|
| 2 | 14,083 | 34,660 | 1,154 | 13,830 / 12,420 / 96 |
| 3 | 13,856 | 33,332 | 1,305 | 12,126 / 10,990 / 188 |
| 4 | 13,749 | 32,864 | 1,381 | 11,406 / 9,984 / 388 |
| 5 | 13,685 | 32,504 | 1,434 | 11,006 / 9,492 / 388 |

Two large pieces (the two canals) stay separate from alpha 2 to 5. None of the meshes is watertight.
Alpha 3 is the setting currently used.

![The two canal meshes built from the label-1 points at alpha 3, shown alone in the layers viewer](docs/images/canal_meshes.png)

*The two canal meshes (alpha 3, label-1 points) with the bone layer hidden, in the layers viewer. The axes helper
is drawn at the corner of the bounding box.*

**Full-cloud mesh (all 3,116,691 points, alpha 3, 18 slabs of 20 units with 6 units of overlap):**
3,012,095 vertices and 15,287,373 triangles, about 34 minutes to build.

| Mesh file in `output/3d/alpha_mesh/` | Triangles | `.ply` size |
|---|---|---|
| `point_cloud_3d_20_alpha3_mesh.ply` | 15,287,373 | 343 MB |
| `point_cloud_3d_20_alpha3_mesh_dec2500k.ply` | 2,610,558 | 47 MB |
| `point_cloud_3d_20_alpha3_mesh_dec1000k.ply` | 1,039,673 | 18 MB |

Quadric decimation was tried first and barely reduced the mesh (15.29M to 15.23M triangles). The alpha-shape
mesh is non-manifold, which leaves it very few collapsible edges. Vertex clustering works on non-manifold meshes, so
`decimate_mesh.py` uses that.

### Validation

`scripts/meshing/validate_mesh.py` reports the cloud-to-mesh distance (voxel units), measured against the 2.5M-triangle mesh:

| Points | n | mean | median | 95th pct | max | within 1 voxel |
|---|---|---|---|---|---|---|
| label 1 (canal) | 29,331 | 0.39 | 0.48 | 0.96 | 1.41 | 99.1% |
| label 0 (sample) | 300,000 | 0.38 | 0.48 | 0.95 | 15.38 | 99.0% |

It also writes `c2m_histogram.png` and `cross_sections.png` to `output/3d/alpha_mesh/validation/`.

---

## 3. Web visualisation (Three.js)

Three standalone viewers live in [`rendering/web/`](rendering/web/). They use Three.js r170 with `OrbitControls` and the standard
`PLYLoader` / `GLTFLoader`.

**Start view:** every link opens with the same fixed orientation, so no manual rotation is needed. The jaw is upright
and viewed from the front, slightly from above. The vertical axis is display **X** (the shortest extent, file column 0),
with `+X` pointing **down** the screen, because high X is inferior in this scan. The anterior-posterior axis is display
Y, with the camera on the anterior side (the low end, where the two canals converge) looking posteriorly. The two
canals sit side by side along Z. The **Reset view** button returns to this view. The up direction and `FRONT_DIR` are
set once near the top of each viewer's script. Which end is inferior was **inferred from the data** (the canal lies
about 20% in from the high-X edge of the bone), not read from scan metadata, so flip `up` to `(1, 0, 0)` if a scan
loads upside-down.

**Coordinate order:** the exported files store coordinates as `(x, z, y)`. The viewers swap the last two columns on
load, so the display axes are the volume's native `(x, y, z)`. The swap mirrors the model, so mesh triangle winding is
reversed and normals are recomputed. Add `?order=xyz` to a link to turn the swap off and show the file order as stored.

### Start a local server

The pages use ES modules, so open them over HTTP. `file://` will not work.

```
python -m http.server 8000 --directory rendering/web
```

### Rendering links

These links work while the server above is running.

| Viewer | Link | Shows |
|---|---|---|
| Point cloud | [http://localhost:8000/pointcloud_viewer.html?file=points.ply](http://localhost:8000/pointcloud_viewer.html?file=points.ply) | Labelled point cloud, with colour by file, by height or a solid colour |
| Mesh | [http://localhost:8000/mesh_viewer.html?file=point_cloud_3d_20_alpha3_mesh_dec1000k.glb](http://localhost:8000/mesh_viewer.html?file=point_cloud_3d_20_alpha3_mesh_dec1000k.glb) | A single mesh, with cross-sections |
| Layers (bone + canal) | [http://localhost:8000/layers_viewer.html](http://localhost:8000/layers_viewer.html) | Translucent bone mesh with the canal mesh inside it |
| Gaussian splats | [http://localhost:8000/splat_viewer.html](http://localhost:8000/splat_viewer.html) | The point cloud as 3D Gaussians (see [3D Gaussian splatting](#3d-gaussian-splatting-experimental)) |

Other meshes, by changing `?file=`: `mesh_alpha2` to `mesh_alpha5` (`.glb` / `.ply`), and
`point_cloud_3d_20_alpha3_mesh_dec2500k.glb` (about 50 MB, slower to load). Any file can also be dragged onto the
page. The layers viewer takes `?bone=<file>&canal=<file>`, and any other `?name=<file>` adds a layer.

Source files: [`pointcloud_viewer.html`](rendering/web/pointcloud_viewer.html), [`mesh_viewer.html`](rendering/web/mesh_viewer.html), [`layers_viewer.html`](rendering/web/layers_viewer.html), [`splat_viewer.html`](rendering/web/splat_viewer.html).

![Layers viewer: translucent bone mesh (1M triangles) with the canal mesh inside it](docs/images/layers_bone_canal.png)

*Layers viewer: the translucent bone mesh (1,039,673 triangles) with the red canal mesh (33,332 triangles) inside it.
The panel on the left holds the per-layer controls and the cross-section sliders.*

### 3D Gaussian splatting (experimental)

`scripts/splatting/points_to_gaussians.py` turns the labelled point cloud into a 3D Gaussian Splatting scene, and
`splat_viewer.html` renders it with the [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D) library on top of Three.js.

```
python scripts/splatting/points_to_gaussians.py --npy output/3d/3d/pointcloud_sampled_20_kn5.npy --max-points 400000
python -m http.server 8000 --directory rendering/web
```

Then open [http://localhost:8000/splat_viewer.html](http://localhost:8000/splat_viewer.html).

> **This is not a trained reconstruction.** Real 3D Gaussian Splatting has two stages: (1) initialise Gaussians
> from a point cloud, then (2) optimise their position, shape, colour and opacity so that differentiable renders
> match many photographs taken from known camera poses. This project runs **only stage 1**. There are no camera
> images (the source is a CBCT volume), so stage 2 is skipped, and **every Gaussian parameter below is set by a
> fixed rule, not fitted to data**. The result is a point-based splat rendering of the extracted cloud.

**How each Gaussian is built**

| Property | Rule |
|---|---|
| Position | The point itself, with the stored `(x, z, y)` columns swapped to native `(x, y, z)`, then multiplied by `--unit-scale`. |
| Shape | PCA of the point's `k` nearest neighbours: covariance `R diag(s²) Rᵀ` with `s = sqrt(eigenvalue) × scale-mult`. The smallest axis is along the surface normal, so the Gaussian is a flat disc on a surface. Each axis is floored at `min-scale-frac × mean neighbour spacing`. |
| Colour | Label 1 (canal) red, label 0 (bone) pale. Bone is dimmed by gradient magnitude (factor 0.7 to 1.0, normalised by the 99th percentile of positive gradients). Colours are artificial, **not** sampled from CT intensity. |
| Opacity | Label 1: 0.95, label 0: 0.25. Fixed, not learned. |
| Rotation | Unit quaternion from the PCA eigenvectors (stored as `w, x, y, z`). |

**Parameters** (command-line options of `points_to_gaussians.py`; none were tuned against data, they are starting choices)

| Option | Default | Meaning |
|---|---|---|
| `--npy` | `output/3d/3d/pointcloud_sampled_20_kn5.npy` | Input cloud, columns `c0 c1 c2 grad label` |
| `--out` | `rendering/web/gaussians_sampled_20_kn5.ply` | Output scene (a `.meta.json` is written next to it) |
| `--max-points` | 400,000 | Cap on label-0 points, chosen at random. All label-1 points are always kept. |
| `--k` | 8 | Neighbours used for each covariance |
| `--scale-mult` | 1.2 | Multiplier on the PCA standard deviations |
| `--min-scale-frac` | 0.35 | Scale floor, as a fraction of the mean neighbour spacing |
| `--opacity-bone` / `--opacity-canal` | 0.25 / 0.95 | Fixed opacities |
| `--unit-scale` | 0.05 | Multiplier on all coordinates and scales |
| `--order` | `native` | `native` swaps `(x, z, y)` to `(x, y, z)`. `file` keeps the stored order. |
| `--seed` | 0 | Seed of the random bone subsample, so runs are reproducible |

Fixed in the code: bone colour `(0.85, 0.79, 0.66)`, canal colour `(0.91, 0.26, 0.23)`, and covariance computed in
chunks of 200,000 points to bound memory. The cloud used is the curvature-sampled one (1,558,246 points: 1,542,178
bone, 16,068 canal), which gives 400,000 + 16,068 = 416,068 Gaussians, 28 MB.

**Assumptions**

1. The stored column order is `(x, z, y)` and is swapped to native `(x, y, z)`, the same swap the other viewers apply.
2. Label 1 is the canal. Every other label value is treated as bone.
3. The points lie on surfaces (they are gradient-edge points), so a flat disc is a sensible shape. In dense interior regions this holds only approximately.
4. Gaussian size follows point spacing, so thinning the bone points with `--max-points` makes the remaining Gaussians larger. This is intended: it keeps the surface covered.
5. Neighbours are searched separately inside each label, because canal and bone points have different spacing.
6. Colour is view-independent (spherical-harmonics degree 0, no `f_rest_*` coefficients) and is set by label, not by the image.
7. The cloud has no normals and no per-point colour, so the `nx ny nz` fields are written as 0.
8. Coordinates are scaled by 0.05 because splat viewers struggle with scenes thousands of units wide. Scales get the same factor, so the shape is unchanged.

**Viewer settings** (`splat_viewer.html`)

| Setting | Value | Why |
|---|---|---|
| `cameraUp` | `[-1, 0, 0]` | Same upright start view as the other viewers (`+X` down). This orientation is inferred from the data, not from scan metadata. |
| Start camera | centre + `(-0.6, -1.3, 0.3) × extent` | In front of the jaw, slightly above, looking posteriorly |
| `sharedMemoryForWorkers` | `false` | `python -m http.server` does not send the cross-origin-isolation headers that shared memory needs |
| `gpuAcceleratedSort` | `false` | The library recommends this when shared memory is off. Sorting is slower than its default. |
| `splatAlphaRemovalThreshold` | 1 | Keeps even the faint (alpha about 0.25) bone splats |
| `progressiveLoad` | `false` | Load the whole file before showing it |

### Controls

- **Orbit / zoom / pan:** mouse, via `OrbitControls`.
- **Cross-section:** X, Y and Z clipping planes with a slider each and a flip toggle (⇄). Several can be active at once.
- **Colour inside faces (mesh viewer):** paints the inner side of the shell orange when a cut is active. Open meshes would give broken solid caps, so back faces are coloured instead.
- **Sagittal presets (mesh and layers viewers):** cut at a constant coordinate through one canal and look along the cut. The axis used is the one that separates the two canals (the left-right axis), **inferred from the label-1 point cloud** and not taken from image metadata. With the default `(x, z, y)` swap this is the display **Z** axis; with `?order=xyz` it is **Y**. The cut positions (about 24% and 79% along that axis) are specific to this patient, and the slider for that axis overrides them.
- **Layers viewer:** per-layer visibility, opacity, wireframe and colour.

---

## 4. Findings and limitations

- **Canal separation comes from the annotation.** Label 1 is assigned from `gt_alpha.npy` at point extraction. The canal mesh is separated before meshing by keeping only label-1 points. The full mesh ignores labels, so the canal is merged into the bone mass there. Nothing is separated after meshing.
- **Canal points are edge points inside the annotation, not a traced canal wall.** In cross-sections each canal is a filled disc, not a tube with an empty lumen, so no mesh from this data can show a hollow canal.
- **Low cloud-to-mesh distance is expected and weak evidence.** The mesh vertices are the points themselves. The cross-sections show a single merged mass with grid-like internal faces, small stray fragments, and no separate canal wall.
- **The meshes are non-manifold and not watertight.** This is why quadric decimation stalls.
- **A better route to clean canal and bone surfaces** is marching cubes on the annotated canal mask and on a bone mask, which gives closed surfaces. This is not implemented here.
- **Orientation (which axis is sagittal) is inferred from the data.** The sagittal presets use the axis that separates the two canals, found from the label-1 points and not from scan metadata. Confirm it before relying on the anatomical labels.
- **Viewer axis order is a display choice.** The viewers show native `(x, y, z)` by swapping the stored `(x, z, y)` columns, with the jaw upright and `+X` pointing down (see the start view in section 3). The up direction was inferred from the data and is set in one line per viewer if it needs flipping.

---

## 5. Noise modelling

Code in [`scripts/noise/`](scripts/noise/) and [`scripts/analysis/`](scripts/analysis/). The model describes CBCT noise in intensity ranges that should be uniform
(air, bony, soft tissue) and checks how well synthetic noise matches the real distribution.

### Method

1. **Load and normalise** a patch: `img_offset = (img + 1001) * 100 / range`, which maps intensities to roughly 0 to 100.
2. **Custom Poisson likelihood:** for each normalised intensity value, probability `mean^b * exp(-mean) / b!`, built into a distribution.
3. **Overlapping range version (`noise_modeling2.py`):** the intensity range is split into overlapping HU-equivalent bins (`hu_bin_width`, `overlap_ratio`), a Poisson distribution is built per bin, and the distributions are merged.
4. **Synthetic noise:** `combined = a * poisson_noise + b * uniform_noise`, with `a = 1.0` and `b = 0.01` in `noise_modeling2.py`. Seeds are fixed (42 for Poisson, 25 for uniform).
5. **Log rescale:** the combined noise is log-transformed and rescaled back to the original `[l_b, u_b]` range.
6. **Compare:** histograms of the original and estimated noise are compared with **KL** and **JS divergence**. Lower is a better match.

### Scripts

| Script | Role |
|---|---|
| `scripts/noise/noise_modeling.py` | Single custom Poisson likelihood plus uniform noise, log rescale, KL / JS |
| `scripts/noise/noise_modeling2.py` | Overlapping intensity-range Poisson version for non-uniform images (`hu_bin_width=200`, `overlap_ratio=0.05` in `main`) |
| `archive/NM_positional_embedding.py` | Variant of the same framework (archived, see `archive/README.md`) |
| `scripts/noise/extract_3d_uniform_patches.py` | Interactive extraction of 10 × 10 patches from uniform regions (select an ROI on a slice) |
| `scripts/noise/noise_model_analysis_iterative.py` | Runs the noise model over every patch in the `P*_stats` folders. Writes `<patch>_dist.png`, `<patch>_noise_stats.png` and `noise_model_analysis.xlsx` (sheets `All_Summary`, one per dataset, and `<dataset>_dist`) |
| `scripts/noise/js_region_average_analysis.py` | Reads `All_Summary`, drops unprocessed patches, keeps JS divergence below a threshold (default 0.2), and averages per region (air / bony / soft_tissue) into `js_region_average_analysis.xlsx` |
| `scripts/analysis/frequency_distribution_analysis.py` | Wavelet (3D) sub-band analysis of a volume: energy, entropy, sparsity and histograms per sub-band |
| `scripts/analysis/npy_hist_visual.py`, `scripts/analysis/dataset_stats_npy.py`, `scripts/analysis/npy_print.py` | Supporting histogram and dataset-statistics utilities (see each file's docstring). `fourier_analysis.py` was an empty file and is in `archive/`. |

### Running

```
python scripts/noise/noise_modeling2.py
python scripts/noise/noise_model_analysis_iterative.py --root D:\Mphil\Dataset_overview --datasets P20 P50
python scripts/noise/noise_model_analysis_iterative.py --skip-existing-plots
python scripts/noise/js_region_average_analysis.py --threshold 0.15
python scripts/analysis/frequency_distribution_analysis.py --input <volume.npy> --output_dir <folder> --wavelet db4 --level 3
```

`noise_modeling2.py` reads its patch path from the `path` variable in `main()`. Edit it before running.

### JS divergence figures

Heatmap and radar plots of JS divergence are in `docs/figures/noise/`:
[`JS_divergence_heatmap.png`](docs/figures/noise/JS_divergence_heatmap.png),
[`JS_divergence_radar.png`](docs/figures/noise/JS_divergence_radar.png),
[`JS_divergence_radar_final.png`](docs/figures/noise/JS_divergence_radar_final.png),
[`JS_divergence_radar_futuristic.png`](docs/figures/noise/JS_divergence_radar_futuristic.png)
(each also as `.pdf`).
