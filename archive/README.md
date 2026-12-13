# archive/

Files moved out of the active code during the repository restructure. Nothing here was edited or deleted
except where noted, so you can move any of them back.

| File | Why it is here |
|---|---|
| `2d_img_denoising.py` | Per-slice script that overlaps with `efficientpointmed/preprocessing/slice_denoise_flow.py`. Only its import was updated, to `efficientpointmed.preprocessing.denoise_utilities`. Its `../output` and `../dataset` paths still work when it is run from this folder. |
| `NM_positional_embedding.py` | Variant of `scripts/noise/noise_modeling.py` (same docstring and framework). |
| `dataset_test.py` | Empty file (0 bytes). |
| `fourier_analysis.py` | Empty file (0 bytes). The README previously listed it as a Fourier utility; there is no code in it. |

Not moved: `dataset/__init__.py` (empty). `dataset/` is the git-ignored data folder, so that file is not part of the repository.
