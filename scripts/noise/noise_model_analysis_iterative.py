"""
Iterative Noise Model Analysis
------------------------------
Runs the noise_modeling.py process (custom Poisson likelihood + uniform noise ->
log rescale -> PDF comparison / JS divergence) over every patch found in the
`P*_stats` folders under the Dataset_overview directory.

For each patch  <region>_<slice>_3d.npy :
    - <patch>_dist.png         PDF comparison (original vs estimated), saved next to the patch
    - <patch>_noise_stats.png  4-panel noise statistics, saved next to the patch

A single Excel workbook (noise_model_analysis.xlsx, in the dataset root) records:
    - All_Summary   : one row per patch (dataset, region, slice, mean, bounds, KL, JS, ...)
    - <P50>         : summary rows for that dataset (one sheet per dataset)
    - <P50>_dist    : binned distributions (original P / estimated Q) per patch

Usage:
    python scripts/noise/noise_model_analysis_iterative.py
    python scripts/noise/noise_model_analysis_iterative.py --root D:\\Mphil\\Dataset_overview --datasets P20 P50
    python scripts/noise/noise_model_analysis_iterative.py --skip-existing-plots
"""

import argparse
import os
import re
import sys
import traceback

import matplotlib

matplotlib.use("Agg")  # save to file only, never open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import gammaln

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_modeling as nm  # noqa: E402  (reuses the existing pipeline functions)

DEFAULT_ROOT = r"D:\Mphil\Dataset_overview"
PATCH_RE = re.compile(r"^(?P<region>air|bony|st|soft_tissue)_(?P<slice>\d+)_3d\.npy$")
REGION_ALIASES = {"st": "soft_tissue"}

# Parameters (same as noise_modeling.main)
A_POISSON = 1.0
B_UNIFORM = 0.001
UNIFORM_SEED = 25
POISSON_SEED = 42
BINS = 100


# ------------------------------------------------------------
# Vectorised equivalent of nm.build_custom_poisson_distribution
# (same formula, but over unique values only and in log-space, so it is fast
#  and does not overflow for large intensities)
# ------------------------------------------------------------
def build_distribution(img_offset):
    mean = float(np.mean(img_offset))
    l_b = float(np.min(img_offset))
    u_b = float(np.max(img_offset))
    keys = np.unique(img_offset)
    log_p = keys * np.log(mean) - mean - gammaln(keys + 1.0)
    values = np.exp(log_p)
    return dict(zip(keys.tolist(), values.tolist())), mean, l_b, u_b


class SkipPatch(Exception):
    """Patch cannot be modelled (e.g. constant / saturated); recorded in Excel with a note."""


def analyse_patch(path):
    """Run the full noise-model process on one patch. Returns (record, plot data)."""
    img = np.load(path)
    if not np.all(np.isfinite(img)):
        raise SkipPatch("patch contains NaN/inf")
    if np.ptp(img) == 0:
        # Constant patch (e.g. all voxels clipped to one HU value): the log-rescale
        # divides by (max-min)=0, so no distribution can be estimated.
        raise SkipPatch(f"constant patch (all voxels = {img.flat[0]:.2f}); zero variance")
    img_offset = nm.normalize_image(img)

    distribution, mean, l_b, u_b = build_distribution(img_offset)
    keys = list(distribution.keys())
    values = list(distribution.values())

    np.random.seed(POISSON_SEED)
    poisson_noise = nm.generate_custom_poisson_noise(distribution, shape=img.shape)
    uniform_noise = nm.generate_random_noise(img.shape, l_b, u_b, seed=UNIFORM_SEED)
    combined_noise = A_POISSON * poisson_noise + B_UNIFORM * uniform_noise

    _, _, rescaled = nm.transform_and_rescale(combined_noise, mean, u_b, l_b, img_offset)

    img_flat = img_offset.ravel()
    resc_flat = rescaled.ravel()
    if not np.all(np.isfinite(resc_flat)):
        raise SkipPatch("estimated noise contains NaN/inf")
    lo = min(img_flat.min(), resc_flat.min())
    hi = max(img_flat.max(), resc_flat.max())
    P, edges = nm.compute_pdf(img_flat, bins=BINS, data_range=(lo, hi))
    Q, _ = nm.compute_pdf(resc_flat, bins=BINS, data_range=(lo, hi))

    record = {
        "patch_shape": "x".join(map(str, img.shape)),
        "raw_mean": float(img.mean()),
        "raw_std": float(img.std()),
        "norm_mean": mean,
        "norm_std": float(img_flat.std()),
        "l_b": l_b,
        "u_b": u_b,
        "est_mean": float(resc_flat.mean()),
        "est_std": float(resc_flat.std()),
        "poisson_noise_mean": float(poisson_noise.mean()),
        "uniform_noise_mean": float(uniform_noise.mean()),
        "combined_noise_mean": float(combined_noise.mean()),
        "KL_P_Q": float(nm.kl_divergence(P, Q)),
        "KL_Q_P": float(nm.kl_divergence(Q, P)),
        "JS_divergence": float(nm.js_divergence(P, Q)),
    }
    centers = (edges[:-1] + edges[1:]) / 2
    plot_data = dict(keys=keys, values=values, poisson=poisson_noise, uniform=uniform_noise,
                     rescaled=rescaled, P=P, Q=Q, centers=centers, l_b=l_b, u_b=u_b)
    return record, plot_data


# ------------------------------------------------------------
# Plot saving (non-blocking versions of the nm.plot_* functions)
# ------------------------------------------------------------
def save_pdf_plot(pd_, title, out_path):
    plt.figure(figsize=(8, 5))
    plt.plot(pd_["centers"], pd_["P"], label="Original PDF", color="#1F4E79", linewidth=1)
    plt.plot(pd_["centers"], pd_["Q"], label="Estimated PDF", color="#287271", linewidth=1)
    plt.xlabel("Intensity")
    plt.ylabel("Probability")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_noise_stats_plot(pd_, title, out_path):
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    ax[0].bar(pd_["keys"], pd_["values"], width=1, color="#1F4E79", edgecolor="none")
    ax[0].set_title("Custom Poisson Likelihood")
    ax[0].set_xlabel("Pixel Intensity (k)")
    ax[0].set_ylabel("P(k|μ)")
    ax[1].hist(pd_["poisson"].ravel(), bins=100, color="#5B9BD5", edgecolor="none")
    ax[1].set_title("Custom Poisson Noise")
    ax[2].hist(pd_["uniform"].ravel(), bins=100, color="#2A9D8F", edgecolor="none")
    ax[2].set_title("Uniform Random Noise")
    ax[3].hist(pd_["rescaled"].ravel(), bins=100, color="#287271", edgecolor="none")
    ax[3].set_title("Combined Noise model")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------
# Discovery
# ------------------------------------------------------------
def find_patches(root, only_datasets=None):
    items = []
    for d in sorted(os.listdir(root)):
        full = os.path.join(root, d)
        if not (os.path.isdir(full) and d.endswith("_stats")):
            continue
        dataset = d[: -len("_stats")]
        if only_datasets and dataset.upper() not in {x.upper() for x in only_datasets}:
            continue
        for f in sorted(os.listdir(full)):
            m = PATCH_RE.match(f)
            if not m:
                continue
            region = REGION_ALIASES.get(m["region"], m["region"])
            items.append((dataset, region, int(m["slice"]), os.path.join(full, f)))
    return items


def natural_key(dataset):
    m = re.match(r"[A-Za-z]*(\d+)", dataset)
    return int(m.group(1)) if m else 0


def write_excel(rows, dist_rows, out_xlsx):
    df = pd.DataFrame(rows)
    dist = pd.DataFrame(dist_rows, columns=["dataset", "region", "slice", "bin_center", "P_original", "Q_estimated"])
    datasets = sorted(df["dataset"].unique(), key=natural_key)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        df.sort_values(["dataset", "region", "slice"], key=lambda s: s.map(natural_key) if s.name == "dataset" else s) \
            .to_excel(xw, sheet_name="All_Summary", index=False)
        for ds in datasets:
            df[df.dataset == ds].sort_values(["region", "slice"]).to_excel(xw, sheet_name=ds[:31], index=False)
            dist[dist.dataset == ds].to_excel(xw, sheet_name=f"{ds}_dist"[:31], index=False)
        for ws in xw.book.worksheets:  # readable column widths
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = max(10, min(28, len(str(col[0].value)) + 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT, help="Dataset_overview directory")
    ap.add_argument("--datasets", nargs="*", help="Only these datasets, e.g. P20 P50")
    ap.add_argument("--output-xlsx", default=None, help="Default: <root>/noise_model_analysis.xlsx")
    ap.add_argument("--skip-existing-plots", action="store_true", help="Don't regenerate plots that already exist")
    args = ap.parse_args()

    out_xlsx = args.output_xlsx or os.path.join(args.root, "noise_model_analysis.xlsx")
    patches = find_patches(args.root, args.datasets)
    if not patches:
        print(f"No patches found under {args.root}")
        return
    print(f"Found {len(patches)} patches")

    rows, dist_rows, failed = [], [], []
    for i, (dataset, region, slc, path) in enumerate(patches, 1):
        label = f"{dataset} | {region} | slice {slc}"
        print(f"[{i}/{len(patches)}] {label}")
        base = {"dataset": dataset, "region": region, "slice": slc, "file": os.path.basename(path)}
        try:
            rec, pdat = analyse_patch(path)
            stem = os.path.splitext(path)[0]
            title = f"{label}  (JS={rec['JS_divergence']:.4f})"
            if not (args.skip_existing_plots and os.path.exists(stem + "_dist.png")):
                save_pdf_plot(pdat, title, stem + "_dist.png")
                save_noise_stats_plot(pdat, label, stem + "_noise_stats.png")
        except SkipPatch as e:
            print(f"    SKIPPED: {e}")
            rows.append({**base, "status": f"skipped: {e}"})
            continue
        except Exception as e:  # keep going on unexpected errors
            traceback.print_exc()
            failed.append((path, str(e)))
            rows.append({**base, "status": f"error: {e}"})
            continue

        rows.append({**base, "status": "ok", **rec})
        for c, p, q in zip(pdat["centers"], pdat["P"], pdat["Q"]):
            dist_rows.append({"dataset": dataset, "region": region, "slice": slc,
                              "bin_center": float(c), "P_original": float(p), "Q_estimated": float(q)})

    if rows:
        write_excel(rows, dist_rows, out_xlsx)
        print(f"\nSaved Excel: {out_xlsx}")
    n_ok = sum(r["status"] == "ok" for r in rows)
    print(f"Done: {n_ok} ok, {len(rows) - n_ok - len(failed)} skipped, {len(failed)} failed")
    for p, e in failed:
        print(f"  FAILED {p}: {e}")


if __name__ == "__main__":
    main()
