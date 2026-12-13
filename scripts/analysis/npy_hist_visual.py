# # # hist_npy.py
# # # Usage:
# # #   python hist_npy.py --npy slice.npy --bins 256 --out hist.png
# # # Optional robust view (ignore extreme outliers in the P1..P99 range for the plot only):
# # #   python hist_npy.py --npy slice.npy --bins 512 --out hist.png --robust
# #
# # import argparse
# # import numpy as np
# # import matplotlib.pyplot as plt
# # import seaborn as sns
# #
# # def main():
# #     ap = argparse.ArgumentParser(description="Plot histogram of values in a .npy array.")
# #     ap.add_argument("--npy", required=True, help="Path to .npy file (any shape).")
# #     ap.add_argument("--bins", type=int, default=256, help="Number of histogram bins.")
# #     ap.add_argument("--out",  default="hist.png", help="Output PNG path.")
# #     ap.add_argument("--robust", action="store_true",
# #                     help="If set, plot x-range from 1st to 99th percentile (data unchanged).")
# #     args = ap.parse_args()
# #
# #     arr = np.load(args.npy)
# #     arr = np.asarray(arr, dtype=np.float32)
# #     arr = np.nan_to_num(arr, copy=False)
# #
# #     arr = arr+1001
# #
# #     vmin, vmax = float(arr.min()), float(arr.max())
# #     p1, p99 = np.percentile(arr, [1, 99])
# #
# #     unq_val = np.unique(arr)
# #
# #     print(unq_val.shape)
# #
# #     #vmax = 6000
# #
# #     print(f"Shape: {arr.shape}, dtype={arr.dtype}")
# #     print(f"Min={vmin:.6g}, Max={vmax:.6g}, Mean={arr.mean():.6g}, Std={arr.std():.6g}")
# #     print(f"P1={p1:.6g}, P99={p99:.6g}")
# #
# #     # Choose range
# #     # xr = (p1, p99) if args.robust else (vmin+1, vmax)
# #     xr = (vmin, vmax)
# #
# #
# #     #
# #     # plt.figure()
# #     # plt.hist(arr.ravel(), bins=args.bins, range=xr)
# #     # plt.title("Value Histogram")
# #     # plt.xlabel("Value")
# #     # plt.ylabel("Count")
# #     # plt.tight_layout()
# #     # plt.savefig(args.out, dpi=150)
# #     # plt.close()
# #     # print(f"Saved: {args.out}")
# #
# #     plt.figure()
# #     # plt.hist(arr.ravel(), bins=args.bins, range=xr)
# #     sns.histplot(
# #         x=arr.ravel(),
# #         bins=args.bins,
# #         binrange=xr,  # xr should be a (min, max) tuple like 'range' in plt.hist
# #         kde=True,  # just histogram, no KDE
# #         stat="count"  # y-axis shows counts, like plt.hist
# #     )
# #
# #     # Axis labels (Times New Roman, size 16)
# #     plt.xlabel("Value", fontname="Times New Roman", fontsize=16)
# #     plt.ylabel("Count", fontname="Times New Roman", fontsize=16)
# #
# #     # Title (optional: also Times New Roman)
# #     plt.title("Value Histogram", fontname="Times New Roman", fontsize=16)
# #
# #     # Tick labels (axis values): Times New Roman, size 14
# #     ax = plt.gca()
# #
# #     # Mean and Std annotation (top-right corner)
# #     mean_val = arr.mean()
# #     std_val = arr.std()
# #
# #     textstr = (
# #                   r"$\mu = %.3f$" "\n"
# #                   r"$\sigma = %.3f$"
# #               ) % (mean_val, std_val)
# #
# #     ax.text(
# #         0.98, 0.98, textstr,
# #         transform=ax.transAxes,
# #         fontsize=14,
# #         fontname="Times New Roman",
# #         verticalalignment="top",
# #         horizontalalignment="right",
# #         bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
# #     )
# #
# #     for tick in ax.get_xticklabels():
# #         tick.set_fontname("Times New Roman")
# #         tick.set_fontsize(14)
# #
# #     for tick in ax.get_yticklabels():
# #         tick.set_fontname("Times New Roman")
# #         tick.set_fontsize(14)
# #
# #     plt.tight_layout()
# #     plt.savefig(args.out, dpi=150)
# #     plt.close()
# #     print(f"Saved: {args.out}")
# #
# #
# # if __name__ == "__main__":
# #     main()
#
# import numpy as np
# import matplotlib.pyplot as plt
#
# # ---------------------------------------------------------
# # JS divergence values
# # Rows    = Cases / Samples
# # Columns = Air, Soft Tissue, Bone
# # Replace these example values with your actual values
# # ---------------------------------------------------------
#
# js_values = np.array([
#     [0.09833, 0.097118, 0.094456],   # Case 1
#     [0.11826, 0.105654, 0.12917],   # Case 2
#     [0.17537, 0.106387, 0.080936],   # Case 3
#     [0.16843, 0.128385, 0.097134]    # Case 4
# ])
#
# regions = ["Air", "Soft Tissue", "Bone"]
# cases = ["Sample 1", "Sample 2", "Sample 3", "Sample 4"]
#
#
# # ---------------------------------------------------------
# # Create heatmap
# # ---------------------------------------------------------
#
# fig, ax = plt.subplots(figsize=(6, 4))
#
# im = ax.imshow(
#     js_values,
#     cmap="GnBu",
#     aspect="auto"
# )
#
#
# # ---------------------------------------------------------
# # Axis labels
# # ---------------------------------------------------------
#
# ax.set_xticks(np.arange(len(regions)))
# ax.set_xticklabels(regions)
#
# ax.set_yticks(np.arange(len(cases)))
# ax.set_yticklabels(cases)
#
# ax.set_xlabel("CBCT Region")
# ax.set_ylabel("Sample")
#
# ax.set_title("Regional Jensen–Shannon Divergence")
#
#
# # ---------------------------------------------------------
# # Display JS value inside each cell
# # ---------------------------------------------------------
#
# threshold = (js_values.min() + js_values.max()) / 2
#
# for i in range(js_values.shape[0]):
#     for j in range(js_values.shape[1]):
#
#         # Change text automatically for readability
#         text_color = "white" if js_values[i, j] > threshold else "black"
#
#         ax.text(
#             j,
#             i,
#             f"{js_values[i, j]:.4f}",
#             ha="center",
#             va="center",
#             color=text_color,
#             fontsize=10
#         )
#
#
# # ---------------------------------------------------------
# # Color bar
# # ---------------------------------------------------------
#
# cbar = fig.colorbar(im, ax=ax)
#
# cbar.set_label(
#     "Jensen–Shannon Divergence",
#     rotation=270,
#     labelpad=18
# )
#
#
# # ---------------------------------------------------------
# # Publication formatting
# # ---------------------------------------------------------
#
# ax.tick_params(
#     top=False,
#     bottom=True,
#     labeltop=False,
#     labelbottom=True
# )
#
# # Thin white separation between cells
# ax.set_xticks(
#     np.arange(-0.5, len(regions), 1),
#     minor=True
# )
#
# ax.set_yticks(
#     np.arange(-0.5, len(cases), 1),
#     minor=True
# )
#
# ax.grid(
#     which="minor",
#     color="white",
#     linewidth=1.5
# )
#
# ax.tick_params(
#     which="minor",
#     bottom=False,
#     left=False
# )
#
# plt.tight_layout()
#
#
# # ---------------------------------------------------------
# # Save publication-quality versions
# # ---------------------------------------------------------
#
# plt.savefig(
#     "JS_divergence_heatmap.pdf",
#     bbox_inches="tight"
# )
#
# plt.savefig(
#     "JS_divergence_heatmap.png",
#     dpi=600,
#     bbox_inches="tight"
# )
#
# plt.show()

import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# FONT SETTINGS
# =========================================================

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 11


# =========================================================
# JS DIVERGENCE DATA
# Columns = Air, Soft Tissue, Bone
# Rows = different CBCT slices
# =========================================================

# js_values = np.array([
#     [0.021, 0.047, 0.082],
#     [0.028, 0.052, 0.075],
#     [0.019, 0.061, 0.091],
#     [0.025, 0.049, 0.086]
# ])
js_values = np.array([
    [0.09833, 0.097118, 0.094456],   # Case 1
    [0.11826, 0.105654, 0.12917],   # Case 2
    [0.17537, 0.106387, 0.080936],   # Case 3
    [0.16843, 0.128385, 0.097134]    # Case 4
])

regions = ["Air", "Soft Tissue", "Bone"]

slices = [
    "Volume 1 – Slice 1",
    "Volume 1 – Slice 2",
    "Volume 2 – Slice 1",
    "Volume 2 – Slice 2"
]


# =========================================================
# CREATE HEATMAP
# =========================================================

fig, ax = plt.subplots(figsize=(6, 4))

im = ax.imshow(
    js_values,
    cmap="GnBu",
    aspect="auto"
)


# =========================================================
# AXES
# =========================================================

ax.set_xticks(np.arange(len(regions)))
ax.set_xticklabels(
    regions,
    fontsize=11,
    fontfamily="Times New Roman"
)

ax.set_yticks(np.arange(len(slices)))
ax.set_yticklabels(
    slices,
    fontsize=10,
    fontfamily="Times New Roman"
)

ax.set_xlabel(
    "CBCT Region",
    fontsize=11,
    fontfamily="Times New Roman"
)

ax.set_ylabel(
    "CBCT Volume and Slice",
    fontsize=11,
    fontfamily="Times New Roman"
)


# =========================================================
# VALUES INSIDE CELLS
# =========================================================

threshold = (js_values.min() + js_values.max()) / 2

for i in range(js_values.shape[0]):
    for j in range(js_values.shape[1]):

        text_color = (
            "white"
            if js_values[i, j] > threshold
            else "black"
        )

        ax.text(
            j,
            i,
            f"{js_values[i, j]:.4f}",
            ha="center",
            va="center",
            color=text_color,
            fontsize=10,
            fontfamily="Times New Roman"
        )


# =========================================================
# COLOR BAR
# =========================================================

cbar = fig.colorbar(
    im,
    ax=ax,
    fraction=0.046,
    pad=0.04
)

cbar.set_label(
    "Jensen–Shannon Divergence",
    rotation=270,
    labelpad=18,
    fontsize=10,
    fontfamily="Times New Roman"
)

# Set colorbar tick font
for label in cbar.ax.get_yticklabels():
    label.set_fontfamily("Times New Roman")
    label.set_fontsize(9)


# =========================================================
# CELL SEPARATION
# =========================================================

ax.set_xticks(
    np.arange(-0.5, len(regions), 1),
    minor=True
)

ax.set_yticks(
    np.arange(-0.5, len(slices), 1),
    minor=True
)

ax.grid(
    which="minor",
    color="white",
    linewidth=1.5
)

ax.tick_params(
    which="minor",
    bottom=False,
    left=False
)


# =========================================================
# SAVE
# =========================================================

plt.tight_layout()

plt.savefig(
    "JS_divergence_heatmap.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "JS_divergence_heatmap.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()