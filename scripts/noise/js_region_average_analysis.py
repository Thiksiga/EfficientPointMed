"""
Average JS divergence per uniform region
----------------------------------------
Reads the All_Summary sheet of noise_model_analysis.xlsx, then:
    1. drops patches that were not processed (status != "ok" / no JS value)
    2. keeps only patches with JS divergence below a threshold (default 0.2)
    3. averages JS divergence per region (air / bony / soft_tissue)

Outputs a table to the console and writes js_region_average_analysis.xlsx
(sheets: Region_Average, Filtered_Data) next to the input workbook.

Usage:
    python stats\js_region_average_analysis.py
    python stats\js_region_average_analysis.py --threshold 0.15
    python stats\js_region_average_analysis.py --input D:\path\file.xlsx --output D:\path\out.xlsx
"""

import argparse
import os

import pandas as pd

DEFAULT_INPUT = r"D:\Mphil\Dataset_overview\noise_model_analysis.xlsx"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--output", default=None, help="Default: js_region_average_analysis.xlsx beside the input")
    ap.add_argument("--threshold", type=float, default=0.2, help="Keep JS divergence strictly below this")
    args = ap.parse_args()

    out_path = args.output or os.path.join(os.path.dirname(args.input), "js_region_average_analysis.xlsx")

    df = pd.read_excel(args.input, sheet_name="All_Summary")
    total = len(df)

    # 1. omit skipped / failed patches
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.strip().str.lower() == "ok"]
    df = df[pd.to_numeric(df["JS_divergence"], errors="coerce").notna()]
    processed = len(df)

    # 2. JS divergence below threshold
    filtered = df[df["JS_divergence"] < args.threshold].copy()

    # 3. average per region
    summary = (
        filtered.groupby("region")["JS_divergence"]
        .agg(patch_count="count", mean_JS="mean", std_JS="std", min_JS="min", max_JS="max")
        .reset_index()
    )
    # also show how many processed patches each region had before filtering
    before = df.groupby("region")["JS_divergence"].count().rename("processed_patches")
    summary = summary.merge(before, on="region", how="right").fillna({"patch_count": 0})
    summary["patch_count"] = summary["patch_count"].astype(int)
    summary = summary[["region", "processed_patches", "patch_count", "mean_JS", "std_JS", "min_JS", "max_JS"]]

    print(f"Total rows: {total} | processed (not skipped): {processed} | JS < {args.threshold}: {len(filtered)}\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Region_Average", index=False)
        filtered.sort_values(["region", "dataset", "slice"]).to_excel(xw, sheet_name="Filtered_Data", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = max(12, min(28, len(str(col[0].value)) + 3))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
