#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, re
from pathlib import Path
import pandas as pd
import numpy as np

# ----------------------- Patterns -----------------------
# Detect iteration files like: ..._iter_num_7.csv
ITER_FILE_RE = re.compile(r"^(?P<root>.+)_iter_num_(?P<iter>\d+)\.csv$", re.IGNORECASE)

# Extract "..._<year>" where year is 4 digits at the end (allow trailing spaces)
AREA_YEAR_RE = re.compile(r"^(?P<base>.+?)_(?P<year>\d{4})\s*$")

# ----------------------- Helpers ------------------------
def find_model_roots(dirpath: Path):
    """
    Return {root_stem: [files...]} mapping for *_iter_num_#.csv files.
    Files per root are sorted by iteration number.
    """
    buckets = {}
    for p in dirpath.glob("*.csv"):
        m = ITER_FILE_RE.match(p.name)
        if not m:
            continue
        root = m.group("root")
        buckets.setdefault(root, []).append(p)

    for root, files in buckets.items():
        buckets[root] = sorted(
            files, key=lambda q: int(ITER_FILE_RE.match(q.name).group("iter"))
        )
    return buckets

def split_area_year(area_id: str):
    """
    Robustly split "region_YYYY" -> ("region", "YYYY").
    Returns (area_base, year or None).
    """
    s = str(area_id).replace("\u00A0", " ").strip()  # normalize NBSP and whitespace
    m = AREA_YEAR_RE.match(s)
    if m:
        return m.group("base"), m.group("year")
    # Fallback: find trailing year anywhere at end
    m2 = re.search(r"(\d{4})\s*$", s)
    if m2:
        year = m2.group(1)
        idx = s.rfind("_" + year)
        if idx != -1:
            base = s[:idx]
            return base, year
    return s, None

def to_numeric_scores(s: pd.Series) -> pd.Series:
    """Coerce 'score' to numeric; drop NaNs."""
    return pd.to_numeric(s, errors="coerce").dropna()

def iqr_filter(values: pd.Series) -> pd.Series:
    """Remove IQR outliers using 1.5*IQR rule."""
    if len(values) < 4:
        return values
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return values[(values >= lo) & (values <= hi)]

def agg_stats(values: pd.Series):
    """
    Compute mean/std and IQR-filtered mean/std (+ outlier count).
    Returns dict with: mean, std, mean_wo, std_wo, out_ct, n
    """
    vals = to_numeric_scores(values)
    n = len(vals)
    if n == 0:
        return dict(mean=np.nan, std=np.nan, mean_wo=np.nan, std_wo=np.nan, out_ct=0, n=0)
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if n > 1 else 0.0

    filt = iqr_filter(vals)
    out_ct = int(n - len(filt))
    mean_wo = float(filt.mean()) if len(filt) > 0 else np.nan
    std_wo = float(filt.std(ddof=1)) if len(filt) > 1 else (0.0 if len(filt) == 1 else np.nan)

    return dict(mean=mean, std=std, mean_wo=mean_wo, std_wo=std_wo, out_ct=out_ct, n=n)

def per_area_year_stats(all_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Input columns: area_id, score
    Output long-format stats per (area_base, year).
    """
    df = all_rows.copy()
    df["area_base"], df["year"] = zip(*df["area_id"].map(split_area_year))

    rows = []
    for (area_base, year), sub in df.groupby(["area_base", "year"], dropna=False):
        stats = agg_stats(sub["score"])
        rows.append({
            "area_base": area_base,
            "year": year if year is not None else "",
            "n_iters": stats["n"],
            "mean": stats["mean"],
            "std_dev": stats["std"],
            "mean_wo_outlier": stats["mean_wo"],
            "std_wo_outlier": stats["std_wo"],
            "outlier_count": stats["out_ct"],
        })
    return pd.DataFrame(rows)

def per_area_totals(all_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Totals across ALL years for each area_base using raw rows.
    """
    tmp = all_rows.copy()
    tmp["area_base"], tmp["year"] = zip(*tmp["area_id"].map(split_area_year))

    rows = []
    for area_base, sub in tmp.groupby("area_base"):
        stats = agg_stats(sub["score"])
        rows.append({
            "area_base": area_base,
            "year": "ALL",
            "n_iters_total": stats["n"],
            "mean_total": stats["mean"],
            "std_dev_total": stats["std"],
            "mean_total_wo_outlier": stats["mean_wo"],
            "std_total_wo_outlier": stats["std_wo"],
            "outlier_count_total": stats["out_ct"],
        })
    return pd.DataFrame(rows)

def parse_output_name(root: str) -> str:
    """
    root like: PRK_14_20x10_2024_gpt-5.1_GRDP_paragraph_output
    -> PRK_14_20x10_2024_gpt-5.1_output.csv
    """
    stem = root
    if stem.endswith("_paragraph_output"):
        stem = stem[: -len("_paragraph_output")]
    parts = stem.rsplit("_", 2)  # <prefix>_<model>_<target>
    if len(parts) == 3:
        prefix, model, _target = parts
        return f"{prefix}_{model}_output.csv"
    return f"{stem}_output.csv"

def to_wide_format(per_year_df: pd.DataFrame, totals_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the exact wide table:
      region_kor | Mean_2022 | SD_2022 | ... | Total_Mean | Total_SD | MeanWO_2022 | SDWO_2022 | ...
    (We’ll call the first column 'region_kor' as requested, using area_base.)
    """
    # Keep only year rows (excluding "ALL") for pivot
    per_year = per_year_df.copy()
    per_year = per_year[per_year["year"].astype(str).str.len() > 0]

    # Pivot mean/std
    wide_mean = per_year.pivot(index="area_base", columns="year", values="mean")
    wide_std  = per_year.pivot(index="area_base", columns="year", values="std_dev")
    wide_mwo  = per_year.pivot(index="area_base", columns="year", values="mean_wo_outlier")
    wide_swo  = per_year.pivot(index="area_base", columns="year", values="std_wo_outlier")

    # Rename columns to desired names
    wide_mean.columns = [f"Mean_{y}" for y in wide_mean.columns]
    wide_std.columns  = [f"SD_{y}" for y in wide_std.columns]
    wide_mwo.columns  = [f"MeanWO_{y}" for y in wide_mwo.columns]
    wide_swo.columns  = [f"SDWO_{y}" for y in wide_swo.columns]

    # Merge pivoted pieces
    wide = wide_mean.join(wide_std, how="outer").join(wide_mwo, how="outer").join(wide_swo, how="outer")

    # Totals
    totals = totals_df.set_index("area_base")[[
        "mean_total", "std_dev_total", "mean_total_wo_outlier", "std_total_wo_outlier"
    ]].rename(columns={
        "mean_total": "Total_Mean",
        "std_dev_total": "Total_SD",
        "mean_total_wo_outlier": "Total_MeanWO",
        "std_total_wo_outlier": "Total_SDWO",
    })

    final = wide.join(totals, how="left")

    # Column ordering:
    # 1) Mean_YYYY / SD_YYYY in year order
    # 2) Total_Mean / Total_SD
    # 3) MeanWO_YYYY / SDWO_YYYY in year order
    # 4) Total_MeanWO / Total_SDWO
    def year_key(col):
        # Extract trailing year if present; use large number to push "Total" to the end of each block
        m = re.search(r"_(\d{4})$", col)
        return int(m.group(1)) if m else 99999

    mean_cols = sorted([c for c in final.columns if c.startswith("Mean_") and not c.startswith("MeanWO_")], key=year_key)
    sd_cols   = sorted([c for c in final.columns if c.startswith("SD_")   and not c.startswith("SDWO_")],   key=year_key)
    meanwo_cols = sorted([c for c in final.columns if c.startswith("MeanWO_")], key=year_key)
    sdwo_cols   = sorted([c for c in final.columns if c.startswith("SDWO_")],   key=year_key)

    ordered_cols = (
        mean_cols + sd_cols + ["Total_Mean", "Total_SD"] + meanwo_cols + sdwo_cols + ["Total_MeanWO", "Total_SDWO"]
    )

    # Some columns may not exist; keep only those present
    ordered_cols = [c for c in ordered_cols if c in final.columns]

    final = final.reindex(columns=ordered_cols)
    final = final.reset_index().rename(columns={"area_base": "region_kor"})
    return final

# ----------------------- Core per-model -----------------------
def process_model(root: str, files: list[Path], out_dir: Path):
    """
    Read all iteration CSVs for one model root, compute stats, write the final wide CSV.
    """
    frames = []
    for p in files:
        df = pd.read_csv(p, dtype={"area_id": str})
        if "area_id" not in df.columns or "score" not in df.columns:
            continue
        frames.append(df[["area_id", "score"]].copy())

    if not frames:
        return None

    all_rows = pd.concat(frames, ignore_index=True)

    # Compute long-format stats and totals
    per_year = per_area_year_stats(all_rows)
    totals = per_area_totals(all_rows)

    # Build wide-format table in the requested layout
    final = to_wide_format(per_year, totals)

    # Write output
    out_path = out_dir / parse_output_name(root)
    final.to_csv(out_path, index=False)
    return out_path

# ----------------------- CLI -----------------------
def main():
    ap = argparse.ArgumentParser(description="Aggregate *_iter_num_#.csv to wide per-region table with per-year and total stats.")
    ap.add_argument("--dir", type=str, default=".", help="Directory containing CSVs")
    ap.add_argument("--out_dir", type=str, default=None, help="Where to write outputs (default: --dir)")
    args = ap.parse_args()

    base = Path(args.dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else base
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets = find_model_roots(base)
    if not buckets:
        print(f"[fatal] No iteration files found in {base}")
        return

    written = []
    for root, files in buckets.items():
        outp = process_model(root, files, out_dir)
        if outp:
            print(f"[ok] wrote {outp.name}")
            written.append(outp.name)
        else:
            print(f"[skip] {root} (no readable rows)")

    if written:
        print("\n[summary] Outputs:")
        for n in written:
            print("  -", n)

if __name__ == "__main__":
    main()
