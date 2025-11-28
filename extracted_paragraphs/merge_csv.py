import re
import pandas as pd
from pathlib import Path

# === CONFIG ===
DIR = Path("./")     # directory containing your CSVs
SAVE_IN_PLACE = True                 # overwrite original files
MERGED_OUTPUT = Path("merged_output.csv")   # merged file


def extract_timeline(filename: str):
    """
    Extracts the final 4-digit timeline before '.csv'
    Example:
      PRK_14_20x10_2024_gpt-5.1_GRDP_2022_paragraph_output.csv
      → 2022
    """
    m = re.search(r"_(\d{4})_paragraph_output\.csv$", filename)
    if not m:
        raise ValueError(f"Cannot extract timeline from filename: {filename}")
    return m.group(1)


def append_timeline(area_id: str, timeline: str):
    """
    Adds timeline suffix to area_id if missing.
    """
    area_id = str(area_id)
    if area_id.endswith("_" + timeline):
        return area_id
    return f"{area_id}_{timeline}"


def process_csv(path: Path):
    print(f"[process] {path.name}")

    timeline = extract_timeline(path.name)
    df = pd.read_csv(path, dtype={'area_id': str})

    if "area_id" not in df.columns:
        print(f"  [skip] missing area_id column")
        return None

    df["area_id"] = df["area_id"].apply(lambda x: append_timeline(x, timeline))

    # Save processed file
    if SAVE_IN_PLACE:
        df.to_csv(path, index=False)
        print(f"  [saved] {path}")
    else:
        out_path = path.with_name(path.stem + "_fixed.csv")
        df.to_csv(out_path, index=False)
        print(f"  [saved] {out_path}")
        path = out_path

    return df


def main():
    csv_files = sorted(DIR.glob("*.csv"))

    if not csv_files:
        print(f"[fatal] No CSV files found in {DIR}")
        return

    merged_df_list = []

    for csv_path in csv_files:
        try:
            df = process_csv(csv_path)
            if df is not None:
                merged_df_list.append(df)
        except Exception as e:
            print(f"[error] Failed on {csv_path.name}: {e}")

    # Combine all cleaned CSVs into one big file
    if merged_df_list:
        merged_df = pd.concat(merged_df_list, ignore_index=True)
        merged_df.to_csv(MERGED_OUTPUT, index=False)
        print(f"\n[success] Merged CSV saved → {MERGED_OUTPUT}")
    else:
        print("[warn] No CSVs were processed.")


if __name__ == "__main__":
    main()
