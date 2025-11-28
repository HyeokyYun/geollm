#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import shlex
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ====== CONFIG ======
SCRIPT = "predict_prk.py"   # your main prediction script
ROOT   = Path("extracted_paragraphs/PRK")  # folder containing the 12 CSVs
# If your predict script still requires some extra args, add them here:
EXTRA_ARGS = []  # e.g., ["--timeline", "2024"] or ["--label_csv", "labels.csv"]

# Concurrency (None -> use os.cpu_count())
MAX_WORKERS = None

# GPU assignment (optional):
# If you want to pin jobs to GPUs, set this to a list like ["0","1"].
# If empty, runner doesn’t set CUDA_VISIBLE_DEVICES (your script can manage it).
GPU_SLOTS = []  # e.g., ["0","1"]


# Matches:
#   PRK_14_20x10_2024_gpt-5.1_GRDP_paragraph_output.csv
#   PRK_16_20x10_2025_Llama-3.3-70B-Instruct_GRDP_paragraph_output.csv
#   PRK_16_20x10_2024_o4-mini_GRDP_paragraph_output.csv
NAME_RE = re.compile(
    r'^(?P<ccode>.+?)_'             # PRK_14_20x10_2025
    r'(?P<model>[^_]+)_'            # gpt-5.1 / Llama-3.3-70B-Instruct / o4-mini
    r'(?P<target>[^_]+)'            # GRDP
    r'_paragraph_output\.csv$',
    re.IGNORECASE
)


def find_csvs(root: Path):
    return sorted([p for p in root.glob("*.csv") if NAME_RE.match(p.name)])


def parse_parts(path: Path):
    m = NAME_RE.match(path.name)
    if not m:
        raise ValueError(f"Unrecognized filename format: {path.name}")
    parts = m.groupdict()
    # Normalize fields
    ccode = parts["ccode"]
    model = parts["model"]
    target = parts["target"]
    return ccode, model, target


def build_cmd(script: str, csv_path: Path, ccode: str, model: str, target: str):
    # Only pass the args your predict script expects
    cmd = [
        "python3", script,
        "--ccode", ccode,
        "--target_var", target,
        "--model", model,
        "--csv", str(csv_path),
    ]
    if EXTRA_ARGS:
        cmd.extend(EXTRA_ARGS)
    return cmd


def run_one(idx: int, cmd: list, gpu_slots: list):
    # Prepare env (optional GPU pinning)
    env = os.environ.copy()
    if gpu_slots:
        env["CUDA_VISIBLE_DEVICES"] = gpu_slots[idx % len(gpu_slots)]
    # Run
    proc = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc.returncode, cmd, proc.stdout, proc.stderr


def main():
    root = ROOT
    assert root.exists(), f"Folder not found: {root}"

    csvs = find_csvs(root)
    if not csvs:
        raise SystemExit(f"No matching CSVs found in {root}")

    jobs = []
    for i, csv_path in enumerate(csvs):
        ccode, model, target = parse_parts(csv_path)
        cmd = build_cmd(SCRIPT, csv_path, ccode, model, target)
        jobs.append((i, cmd))

    print("\n=== Discovered CSVs ===")
    for _, cmd in jobs:
        print("  -", " ".join(shlex.quote(x) for x in cmd))

    max_workers = MAX_WORKERS or os.cpu_count() or 4
    print(f"\n=== Launching {len(jobs)} jobs with max_workers={max_workers} ===\n")

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(run_one, i, cmd, GPU_SLOTS): (i, cmd) for i, cmd in jobs}
        for fut in as_completed(futs):
            i, cmd = futs[fut]
            try:
                code, rc_cmd, out, err = fut.result()
            except Exception as e:
                results.append((i, cmd, 1, "", f"[runner] {e}"))
                continue
            results.append((i, rc_cmd, code, out, err))

    # Sort by original index
    results.sort(key=lambda x: x[0])

    print("\n=== Job summaries ===")
    for i, cmd, code, out, err in results:
        name = " ".join(shlex.quote(x) for x in cmd)
        print(f"\n[{i}] EXIT {code} :: {name}")
        if out.strip():
            print("  --- STDOUT ---")
            print(out)
        if err.strip():
            print("  --- STDERR ---")
            print(err)

    # Non-zero exit detection
    failed = [r for r in results if r[2] != 0]
    if failed:
        print(f"\n🔥 {len(failed)} job(s) failed.")
        raise SystemExit(1)
    else:
        print("\n✅ All jobs finished successfully.")


if __name__ == "__main__":
    main()
