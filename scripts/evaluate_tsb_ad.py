"""Evaluate CISE on TSB-AD-U (350 univariate) and TSB-AD-M (180 multivariate) benchmarks.

Requires TSB-AD installed (``pip install TSB-AD`` or editable checkout) and the extracted
TSB-AD dataset directory containing ``TSB-AD-U/*.csv``, ``TSB-AD-M/*.csv``, and file lists.

Example
-------
python scripts/evaluate_tsb_ad.py \
    --data_dir /path/to/TSB-AD/Datasets \
    --track U \
    --mode offline \
    --output results_uni_offline.csv
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
import numpy as np
import pandas as pd

from cise import CISE


def parse_prefix_length(filename: str) -> int:
    parts = Path(filename).stem.split("_")
    for i, token in enumerate(parts):
        if token == "tr" and i + 1 < len(parts):
            return int(parts[i + 1])
    raise ValueError(f"Could not parse training prefix length from {filename!r}.")


def evaluate_track(data_dir: Path, file_list_csv: Path, track: str, causal: bool, output_csv: Path) -> None:
    from TSB_AD.evaluation.metrics import get_metrics
    from TSB_AD.utils.slidingWindows import find_length_rank

    with file_list_csv.open(encoding="utf-8-sig", newline="") as f:
        filenames = [row["file_name"].strip() for row in csv.DictReader(f)]

    series_dir = data_dir / f"TSB-AD-{track}"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file", "Time", "AUC-PR", "AUC-ROC", "VUS-PR", "VUS-ROC",
        "Standard-F1", "PA-F1", "Event-based-F1", "R-based-F1", "Affiliation-F",
    ]
    vus_pr_scores = []

    with output_csv.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, fname in enumerate(filenames, start=1):
            df = pd.read_csv(series_dir / fname).dropna()
            data = df.iloc[:, 0:-1].values.astype(float)
            label = df["Label"].astype(int).to_numpy()
            prefix_len = parse_prefix_length(fname)
            data_train = data[:prefix_len, :]

            t0 = time.perf_counter()
            detector = CISE().fit(data_train)
            scores = detector.score(data, causal=causal)
            elapsed = time.perf_counter() - t0

            sliding_window = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
            metrics = get_metrics(scores, label, slidingWindow=sliding_window)
            vus_pr_scores.append(float(metrics["VUS-PR"]))

            row = {"file": fname, "Time": elapsed}
            for col in fieldnames[2:]:
                row[col] = float(metrics[col])
            writer.writerow(row)
            if idx % 25 == 0 or idx == len(filenames):
                print(f"[{track} {idx:3d}/{len(filenames)}] running mean VUS-PR = {np.mean(vus_pr_scores):.6f}")

    print(f"Completed {track} ({len(filenames)} files). Mean VUS-PR = {np.mean(vus_pr_scores):.6f} -> {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CISE on TSB-AD benchmark.")
    parser.add_argument("--data_dir", type=Path, required=True, help="Directory containing TSB-AD-U, TSB-AD-M, and File_List.")
    parser.add_argument("--file_list", type=Path, default=None, help="Optional explicit path to TSB-AD-{U,M}-Eva.csv.")
    parser.add_argument("--track", choices=("U", "M"), default="U", help="Benchmark track: U (univariate) or M (multivariate).")
    parser.add_argument("--mode", choices=("offline", "online"), default="offline", help="Scoring mode: offline localization or causal online detection.")
    parser.add_argument("--output", type=Path, default=Path("cise_tsb_ad_results.csv"), help="Output CSV path.")
    args = parser.parse_args()

    file_list = args.file_list or (args.data_dir / "File_List" / f"TSB-AD-{args.track}-Eva.csv")
    evaluate_track(args.data_dir, file_list, args.track, causal=(args.mode == "online"), output_csv=args.output)


if __name__ == "__main__":
    main()
