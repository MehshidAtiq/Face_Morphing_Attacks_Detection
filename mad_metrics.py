"""
MAD metrics from mad_detect.py score CSVs.

Attack score convention: higher score = classified as MORPH (attack).
  APCER(tau) = fraction of morphs with score <= tau   (attacks missed)
  BPCER(tau) = fraction of bona fide with score > tau (bona fide rejected)

Reported per morph type and score column:
  EER, AUC,
  APCER @ BPCER = {1, 10, 20}%   (tau fixed on bona fide scores)
  BPCER @ APCER = {1, 10, 20}%   (tau fixed on that morph type's scores)

Usage:
  python mad_metrics.py                          # all scores_t*.csv + ae_scores.csv
  python mad_metrics.py --scores_dir MAD22/mad_scores
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np

BONA = "BonaFide"
OPERATING_POINTS = (1.0, 10.0, 20.0)


def read_scores(path):
    """csv -> {column: {folder: np.array}}"""
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        cols = [c for c in r.fieldnames if c not in ("relpath", "folder")]
        data = {c: defaultdict(list) for c in cols}
        for row in r:
            for c in cols:
                data[c][row["folder"]].append(float(row[c]))
    return {c: {k: np.asarray(v) for k, v in d.items()} for c, d in data.items()}


def auc_mannwhitney(bona, mor):
    """P(morph score > bona score) via rank statistic (ties get 0.5)."""
    all_s = np.concatenate([bona, mor])
    ranks = np.argsort(np.argsort(all_s, kind="mergesort"), kind="mergesort").astype(float)
    # average ranks for ties
    order = np.argsort(all_s, kind="mergesort")
    sorted_s = all_s[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    r_mor = ranks[len(bona):].sum()
    n_b, n_m = len(bona), len(mor)
    u = r_mor - n_m * (n_m - 1) / 2.0
    return u / (n_b * n_m)


def eer(bona, mor):
    taus = np.unique(np.concatenate([bona, mor]))
    best, best_gap = 1.0, 1e9
    for tau in taus:
        apcer = np.mean(mor <= tau)
        bpcer = np.mean(bona > tau)
        gap = abs(apcer - bpcer)
        if gap < best_gap:
            best_gap, best = gap, (apcer + bpcer) / 2.0
    return best


def metrics_for(bona, mor):
    out = {"EER": eer(bona, mor) * 100, "AUC": auc_mannwhitney(bona, mor) * 100}
    for x in OPERATING_POINTS:
        tau = np.quantile(bona, 1.0 - x / 100.0)
        out[f"APCER@BPCER={x:g}%"] = np.mean(mor <= tau) * 100
    for x in OPERATING_POINTS:
        tau = np.quantile(mor, x / 100.0)
        out[f"BPCER@APCER={x:g}%"] = np.mean(bona > tau) * 100
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores_dir", default=os.path.join("MAD22", "mad_scores"))
    ap.add_argument("--out_csv", default=None,
                    help="optional path to write the full summary as CSV")
    ap.add_argument("--invert", action="store_true",
                    help="attack score := -reconstruction_error (morphs reconstruct "
                         "BETTER than bona fide, so lower error indicates a morph)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.scores_dir, "*.csv")))
    files = [f for f in files if "summary" not in os.path.basename(f)]
    if not files:
        raise SystemExit(f"no score CSVs in {args.scores_dir}")

    summary_rows = []
    for path in files:
        tag = os.path.splitext(os.path.basename(path))[0]
        data = read_scores(path)
        for col, per_folder in data.items():
            if BONA not in per_folder:
                continue
            if args.invert:
                per_folder = {k: -v for k, v in per_folder.items()}
            bona = per_folder[BONA]
            morph_types = [k for k in sorted(per_folder) if k != BONA]

            print(f"\n=== {tag} | score: {col} | bona n={len(bona)} ===")
            header = ["morph type", "n", "EER", "AUC"] \
                + [f"A@B={x:g}%" for x in OPERATING_POINTS] \
                + [f"B@A={x:g}%" for x in OPERATING_POINTS]
            print("  " + " | ".join(f"{h:>12s}" for h in header))

            acc = defaultdict(list)
            for mt in morph_types:
                m = metrics_for(bona, per_folder[mt])
                row = [mt, str(len(per_folder[mt]))] + [f"{v:.2f}" for v in m.values()]
                print("  " + " | ".join(f"{c:>12s}" for c in row))
                for k, v in m.items():
                    acc[k].append(v)
                summary_rows.append({"file": tag, "score": col, "morph": mt,
                                     "n": len(per_folder[mt]), **m})

            avg = {k: float(np.mean(v)) for k, v in acc.items()}
            row = ["AVERAGE", "-"] + [f"{v:.2f}" for v in avg.values()]
            print("  " + " | ".join(f"{c:>12s}" for c in row))
            summary_rows.append({"file": tag, "score": col, "morph": "AVERAGE",
                                 "n": "-", **avg})

    out_csv = args.out_csv or os.path.join(args.scores_dir, "summary.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nsummary written to {out_csv}")


if __name__ == "__main__":
    main()
