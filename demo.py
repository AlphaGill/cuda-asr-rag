"""Recalculate reported comparisons, then demonstrate merging on synthetic scores."""
import csv
from pathlib import Path

import numpy as np
from migration import merge

ROOT = Path(__file__).resolve().parent


def results():
    with (ROOT / "kernels.csv").open() as f:
        timings = {(r["operation"].split()[0].rstrip(","), int(r["tile"])): float(r["milliseconds"])
                   for r in csv.DictReader(f)}
    with (ROOT / "retrieval.csv").open() as f:
        quality = {r["method"]: float(r["ndcg_at_10"]) for r in csv.DictReader(f)
                   if float(r["fraction"]) == 0.9}
    return timings, quality


def illustrate():
    # Two partitions contain comparable documents but report different score ranges.
    a = np.linspace(0.6, 0.8, 100)
    b = np.linspace(0.1, 0.4, 900)
    b[432] = 0.56
    for rule in ("raw", "tailz"):
        ranking = merge(np.arange(100), a, np.arange(100, 1000), b, 1000,
                        rule=rule, tail_frac=0.05)
        print(f"{rule:>5} | top five document IDs {ranking[:5]}")


if __name__ == "__main__":
    t, q = results()
    print(f"Recorded encoder FC1 speedup {t['encoder', 16] / t['encoder', 32]:.2f}x")
    print(f"Recorded 90% migration nDCG@10 {q['naive_mix']:.4f} -> {q['tailz_mix']:.4f}")
    print("Synthetic example | document 532 has a high score within its own partition")
    illustrate()
