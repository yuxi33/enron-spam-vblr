"""对固定测试集做逐封比较及配对 Bootstrap，差值方向为 VBLR 减对照。"""

import csv
from pathlib import Path

import numpy as np


def compare(folder: Path):
    with np.load(folder / "test_predictions.npz") as data:
        y, p = data["label"], data["VBLR"]
        names = ["LR", "MNB", "Fixed", "Mean", "VBLR_dup"]
        others = np.column_stack([data[k] for k in names])
    diff = (p - y)[:, None] ** 2 - (others - y[:, None]) ** 2
    disagreement = ((p[:, None] >= 0.5) != (others >= 0.5)).sum(axis=0)
    rng = np.random.default_rng(42)
    bootstrap = np.empty((5000, len(names)))
    for i in range(len(bootstrap)):
        sample = rng.integers(len(y), size=len(y))
        bootstrap[i] = diff[sample].mean(axis=0)
    lower, upper = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    with (folder / "paired.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["reference", "different_labels", "delta_brier", "low95", "high95"])
        writer.writerows(zip(names, disagreement, diff.mean(axis=0), lower, upper))


if __name__ == "__main__":
    compare(Path(__file__).resolve().parent / "results")
