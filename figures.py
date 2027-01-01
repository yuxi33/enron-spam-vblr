"""根据保存的预测概率及下界记录作图，无须重新训练。"""

import csv
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap


def plot_results(folder: Path):
    font = next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
                 if f in font_manager.get_font_names()), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlepad": 12})
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), layout="constrained")
    colors = ["#bd6326", "#4865a7", "#00786c"]
    with (folder / "trace_VBLR.csv").open(encoding="utf-8-sig") as file:
        bounds = np.array([float(row["bound"]) for row in csv.DictReader(file)])
    ax = axes[0]
    ax.plot(np.arange(1, len(bounds) + 1), bounds, lw=2.4, color=colors[2])
    ax.scatter(len(bounds), bounds[-1], color=colors[2], s=32)
    ax.set(title="变分贝叶斯训练过程", xlabel="迭代轮次", ylabel="变分目标下界")
    ax.grid(axis="y", alpha=0.22)
    ax.text(0.95, 0.1, f"第 {len(bounds)} 轮收敛", transform=ax.transAxes, ha="right")
    data = np.load(folder / "test_predictions.npz")
    y = data["label"]
    ax = axes[1]
    for name, color in zip(("MNB", "LR", "VBLR"), colors):
        fpr, tpr, _ = roc_curve(y, data[name])
        auc = roc_auc_score(y, data[name])
        ax.plot(fpr, tpr, label=f"{name}   AUC = {auc:.4f}", color=color, lw=1.8)
    ax.set(title="测试集 ROC 曲线（局部放大）", xlabel="假阳性率", ylabel="真正率",
           xlim=(0, 0.15), ylim=(0.8, 1.005))
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="lower right")
    ax = axes[2]
    matrix = confusion_matrix(y, data["VBLR"] >= 0.5)
    cmap = LinearSegmentedColormap.from_list("teal", ["#eff6f4", "#00685f"])
    ax.imshow(matrix, cmap=cmap, vmin=0)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}", ha="center", va="center", fontsize=16,
                color="white" if value > matrix.max() / 2 else "#163237")
    ax.set(title="VBLR 测试集混淆矩阵", xticks=[0, 1], yticks=[0, 1],
           xticklabels=["正常", "垃圾"], yticklabels=["正常", "垃圾"],
           xlabel="预测类别", ylabel="真实类别")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(folder / "overview.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot_results(Path(__file__).resolve().parent / "results")
