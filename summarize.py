"""Compare the historical peak accuracy with final validation loss."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path, default=Path("results/history"))
    folder = parser.parse_args().folder
    tags = {"WD0.0_DO0_BN0_ES0": "Baseline", "WD0.0001_DO0_BN0_ES0": "Weight decay",
            "WD0.0_DO1_BN0_ES0": "Dropout", "WD0.0_DO0_BN1_ES0": "BatchNorm",
            "WD0.0_DO0_BN0_ES1": "Early stopping"}
    data = []
    for tag in tags:
        lines = (folder / f"result_{tag}.txt").read_text(encoding="utf8").splitlines()
        data.append(dict(line.split(": ", 1) for line in lines if ": " in line))
    fig, panels = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, field, label, color in zip(panels, ["best_val_acc", "last_val_loss"],
                                       ["Peak validation accuracy", "Final validation loss"],
                                       ["#086d75", "#ad512e"]):
        values = [float(row[field]) for row in data]
        bars = ax.barh(list(tags.values()), values, color=color)
        ax.bar_label(bars, fmt="%.4f", padding=4)
        ax.set_xlim(0, max(values) * 1.27)
        ax.invert_yaxis()
        ax.set_title(label)
        ax.spines[["top", "right"]].set_visible(False)
    Path("results").mkdir(exist_ok=True)
    fig.savefig("results/ablation.png", dpi=160)


if __name__ == "__main__":
    main()
