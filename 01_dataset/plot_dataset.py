"""Disegna i tre grafici della card partendo dai metadati correnti."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BLUE = "#2979b8"
ORANGE = "#e59436"


def draw_split_counts(training, validation, destination):
    """Due pannelli: conta i due segni nel training e nella validation."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for axis, pairs, title in zip(
        axes, [training, validation], ["Balanced training", "Balanced validation"]
    ):
        counts = [int((pairs.lc > pairs.lr).sum()), int((pairs.lc < pairs.lr).sum())]
        assert counts[0] == counts[1] and sum(counts) == len(pairs)
        bars = axis.bar(
            ["Chosen longer", "Rejected longer"],
            counts,
            color=[BLUE, ORANGE],
            width=0.6,
        )
        axis.set_title(title, fontsize=14)
        axis.set_ylabel("Number of pairs")
        axis.set_ylim(0, max(counts) * 1.25)
        for bar, count in zip(bars, counts):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                count + max(counts) * 0.035,
                f"{count:,}\n{count / len(pairs):.0%}",
                ha="center",
                va="bottom",
                fontsize=12,
            )
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(destination / "balanced_splits.png", dpi=180)
    plt.close(figure)


def draw_length_difference(training, destination):
    """Istogramma con rejected più lunga a sinistra e chosen più lunga a destra."""
    differences = training.lc - training.lr
    extent = int(abs(differences).max())
    figure, axis = plt.subplots(figsize=(10, 4.3))
    _, edges, bars = axis.hist(
        differences,
        bins=np.linspace(-extent, extent, 81),
        edgecolor="white",
        linewidth=0.3,
    )
    for left, right, bar in zip(edges[:-1], edges[1:], bars):
        bar.set_facecolor(BLUE if (left + right) / 2 > 0 else ORANGE)
    axis.axvline(0, color="#333333", linestyle="--", linewidth=1)
    axis.set_title("Response length difference — training", fontsize=14)
    axis.set_xlabel("Chosen tokens − rejected tokens")
    axis.set_ylabel("Number of pairs")
    axis.legend(
        handles=[
            Patch(color=ORANGE, label="Rejected longer"),
            Patch(color=BLUE, label="Chosen longer"),
        ]
    )
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(destination / "response_length_difference.png", dpi=180)
    plt.close(figure)


def draw_bin_counts(training, destination):
    """Mostra che ogni bin, non solo il totale, contiene i due segni in parti uguali."""
    counts = pd.crosstab(training.cell, training.chosen_longer).reindex(
        columns=[False, True], fill_value=0
    )
    assert len(counts) == 16 and (counts[False] == counts[True]).all()
    counts.columns = ["Rejected longer", "Chosen longer"]
    axis = counts.plot.bar(figsize=(11, 4.4), color=[ORANGE, BLUE], width=0.8, rot=0)
    axis.set_title("50/50 inside each of the 16 bins — training", fontsize=14)
    axis.set_xlabel("Bin: average-length group / relative-gap group (0–3)")
    axis.set_xticklabels([cell.replace("_", " / ") for cell in counts.index], fontsize=9)
    axis.set_ylabel("Number of pairs")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(ncol=2, fontsize=10)
    axis.figure.tight_layout()
    axis.figure.savefig(destination / "balanced_bins.png", dpi=180)
    plt.close(axis.figure)


def generate_plots(input_directory, destination):
    destination.mkdir(parents=True, exist_ok=True)
    training = pd.read_parquet(input_directory / "train_metadata.parquet")
    validation = pd.read_parquet(input_directory / "validation_metadata.parquet")
    draw_split_counts(training, validation, destination)
    draw_length_difference(training, destination)
    draw_bin_counts(training, destination)
    print("Grafici pubblici aggiornati:", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "huggingface/images")
    arguments = parser.parse_args()
    generate_plots(arguments.input_dir, arguments.images_dir)


if __name__ == "__main__":
    main()
