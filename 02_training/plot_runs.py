"""Plot the training loss and the validation metrics of one run in a single chart.

Usage:
    python plot_runs.py outputs/full_run/metrics_history.json --title "Run 1 (LR 1e-5)" --out run1.png
"""

import argparse
import json

import matplotlib.pyplot as plt

TEXT = "#3d3d3a"
GRID = "#e4e3dd"

METRICS = [
    ("loss", "training loss", "#2a78d6"),
    ("eval_loss", "validation loss", "#eb6834"),
    ("eval_rewards/accuracies", "validation reward accuracy", "#1baf7a"),
    ("eval_rewards/margins", "validation reward margin", "#eda100"),
]


def series(history, key):
    """Steps and values of one metric in the trainer log history."""
    points = [(e["step"], e[key]) for e in history if key in e]
    return [s for s, _ in points], [v for _, v in points]


def moving_average(values, window):
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("history", help="metrics_history.json of the run")
    parser.add_argument("--title", default="", help="chart title (e.g. the run name)")
    parser.add_argument("--out", default="run.png", help="output image")
    parser.add_argument("--smooth", type=int, default=5, help="moving-average window for the training loss")
    args = parser.parse_args()

    with open(args.history) as f:
        history = json.load(f)

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    end_labels = []
    for key, label, color in METRICS:
        steps, values = series(history, key)
        if not steps:
            continue
        if key == "loss":

            ax.plot(steps, values, color=color, linewidth=1, alpha=0.25)
            values = moving_average(values, args.smooth)
            ax.plot(steps, values, color=color, linewidth=2, label=f"{label} (moving average over {args.smooth} logs)")
        else:
            ax.plot(steps, values, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=label)
        end_labels.append((steps[-1], values[-1]))

    min_gap = 0.025 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    last_y = None
    for x, y in sorted(end_labels, key=lambda p: p[1]):
        label_y = y if last_y is None else max(y, last_y + min_gap)
        ax.text(x, label_y, f"  {y:.3f}", va="center", fontsize=9, color=TEXT, clip_on=False)
        last_y = label_y

    ax.set_title(args.title, loc="left", fontsize=12, color=TEXT)
    ax.set_xlabel("step", fontsize=10, color=TEXT)
    ax.set_xlim(left=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT, labelsize=9, length=0)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=9)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
