"""Redraw the four saved development-set means in stages.csv."""
import csv
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "stages.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    values = [float(row["mean_full_psnr_db"]) for row in rows]
    labels = [row["stage"] for row in rows]

    # Keep labels as text and make SVG element identifiers reproducible.
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "hiremri-stages"})
    fig, axis = plt.subplots(figsize=(4.5, 2.15), layout="constrained")
    y = range(len(values))
    axis.set_yticks(y, labels)
    axis.set_ylim(len(values) - 0.5, -0.5)
    axis.set_xlim(25, 45)
    axis.set_xticks([25, 30, 35, 40, 45])
    axis.set_xlabel("Mean full-volume PSNR (dB)")
    axis.grid(axis="x", color="#dbe4e6")
    axis.set_axisbelow(True)
    axis.spines[["top", "left", "right"]].set_visible(False)
    axis.spines["bottom"].set_color("#9caeb3")
    axis.tick_params(axis="both", length=0, pad=5, labelsize=10)
    axis.scatter(values, y, s=48, color="#146e66", zorder=3)
    for position, value in enumerate(values):
        axis.annotate(f"{value:.2f}", (value, position), xytext=(7, 0),
                      textcoords="offset points", va="center", color="#173846")
    svg = StringIO()
    fig.savefig(svg, format="svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    lines = [line.rstrip() for line in svg.getvalue().splitlines()]
    (directory / "stages.svg").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
