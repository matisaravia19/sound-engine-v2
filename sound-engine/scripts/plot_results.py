"""Plot a bench run: how close each case comes to its tolerance.

Usage: plot_results.py RUN_DIR [--x COLUMN]

Reads RUN_DIR/results.csv, written by `cargo run --release -p bench`, and
writes RUN_DIR/results.png. Every checked measurement becomes its share of
the tolerance (|error| / tolerance, or value / limit), so 1 is the edge of
passing. With a single setting it draws the worst share per case; with a
sweep it draws, per group, the median and worst share against the swept
column (by default the first settings column that varies).
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SETTINGS = ["rays", "bands", "sample_rate", "radius", "bounces"]


def share(row):
    """Fraction of the tolerance a checked measurement uses, or None."""
    if not row["tolerance"]:
        return None
    tolerance = float(row["tolerance"])
    value = abs(float(row["error"])) if row["error"] else float(row["value"])
    return value / tolerance if tolerance > 0 else float("inf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--x", choices=SETTINGS)
    args = parser.parse_args()
    with (args.run / "results.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if share(row) is not None]
    if not rows:
        raise SystemExit("no checked measurements in this run")
    varying = [c for c in SETTINGS if len({row[c] for row in rows}) > 1]
    x = args.x or (varying[0] if varying else None)

    # Worst share per (setting value, group, case) over seeds and quantities.
    worst = defaultdict(float)
    for row in rows:
        key = (row[x] if x else "", row["group"], row["case"])
        worst[key] = max(worst[key], share(row))

    figure, axis = plt.subplots(figsize=(10, 6))
    if x is None:
        items = sorted(worst.items(), key=lambda item: (item[0][1], item[0][2]))
        labels = [f"{group}/{case}" for (_, group, case), _ in items]
        values = [value for _, value in items]
        axis.barh(labels, values, color=["tab:red" if v > 1 else "tab:blue" for v in values])
        axis.set_xlabel("worst |error| / tolerance")
        axis.tick_params(axis="y", labelsize=6)
        axis.axvline(1.0, color="black", linewidth=0.8)
        figure.set_size_inches(10, max(6, 0.12 * len(labels)))
    else:
        by_group = defaultdict(lambda: defaultdict(list))
        for (setting, group, _), value in worst.items():
            by_group[group][float(setting)].append(value)
        for group, points in sorted(by_group.items()):
            xs = sorted(points)
            medians = [sorted(points[v])[len(points[v]) // 2] for v in xs]
            line = axis.plot(xs, medians, marker="o", label=f"{group} median")[0]
            axis.plot(
                xs,
                [max(points[v]) for v in xs],
                "--",
                color=line.get_color(),
                label=f"{group} worst",
            )
        if x == "rays":
            axis.set_xscale("log", base=2)
        axis.set_xlabel(x)
        axis.set_ylabel("|error| / tolerance")
        axis.legend(fontsize=7)
        axis.axhline(1.0, color="black", linewidth=0.8)
    figure.tight_layout()
    figure.savefig(args.run / "results.png", dpi=150)
    print(args.run / "results.png")


if __name__ == "__main__":
    main()
