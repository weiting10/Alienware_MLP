"""
Plot a PMD2/PMD2X capture CSV written by pmd_capture.py.

Top panel:    power of every rail (each <rail>_W column that has matching _V and _A columns)
Bottom panel: the device's aggregate power (EPS, PCIE, MB, TOTAL)

Usage:
    python plot_pmd_capture.py capture.csv                  # saves capture.png next to the CSV
    python plot_pmd_capture.py capture.csv --show           # also opens a window
    python plot_pmd_capture.py capture.csv --start 10 --end 12   # zoom to 10-12 s
    python plot_pmd_capture.py capture.csv --out fig.png
"""

import argparse
import csv
import os

import matplotlib
import numpy as np

AGGREGATES = ["EPS_W", "PCIE_W", "MB_W", "TOTAL_W"]


def parse_args():
    p = argparse.ArgumentParser(description="Plot a PMD2/PMD2X capture CSV")
    p.add_argument("csv", help="CSV file written by pmd_capture.py")
    p.add_argument("--out", default=None,
                   help="output image path (default: same name as the CSV, .png)")
    p.add_argument("--start", type=float, default=None, help="first second to plot")
    p.add_argument("--end", type=float, default=None, help="last second to plot")
    p.add_argument("--show", action="store_true", help="open the figure in a window too")
    return p.parse_args()


def to_float(text):
    """Empty cells (e.g. a missing temperature) become NaN instead of crashing."""
    try:
        return float(text)
    except ValueError:
        return np.nan


def load_csv(path):
    """Return {column name: numpy array} for every column in the CSV."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [[to_float(x) for x in row] for row in reader if row]
    if not rows:
        raise SystemExit(f"{path} has a header but no samples.")
    data = np.array(rows, dtype=float)
    return {name: data[:, i] for i, name in enumerate(header)}, header


def rail_names(header):
    """Rails are the prefixes that have all three of _V, _A and _W columns."""
    cols = set(header)
    rails = []
    for name in header:
        if name.endswith("_W"):
            prefix = name[:-2]
            if f"{prefix}_V" in cols and f"{prefix}_A" in cols:
                rails.append(prefix)
    return rails


def main():
    args = parse_args()
    cols, header = load_csv(args.csv)

    if "Time_s" not in cols:
        raise SystemExit("No Time_s column; is this a pmd_capture.py CSV?")
    t = cols["Time_s"]

    # Optional time window
    keep = np.ones_like(t, dtype=bool)
    if args.start is not None:
        keep &= t >= args.start
    if args.end is not None:
        keep &= t <= args.end
    if not keep.any():
        raise SystemExit("No samples in the requested time window.")
    t = t[keep]

    rails = rail_names(header)
    aggregates = [c for c in AGGREGATES if c in cols]

    # Sample count and rate for the title (over the whole file, not just the window)
    all_t = cols["Time_s"]
    n = len(all_t)
    rate = (n - 1) / (all_t[-1] - all_t[0]) if n > 1 and all_t[-1] > all_t[0] else 0.0

    if not args.show:
        matplotlib.use("Agg")  # no display needed when only saving (works over SSH)
    import matplotlib.pyplot as plt

    fig, (ax_rail, ax_agg) = plt.subplots(
        2, 1, figsize=(18, 12), sharex=True,
        gridspec_kw={"height_ratios": [2.5, 1]},
    )

    for r in rails:
        ax_rail.plot(t, cols[f"{r}_W"][keep], linewidth=0.8, alpha=0.8, label=r)
    ax_rail.set_ylabel("Rail power (W)", fontsize=16)
    ax_rail.set_title(f"PMD2X High-Speed Power Monitoring ({n} samples, ~{rate:.0f} Hz)",
                      fontsize=18)

    for c in aggregates:
        ax_agg.plot(t, cols[c][keep], linewidth=1.2, label=c[:-2])  # "TOTAL_W" -> "TOTAL"
    ax_agg.set_ylabel("Aggregate power (W)", fontsize=16)
    ax_agg.set_xlabel("Time (s)", fontsize=16)

    for ax in (ax_rail, ax_agg):
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.tick_params(labelsize=13)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=14)

    fig.tight_layout()

    out = args.out or os.path.splitext(args.csv)[0] + ".png"
    fig.savefig(out, dpi=100, bbox_inches="tight")
    print(f"Rails plotted: {', '.join(rails) if rails else '(none found)'}")
    print(f"Saved {out}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()