#!/usr/bin/env python3
"""
Is a binarized network more like ITS OWN network or like BNNs in general?
Nearest-average version: no training, batch size matched, large batches only.

The leave-one-out classifier in bnn_identity.py had to learn every network across all batch
sizes from ~6 traces per setting, and batch size changes power far more than architecture,
so it never got good at the basic task. This script avoids both problems:

  * Every comparison is made at the SAME batch size.
  * Only batch sizes >= --min-batch (default 64) are used, where the workload is large
    enough to leave a clear power signature.
  * Each network (not architecture) is its own group: mlp_L2_W512 and mlp_L8_W2048 are
    kept apart, so a group's average is one network at one batch size.

For every hidden binarized network H and every single trace of it (each repetition):
  distance (RMS watts over the trace) to the average trace, at the same batch size, of
    own        H's full-precision twin
    bnn        every OTHER binarized network of a different architecture
    other      every other full-precision network
  The trace "votes" for whichever group's average is closest.
  mostly own   -> it looks like its own network
  mostly bnn   -> it looks like BNNs in general
  mostly other -> it looks like an unrelated full-precision network

Sanity check first: can this method tell the 8 networks apart at all? Each trace is
assigned to the nearest network average (its own trace left out of that average). This
must be high, or the votes above mean nothing.

    python bnn_nearest.py --folders pairs_repeat_out
    python bnn_nearest.py --csv bnn_identity_results/pairs_dataset.csv --min-batch 16

Output folder (default bnn_nearest_results/):
    summary.txt          sanity accuracy, votes per hidden network and per batch size
    votes.png            one bar per hidden network: own / bnn / other
    votes.csv            every hidden trace, its distances and its vote
    sanity_cm.png        which network each trace was assigned to (sanity check)
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from train_classifier import load_csv, plot_confusion, preprocess


def parse_args():
    p = argparse.ArgumentParser(description="Nearest-average test: binarized network vs. its own twin vs. BNNs.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--folders", nargs="+", help="sweep_pairs.py output folder(s)")
    src.add_argument("--csv", help="dataset CSV made by build_dataset.py from those folders")
    p.add_argument("--min-batch", type=int, default=64, help="use only batch sizes >= this")
    p.add_argument("--out", default="bnn_nearest_results")
    return p.parse_args()


def rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def twin(model, binary):
    """bnn_vggnet7_w1 -> vggnet7_float, bnn_lenet5_w1 -> lenet5_float, bnn_mlp_L2_W512 -> mlp_L2_W512"""
    if not binary:
        return None
    base = model[len("bnn_"):]
    if base.endswith("_w1"):
        return base[:-len("_w1")] + "_float"
    return base


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.folders:
        from build_dataset import build
        csv_path = out / "pairs_dataset.csv"
        build(args.folders, csv_path)
    else:
        csv_path = Path(args.csv)
    X, _, meta = load_csv(csv_path, "model_type")
    pre_s, grid_ms = float(meta[0]["pre_s"]), float(meta[0]["grid_ms"])
    X = preprocess(X, int(round(pre_s * 1000 / grid_ms)))

    batch = np.array([int(m["batch"]) for m in meta])
    keep = batch >= args.min_batch
    X, batch, meta = X[keep], batch[keep], [m for m, k in zip(meta, keep) if k]
    model = np.array([m["model"] for m in meta])
    arch = np.array([m["family"] for m in meta])
    binary = np.array([m["model_type"] == "bnn" for m in meta])
    nets = sorted(set(model), key=lambda n: (arch[model == n][0], binary[model == n][0], n))
    batches = sorted(set(batch))
    lines = [f"Nearest-average test, batch sizes {batches} (>= {args.min_batch}); {len(X)} traces; "
             f"distance = RMS watts over the whole trace, idle subtracted"]

    # ---------- sanity: assign every trace to the nearest network average (leave the trace out)
    sums = {(n, b): X[(model == n) & (batch == b)].sum(0) for n in nets for b in batches}
    cnts = {(n, b): int(((model == n) & (batch == b)).sum()) for n in nets for b in batches}
    conf = np.zeros((len(nets), len(nets)), dtype=int)
    per_batch_ok = {b: [0, 0] for b in batches}
    for i in range(len(X)):
        b, best = batch[i], None
        for n in nets:
            s, c = sums[(n, b)], cnts[(n, b)]
            if n == model[i]:
                s, c = s - X[i], c - 1
            if c == 0:
                continue
            d = rms(X[i], s / c)
            if best is None or d < best[0]:
                best = (d, n)
        conf[nets.index(model[i]), nets.index(best[1])] += 1
        per_batch_ok[b][0] += best[1] == model[i]
        per_batch_ok[b][1] += 1
    acc = np.trace(conf) / conf.sum()
    lines += [f"\nSanity check: each trace assigned to the nearest of the {len(nets)} network averages "
              f"(chance {100 / len(nets):.0f}%)",
              f"  accuracy {acc * 100:.1f}%  (" + ", ".join(
                  f"b{b}: {ok / n * 100:.0f}%" for b, (ok, n) in per_batch_ok.items()) + ")"]
    for k, n in enumerate(nets):
        lines.append(f"    {n:22s} {conf[k, k]:3d}/{conf[k].sum():3d} correct")
    plot_confusion(conf, nets, out / "sanity_cm.png",
                   f"Sanity check: nearest network average, batch >= {args.min_batch}\n"
                   f"accuracy {acc * 100:.1f}% (chance {100 / len(nets):.0f}%)")

    # ---------- the question: own twin vs. other BNNs vs. other float networks
    avg = {(n, b): sums[(n, b)] / cnts[(n, b)] for n in nets for b in batches if cnts[(n, b)]}
    rows, summary = [], {}
    for H in [n for n in nets if binary[model == n][0]]:
        own = twin(H, True)
        if own not in nets:
            lines.append(f"\n{H}: float twin '{own}' not found, skipped")
            continue
        h_arch = arch[model == H][0]
        other_bnn = [n for n in nets if binary[model == n][0] and arch[model == n][0] != h_arch]
        other_float = [n for n in nets if not binary[model == n][0] and n != own]
        votes = {"own": 0, "bnn": 0, "other": 0}
        by_b = {b: {"own": 0, "bnn": 0, "other": 0} for b in batches}
        for i in np.where(model == H)[0]:
            b = batch[i]
            d_own = rms(X[i], avg[(own, b)])
            d_bnn, n_bnn = min((rms(X[i], avg[(n, b)]), n) for n in other_bnn)
            d_oth, n_oth = min((rms(X[i], avg[(n, b)]), n) for n in other_float)
            vote = min((d_own, "own"), (d_bnn, "bnn"), (d_oth, "other"))[1]
            votes[vote] += 1
            by_b[b][vote] += 1
            rows.append(dict(hidden=H, batch=b, trace_id=meta[i]["trace_id"], d_own_w=round(d_own, 2),
                             d_nearest_bnn_w=round(d_bnn, 2), nearest_bnn=n_bnn,
                             d_nearest_other_float_w=round(d_oth, 2), nearest_other_float=n_oth, vote=vote))
        total = sum(votes.values())
        summary[H] = {k: v / total * 100 for k, v in votes.items()}
        verdict = max(summary[H], key=summary[H].get)
        lines += [f"\n{H}  (twin: {own}; other BNNs: {', '.join(other_bnn)})",
                  f"  {total} traces voted:  own {summary[H]['own']:.0f}%   bnn {summary[H]['bnn']:.0f}%   "
                  f"other float {summary[H]['other']:.0f}%   -> "
                  + {"own": "looks like its OWN network", "bnn": "looks like BNNs in general",
                     "other": "looks like an unrelated float network"}[verdict],
                  "  by batch (own/bnn/other): " + ", ".join(
                      f"b{b}: {v['own']}/{v['bnn']}/{v['other']}" for b, v in by_b.items())]

    with open(out / "votes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_votes(summary, out / "votes.png", args.min_batch)
    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")
    print(f"\nsaved summary.txt, votes.png, votes.csv, sanity_cm.png in {out}/")


def plot_votes(summary, path, min_batch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"own": "#2F6FB3", "bnn": "#E8A33D", "other": "#A0A7B4"}
    names = {"own": "own float twin", "bnn": "other BNNs", "other": "other float network"}
    nets = list(summary)
    fig, ax = plt.subplots(figsize=(11, 1.4 + 0.8 * len(nets)))
    for r, H in enumerate(nets):
        left = 0.0
        for k in ("own", "bnn", "other"):
            v = summary[H][k]
            ax.barh(r, v, left=left, color=colors[k], label=names[k] if r == 0 else None)
            if v >= 7:
                ax.text(left + v / 2, r, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                        color="white" if k == "own" else "black")
            left += v
    ax.set_yticks(range(len(nets)))
    ax.set_yticklabels(nets)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the binarized network's traces closest to each group (same batch size)")
    ax.set_title(f"Which average trace is each binarized network closest to?  (batch >= {min_batch})",
                 loc="left", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
