#!/usr/bin/env python3
"""
Is a binarized network more like ITS OWN (full-precision) network, or more like BNNs in general?

Data: the matched pairs from sweep_pairs.py (pairs_repeat_out/). Each trace has an
architecture (family: vggnet7 / lenet5 / mlp) and a precision (float, or binary when
model_type == bnn).

Test 1, leave one binarized architecture out (one round per architecture H):
    training classes: vggnet7, lenet5, mlp   (full-precision traces only)
                      bnn                     (binarized traces of every architecture EXCEPT H)
    hidden test:      every binarized-H trace (never seen in training)
    Where do the hidden traces land?
        mostly "H"       -> the binarized network looks like its own architecture
        mostly "bnn"     -> binarization leaves a general BNN signature
        mostly elsewhere -> it looks like neither
    Repeated with several seeds; a held-out part of the training pool also checks that the
    classifier works at all (sanity accuracy).

Test 2, distance check (no training): for each architecture and batch size, how far is the
binarized network's average trace from its float twin's, compared with the normal
difference between two repetitions of the same setting (measurement noise)?
    ratio ~ 1  -> binarization is invisible in the power trace
    ratio >> 1 -> binarization changes the trace

    python bnn_identity.py --folders pairs_repeat_out
    python bnn_identity.py --csv pairs.csv --seeds 0 1 2 3 4 --out bnn_identity_results

Output folder (default bnn_identity_results/):
    summary.txt                where the hidden traces landed, per round, plus the distance table
    hidden_predictions.png     one bar per round: share of hidden traces in each class
    round_<H>_by_batch.csv     the same split by batch size (small batches may behave differently)
    round_<H>_sanity_cm.png    confusion matrix of the normal held-out test (classifier check)
    distance.csv               test 2 numbers
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from train_classifier import TraceCNN, confusion, load_csv, plot_confusion, preprocess, run_epoch

ARCHS = ["vggnet7", "lenet5", "mlp"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--folders", nargs="+", help="sweep_pairs.py output folder(s)")
    src.add_argument("--csv", help="dataset CSV made by build_dataset.py from those folders")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="one training run per seed and round")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="bnn_identity_results")
    return p.parse_args()


# =========================================================================== data

def load(args, out):
    if args.folders:
        from build_dataset import build
        csv_path = out / "pairs_dataset.csv"
        build(args.folders, csv_path)
    else:
        csv_path = Path(args.csv)
    X, _, meta = load_csv(csv_path, "model_type")
    pre_s, grid_ms = float(meta[0]["pre_s"]), float(meta[0]["grid_ms"])
    X = preprocess(X, int(round(pre_s * 1000 / grid_ms)))
    arch = [m["family"] for m in meta]
    binary = [m["model_type"] == "bnn" for m in meta]
    unknown = sorted(set(arch) - set(ARCHS))
    if unknown:
        sys.exit(f"unexpected families {unknown}: this script expects sweep_pairs.py output "
                 f"(families {ARCHS})")
    return X, arch, binary, meta


# =========================================================================== test 1

def train_once(X, y, n_classes, tr, va, args, seed):
    torch.manual_seed(seed)
    device = torch.device(args.device)
    scale = float(X[tr].std()) or 1.0
    T = lambda idx: (torch.tensor(X[idx] / scale), torch.tensor(y[idx]))
    (Xtr, ytr), (Xva, yva) = T(tr), T(va)
    model = TraceCNN(n_classes).to(device)
    counts = np.bincount(y[tr], minlength=n_classes).astype(float)
    weights = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_state, wait = float("inf"), None, 0
    for ep in range(1, args.epochs + 1):
        run_epoch(model, Xtr, ytr, loss_fn, device, args.batch, opt)
        vl, _, _ = run_epoch(model, Xva, yva, loss_fn, device, args.batch)
        if vl < best - 1e-4:
            best, wait = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(best_state)

    def predict(idx):
        Xt, yt = T(idx)
        _, _, pred = run_epoch(model, Xt, yt, loss_fn, device, args.batch)
        return pred.numpy()
    return predict, ep


def stratified_split(groups, seed, fracs=(0.7, 0.15, 0.15)):
    """Split indices so every group (class) is spread over train / val / test."""
    rng = random.Random(seed)
    by = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    tr, va, te = [], [], []
    for idx in by.values():
        rng.shuffle(idx)
        n_va = max(1, round(len(idx) * fracs[1]))
        n_te = max(1, round(len(idx) * fracs[2]))
        te += idx[:n_te]
        va += idx[n_te:n_te + n_va]
        tr += idx[n_te + n_va:]
    return tr, va, te


def leave_one_out(X, arch, binary, meta, args, out):
    classes = ARCHS + ["bnn"]
    batches = [m["batch"] for m in meta]
    results, lines = {}, []
    for H in ARCHS:
        hidden = [i for i in range(len(X)) if binary[i] and arch[i] == H]
        if not hidden:
            print(f"\nround '{H}': no binarized {H} traces, skipped")
            continue
        pool = [i for i in range(len(X)) if not (binary[i] and arch[i] == H)]
        label = lambda i: "bnn" if binary[i] else arch[i]
        pool_set = set(pool)
        y = np.array([classes.index(label(i)) if i in pool_set else 0 for i in range(len(X))])
        present = sorted({label(i) for i in pool})
        print(f"\n===== round '{H}': hide binarized {H} ({len(hidden)} traces); "
              f"train on {len(pool)} traces: " +
              ", ".join(f"{c} {sum(label(i) == c for i in pool)}" for c in present))

        counts = np.zeros((len(args.seeds), len(classes)), dtype=int)
        by_batch = {}
        sanity_m = np.zeros((len(classes), len(classes)), dtype=int)
        sanity_acc = []
        for s_i, seed in enumerate(args.seeds):
            # group = class + batch size, so every batch size of every class is in train/val/test
            tr, va, te = stratified_split([f"{label(i)}|{batches[i]}" for i in pool], seed)
            tr, va, te = [pool[k] for k in tr], [pool[k] for k in va], [pool[k] for k in te]
            predict, ep = train_once(X, y, len(classes), tr, va, args, seed)
            p_te = predict(te)
            m = confusion(y[te], p_te, len(classes))
            sanity_m += m
            acc = (p_te == y[te]).mean()
            sanity_acc.append(acc)
            p_h = predict(hidden)            # their labels in y are placeholders; only predictions are used
            counts[s_i] = np.bincount(p_h, minlength=len(classes))
            for i, p in zip(hidden, p_h):
                by_batch.setdefault(batches[i], np.zeros(len(classes), dtype=int))[p] += 1
            share = counts[s_i] / counts[s_i].sum() * 100
            print(f"  seed {seed}: sanity test accuracy {acc * 100:.1f}% (stopped at epoch {ep});  hidden -> " +
                  ", ".join(f"{c} {v:.0f}%" for c, v in zip(classes, share)), flush=True)
        total = counts.sum(0)
        share = total / total.sum() * 100
        sd = (counts / counts.sum(1, keepdims=True) * 100).std(0)
        results[H] = share
        verdict = ("its OWN architecture" if share[classes.index(H)] > 50 else
                   "BNNs in general" if share[classes.index("bnn")] > 50 else
                   "neither (no majority)")
        top_other = max((c for c in ARCHS if c != H), key=lambda c: share[classes.index(c)])
        lines += [f"\nRound '{H}': hidden = binarized {H}, {len(hidden)} traces x {len(args.seeds)} seeds",
                  f"  sanity accuracy on normal held-out traces: {np.mean(sanity_acc) * 100:.1f}% "
                  f"(seeds {', '.join(f'{a * 100:.0f}' for a in sanity_acc)})",
                  f"  hidden traces predicted as:"]
        for c, v, d in zip(classes, share, sd):
            tag = "  <- its own architecture" if c == H else "  <- BNN class" if c == "bnn" else ""
            lines.append(f"    {c:8s} {v:5.1f}%  (+/- {d:.1f} across seeds){tag}")
        lines.append(f"  verdict: binarized {H} looks most like {verdict}"
                     + (f"; largest other architecture: {top_other}" if "neither" in verdict else ""))

        with open(out / f"round_{H}_by_batch.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["batch", "hidden_traces"] + [f"pred_{c}_%" for c in classes])
            for b in sorted(by_batch, key=lambda v: int(v)):
                v = by_batch[b]
                w.writerow([b, int(v.sum())] + [f"{x / v.sum() * 100:.1f}" for x in v])
        lines.append("  by batch size (share predicted as own architecture / bnn): " +
                     ", ".join(f"b{b}: {by_batch[b][classes.index(H)] / by_batch[b].sum() * 100:.0f}/"
                               f"{by_batch[b][classes.index('bnn')] / by_batch[b].sum() * 100:.0f}"
                               for b in sorted(by_batch, key=lambda v: int(v))))
        keep = [k for k, c in enumerate(classes) if sanity_m[k].sum()]
        plot_confusion(sanity_m[np.ix_(keep, keep)], [classes[k] for k in keep], out / f"round_{H}_sanity_cm.png",
                       f"Round '{H}' sanity check: normal held-out traces, {len(args.seeds)} seeds\n"
                       f"mean accuracy {np.mean(sanity_acc) * 100:.1f}% (binarized {H} not included)")
    plot_hidden(results, classes, out / "hidden_predictions.png")
    return lines


def plot_hidden(results, classes, path):
    if not results:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"vggnet7": "#2F6FB3", "lenet5": "#3C8D6E", "mlp": "#8C6BB1", "bnn": "#E8A33D"}
    rounds = list(results)
    fig, ax = plt.subplots(figsize=(11, 1.4 + 0.9 * len(rounds)))
    for r, H in enumerate(rounds):
        left = 0.0
        for c, v in zip(classes, results[H]):
            if v <= 0:
                continue
            own = c == H
            ax.barh(r, v, left=left, color=colors[c], edgecolor="black" if own else "white",
                    linewidth=2 if own else 0.5)
            if v >= 6:
                ax.text(left + v / 2, r, f"{c}\n{v:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if c != "bnn" else "black")
            left += v
    ax.set_yticks(range(len(rounds)))
    ax.set_yticklabels([f"binarized {H}" for H in rounds])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of hidden binarized traces predicted as each class (all seeds)")
    ax.set_title("Where does an unseen binarized network land?  Black outline = its own architecture",
                 loc="left", fontsize=11)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=colors[c]) for c in classes], [f"predicted {c}" for c in classes],
              loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =========================================================================== test 2

def rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def distance_check(X, arch, binary, meta, out):
    """For each architecture x batch: RMS distance (W) between the float and binary average traces,
    and the typical RMS distance between two single repetitions of the same setting (noise)."""
    batches = [m["batch"] for m in meta]
    run_ms = [float(m.get("run_ms") or "nan") for m in meta]
    # average watts above idle while the run lasts, from the (idle-subtracted) trace itself;
    # the manifest's idle_w is often empty because the driver samples sparsely when idle
    pre_s, grid_ms = float(meta[0]["pre_s"]), float(meta[0]["grid_ms"])
    n_idle = int(round(pre_s * 1000 / grid_ms))
    mean_w = [float(np.mean(X[i, n_idle:n_idle + max(1, int(round(r / grid_ms)))])) if r == r else float("nan")
              for i, r in enumerate(run_ms)]
    rows = []
    for a in ARCHS:
        for b in sorted({batches[i] for i in range(len(X)) if arch[i] == a}, key=int):
            f_idx = [i for i in range(len(X)) if arch[i] == a and batches[i] == b and not binary[i]]
            b_idx = [i for i in range(len(X)) if arch[i] == a and batches[i] == b and binary[i]]
            if len(f_idx) < 2 or len(b_idx) < 2:
                continue
            between = rms(X[f_idx].mean(0), X[b_idx].mean(0))

            def noise(idx):
                d = [rms(X[i], X[j]) for k, i in enumerate(idx) for j in idx[k + 1:]]
                return float(np.median(d)) / np.sqrt(len(idx))   # noise level of an average of len(idx)

            nz = (noise(f_idx) + noise(b_idx)) / 2
            rows.append(dict(arch=a, batch=b, n_float=len(f_idx), n_binary=len(b_idx),
                             rms_float_vs_binary_w=round(between, 2), noise_w=round(nz, 2),
                             ratio=round(between / nz, 1) if nz else "",
                             run_ms_float=round(np.nanmean([run_ms[i] for i in f_idx]), 1),
                             run_ms_binary=round(np.nanmean([run_ms[i] for i in b_idx]), 1),
                             rise_w_float=round(np.nanmean([mean_w[i] for i in f_idx]), 1),
                             rise_w_binary=round(np.nanmean([mean_w[i] for i in b_idx]), 1)))
    if not rows:
        return ["\nDistance check: not enough repetitions (need at least 2 float and 2 binary per setting)."]
    with open(out / "distance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["\nDistance check (no training): float vs binarized average trace, per batch size",
             "  ratio = (float-vs-binary distance) / (repetition noise); ~1 = no visible difference",
             f"  {'arch':8s} {'batch':>5s} {'float vs bin (W)':>16s} {'noise (W)':>9s} {'ratio':>6s}"
             f" {'rise W float/bin':>17s} {'run ms float/bin':>17s}"]
    for r in rows:
        lines.append(f"  {r['arch']:8s} {r['batch']:>5s} {r['rms_float_vs_binary_w']:16.2f} {r['noise_w']:9.2f} "
                     f"{r['ratio']:6} {r['rise_w_float']:8.1f}/{r['rise_w_binary']:<8.1f}"
                     f" {r['run_ms_float']:8.1f}/{r['run_ms_binary']:<8.1f}")
    return lines


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X, arch, binary, meta = load(args, out)
    print(f"{len(X)} traces: " + ", ".join(
        f"{a} {p} {sum(1 for i in range(len(X)) if arch[i] == a and binary[i] == (p == 'binary'))}"
        for a in ARCHS for p in ("float", "binary")))
    lines = ["Is a binarized network more like its own architecture or like BNNs in general?",
             f"{len(X)} traces; seeds {args.seeds}; training device {args.device}"]
    lines += leave_one_out(X, arch, binary, meta, args, out)
    lines += distance_check(X, arch, binary, meta, out)
    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")
    print(f"\nsaved summary.txt, hidden_predictions.png, round_*_by_batch.csv, round_*_sanity_cm.png, "
          f"distance.csv in {out}/")


if __name__ == "__main__":
    main()
