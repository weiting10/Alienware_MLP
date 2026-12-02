#!/usr/bin/env python3
"""
Matched float / binarized pairs for the "is a BNN more like its own network or like BNNs
in general?" experiment.

Every binarized network is recorded next to its full-precision twin with the same layers,
input and batch sizes:
    VGGNet7  (float, models/vgg.py)    <->  VGGNet7_binary, width_scale 1
    LeNet5   (float, models/lenet.py)  <->  LeNet5_binary,  width_infl 1
    MLP LxW  (float, sweep_mlp.py)     <->  binarized MLP LxW (sweep_bnn.py)
All random weights, all ~1 s of back-to-back passes per recording (--repeat-ms 1000).

Recording is done in rounds: round k records repetition k of every (network, batch), in a
new random order, before round k+1 starts. So float and binary recordings are interleaved
in time and slow drift (temperature, clocks) can't line up with one class.

Output: pairs_repeat_out/ (manifest.csv, traces/, raw/, plots/), same format as the other
sweeps. family = architecture (vggnet7 / lenet5 / mlp); model_type = cnn / mlp for float,
bnn for binarized.

    python sweep_pairs.py --match released_out --repeat-ms 1000 --dry-run
    python sweep_pairs.py --match released_out --repeat-ms 1000 --pilot
    python sweep_pairs.py --match released_out --repeat-ms 1000 --no-plots
Stopped part-way? Run the same command again; it continues where it left off.
"""

import sys
from pathlib import Path

import nn_common as C
import sweep as S
from sweep_bnn import BinaryMLP
from sweep_mlp import MLP


def parse_mlp(text):
    """'2x512' -> (2, 512)"""
    try:
        layers, width = text.lower().split("x")
        return int(layers), int(width)
    except ValueError:
        sys.exit(f"--mlp-pairs: '{text}' should look like 2x512 (hidden layers x width)")


def make_specs(args):
    repo, bm, lenet, vgg = C.import_bnn_repo(args.bnn_repo)
    specs = []
    if "vggnet7" in args.archs:
        specs += [
            C.Spec("cnn", "vggnet7", "vggnet7_float", lambda: vgg.VGGNet7("cifar10"), "image",
                   "VGGNet7 (full precision)", 9, 128, fixed_size=(3, 32, 32)),
            C.Spec("bnn", "vggnet7", "bnn_vggnet7_w1",
                   lambda: vgg.VGGNet7_binary(C.bnn_args(repo, "VGGNet7", width_scale=1)), "image",
                   "VGGNet7_binary, width_scale 1", 9, 128, fixed_size=(3, 32, 32)),
        ]
    if "lenet5" in args.archs:
        specs += [
            C.Spec("cnn", "lenet5", "lenet5_float", lambda: lenet.LeNet5(C.bnn_args(repo, "LeNet5", False)),
                   "image", "LeNet5 (full precision)", 4, 32, fixed_size=(1, 28, 28)),
            C.Spec("bnn", "lenet5", "bnn_lenet5_w1",
                   lambda: lenet.LeNet5_binary(C.bnn_args(repo, "LeNet5", width_infl=1)), "image",
                   "LeNet5_binary, width_infl 1", 4, 32, fixed_size=(1, 28, 28)),
        ]
    if "mlp" in args.archs:
        for L, W in (parse_mlp(t) for t in args.mlp_pairs):
            specs += [
                C.Spec("mlp", "mlp", f"mlp_L{L}_W{W}", lambda L=L, W=W: MLP(784, L, W), "vector",
                       f"{L} hidden layers x {W}", L, W, input_dim=784),
                C.Spec("bnn", "mlp", f"bnn_mlp_L{L}_W{W}", lambda L=L, W=W: BinaryMLP(bm, 784, L, W), "vector",
                       f"binarized MLP, {L} hidden layers x {W}", L, W, input_dim=784),
            ]
    return specs


def main():
    p = C.common_args("Record matched float / binarized network pairs, interleaved in rounds.",
                      [1, 4, 16, 64, 256, 1024], "pairs_out")
    a = p.add_argument_group("pairs")
    a.add_argument("--archs", nargs="+", default=["vggnet7", "lenet5", "mlp"],
                   choices=["vggnet7", "lenet5", "mlp"], help="which float/binary pairs to record")
    a.add_argument("--mlp-pairs", nargs="+", default=["2x512", "8x2048"],
                   help="MLP sizes (hidden layers x width) recorded as float + binarized")
    a.add_argument("--rounds", type=int, default=10,
                   help="repetitions of every (network, batch); one round = one repetition of each")
    a.add_argument("--bnn-repo", default="../efficient-binary-neural-networks", help="path to your BNN repo")
    args = C.finish_args(p.parse_args(), "pairs")
    if args.pilot:
        args.rounds = 1
    first_seed = args.seed

    if args.dry_run or args.replot:
        args.repeats = args.rounds
        C.run(args, make_specs)
        return

    # expected traces per round = every network x every batch size (pilot: the reduced plan)
    specs = make_specs(args)
    for i, s in enumerate(specs):
        s.rank = i
    per_round = sum(len(wls) for _, wls in C.build_plan(specs, args))
    manifest = Path(args.out) / "manifest.csv"

    for k in range(1, args.rounds + 1):
        print(f"\n================ round {k} of {args.rounds} ================", flush=True)
        args.repeats = k                 # rounds 1..k-1 are already in the manifest -> only round k runs
        args.seed = first_seed + k       # a new shuffled order every round
        C.run(args, make_specs)
        done = [r for r in S.load_manifest(manifest)
                if r["trace_id"].endswith(f"_r{k}") and r["status"] in ("ok", "oom")]
        if len(done) < per_round:
            print(f"\nround {k} is incomplete ({len(done)} of {per_round} traces); stopping here. "
                  f"Run the same command again to continue.")
            return
    print(f"\nall {args.rounds} rounds recorded in {args.out}/")


if __name__ == "__main__":
    main()
