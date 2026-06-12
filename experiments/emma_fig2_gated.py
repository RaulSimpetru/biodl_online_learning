"""M2 -- Fig 2 with Emma's deviation teacher gating WHEN to learn.

Two reliable passes (running the spiking teacher *inside* the learning loop blows
up after the first consolidation, so they are decoupled):
  1. the spiking DeviationTeacher on the A/B block stream -> the surprise signal
     D(t), which peaks at the block switches;
  2. supervised learning gated to exactly those switch points -> the two columns
     separate by class (Fig 2d). Consolidation is triggered by surprise, not a
     fixed schedule.

Run:  python experiments/emma_fig2_gated.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from biodl.deviation_teacher import DeviationTeacher  # noqa: E402
from biodl.network import ClassifierNetwork, Fig2Config  # noqa: E402
from biodl.sim import reset  # noqa: E402

N = 16
PAT = {"A": list(range(0, 10)), "B": list(range(6, 16))}
A_ONLY, B_ONLY = list(range(0, 6)), list(range(10, 16))
N_BLOCKS, K = 6, 3
T_SENSE = 150.0
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
blocks = ["AB"[b % 2] for b in range(N_BLOCKS) for _ in range(K)]
block_id = [b for b in range(N_BLOCKS) for _ in range(K)]
switches = [i for i in range(1, len(blocks)) if block_id[i] != block_id[i - 1]]


def pass1_deviation():
    """Spiking deviation teacher over the block stream -> D per presentation."""
    reset(seed=1)
    net = ClassifierNetwork(Fig2Config(n_input=N, n_pyr=4, seed=1)).build()
    teacher = DeviationTeacher(net.parrots, w_exc=1000.0)
    devs = []
    for name in blocks:
        teacher.sr_detectors.set({"n_events": 0})
        net.infer_rates(PAT[name], T_SENSE)
        devs.append(int(teacher.sr_detectors.get("n_events")))
    return np.array(devs)


def pass2_learning(learn_at):
    """Supervised learning gated to the surprise points -> weights."""
    reset(seed=1)
    net = (ClassifierNetwork(Fig2Config(n_input=N, n_pyr=4, seed=1))
           .build().randomize_input_weights(seed=1))
    for i, name in enumerate(blocks):
        if i in learn_at:
            net.present(PAT[name], name, 400.0)
    return net.weight_matrix("A"), net.weight_matrix("B")


def main():
    devs = pass1_deviation()
    steps = np.arange(len(blocks))
    thr = 0.5 * (devs[list(switches) + [0]].mean() + np.median(devs))
    learned = devs > thr
    wA, wB = pass2_learning(set(np.where(learned)[0]))  # learn exactly where surprise fires

    fig = plt.figure(figsize=(10, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], hspace=0.32, wspace=0.22)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.bar(steps, devs, color=["#C0392B" if x else "#B0B0B0" for x in learned], width=0.8)
    ax1.axhline(thr, color="black", ls="--", lw=1, label=f"learn threshold ({thr:.0f})")
    for s in switches:
        ax1.axvline(s - 0.5, color="#2874A6", lw=0.9, alpha=0.5)
    ax1.set_ylabel("deviation D\n(detector spikes/150ms)")
    ax1.set_xlabel("presentation (blocks: A B A B …)")
    ax1.set_title("Fig 2 with Emma's deviation teacher — surprise fires at block switches, gates learning")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.text(0.01, 0.9, "red = surprise → learn   ·   grey = frozen",
             transform=ax1.transAxes, fontsize=8.5, color="#555")

    for ax, (w, title) in zip(
        [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
        [(wA, "column A weights"), (wB, "column B weights")]):
        im = ax.imshow(w, aspect="auto", cmap="YlGnBu", vmin=0, vmax=15)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("PYR"); ax.set_ylabel("input channel")
        fig.colorbar(im, ax=ax, fraction=0.05, label="w")

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "emma_fig2_gated.png")
    fig.savefig(out, dpi=125, bbox_inches="tight")
    wa, wb = wA.mean(1), wB.mean(1)
    print(f"surprise→learn at {sorted(np.where(learned)[0].tolist())} | col A [A {wa[A_ONLY].mean():.1f} B {wa[B_ONLY].mean():.1f}] "
          f"col B [A {wb[A_ONLY].mean():.1f} B {wb[B_ONLY].mean():.1f}]")
    print("saved", out)


if __name__ == "__main__":
    main()
