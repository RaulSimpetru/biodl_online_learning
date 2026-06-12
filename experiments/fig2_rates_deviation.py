"""2-column Fig-2 rates trace + Emma's deviation teacher discharge rate.

A trained 2-column classifier is shown an A / B / none sequence (inference,
frozen). We trace the col-A and col-B PYR discharge rates over time AND, on the
same input, Emma's spiking DeviationTeacher -- its discharge rate (the surprise
signal) fires at every condition switch. So: the columns classify A/B/none, and
the self-supervised teacher marks the transitions.

Run:  python experiments/fig2_rates_deviation.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import nest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from biodl.deviation_teacher import DeviationTeacher  # noqa: E402
from biodl.network import ClassifierNetwork, Fig2Config  # noqa: E402
from biodl.sim import reset  # noqa: E402

N = 16
PAT = {"A": list(range(0, 10)), "B": list(range(6, 16)), "none": []}
SEQ = ["A", "B", "none", "A", "B", "none", "A", "B", "none"]
T_WIN, BIN = 500.0, 25.0
W_EXC = 1200.0  # change-selective: fires at switches, quiet on sustained input
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
COND_COLOR = {"A": "#6C3483", "B": "#1F8A4C", "none": "#909497"}


def main():
    reset(seed=1)
    net = (ClassifierNetwork(Fig2Config(n_input=N, n_pyr=4, seed=1))
           .build().randomize_input_weights(seed=1))
    # train (label teacher, supervised)
    for _ in range(8):
        net.present(PAT["A"], "A", 400.0)
        net.present(PAT["B"], "B", 400.0)

    # attach Emma's deviation teacher to the shared input
    teacher = DeviationTeacher(net.parrots, w_exc=W_EXC)

    # present the A/B/none sequence -- inference (frozen, no teaching)
    net.set_teacher(None)
    net.set_attention(False)
    net._set_input_plasticity(False)
    net.set_pattern(PAT["A"]); nest.Simulate(300.0)      # warm up teacher traces
    net.set_pattern(PAT["B"]); nest.Simulate(300.0)
    for col in net.COLUMNS:
        net.sr[col].set({"n_events": 0})
    teacher.sr_detectors.set({"n_events": 0})
    teacher.sr_pool.set({"n_events": 0})

    t_start = float(nest.GetKernelStatus("biological_time"))
    windows = []
    for label in SEQ:
        t0 = float(nest.GetKernelStatus("biological_time"))
        net.set_pattern(PAT[label])
        nest.Simulate(T_WIN)
        windows.append((label, (t0 - t_start) / 1e3, (t0 - t_start + T_WIN) / 1e3))

    t_end = len(SEQ) * T_WIN
    edges = np.arange(0, t_end + BIN, BIN)
    ctr = (edges[:-1] + edges[1:]) / 2 / 1e3

    def binned(times, n):
        t = np.asarray(times, dtype=float) - t_start
        c, _ = np.histogram(t, bins=edges)
        return c * 1e3 / (BIN * n)

    rate_a = binned(net.sr["A"].get("events")["times"], len(net.pyr["A"]))
    rate_b = binned(net.sr["B"].get("events")["times"], len(net.pyr["B"]))
    # graded surprise = the whole detector bank (mean-over-inputs deviation, as in
    # Emma): a baseline whenever the input is active (D=1 regime), spiking at the
    # switches (D>=2). NOT a clean zero -- faithful to the original.
    dev = binned(teacher.detector_spike_times(), 1)

    fig, (ax_d, ax_r) = plt.subplots(2, 1, figsize=(11, 6.0), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 1.5]})
    for label, a, b in windows:
        for ax in (ax_d, ax_r):
            ax.axvspan(a, b, color=COND_COLOR[label], alpha=0.10, lw=0)
        ax_d.text((a + b) / 2, 1.04, label, transform=ax_d.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                  color=COND_COLOR[label])

    ax_d.fill_between(ctr, dev, color="#7D3C98", alpha=0.85)
    ax_d.set_ylabel("Emma's teacher\ndeviation D (spikes/s)")
    ax_d.set_title("2-column Fig 2 rates + Emma's deviation teacher — graded surprise: D=1 baseline on input, D>=2 spikes at switches")

    ax_r.plot(ctr, rate_a, color="#6C3483", lw=2.2, label="col A (rest) PYR")
    ax_r.plot(ctr, rate_b, color="#1F8A4C", lw=2.2, label="col B (fist) PYR")
    ax_r.set_ylabel("PYR discharge\nrate (Hz)")
    ax_r.set_xlabel("time (s)")
    ax_r.set_xlim(0, t_end / 1e3)
    ax_r.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "fig2_rates_deviation.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"deviation peak/baseline: {dev.max():.0f} / {np.median(dev):.0f} spikes/s")
    print("saved", out)


if __name__ == "__main__":
    main()
