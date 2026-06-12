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

    # attach Emma's deviation teacher to the shared input. w_pool tuned so the
    # coincidence pool only crosses threshold when many detectors fire together
    # (i.e. at a real block switch) -> the clean "fires at switches" readout.
    teacher = DeviationTeacher(net.parrots, w_exc=W_EXC, w_pool=500.0)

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
    # two readouts of the SAME teacher on the SAME input:
    #  - graded   = whole detector bank (mean-over-inputs deviation, as in Emma):
    #    a baseline whenever input is active (D=1), spiking at switches (D>=2).
    #  - switches = the coincidence pool: fires only when many detectors agree,
    #    i.e. at the real block transitions. Cleaner, but more selective than D.
    dev_graded = binned(teacher.detector_spike_times(), 1)
    dev_switch = binned(teacher.pool_spike_times(), 1)

    def render(dev, color, dev_label, title, fname):
        fig = plt.figure(figsize=(11, 6.7))
        gs = fig.add_gridspec(3, 1, height_ratios=[0.32, 1, 1.5], hspace=0.13)
        ax_s = fig.add_subplot(gs[0])
        ax_d = fig.add_subplot(gs[1], sharex=ax_s)
        ax_r = fig.add_subplot(gs[2], sharex=ax_s)
        # condition strip: the A / B / none blocks (like the original Fig 2 rates)
        for label, a, b in windows:
            ax_s.axvspan(a, b, color=COND_COLOR[label], alpha=0.62, lw=0)
            ax_s.text((a + b) / 2, 0.5, label, ha="center", va="center", fontsize=11,
                      fontweight="bold", color="white", transform=ax_s.get_xaxis_transform())
        ax_s.set_yticks([])
        ax_s.tick_params(labelbottom=False)
        ax_s.set_ylabel("input", rotation=0, ha="right", va="center", fontsize=9)
        for label, a, b in windows:
            for ax in (ax_d, ax_r):
                ax.axvspan(a, b, color=COND_COLOR[label], alpha=0.08, lw=0)
        ax_d.tick_params(labelbottom=False)

        ax_d.fill_between(ctr, dev, color=color, alpha=0.85)
        ax_d.set_ylabel(dev_label)
        ax_s.set_title(title)

        ax_r.plot(ctr, rate_a, color="#6C3483", lw=2.2, label="col A (rest) PYR")
        ax_r.plot(ctr, rate_b, color="#1F8A4C", lw=2.2, label="col B (fist) PYR")
        ax_r.set_ylabel("PYR discharge\nrate (Hz)")
        ax_r.set_xlabel("time (s)")
        ax_r.set_xlim(0, t_end / 1e3)
        ax_r.legend(loc="upper right", fontsize=9)

        fig.tight_layout()
        os.makedirs(FIG_DIR, exist_ok=True)
        out = os.path.join(FIG_DIR, fname)
        fig.savefig(out, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"{fname}: peak {dev.max():.0f} / median {np.median(dev):.0f} spikes/s")

    render(dev_graded, "#7D3C98",
           "Emma's teacher\ndeviation D (spikes/s)",
           "2-column Fig 2 rates + Emma's deviation teacher — graded surprise "
           "(D=1 baseline on input, D>=2 spikes at switches)",
           "fig2_rates_deviation.png")
    render(dev_switch, "#B03A2E",
           "Emma's teacher\nswitch pool (spikes/s)",
           "2-column Fig 2 rates + Emma's deviation teacher — coincidence pool "
           "(fires only at the A/B/none switches)",
           "fig2_rates_deviation_switches.png")


if __name__ == "__main__":
    main()
