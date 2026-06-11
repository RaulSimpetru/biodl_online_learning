"""M1 -- Emma's deviation teacher as a spiking NEST circuit.

Presents a stream whose input pattern switches part-way (pattern A -> pattern B,
disjoint channel sets), and shows the NEST DeviationTeacher firing on the switch
-- a label-free surprise signal. This is the spiking analogue of Emma's
fast/slow-trace deviation detector (Emma.py); next milestone wires the deviation
to the dynaple calcium-gated student so it consolidates on surprise.

Run:  python experiments/emma_deviation.py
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
from biodl.sim import reset  # noqa: E402

T, SWITCH, N = 800.0, 350.0, 40
PAT_A, PAT_B = list(range(0, 10)), list(range(15, 25))
R_ON, R_OFF = 300.0, 15.0
BIN = 10.0
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def main():
    reset(seed=1)
    gens = nest.Create("poisson_generator", N)
    parrots = nest.Create("parrot_neuron", N)
    nest.Connect(gens, parrots, "one_to_one")
    sr_in = nest.Create("spike_recorder")
    nest.Connect(parrots, sr_in)

    teacher = DeviationTeacher(parrots)

    for ch in range(N):
        gens[ch].set(rate=R_ON if ch in PAT_A else R_OFF)
    nest.Simulate(SWITCH)
    for ch in range(N):
        gens[ch].set(rate=R_ON if ch in PAT_B else R_OFF)
    nest.Simulate(T - SWITCH)

    ev = sr_in.get("events")
    it, isnd = np.asarray(ev["times"]), np.asarray(ev["senders"])
    pid = np.asarray(parrots.tolist())
    edges = np.arange(0, T + BIN, BIN)
    ctr = (edges[:-1] + edges[1:]) / 2

    def rate(chs):
        h, _ = np.histogram(it[np.isin(isnd, pid[chs])], bins=edges)
        return h / len(chs) / (BIN / 1000.0)

    dev, _ = np.histogram(teacher.detector_spike_times(), bins=edges)
    dev = np.convolve(dev, np.ones(3) / 3, mode="same")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax1.plot(ctr, rate(PAT_A), color="#2874A6", label="pattern A inputs (0-9)")
    ax1.plot(ctr, rate(PAT_B), color="#C0392B", label="pattern B inputs (15-24)")
    ax1.axvline(SWITCH, ls="--", color="grey")
    ax1.set_ylabel("input rate (Hz)")
    ax1.legend(fontsize=8)
    ax1.set_title("Emma's deviation teacher in NEST — fires on the pattern switch (label-free)")

    ax2.fill_between(ctr, dev, color="#7D3C98", alpha=0.85)
    ax2.axvline(SWITCH, ls="--", color="grey", label="pattern switch")
    ax2.set_ylabel("deviation D\n(detector spikes/10ms)")
    ax2.set_xlabel("time (ms)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "emma_deviation_nest.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"deviation peak at switch: {dev[int(SWITCH // BIN):int((SWITCH + 80) // BIN)].max():.1f} "
          f"vs baseline ~{np.median(dev[10:30]):.1f}")
    print("saved", out)


if __name__ == "__main__":
    main()
