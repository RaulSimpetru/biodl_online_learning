"""Emma's two-timescale plasticity, driven by our spiking deviation teacher.

The missing piece of the Emma reproduction. Our NEST DeviationTeacher produces
the graded surprise signal D over a pattern stream that switches A->B partway.
A faithful two-timescale student (Emma's StudentSNN: long-term W + short-term S +
eligibility trace) consumes D:

    D = 0  -> no plasticity
    D = 1  -> short-term adaptation only  (S += eta_stp * eligibility, S decays)
    D >= 2 -> long-term consolidation     (W += eta_ltp * D * eligibility)

So weak/ongoing surprise nudges a *transient* S that decays; a strong surprise
(the switch) *consolidates* into the permanent W -- don't overwrite long-term
memory for blips. The figure shows D, the short-term S, and the long-term W for
the old (A) and new (B) patterns.

Run:  python experiments/emma_two_timescale.py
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

T, N_IN, SWITCH = 800, 40, 350
PAT_A, PAT_B = np.arange(0, 10), np.arange(15, 25)
P_ON, P_OFF = 0.35, 0.02
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def generate_input(seed=1):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, N_IN), dtype=np.float32)
    for t in range(T):
        active = PAT_A if t < SWITCH else PAT_B
        row = (rng.random(N_IN) < P_OFF)
        row[active] = (rng.random(len(active)) < P_ON)
        x[t] = row
    return x


def deviation_D(x):
    """Run the spiking DeviationTeacher on the input -> graded D(t) per ms."""
    reset(seed=1)
    nest.SetKernelStatus({"local_num_threads": 1})
    gens = nest.Create("spike_generator", N_IN)
    for ch in range(N_IN):
        times = np.where(x[:, ch] > 0)[0].astype(float) + 1.0  # spike at ms boundaries
        gens[ch].set({"spike_times": times})
    parrots = nest.Create("parrot_neuron", N_IN)
    nest.Connect(gens, parrots, "one_to_one", {"delay": 0.1})
    teacher = DeviationTeacher(parrots, w_exc=600.0)
    nest.Simulate(float(T) + 1.0)
    counts, _ = np.histogram(teacher.detector_spike_times(), bins=np.arange(0, T + 1, 1))
    # quantize to {0,1,2,3} like Emma (thresholds from the count distribution)
    thr = np.percentile(counts[counts > 0], [35, 80, 96]) if (counts > 0).any() else [1, 2, 3]
    D = np.digitize(counts, thr)  # 0..3
    return D, counts


class TwoTimescaleStudent:
    """Emma's StudentSNN: LIF + long-term W + short-term S, eligibility, D-gated."""

    def __init__(self, n_inputs, n_neurons, seed=2, v_decay=0.92, v_th=1.0,
                 trace_decay=0.90, elig_decay=0.95, stp_decay=0.96,
                 eta_stp=0.003, eta_ltp=0.0008, w_max=1.5):
        rng = np.random.default_rng(seed)
        self.W = rng.uniform(0.0, 0.25, (n_neurons, n_inputs)).astype(np.float32)
        self.S = np.zeros_like(self.W)
        self.v = np.zeros(n_neurons, dtype=np.float32)
        self.pre = np.zeros(n_inputs, dtype=np.float32)
        self.post = np.zeros(n_neurons, dtype=np.float32)
        self.elig = np.zeros_like(self.W)
        self.p = dict(v_decay=v_decay, v_th=v_th, trace_decay=trace_decay,
                      elig_decay=elig_decay, stp_decay=stp_decay,
                      eta_stp=eta_stp, eta_ltp=eta_ltp, w_max=w_max)

    def step(self, x, D):
        p = self.p
        self.S *= p["stp_decay"]
        w_eff = np.clip(self.W + self.S, 0.0, p["w_max"])
        self.v = p["v_decay"] * self.v + w_eff @ x
        y = (self.v >= p["v_th"]).astype(np.float32)
        self.v[y > 0] = 0.0
        self.pre = p["trace_decay"] * self.pre + x
        self.post = p["trace_decay"] * self.post + y
        self.elig = np.clip(p["elig_decay"] * self.elig + np.outer(y, self.pre), 0.0, 5.0)
        if D == 1:
            self.S = np.clip(self.S + p["eta_stp"] * self.elig, -0.3, 0.3)
        elif D >= 2:
            self.W = np.clip(self.W + p["eta_ltp"] * D * self.elig, 0.0, p["w_max"])
        return y


def main():
    x = generate_input()
    D, counts = deviation_D(x)
    student = TwoTimescaleStudent(N_IN, 12)
    S_a, S_b, W_a, W_b = [], [], [], []
    for t in range(T):
        student.step(x[t], int(D[t]))
        S_a.append(float(np.mean(np.abs(student.S[:, PAT_A]))))
        S_b.append(float(np.mean(np.abs(student.S[:, PAT_B]))))
        W_a.append(float(np.mean(student.W[:, PAT_A])))
        W_b.append(float(np.mean(student.W[:, PAT_B])))
    tt = np.arange(T)

    fig, (axD, axS, axW) = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True,
                                        gridspec_kw={"height_ratios": [1, 1, 1.2]})
    for ax in (axD, axS, axW):
        ax.axvline(SWITCH, ls="--", color="#C0392B", lw=1.2)
    axD.fill_between(tt, D, color="#7D3C98", step="mid", alpha=0.85)
    axD.set_ylabel("surprise D\n(our NEST teacher)")
    axD.set_yticks([0, 1, 2, 3])
    axD.set_title("Emma's two-timescale plasticity, gated by our spiking deviation teacher")
    axD.text(SWITCH + 8, 2.6, "A→B switch", color="#C0392B", fontsize=9)

    axS.plot(tt, S_a, color="#2874A6", lw=1.6, label="|S| pattern A")
    axS.plot(tt, S_b, color="#C0392B", lw=1.6, label="|S| pattern B")
    axS.set_ylabel("short-term S\n(transient)")
    axS.legend(fontsize=8, loc="upper right")

    axW.plot(tt, W_a, color="#2874A6", lw=2.0, label="W pattern A (old)")
    axW.plot(tt, W_b, color="#C0392B", lw=2.0, label="W pattern B (new)")
    axW.set_ylabel("long-term W\n(consolidated)")
    axW.set_xlabel("time (ms)")
    axW.set_xlim(0, T)
    axW.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "emma_two_timescale.png")
    fig.savefig(out, dpi=125, bbox_inches="tight")
    print(f"D distribution: {np.bincount(D, minlength=4).tolist()}")
    print(f"W[A] {W_a[0]:.2f}->{W_a[-1]:.2f}   W[B] {W_b[0]:.2f}->{W_b[-1]:.2f}")
    print(f"S[B] peak {max(S_b):.3f} -> end {S_b[-1]:.3f} (transient)")
    print("saved", out)


if __name__ == "__main__":
    main()
