"""A/B/none discharge-rate trace for the SINGLE full-motif detector.

One microcircuit (PYR + PV + SST + VIP), trained as a rest(A)-detector, then
shown an A / B / none sequence in inference mode (teacher off, attention off).
Plots the discharge rate over time for all four cell types -- the PYR fires for
A (rest), goes quiet for B (fist) and none.

Run:  python experiments/single_motif_rates.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import nest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from single_motif_detector import (  # noqa: E402
    FIG_DIR,
    PATTERN_A,
    PATTERN_B,
    Config,
    SingleMotifDetector,
)

T_WIN = 500.0
BIN = 25.0
SEQ = [("A", PATTERN_A), ("B", PATTERN_B), ("none", ()),
       ("A", PATTERN_A), ("B", PATTERN_B), ("none", ()),
       ("A", PATTERN_A), ("B", PATTERN_B), ("none", ())]
CELL_COLOR = {"pyr": "#922B21", "pv": "#1F618D", "sst": "#1E8449", "vip": "#B7950B"}
COND_COLOR = {"A": "#2874A6", "B": "#C0392B", "none": "#909497"}


def main():
    cfg = Config(save_figure=False)
    det = SingleMotifDetector(cfg).build()
    # --- train (replicate the detector's training schedule) ---
    for _ in range(cfg.n_iter):
        if cfg.a_warmup > 0.0:
            det.present("A warmup", tuple(), cfg.teacher_rate, True, cfg.a_warmup)
        det.present("A train", PATTERN_A, cfg.teacher_rate, True, cfg.t_train)
        det.present("B train", PATTERN_B, 0.0, True, cfg.t_train)
    det.present("settle", tuple(), 0.0, False, cfg.t_gap)

    # --- record the A/B/none sequence (inference: teacher off, attention off) ---
    for sr in det.spike_rec.values():
        sr.set({"n_events": 0})
    t_start = float(nest.GetKernelStatus("biological_time"))
    windows = []
    for label, pat in SEQ:
        t0 = float(nest.GetKernelStatus("biological_time"))
        det.present(label, pat, 0.0, False, T_WIN)
        windows.append((label, (t0 - t_start) / 1e3, (t0 - t_start + T_WIN) / 1e3))

    t_end = len(SEQ) * T_WIN
    edges = np.arange(0, t_end + BIN, BIN)
    ctr = (edges[:-1] + edges[1:]) / 2 / 1e3

    def rate(pop_key):
        ev = det.spike_rec[pop_key].get("events")["times"]
        t = np.asarray(ev, dtype=float) - t_start
        counts, _ = np.histogram(t, bins=edges)
        return counts * 1e3 / (BIN * len(det.pop[pop_key]))

    fig, ax = plt.subplots(figsize=(11, 4.6))
    for label, a, b in windows:
        ax.axvspan(a, b, color=COND_COLOR[label], alpha=0.10, lw=0)
        ax.text((a + b) / 2, 1.02, label, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=10, fontweight="bold",
                color=COND_COLOR[label])
    for key in ("pv", "sst", "vip"):
        ax.plot(ctr, rate(key), color=CELL_COLOR[key], lw=1.0, alpha=0.6, label=key.upper())
    ax.plot(ctr, rate("pyr"), color=CELL_COLOR["pyr"], lw=2.4, label="PYR (output)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("discharge rate (Hz)")
    ax.set_xlim(0, t_end / 1e3)
    ax.set_title("Single microcircuit (PYR + PV/SST/VIP) — discharge rate for A / B / none")
    ax.legend(loc="upper right", ncol=4, fontsize=9)

    fig.tight_layout()
    os.makedirs(str(FIG_DIR), exist_ok=True)
    out = os.path.join(str(FIG_DIR), "single_motif_rates.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    rp = rate("pyr")
    print("PYR mean rate per condition:",
          {lab: round(float(rp[(ctr >= a) & (ctr < b)].mean()), 0) for lab, a, b in windows[:3]})
    print("saved", out)


if __name__ == "__main__":
    main()
