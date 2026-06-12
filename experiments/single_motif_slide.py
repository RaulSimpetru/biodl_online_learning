"""Clean 2-panel slide figure for the single full-motif A-detector.

Reuses experiments/single_motif_detector.py: runs it, then renders a big, talk-
ready figure -- (top) the PYR rate over the rest/fist blocks (one trace: high on
rest, quiet on fist) and (bottom) the PYR calcium proxy with the LTP/LTD windows
shaded (learns when taught, frozen at inference).

Run:  python experiments/single_motif_slide.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from single_motif_detector import (  # noqa: E402
    FIG_DIR,
    Config,
    SingleMotifDetector,
    binned_rate,
)


def main():
    cfg = Config(save_figure=False)
    res = SingleMotifDetector(cfg).build().run()
    t_end = res.phases[-1][2]
    t_rate, r_pyr = binned_rate(res.spike_events["pyr"]["times"], t_end, cfg.bin_ms)

    fig, (ax_r, ax_ca) = plt.subplots(
        2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]}
    )

    for label, t0, t1 in res.phases:
        color = ("#2874A6" if label.startswith("A")
                 else "#C0392B" if label.startswith("B") else "#D5DBDB")
        alpha = 0.10 if ("train" in label or "warmup" in label) else 0.22
        for ax in (ax_r, ax_ca):
            ax.axvspan(t0 / 1e3, t1 / 1e3, color=color, alpha=alpha, lw=0)
        if "test" in label:
            ax_r.text((t0 + t1) / 2e3, 1.02, label.replace(" test", ""),
                      transform=ax_r.get_xaxis_transform(), ha="center", va="bottom",
                      fontsize=11, fontweight="bold", color="#333")

    # --- top: one clean PYR rate trace ---
    ax_r.plot(t_rate / 1e3, r_pyr, color="#922B21", lw=2.4)
    ax_r.set_ylabel("PYR rate (Hz)")
    ax_r.set_title(
        f"One microcircuit, one teacher: rest (A) → PYR {res.rate_a:.0f} Hz   |   "
        f"fist (B) → {res.rate_b:.0f} Hz",
        fontsize=13, fontweight="bold")
    ax_r.text(0.01, 0.93, "blue = rest blocks · red = fist blocks · learning ON during training, frozen at test",
              transform=ax_r.transAxes, fontsize=8.5, color="#555")

    # --- bottom: calcium proxy + learning windows ---
    ax_ca.axhspan(res.windows["k_ca_th_L_minus"], res.windows["k_ca_th_H_minus"],
                  color="#2980B9", alpha=0.16, label="LTD window (depress)")
    ax_ca.axhspan(res.windows["k_ca_th_L_plus"], res.windows["k_ca_th_H_plus"],
                  color="#E74C3C", alpha=0.16, label="LTP window (potentiate)")
    ax_ca.plot(res.pyr_trace["times"] / 1e3, res.pyr_trace["Isoma_ca"], color="black", lw=0.9)
    ax_ca.set_ylabel("PYR calcium\n(Isoma_ca)")
    ax_ca.set_xlabel("time (s)")
    ax_ca.legend(loc="upper right", fontsize=9)
    ax_ca.set_xlim(0, t_end / 1e3)

    fig.tight_layout()
    out = os.path.join(str(FIG_DIR), "single_motif_slide.png")
    os.makedirs(str(FIG_DIR), exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"rest→{res.rate_a:.0f}Hz  fist→{res.rate_b:.0f}Hz  margin {res.margin:.0f}Hz")
    print("saved", out)


if __name__ == "__main__":
    main()
