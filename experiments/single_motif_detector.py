"""Single full-motif A-detector.

One PYR detector is wrapped by the De Luca/Maryada PV/SST/VIP motif. Eight
plastic basal NMDA input channels encode two overlapping patterns:

    A/rest = channels 0-4
    B/fist = channels 3-7

The only class label is the apical teacher: teacher is high for A-training and
zero for B-training. VIP attention is on during both training presentations and
off during inference, where SST clamps the apical path and the calcium proxy
falls below the learning windows. The default constants are calibrated for the
full motif: weak PV feedback lowers the tonic B baseline, a stronger apical
floor lets SST freeze inference, and separated calcium windows avoid the
default LTD/LTP overlap that collapses A-only weights in this motif.

Run:
    /Users/oj98yqyk/code/workshop/.venv/bin/python experiments/single_motif_detector.py
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/workshop-exp-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nest  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from biodl.microcircuit import MOTIF_EDGES, PORT  # noqa: E402
from biodl.nest_setup import NEURON_MODEL, SYNAPSE_MODEL  # noqa: E402
from biodl.params import neuron_params  # noqa: E402
from biodl.sim import reset  # noqa: E402

nest.set_verbosity("M_ERROR")

FIG_DIR = ROOT / "figures"
OUT_FIG = FIG_DIR / "single_motif_detector.png"

N_INPUT = 8
PATTERN_A = tuple(range(0, 5))
PATTERN_B = tuple(range(3, 8))
STATIC_SYN = "single_motif_static_syn"
PLASTIC_SYN = "single_motif_plastic_syn"

COLORS = {
    "A": "#D8A21B",
    "B": "#5DADE2",
    "pyr": "#C0392B",
    "pv": "#2874A6",
    "sst": "#3FB7E8",
    "vip": "#3FAE3A",
    "ca": "#1B1B1B",
}


@dataclass(frozen=True)
class Config:
    seed: int = 1
    n_iter: int = 8
    t_train: float = 500.0
    t_test: float = 500.0
    a_warmup: float = 200.0
    t_gap: float = 500.0
    rate_active: float = 10.0
    teacher_rate: float = 200.0
    attention_rate: float = 400.0
    sst_tonic_rate: float = 200.0
    w0: int = 7
    plastic_ibias: float = 30.0
    eta: float = 0.2
    eta_l: float = 0.2
    teacher_ibias: float = 6000.0
    ltd_low: float = 6500.0
    ltd_high: float = 7800.0
    ltp_low: float = 8000.0
    ltp_high: float = 9000.0
    iapical_low: float = 5000.0
    cue_ibias: float = 6000.0
    sst_tonic_ibias: float = 2600.0
    pyr_pv_ibias: float = 900.0
    pv_pyr_ibias: float = 200.0
    pyr_sst_ibias: float = 2600.0
    sst_pyr_ibias: float = 8000.0
    vip_sst_ibias: float = 6000.0
    bin_ms: float = 100.0
    mm_interval: float = 2.0
    save_figure: bool = True


@dataclass
class Result:
    cfg: Config
    rate_a: float
    rate_b: float
    margin: float
    weights: np.ndarray
    weight_times: np.ndarray
    weight_senders: np.ndarray
    weight_values: np.ndarray
    parrot_ids: list[int]
    windows: dict[str, float]
    phases: list[tuple[str, float, float]]
    spike_events: dict[str, dict[str, np.ndarray]]
    pyr_trace: dict[str, np.ndarray]
    calcium_summary: dict[str, float]


class SingleMotifDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pop: dict[str, nest.NodeCollection] = {}
        self.input_gen: nest.NodeCollection | None = None
        self.parrots: nest.NodeCollection | None = None
        self.teacher: nest.NodeCollection | None = None
        self.attention: nest.NodeCollection | None = None
        self.sst_tonic: nest.NodeCollection | None = None
        self.spike_rec: dict[str, nest.NodeCollection] = {}
        self.mm_pyr: nest.NodeCollection | None = None
        self.weight_rec: nest.NodeCollection | None = None
        self.rt: dict[str, int] | None = None
        self.phases: list[tuple[str, float, float]] = []

    def build(self) -> "SingleMotifDetector":
        c = self.cfg
        reset(seed=c.seed)
        self._copy_synapses()
        self._create_populations()
        self._connect_motif()
        self._connect_plastic_input()
        self._connect_teacher_attention()
        self._attach_recorders()
        return self

    def _copy_synapses(self) -> None:
        c = self.cfg
        self.weight_rec = nest.Create("weight_recorder")
        nest.CopyModel(
            SYNAPSE_MODEL,
            PLASTIC_SYN,
            {
                "plastic": True,
                "binarize": False,
                "n_bit": 4,
                "eta": c.eta,
                "eta_L": c.eta_l,
                "delay": 0.1,
                "weight_recorder": self.weight_rec,
            },
        )
        nest.CopyModel(
            SYNAPSE_MODEL,
            STATIC_SYN,
            {
                "plastic": False,
                "binarize": True,
                "n_bit": 3,
                "eta": 0.0,
                "eta_L": 0.0,
                "delay": 0.1,
            },
        )

    def _create_populations(self) -> None:
        for key, cfg_key in (("pyr", "pyr"), ("pv", "pvc"), ("sst", "sst"), ("vip", "vip")):
            pop = nest.Create(NEURON_MODEL, 1)
            params = neuron_params(cfg_key)
            if key == "pyr":
                params.update(
                    {
                        "effective_bias": True,
                        "k_ca_th_L_minus": self.cfg.ltd_low,
                        "k_ca_th_H_minus": self.cfg.ltd_high,
                        "k_ca_th_L_plus": self.cfg.ltp_low,
                        "k_ca_th_H_plus": self.cfg.ltp_high,
                        "Iapical_low": self.cfg.iapical_low,
                    }
                )
            pop.set(params)
            self.pop[key] = pop
        self.rt = self.pop["pyr"][0].get("receptor_types")

    def _syn(self, receptor: str, ibias: float, w: int = 7) -> dict:
        assert self.rt is not None
        return {
            "synapse_model": STATIC_SYN,
            "receptor_type": int(self.rt[PORT[receptor]]),
            "w": int(w),
            "Ibias": float(ibias),
        }

    def _connect_motif(self) -> None:
        c = self.cfg
        ibias_by_edge = {
            "pyr_pv": c.pyr_pv_ibias,
            "pv_pyr": c.pv_pyr_ibias,
            "pyr_sst": c.pyr_sst_ibias,
            "sst_pyr": c.sst_pyr_ibias,
            "vip_sst": c.vip_sst_ibias,
        }
        for src, dst, edge, receptor, _sign in MOTIF_EDGES:
            nest.Connect(
                self.pop[src],
                self.pop[dst],
                "one_to_one",
                self._syn(receptor, ibias_by_edge[edge]),
            )

    def _connect_plastic_input(self) -> None:
        c = self.cfg
        assert self.rt is not None
        self.input_gen = nest.Create("poisson_generator", N_INPUT, {"rate": 0.0})
        self.parrots = nest.Create("parrot_neuron", N_INPUT)
        nest.Connect(self.input_gen, self.parrots, "one_to_one", {"weight": 1.0, "delay": 0.1})
        for parrot in self.parrots:
            nest.Connect(
                parrot,
                self.pop["pyr"],
                "one_to_one",
                {
                    "synapse_model": PLASTIC_SYN,
                    "receptor_type": int(self.rt["NMDA_BASAL_SPIKES"]),
                    "w": c.w0,
                    "Ibias": c.plastic_ibias,
                },
            )

    def _connect_teacher_attention(self) -> None:
        c = self.cfg
        self.teacher = nest.Create("poisson_generator", 1, {"rate": 0.0})
        nest.Connect(
            self.teacher,
            self.pop["pyr"],
            "one_to_one",
            self._syn("ampa_apical", c.teacher_ibias),
        )
        self.attention = nest.Create("poisson_generator", 1, {"rate": 0.0})
        nest.Connect(
            self.attention,
            self.pop["vip"],
            "one_to_one",
            self._syn("ampa_basal", c.cue_ibias),
        )
        self.sst_tonic = nest.Create("poisson_generator", 1, {"rate": c.sst_tonic_rate})
        nest.Connect(
            self.sst_tonic,
            self.pop["sst"],
            "one_to_one",
            self._syn("ampa_basal", c.sst_tonic_ibias),
        )

    def _attach_recorders(self) -> None:
        for key, pop in self.pop.items():
            sr = nest.Create("spike_recorder")
            nest.Connect(pop, sr)
            self.spike_rec[key] = sr
        self.mm_pyr = nest.Create(
            "multimeter",
            {
                "interval": self.cfg.mm_interval,
                "record_from": ["Isoma_ca", "Iapical", "Ibasal", "Isoma_mem"],
            },
        )
        nest.Connect(self.mm_pyr, self.pop["pyr"])

    def set_pattern(self, pattern: tuple[int, ...]) -> None:
        assert self.input_gen is not None
        active = set(pattern)
        self.input_gen.set(
            [
                {"rate": self.cfg.rate_active if ch in active else 0.0}
                for ch in range(N_INPUT)
            ]
        )

    def present(self, label: str, pattern: tuple[int, ...], teacher_rate: float, attention: bool, t_ms: float) -> None:
        assert self.teacher is not None
        assert self.attention is not None
        t0 = float(nest.GetKernelStatus("biological_time"))
        self.set_pattern(pattern)
        self.teacher.set({"rate": float(teacher_rate)})
        self.attention.set({"rate": self.cfg.attention_rate if attention else 0.0})
        nest.Simulate(float(t_ms))
        t1 = float(nest.GetKernelStatus("biological_time"))
        self.phases.append((label, t0, t1))

    def run(self) -> Result:
        c = self.cfg
        for _ in range(c.n_iter):
            if c.a_warmup > 0.0:
                self.present("A warmup", tuple(), c.teacher_rate, True, c.a_warmup)
            self.present("A train", PATTERN_A, c.teacher_rate, True, c.t_train)
            self.present("B train", PATTERN_B, 0.0, True, c.t_train)
        if c.t_gap > 0.0:
            self.present("settle", tuple(), 0.0, False, c.t_gap)
        self.present("A test", PATTERN_A, 0.0, False, c.t_test)
        if c.t_gap > 0.0:
            self.present("settle", tuple(), 0.0, False, c.t_gap)
        self.present("B test", PATTERN_B, 0.0, False, c.t_test)
        return self.collect()

    def collect(self) -> Result:
        assert self.weight_rec is not None
        assert self.parrots is not None
        assert self.mm_pyr is not None
        pyr = self.pop["pyr"]
        parrot_ids = [int(p.get("global_id")) for p in self.parrots]
        weights = np.asarray(
            [
                float(np.atleast_1d(nest.GetConnections(self.parrots[i], pyr).get("w"))[0])
                for i in range(N_INPUT)
            ],
            dtype=float,
        )
        wr_ev = self.weight_rec.get("events")
        weight_times = np.asarray(wr_ev["times"], dtype=float)
        weight_senders = np.asarray(wr_ev["senders"], dtype=int)
        weight_values = np.asarray(wr_ev["weights"], dtype=float) / self.cfg.plastic_ibias

        spike_events = {}
        for key, sr in self.spike_rec.items():
            ev = sr.get("events")
            spike_events[key] = {
                "times": np.asarray(ev["times"], dtype=float),
                "senders": np.asarray(ev["senders"], dtype=int),
            }

        mm_ev = self.mm_pyr.get("events")
        pyr_trace = {
            "times": np.asarray(mm_ev["times"], dtype=float),
            "Isoma_ca": np.asarray(mm_ev["Isoma_ca"], dtype=float),
            "Iapical": np.asarray(mm_ev["Iapical"], dtype=float),
            "Ibasal": np.asarray(mm_ev["Ibasal"], dtype=float),
            "Isoma_mem": np.asarray(mm_ev["Isoma_mem"], dtype=float),
        }
        windows = {
            k: float(self.pop["pyr"][0].get(k))
            for k in (
                "k_ca_th_L_minus",
                "k_ca_th_H_minus",
                "k_ca_th_L_plus",
                "k_ca_th_H_plus",
            )
        }
        phase_map = {label: (t0, t1) for label, t0, t1 in self.phases}
        rate_a = mean_rate(spike_events["pyr"]["times"], *phase_map["A test"])
        rate_b = mean_rate(spike_events["pyr"]["times"], *phase_map["B test"])
        calcium_summary = summarize_calcium(pyr_trace, self.phases)
        return Result(
            cfg=self.cfg,
            rate_a=rate_a,
            rate_b=rate_b,
            margin=rate_a - rate_b,
            weights=weights,
            weight_times=weight_times,
            weight_senders=weight_senders,
            weight_values=weight_values,
            parrot_ids=parrot_ids,
            windows=windows,
            phases=list(self.phases),
            spike_events=spike_events,
            pyr_trace=pyr_trace,
            calcium_summary=calcium_summary,
        )


def mean_rate(spike_times: np.ndarray, t0: float, t1: float) -> float:
    return float(1e3 * np.sum((spike_times >= t0) & (spike_times < t1)) / (t1 - t0))


def summarize_calcium(trace: dict[str, np.ndarray], phases: list[tuple[str, float, float]]) -> dict[str, float]:
    t = trace["times"]
    ca = trace["Isoma_ca"]
    out: dict[str, float] = {}
    for label in ("A train", "B train", "A test", "B test"):
        matches = [(a, b) for lbl, a, b in phases if lbl == label]
        if not matches:
            continue
        a, b = matches[-1]
        m = (t >= a) & (t < b)
        key = label.lower().replace(" ", "_")
        out[f"{key}_mean"] = float(np.mean(ca[m])) if np.any(m) else float("nan")
        out[f"{key}_p95"] = float(np.percentile(ca[m], 95)) if np.any(m) else float("nan")
    return out


def binned_rate(spike_times: np.ndarray, t_end: float, bin_ms: float) -> tuple[np.ndarray, np.ndarray]:
    edges = np.arange(0.0, t_end + bin_ms, bin_ms)
    counts, _ = np.histogram(spike_times, bins=edges)
    return 0.5 * (edges[:-1] + edges[1:]), counts * 1e3 / bin_ms


def plot_result(res: Result, path: Path = OUT_FIG) -> None:
    cfg = res.cfg
    t_end = res.phases[-1][2]
    t_rate, r_pyr = binned_rate(res.spike_events["pyr"]["times"], t_end, cfg.bin_ms)
    _t_pv, r_pv = binned_rate(res.spike_events["pv"]["times"], t_end, cfg.bin_ms)
    _t_sst, r_sst = binned_rate(res.spike_events["sst"]["times"], t_end, cfg.bin_ms)
    _t_vip, r_vip = binned_rate(res.spike_events["vip"]["times"], t_end, cfg.bin_ms)

    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(
        3,
        2,
        width_ratios=[4.5, 1.1],
        height_ratios=[1.35, 1.25, 1.25],
        hspace=0.18,
        wspace=0.2,
    )
    ax_rate = fig.add_subplot(gs[0, 0])
    ax_ca = fig.add_subplot(gs[1, 0], sharex=ax_rate)
    ax_w = fig.add_subplot(gs[2, 0], sharex=ax_rate)
    ax_bar = fig.add_subplot(gs[:, 1])

    for label, t0, t1 in res.phases:
        if label.startswith("A"):
            color = COLORS["A"]
        elif label.startswith("B"):
            color = COLORS["B"]
        else:
            color = "#D5DBDB"
        alpha = 0.14 if "train" in label or "warmup" in label else 0.26
        for ax in (ax_rate, ax_ca, ax_w):
            ax.axvspan(t0 / 1e3, t1 / 1e3, color=color, alpha=alpha, lw=0)
        if "test" in label:
            ax_rate.text(
                (t0 + t1) / 2e3,
                1.02,
                label,
                transform=ax_rate.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#333333",
            )

    x_rate = t_rate / 1e3
    ax_rate.plot(x_rate, r_pyr, color=COLORS["pyr"], lw=2.0, label="PYR detector")
    ax_rate.plot(x_rate, r_pv, color=COLORS["pv"], lw=1.0, alpha=0.75, label="PV")
    ax_rate.plot(x_rate, r_sst, color=COLORS["sst"], lw=1.0, alpha=0.75, label="SST")
    ax_rate.plot(x_rate, r_vip, color=COLORS["vip"], lw=1.0, alpha=0.75, label="VIP")
    ax_rate.set_ylabel("rate (Hz)")
    ax_rate.set_title(
        f"Single full-motif A-detector: A={res.rate_a:.1f} Hz, "
        f"B={res.rate_b:.1f} Hz, margin={res.margin:.1f} Hz",
        fontsize=12,
        fontweight="bold",
    )
    ax_rate.legend(loc="upper right", ncol=4, fontsize=8)
    ax_rate.tick_params(labelbottom=False)

    t_ca = res.pyr_trace["times"] / 1e3
    ca = res.pyr_trace["Isoma_ca"]
    ax_ca.axhspan(
        res.windows["k_ca_th_L_minus"],
        res.windows["k_ca_th_H_minus"],
        color="#2980B9",
        alpha=0.12,
        label="LTD window",
    )
    ax_ca.axhspan(
        res.windows["k_ca_th_L_plus"],
        res.windows["k_ca_th_H_plus"],
        color="#E74C3C",
        alpha=0.14,
        label="LTP window",
    )
    ax_ca.plot(t_ca, ca, color=COLORS["ca"], lw=0.85)
    ax_ca.set_ylabel("PYR Isoma_ca")
    ax_ca.legend(loc="upper right", fontsize=8)
    ax_ca.tick_params(labelbottom=False)

    input_colors = [
        "#1E8449" if ch in (0, 1, 2) else "#B7950B" if ch in (3, 4) else "#C0392B"
        for ch in range(N_INPUT)
    ]
    for ch in range(N_INPUT):
        m = res.weight_senders == res.parrot_ids[ch]
        x = np.concatenate([[0.0], res.weight_times[m]]) / 1e3
        y = np.concatenate([[cfg.w0], res.weight_values[m]])
        ax_w.step(x, y, where="post", color=input_colors[ch], alpha=0.72, lw=1.0)
    ax_w.set_ylabel("plastic w")
    ax_w.set_xlabel("time (s)")
    ax_w.set_ylim(-0.6, 15.6)
    ax_w.set_yticks([0, 5, 10, 15])
    ax_w.set_xlim(0, t_end / 1e3)

    y = np.arange(N_INPUT)
    ax_bar.barh(y, res.weights, color=input_colors, height=0.62)
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([f"ch {i}" for i in range(N_INPUT)], fontsize=8)
    ax_bar.set_xlim(0, 15.8)
    ax_bar.set_xticks([0, 5, 10, 15])
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("final w")
    ax_bar.set_title("learned inputs", fontsize=10)
    for yi, v in zip(y, res.weights):
        ax_bar.text(min(v + 0.35, 15.45), yi, f"{v:.0f}", va="center", fontsize=8)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def run_config(cfg: Config) -> Result:
    res = SingleMotifDetector(cfg).build().run()
    if cfg.save_figure:
        plot_result(res)
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single full-motif A-detector")
    p.add_argument("--no-figure", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--n-iter", type=int, default=None)
    p.add_argument("--rate-active", type=float, default=None)
    p.add_argument("--t-train", type=float, default=None)
    p.add_argument("--t-test", type=float, default=None)
    p.add_argument("--a-warmup", type=float, default=None)
    p.add_argument("--t-gap", type=float, default=None)
    p.add_argument("--eta", type=float, default=None)
    p.add_argument("--eta-l", type=float, default=None)
    p.add_argument("--w0", type=int, default=None)
    p.add_argument("--bin-ms", type=float, default=None)
    p.add_argument("--mm-interval", type=float, default=None)
    p.add_argument("--plastic-ibias", type=float, default=None)
    p.add_argument("--teacher-ibias", type=float, default=None)
    p.add_argument("--ltd-low", type=float, default=None)
    p.add_argument("--ltd-high", type=float, default=None)
    p.add_argument("--ltp-low", type=float, default=None)
    p.add_argument("--ltp-high", type=float, default=None)
    p.add_argument("--iapical-low", type=float, default=None)
    p.add_argument("--teacher-rate", type=float, default=None)
    p.add_argument("--attention-rate", type=float, default=None)
    p.add_argument("--cue-ibias", type=float, default=None)
    p.add_argument("--sst-tonic-rate", type=float, default=None)
    p.add_argument("--sst-tonic-ibias", type=float, default=None)
    p.add_argument("--pyr-pv-ibias", type=float, default=None)
    p.add_argument("--pv-pyr-ibias", type=float, default=None)
    p.add_argument("--pyr-sst-ibias", type=float, default=None)
    p.add_argument("--sst-pyr-ibias", type=float, default=None)
    p.add_argument("--vip-sst-ibias", type=float, default=None)
    return p.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config(save_figure=not args.no_figure)
    updates = {}
    for field in cfg.__dataclass_fields__:
        if hasattr(args, field) and getattr(args, field) is not None:
            updates[field] = getattr(args, field)
    return replace(cfg, **updates)


def main() -> None:
    cfg = config_from_args(parse_args())
    res = run_config(cfg)
    print(
        "final test rates: "
        f"rate_A={res.rate_a:.1f} Hz  "
        f"rate_B={res.rate_b:.1f} Hz  "
        f"margin={res.margin:.1f} Hz"
    )
    print("final weights:", np.array2string(res.weights, precision=1, separator=", "))
    print(
        "calcium means: "
        f"A_train={res.calcium_summary.get('a_train_mean', float('nan')):.1f}, "
        f"B_train={res.calcium_summary.get('b_train_mean', float('nan')):.1f}, "
        f"A_test={res.calcium_summary.get('a_test_mean', float('nan')):.1f}, "
        f"B_test={res.calcium_summary.get('b_test_mean', float('nan')):.1f}"
    )
    print(
        "calcium p95: "
        f"A_train={res.calcium_summary.get('a_train_p95', float('nan')):.1f}, "
        f"B_train={res.calcium_summary.get('b_train_p95', float('nan')):.1f}, "
        f"A_test={res.calcium_summary.get('a_test_p95', float('nan')):.1f}, "
        f"B_test={res.calcium_summary.get('b_test_p95', float('nan')):.1f}"
    )
    print(
        "calcium windows: "
        f"LTD=[{res.windows['k_ca_th_L_minus']:.0f}, {res.windows['k_ca_th_H_minus']:.0f}], "
        f"LTP=[{res.windows['k_ca_th_L_plus']:.0f}, {res.windows['k_ca_th_H_plus']:.0f}]"
    )
    if cfg.save_figure:
        print("saved", OUT_FIG)


if __name__ == "__main__":
    main()
