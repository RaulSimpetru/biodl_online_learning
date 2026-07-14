"""Neuromorphic EMG decoder: rest vs fist, on real bracelet recordings.

Drives the spiking two-column classifier (``biodl.network.ClassifierNetwork``, wrapped as
``biodl.decoder.NeuromorphicClassifier``) with EMG recorded through MyoGestic on the
8-channel Galvani bracelet -- the sessions in ``biodl.emg_data.DEFAULT_ROOT``.

What this measures, and why it is set up this way:

1. **Sessions, not windows, are split.** Windows cut from one recording are strongly
   correlated; a window-level split leaks and reports ~0.99 where the honest number is
   ~0.89. A logistic-regression baseline on the same splits bounds what the features hold.

2. **Weight initialisation is separated from encoding.** The original code tied them
   together: asking for rate-coding silently also asked for ``template_init``, which writes
   the class-mean pattern straight into the weights so that *no plasticity runs at all*.
   Here the encoding is held fixed and only the initialisation changes, so the comparison
   isolates what the three-factor delta rule contributes:

     template : weights set analytically from the class means. No learning.
     delta    : weights randomly initialised, then trained by the local three-factor rule.

3. **The weight panel is the actual result.** The delta rule does not learn this task, and
   the learned weight matrices show exactly why -- see ``weight_collapse()`` below and the
   discussion in the report.

Run:  python experiments/emg_rest_fist.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from biodl.decoder import NeuromorphicClassifier  # noqa: E402
from biodl.emg_data import fit_channel_scale, load_dataset, session_split  # noqa: E402

N_CH = 8  # Galvani bracelet
SEEDS = (1, 2, 3, 4, 5)
EPOCHS = 6
TEST_FRAC = 0.3
# Every prediction is its own nest.Simulate() call and they get slower as the biological
# clock advances, so scoring all ~320 test windows per seed dominates the runtime. A
# stratified subsample of 80 leaves a standard error of ~3 points near an accuracy of 0.9,
# well under the spread across seeds.
MAX_TEST = 80
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")

# Encoding is held fixed; only the initialisation differs.
CONDITIONS = {
    "template": (True, "template init\n(no learning)"),
    "delta": (False, "three-factor\ndelta rule"),
}


def subsample(y, te, seed, cap=MAX_TEST):
    """Stratified subsample of the test windows, preserving the class balance."""
    idx = np.flatnonzero(te)
    if len(idx) <= cap:
        return idx
    rng = np.random.default_rng(seed)
    out = []
    for label in (0, 1):
        pool = idx[y[idx] == label]
        take = max(1, round(cap * len(pool) / len(idx)))
        out.append(rng.permutation(pool)[:take])
    return np.sort(np.concatenate(out))


def linear_baseline(X, y, tr, te):
    """How separable the features are at all, on the same split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return clf.fit(X[tr], y[tr]).score(X[te], y[te])


def evaluate(X, y, tr, test_idx, template_init, seed):
    """Fit on the training sessions, score the test windows. One simulation pass."""
    clf = NeuromorphicClassifier(
        n_features=N_CH, n_pyr=4, epochs=EPOCHS, encode="rate",
        template_init=template_init, seed=seed,
    )
    clf.fit(X[tr], y[tr])
    # predict_proba once; derive the labels from it, so the figure and the accuracy
    # describe the same stochastic run (they did not, previously).
    proba = clf.predict_proba(X[test_idx])
    pred = (proba[:, 1] > 0.5).astype(int)
    return float(np.mean(pred == y[test_idx])), proba


def weight_collapse(X, y, tr, seed=1):
    """Train the two columns with the delta rule and return the weights before/after.

    Run directly on the network rather than through the decoder, because the weight matrices
    are what we want to look at. The rule discriminates by potentiating inputs unique to the
    taught class and depressing those unique to the other, which needs *both* classes to own
    some inputs. A fist owns channels 2-7; rest owns nothing, because rest is the absence of
    muscle activity rather than a pattern of it. So the rest column has nothing to potentiate
    that fist does not drive harder, and the weights run to the 4-bit rails instead of forming
    a code -- while channels the encoder leaves silent never update at all, since the update
    dw_i = delta(t_i) only fires at that synapse's own presynaptic spikes.
    """
    from biodl.network import ClassifierNetwork, Fig2Config
    from biodl.sim import reset

    rate_scale = max(float(np.percentile(X[tr][X[tr] > 0], 75)), 1e-12)

    def enc(v):
        return np.clip(np.clip(v - np.median(v), 0, None) / rate_scale * 50.0, 0, 50.0)

    rest = enc(X[tr][y[tr] == 0].mean(0))
    fist = enc(X[tr][y[tr] == 1].mean(0))

    reset(seed=seed)
    cfg = Fig2Config(n_input=N_CH, n_pyr=4, seed=seed)
    net = ClassifierNetwork(cfg).build().randomize_input_weights(seed=seed)
    before = {c: net.weight_matrix(c).mean(1).copy() for c in ("A", "B")}
    for _ in range(EPOCHS):
        net.present(rates=rest, teacher="A", t=cfg.t_present)
        net.present(rates=fist, teacher="B", t=cfg.t_present)
    after = {c: net.weight_matrix(c).mean(1).copy() for c in ("A", "B")}
    return before, after


def main():
    X, y, groups = load_dataset()
    print(f"real bracelet EMG: {X.shape[0]} windows x {X.shape[1]} ch, "
          f"rest={np.sum(y == 0)} fist={np.sum(y == 1)}, "
          f"{len(np.unique(groups))} sessions\n")

    results = {k: [] for k in CONDITIONS}
    results["linear"] = []
    keep = None
    for seed in SEEDS:
        tr, te = session_split(y, groups, test_frac=TEST_FRAC, seed=seed)
        test_idx = subsample(y, te, seed)
        # Put the channels on a common scale, fitted on the training sessions only:
        # channel 0 sits at RMS ~10 in both classes and would otherwise dominate.
        Xn = X / fit_channel_scale(X[tr])
        row = {}
        for key, (template_init, _) in CONDITIONS.items():
            acc, proba = evaluate(Xn, y, tr, test_idx, template_init, seed)
            results[key].append(acc)
            row[key] = acc
            if seed == SEEDS[0] and key == "template":
                keep = (proba, y[test_idx])
        results["linear"].append(linear_baseline(Xn, y, tr, te))
        print("seed {}: {}  linear={:.3f}".format(
            seed, "  ".join(f"{k}={v:.3f}" for k, v in row.items()),
            results["linear"][-1]), flush=True)

    print()
    summary = {}
    labels = {k: v[1].replace("\n", " ") for k, v in CONDITIONS.items()}
    labels["linear"] = "logistic regression (baseline)"
    for k in list(CONDITIONS) + ["linear"]:
        a = np.array(results[k])
        summary[k] = (a.mean(), a.std())
        print(f"{labels[k]:32s}: {a.mean():.3f} +/- {a.std():.3f}")

    tr, _ = session_split(y, groups, test_frac=TEST_FRAC, seed=SEEDS[0])
    Xn = X / fit_channel_scale(X[tr])
    before, after = weight_collapse(Xn, y, tr, seed=SEEDS[0])
    print(f"\ndelta-rule weights, column A (rest): {np.array2string(before['A'], precision=1)}"
          f" -> {np.array2string(after['A'], precision=1)}")
    print(f"delta-rule weights, column B (fist): {np.array2string(before['B'], precision=1)}"
          f" -> {np.array2string(after['B'], precision=1)}")

    # ---- figure ----
    fig, (ax_emg, ax_w, ax_bar) = plt.subplots(1, 3, figsize=(15, 4.2),
                                               gridspec_kw={"width_ratios": [1.1, 1.2, 1.0]})
    ch = np.arange(N_CH)
    Xp = X / fit_channel_scale(X)
    ax_emg.bar(ch - 0.2, Xp[y == 0].mean(0), 0.4, color="#2874A6", label="rest")
    ax_emg.bar(ch + 0.2, Xp[y == 1].mean(0), 0.4, color="#C0392B", label="fist")
    ax_emg.set_xlabel("EMG channel")
    ax_emg.set_ylabel("mean normalised RMS")
    ax_emg.set_title("Channels 2-7 are near-unique to FIST;\nREST has no channel of its own", fontsize=10)
    ax_emg.legend(fontsize=9)

    ax_w.plot(ch, after["A"], "-o", color="#2874A6", lw=2, label="column A (rest), trained")
    ax_w.plot(ch, after["B"], "-o", color="#C0392B", lw=2, label="column B (fist), trained")
    ax_w.plot(ch, before["A"], ":", color="#2874A6", lw=1.2, label="column A, random init")
    ax_w.plot(ch, before["B"], ":", color="#C0392B", lw=1.2, label="column B, random init")
    ax_w.axhline(15, color="grey", ls="--", lw=0.8)
    ax_w.axhline(0, color="grey", ls="--", lw=0.8)
    ax_w.set_ylim(-1, 16)
    ax_w.set_xlabel("EMG channel")
    ax_w.set_ylabel("mean plastic weight $w \\in [0,15]$")
    ax_w.set_title("Weights that move go to the 4-bit rails;\nothers never update at all", fontsize=10)
    ax_w.legend(fontsize=7)

    keys = list(CONDITIONS) + ["linear"]
    names = [CONDITIONS[k][1] if k in CONDITIONS else "logistic\nregression" for k in keys]
    means = [summary[k][0] for k in keys]
    sds = [summary[k][1] for k in keys]
    ax_bar.bar(names, means, yerr=sds, capsize=4, color=["#AAB7B8", "#C0392B", "#2874A6"])
    ax_bar.axhline(0.5, color="grey", ls="--", lw=1, label="chance")
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_ylabel("test accuracy")
    ax_bar.tick_params(axis="x", labelsize=8)
    ax_bar.set_title(f"Session-split, {len(SEEDS)} seeds (mean±sd)", fontsize=10)
    ax_bar.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "emg_rest_fist.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print("\nsaved", out)


if __name__ == "__main__":
    main()
