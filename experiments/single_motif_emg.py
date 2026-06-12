"""Single-motif EMG decoder demo: rest vs fist (synthetic, no hardware).

Run:
    /Users/oj98yqyk/code/workshop/.venv/bin/python experiments/single_motif_emg.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/workshop-exp-mpl")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from biodl.single_motif import SingleMotifClassifier  # noqa: E402
from experiments.emg_rest_fist import N_CH, synthetic_emg  # noqa: E402


def main() -> None:
    Xtr, ytr = synthetic_emg(n_per_class=8, seed=1)
    Xte, yte = synthetic_emg(n_per_class=6, seed=99)

    clf = SingleMotifClassifier(n_features=N_CH)
    print("training single-motif decoder on rest vs fist ...")
    clf.fit(Xtr, ytr)

    rates = []
    for x in Xte:
        clf.predict_proba(x.reshape(1, -1))
        rates.append(clf.last_rate)
    rates = np.asarray(rates, dtype=float)
    pred = (rates < clf.threshold_).astype(int)
    acc = float(np.mean(pred == yte))

    rest_rate = float(np.mean(rates[yte == 0]))
    fist_rate = float(np.mean(rates[yte == 1]))
    print(f"test accuracy: {acc:.0%}  ({np.sum(pred == yte)}/{len(yte)})")
    print(f"mean rest PYR rate: {rest_rate:.1f} Hz")
    print(f"mean fist PYR rate: {fist_rate:.1f} Hz")
    print(f"threshold: {clf.threshold_:.1f} Hz")
    print(f"training rates: rest={clf.train_rest_rate_:.1f} Hz  fist={clf.train_fist_rate_:.1f} Hz")


if __name__ == "__main__":
    main()
