"""Load real EMG recorded with MyoGestic into the features the decoder expects.

Each recording is a ``*.session.zip`` written by MyoGestic: an ``emg.zarr`` array
(samples x channels, int32), a ``labels.json`` holding the ``class_index`` of the
gesture that was held, and a ``meta.json`` with the stream description. One session
is one sustained gesture, so its class label applies to every window in it.

The decoder consumes one RMS value per channel per window, so the pipeline here is
the standard one: band-pass, sliding window, per-channel RMS.

Sessions -- not windows -- are the unit of the train/test split (see
:func:`session_split`). Windows cut from a single recording are strongly correlated;
splitting across them leaks the test set into training and inflates accuracy.
"""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from dataclasses import dataclass

import numpy as np

# The rest-vs-fist recordings made for this project, on the 8-channel bracelet.
# ("Galvani ML" sessions in the same folder are a different, 4-gesture task.)
NEUROMORPHIC_APPS = (
    "Neuromorphic — bracelet rest vs fist",
    "Neuromorphic — rest vs fist",
)
DEFAULT_ROOT = os.path.expanduser("~/code/myogestic-galvani/sessions")
N_CHANNELS = 8


@dataclass
class Session:
    """One recording: a sustained gesture on all channels."""

    name: str
    emg: np.ndarray  # (n_samples, n_channels) float, DC removed
    label: int  # 0 = rest, 1 = fist
    fs: float


def load_session(path: str) -> Session | None:
    """Read one ``*.session.zip``. Returns None if it is not an 8-channel rest/fist run."""
    import zarr

    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("meta.json"))
        labels = json.loads(z.read("labels.json"))
        stream = meta["streams"]["emg"]
        if (
            meta.get("app_name") not in NEUROMORPHIC_APPS
            or stream["n_channels"] != N_CHANNELS
            or not labels
        ):
            return None
        label = int(labels[0]["class_index"])
        if label not in (0, 1):
            return None
        with tempfile.TemporaryDirectory() as tmp:
            z.extractall(tmp)
            emg = np.asarray(zarr.open(os.path.join(tmp, "emg.zarr"), mode="r")[:])

    emg = emg.astype(float)
    return Session(
        name=os.path.basename(path),
        emg=emg - emg.mean(axis=0),  # drop the DC offset
        label=label,
        fs=float(stream["fs"]),
    )


def load_sessions(root: str = DEFAULT_ROOT) -> list[Session]:
    """Every 8-channel rest/fist recording under ``root``, in chronological order."""
    out = []
    for name in sorted(os.listdir(root)):
        if not name.endswith(".session.zip"):
            continue
        session = load_session(os.path.join(root, name))
        if session is not None:
            out.append(session)
    return out


def bandpass(x: np.ndarray, fs: float, low: float = 20.0, high: float = 450.0) -> np.ndarray:
    """4th-order Butterworth band-pass, zero-phase. The usual surface-EMG band."""
    from scipy.signal import butter, sosfiltfilt

    nyq = fs / 2.0
    sos = butter(4, [low / nyq, min(high / nyq, 0.99)], btype="band", output="sos")
    return sosfiltfilt(sos, x, axis=0)


def rms_windows(
    session: Session,
    win_ms: float = 150.0,
    overlap: float = 0.5,
    skip_s: float = 0.3,
) -> np.ndarray:
    """Sliding-window per-channel RMS -> (n_windows, n_channels).

    ``skip_s`` discards the start of the recording, where the subject is still
    ramping into the gesture and the label does not yet describe the signal.
    """
    x = bandpass(session.emg, session.fs)
    x = x[int(skip_s * session.fs) :]

    win = int(win_ms * 1e-3 * session.fs)
    step = max(1, int(win * (1.0 - overlap)))
    if len(x) < win:
        return np.empty((0, x.shape[1]))

    starts = range(0, len(x) - win + 1, step)
    return np.stack([np.sqrt((x[s : s + win] ** 2).mean(axis=0)) for s in starts])


def load_dataset(
    root: str = DEFAULT_ROOT, **window_kw
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All recordings as ``(X, y, groups)``.

    ``X`` is (n_windows, 8) RMS features, ``y`` the gesture (0 rest / 1 fist), and
    ``groups`` the index of the session each window came from -- pass it to
    :func:`session_split`.
    """
    X, y, groups = [], [], []
    for i, session in enumerate(load_sessions(root)):
        feats = rms_windows(session, **window_kw)
        if not len(feats):
            continue
        X.append(feats)
        y.append(np.full(len(feats), session.label))
        groups.append(np.full(len(feats), i))
    if not X:
        raise RuntimeError(f"no usable rest/fist sessions under {root}")
    return np.concatenate(X), np.concatenate(y), np.concatenate(groups)


def fit_channel_scale(X_train: np.ndarray, percentile: float = 95.0) -> np.ndarray:
    """Per-channel gain, estimated on the training windows only.

    Electrodes do not share a gain: on this bracelet channel 0 sits at an RMS of ~10 in
    both rest and fist -- it carries no class information but, being an order of magnitude
    larger than every other channel, it dominates any encoding that compares channels
    within a window. Dividing each channel by its own training-set 95th percentile puts
    them on a common scale, after which an uninformative channel is merely *shared*
    between the classes rather than overwhelming, and the learning rule can drive it to an
    intermediate weight the way it does any other uninformative input.
    """
    return np.maximum(np.percentile(X_train, percentile, axis=0), 1e-9)


def session_split(
    y: np.ndarray, groups: np.ndarray, test_frac: float = 0.3, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split whole sessions into train/test, keeping both classes on each side.

    Returns boolean masks over the windows. Splitting by session rather than by
    window is what keeps the test score honest.
    """
    rng = np.random.default_rng(seed)
    test_sessions: list[int] = []
    for label in (0, 1):
        # sessions carrying this label, deduplicated, order-stable
        sessions = np.unique(groups[y == label])
        n_test = max(1, int(round(test_frac * len(sessions))))
        test_sessions += rng.permutation(sessions)[:n_test].tolist()

    test = np.isin(groups, test_sessions)
    return ~test, test
