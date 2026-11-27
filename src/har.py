"""Load the UCI HAR raw accelerometer windows and map them to tracker states."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data" / "UCI HAR Dataset"
STEP_S = 1.28           # windows are 2.56 s long with 50 % overlap
STATES = ("still", "walking", "stairs")
# HAR labels: 1 walking, 2 upstairs, 3 downstairs, 4 sitting, 5 standing, 6 laying
TO_STATE = {1: 1, 2: 2, 3: 2, 4: 0, 5: 0, 6: 0}


def load(split, decimate=2):
    """Return x (n, 128/decimate, 3) in g, state (n,), subject (n,).

    decimate=2 turns the 50 Hz recording into 25 Hz, a cheaper accelerometer rate.
    """
    d = ROOT / split
    x = np.stack([np.loadtxt(d / "Inertial Signals" / f"total_acc_{a}_{split}.txt", dtype=np.float32)
                  for a in "xyz"], axis=-1)[:, ::decimate]
    y = np.loadtxt(d / f"y_{split}.txt", dtype=int)
    s = np.loadtxt(d / f"subject_{split}.txt", dtype=int)
    return x, np.vectorize(TO_STATE.get)(y), s
