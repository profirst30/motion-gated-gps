"""When to switch the GNSS receiver on: fixed period versus motion gating.

Every function works on a timeline of windows spaced STEP_S apart.
`moving` arrays are booleans, one per window.
"""
import numpy as np


def periodic(n, period_steps):
    """Indices of the windows where a fixed-period schedule takes a fix."""
    return np.arange(0, n, period_steps)


def gated(moving_pred, k_on, k_off, period_steps):
    """Fix on motion start, every period while moving, and once on motion end.

    Motion starts after k_on moving predictions in a row and ends after k_off
    still predictions in a row (debounce). Nothing is sent while still.
    Returns the fix indices and the indices where a start was declared.
    """
    fixes, starts = [], []
    moving, run_on, run_off, last = False, 0, 0, None
    for i, m in enumerate(moving_pred):
        run_on, run_off = (run_on + 1, 0) if m else (0, run_off + 1)
        if not moving and run_on >= k_on:
            moving, last = True, i
            fixes.append(i); starts.append(i)
        elif moving and run_off >= k_off:
            moving = False
            fixes.append(i)
        elif moving and m and i - last >= period_steps:  # no periodic fix while a stop is being confirmed
            last = i
            fixes.append(i)
    return np.array(fixes, int), np.array(starts, int)


def episodes(moving_true):
    """(start, end) index pairs of the true motion episodes, end excluded."""
    m = np.r_[False, np.asarray(moving_true, bool), False].astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def score(fixes, moving_true, step_s):
    """What a schedule costs and what it misses, against the true motion."""
    moving_true = np.asarray(moving_true, bool)
    fixes = np.asarray(fixes, int)
    eps = episodes(moving_true)
    delays, covered = [], 0
    for a, b in eps:
        inside = fixes[(fixes >= a) & (fixes < b)]
        if len(inside):
            covered += 1
            delays.append((inside[0] - a) * step_s)
    # staleness: for each moving window, time since the last fix (inf if none yet)
    last, stale = -np.inf, []
    fx = set(fixes.tolist())
    for i, m in enumerate(moving_true):
        if i in fx:
            last = i
        if m:
            stale.append((i - last) * step_s)
    stale = np.array(stale)
    return {
        "fixes": int(len(fixes)),
        "fixes_while_still": int((~moving_true[fixes]).sum()) if len(fixes) else 0,
        "episodes": len(eps),
        "episodes_with_fix": covered,
        "median_delay_s": float(np.median(delays)) if delays else None,
        "p95_staleness_s": float(np.percentile(stale[np.isfinite(stale)], 95)) if np.isfinite(stale).any() else None,
    }
