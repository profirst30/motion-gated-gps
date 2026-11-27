"""Train the detectors, replay the test subjects, write results/results.json.

python -m src.run
"""
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

from . import detect, energy, policy
from .har import STATES, STEP_S, load

ROOT = Path(__file__).resolve().parents[1]
PERIOD_S = 60            # position refresh while moving, same for every schedule
SLOW_PERIOD_S = 15 * 60  # a cheaper fixed schedule, for comparison
K_ON, K_OFF = 2, 3       # debounce: 2 windows (2.6 s) to start, 3 windows (3.8 s) to stop
PROFILE = {"episodes_per_day": 8, "moving_hours_per_day": 2.0}  # assumption, editable on the demo page
STEDGEAI = Path("C:/ST/STEdgeAI/3.0/Utilities/windows/stedgeai.exe")


def binary(pred_state):
    return np.asarray(pred_state) > 0


def bacc(pred, true):
    return float((pred[true].mean() + (~pred[~true]).mean()) / 2)


def stedgeai_report(model_path):
    """Flash, RAM and MACC from `stedgeai analyze` (no board needed). None if absent."""
    if not STEDGEAI.exists():
        return None
    out = ROOT / "results" / "stedgeai"
    p = subprocess.run([str(STEDGEAI), "analyze", "-m", str(model_path), "--target", "stm32",
                        "-o", str(out), "-w", str(out / "ws")], capture_output=True, text=True)
    txt = "\n".join(l for l in p.stdout.splitlines() if l.strip() and "PASS:" not in l)
    (ROOT / "results" / "stedgeai_analyze.txt").write_text(txt, encoding="utf-8")
    rep = {}
    for line in txt.splitlines():
        s = line.strip()
        for key in ("macc", "weights (ro)", "activations (rw)", "ram (total)"):
            if s.startswith(key) and ":" in s:
                rep[key] = s.split(":", 1)[1].strip()
        if s.startswith("TOTAL"):  # model + runtime, from the "Summary" table
            flash, ram = s.split()[1:3]
            rep["total_flash_bytes"], rep["total_ram_bytes"] = int(flash.replace(",", "")), int(ram.replace(",", ""))
    return rep or {"error": txt[-500:]}


def day_reports(p, rates):
    """Reports per day of a motion-gated schedule for the usage profile."""
    still_h = 24 - p["moving_hours_per_day"]
    per_episode = 2 + (p["moving_hours_per_day"] * 3600 / p["episodes_per_day"]) // PERIOD_S
    return p["episodes_per_day"] * per_episode + rates["false_starts_per_still_hour"] * still_h * 2


def main():
    xtr, ytr, _ = load("train")
    xte, yte, ste = load("test")
    mtr, mte = ytr > 0, yte > 0

    # 1. threshold on the std of |a|, the kind of rule an accelerometer wake-up interrupt applies
    ftr, fte = detect.magnitude_std(xtr), detect.magnitude_std(xte)
    thr = detect.fit_threshold(ftr, mtr)
    p_thr = fte > thr

    # 2. tiny CNN, 3 states, INT8
    cnn = detect.build_cnn(xtr.shape[1])
    cnn.fit(xtr, ytr, epochs=40, batch_size=64, validation_split=0.1, verbose=0)
    fp32_state = cnn.predict(xte, verbose=0).argmax(1)
    tfl = detect.to_int8_tflite(cnn, xtr[::10])
    (ROOT / "models").mkdir(exist_ok=True)
    mpath = ROOT / "models" / "motion_int8.tflite"
    mpath.write_bytes(tfl)
    run = detect.Int8Runner(tfl)
    int8_state = run.predict(xte)
    p_cnn = binary(int8_state)

    conf = np.zeros((3, 3), int)
    for t, q in zip(yte, int8_state):
        conf[t, q] += 1

    detectors = {
        "threshold": {"balanced_accuracy": bacc(p_thr, mte), "threshold_g": thr},
        "cnn_fp32": {"balanced_accuracy": bacc(binary(fp32_state), mte),
                     "accuracy_3_states": float((fp32_state == yte).mean())},
        "cnn_int8": {"balanced_accuracy": bacc(p_cnn, mte),
                     "accuracy_3_states": float((int8_state == yte).mean()),
                     "stairs_recall": float(conf[2, 2] / conf[2].sum()),
                     "confusion_3_states": conf.tolist(),
                     "parameters": int(cnn.count_params()),
                     "tflite_bytes": len(tfl),
                     "pc_latency_us_median": run.latency_us(xte[0]),
                     "stedgeai": stedgeai_report(mpath)},
    }

    # 3. replay the test subjects as one timeline
    n = len(mte)
    steps, slow = round(PERIOD_S / STEP_S), round(SLOW_PERIOD_S / STEP_S)
    still_h = (~mte).sum() * STEP_S / 3600
    schedules = {
        f"fixed every {PERIOD_S} s": policy.periodic(n, steps),
        f"fixed every {SLOW_PERIOD_S // 60} min": policy.periodic(n, slow),
    }
    rates = {}
    for name, pred in (("threshold", p_thr), ("cnn_int8", p_cnn), ("oracle", mte)):
        fixes, starts = policy.gated(pred, K_ON, K_OFF, steps)
        schedules[f"motion-gated ({name})"] = fixes
        fs = int((~mte[starts]).sum())
        rates[name] = {"false_starts": fs, "false_starts_per_still_hour": fs / still_h}
    replay = {k: policy.score(v, mte, STEP_S) for k, v in schedules.items()}

    # 4. energy for an assumed day
    rep = {sf: energy.report_j(sf) for sf in (7, 12)}
    acc = energy.accelerometer_j_per_day()
    day = {}
    for sf in (7, 12):
        row = {f"fixed every {PERIOD_S} s": 86400 / PERIOD_S * rep[sf],
               f"fixed every {SLOW_PERIOD_S // 60} min": 86400 / SLOW_PERIOD_S * rep[sf]}
        for name in ("threshold", "cnn_int8"):
            row[f"motion-gated ({name})"] = day_reports(PROFILE, rates[name]) * rep[sf] + acc
        day[f"SF{sf}"] = {k: round(v, 2) for k, v in row.items()}

    res = {
        "data": {"train_windows": int(len(ytr)), "test_windows": n, "test_subjects": int(len(set(ste))),
                 "test_minutes": round(n * STEP_S / 60, 1), "test_still_hours": round(still_h, 3),
                 "states": STATES, "rate_hz": 25, "window_s": 2.56, "step_s": STEP_S},
        "settings": {"period_s": PERIOD_S, "slow_period_s": SLOW_PERIOD_S, "k_on": K_ON, "k_off": K_OFF,
                     "profile": PROFILE, "fix_payload_bytes": energy.FIX_PAYLOAD_BYTES},
        "detectors": detectors,
        "replay": replay,
        "gating_rates": rates,
        "energy": {"gnss_fix_mj_hot": energy.gnss_fix_j() * 1e3, "gnss_fix_mj_cold": energy.gnss_fix_j(energy.TTFF_COLD_S) * 1e3,
                   "uplink_mj": {f"SF{sf}": energy.uplink_j(sf) * 1e3 for sf in (7, 12)},
                   "report_mj": {f"SF{sf}": rep[sf] * 1e3 for sf in (7, 12)},
                   "accelerometer_j_per_day": acc,
                   "joules_per_day": day},
        "machine": {"cpu": platform.processor(), "python": platform.python_version()},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    txt = json.dumps(res, indent=2)
    (ROOT / "results" / "results.json").write_text(txt, encoding="utf-8")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "results.json").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
