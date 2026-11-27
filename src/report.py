"""Write the result tables of results/results.json into README.md, between the markers.

python -m src.report
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A, B = "<!-- results -->", "<!-- /results -->"


def tables(r):
    d, rp, e = r["detectors"], r["replay"], r["energy"]
    c = d["cnn_int8"]
    st = c["stedgeai"] or {}
    out = ["| detector | moving vs still (balanced accuracy) | 3 states (accuracy) | size | runs where |",
           "|---|---:|---:|---|---|",
           f"| threshold on std of \\|a\\| ({d['threshold']['threshold_g']:.3f} g) | {d['threshold']['balanced_accuracy']:.1%} | n/a | 1 number | in the accelerometer (wake-up interrupt) |",
           f"| CNN FP32 | {d['cnn_fp32']['balanced_accuracy']:.1%} | {d['cnn_fp32']['accuracy_3_states']:.1%} | {c['parameters']} parameters | MCU |",
           f"| CNN INT8 | {c['balanced_accuracy']:.1%} | {c['accuracy_3_states']:.1%} (stairs recall {c['stairs_recall']:.1%}) | {c['tflite_bytes']:,} B TFLite; {st.get('total_flash_bytes', 0):,} B flash, {st.get('total_ram_bytes', 0):,} B RAM with runtime (STEdgeAI) | MCU, {st.get('macc', '?')} MACC per window |",
           "",
           f"Replay of the {r['data']['test_subjects']} test subjects ({r['data']['test_minutes']} min, {rp['fixed every 60 s']['episodes']} motion episodes):",
           "",
           "| schedule | fixes | of which while still | episodes with a fix | median delay to first fix | p95 age of the position while moving |",
           "|---|---:|---:|---:|---:|---:|"]
    for k, v in rp.items():
        delay = "n/a" if v["median_delay_s"] is None else f"{v['median_delay_s']:.1f} s"
        out.append(f"| {k} | {v['fixes']} | {v['fixes_while_still']} | {v['episodes_with_fix']}/{v['episodes']} | {delay} | {v['p95_staleness_s']:.0f} s |")
    p = r["settings"]["profile"]
    out += ["",
            f"Energy per position report: GNSS hot fix {e['gnss_fix_mj_hot']:.1f} mJ (cold {e['gnss_fix_mj_cold']:.0f} mJ) + uplink {e['uplink_mj']['SF7']:.1f} mJ at SF7 or {e['uplink_mj']['SF12']:.1f} mJ at SF12.",
            "",
            f"Joules per day for an assumed day of {p['episodes_per_day']} trips totalling {p['moving_hours_per_day']} h (hot fixes; accelerometer included for the gated schedules):",
            "",
            "| schedule | SF7 | SF12 |", "|---|---:|---:|"]
    for k in e["joules_per_day"]["SF7"]:
        out.append(f"| {k} | {e['joules_per_day']['SF7'][k]:.2f} J | {e['joules_per_day']['SF12'][k]:.2f} J |")
    return "\n".join(out)


def main():
    r = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
    p = ROOT / "README.md"
    t = p.read_text(encoding="utf-8")
    i, j = t.index(A) + len(A), t.index(B)
    p.write_text(t[:i] + "\n" + tables(r) + "\n" + t[j:], encoding="utf-8")


if __name__ == "__main__":
    main()
