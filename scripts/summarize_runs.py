"""Summarize the P2 (and P1) JSON reports into a comparison table."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


for phase, key in [("p1", "err_wr_p95"), ("p2", "err_wr_p95")]:
    files = sorted(glob.glob(os.path.join(RUNS, phase, "*.json")))
    if not files:
        print(f"[{phase}] no reports")
        continue
    print(f"\n=== {phase} ===")
    for fp in files:
        r = load(fp)
        mode = r.get("mode", "?")
        if phase == "p1":
            print(f"  {mode:12s} err wr p95 {r['err_wr_p95']:.2e}  "
                  f"err g abs p95 {r['err_g_abs_p95']:.2e}  "
                  f"resid p50 {r['resid_p50']:.2e}  "
                  f"polish p95 {r['polish_shift_p95']:.2e} ({r['polish_converged']})")
        else:
            print(f"  {mode:12s} err wr p95 {r['err_wr_p95']:.2e}  "
                  f"err g abs p95 {r['err_g_abs_p95']:.2e}  "
                  f"resid p50 {r['resid_p50']:.2e}  "
                  f"polish p95 {r['polish_shift_p95']:.2e} ({r['polish_converged']})")
