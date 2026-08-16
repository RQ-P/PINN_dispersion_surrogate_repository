"""Aggregate multi-seed JSONs into mean+-std tables (ASCII output)."""

import json
import os
import statistics as st

ROOT = os.path.join(os.path.dirname(__file__), "..", "runs")


def load(phase, mode, seed, branch=None):
    p = os.path.join(ROOT, phase, f"{phase}_{mode}_seed{seed}.json")
    with open(p, encoding="utf-8") as f:
        j = json.load(f)
    if branch is None:
        return j["final"]["err_wr_p95"] if "final" in j else j["err_wr_p95"]
    return j[branch]["err_wr_p95"]


def agg(vals):
    good = [v for v in vals if v == v]
    if not good:
        return "no-converged-runs"
    if len(good) < 2:
        return f"single seed {good[0]:.3e} (others diverged); seeds: " + \
            ", ".join("NaN" if v != v else f"{v:.3e}" for v in vals)
    return f"mean {st.mean(good):.3e} +- {st.stdev(good):.3e}  (seeds: " + \
           ", ".join("NaN" if v != v else f"{v:.3e}" for v in vals) + ")"


print("== P1 wr_p95 ==")
for m in ("supervised", "physics", "curriculum"):
    vals = [load("p1", m, s) for s in (0, 1, 2)]
    print(f"  {m:10s}: {agg(vals)}")

print("== P2 wr_p95 ==")
for m in ("supervised", "physics", "curriculum"):
    vals = [load("p2", m, s) for s in (0, 1, 2)]
    print(f"  {m:10s}: {agg(vals)}")

print("== P3 wr_p95 ==")
for m in ("supervised", "curriculum", "physics_anchor"):
    for b in ("whistler", "Rmode", "Lmode"):
        vals = [load("p3", m, s, b) for s in (0, 1, 2)]
        print(f"  {m:14s} {b:9s}: {agg(vals)}")

print("== P3C wr_p95 ==")
for m in ("supervised", "physics_anchor", "curriculum"):
    vals = [load("p3c", m, s) for s in (0, 1, 2)]
    print(f"  {m:14s}: {agg(vals)}")
