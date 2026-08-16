"""G7 speed-accuracy ledger: traditional solver vs PINN surrogate.

Compares the production solver chain (the same code that generates the
labels) against the frozen-recipe PINN surrogates, and computes the
training-cost-amortized breakeven query count.

Settings:
  P1: Landau branch, k lambda_D in [0.25, 0.8]   (1 branch)
  P3: parallel EM, kc in [0.5, 3]                (3 branches)

Solver timing is single-core (the chain is embarrassingly parallel; a
multi-core deployment scales the reported ratio linearly). PINN timing is
batched CPU forward pass. All timings exclude first-call warm-up.
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch

from pinn_dispersion.physics.benchmarks import landau_D, landau_initial_guess
from pinn_dispersion.physics.roots import newton

import p1_landau_surrogate as P1
import p3_parallel_em as P3

OUT = os.path.join(os.path.dirname(__file__), "..", "runs", "g7")


def time_solver_p1(grid):
    """Production label chain for P1: asymptotic guess + damped Newton."""
    t0 = time.perf_counter()
    for kld in grid:
        w, ok, _ = newton(lambda om: landau_D(om, kld), landau_initial_guess(kld))
        assert ok, kld
    return time.perf_counter() - t0


def time_solver_p3(grid_kc):
    """Production label chain for P3: real-axis Brentq + complex Newton."""
    t0 = time.perf_counter()
    for kc in grid_kc:
        k = kc * P3.WP / P3.C
        for b, br in P3.BRANCHES.items():
            w, ok = P3.solve_branch(k, br)
            assert ok, (kc, b)
    return time.perf_counter() - t0


def train_p1(mode, seed=0, epochs=8000):
    """Frozen-recipe P1 training (mirrors p1_landau_surrogate, returns model)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    kld_train = np.geomspace(0.25, 0.8, 64).astype(np.float64)
    labels = P1.make_labels(kld_train)
    u_tr = P1.normalize_u(torch.as_tensor(kld_train, dtype=torch.float64))
    kld_t = torch.as_tensor(kld_train, dtype=torch.float64)
    lab = torch.as_tensor(labels, dtype=torch.float64)
    model = P1.LandauMLP(hidden=64, layers=3, n_freq=6).double()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def lam_data(ep):
        if mode == "supervised":
            return 1.0, 1.0
        if mode == "physics":
            return 0.0, 1.0
        t = min(1.0, ep / max(1, epochs // 2))
        return 1.0 - t, 1.0

    t0 = time.perf_counter()
    for ep in range(epochs):
        opt.zero_grad()
        om_r, om_g = model(u_tr)
        w_data, w_phys = lam_data(ep)
        loss = torch.zeros((), dtype=torch.float64)
        if w_data > 0:
            loss = loss + w_data * (torch.mean(((om_r - lab[:, 0]) / lab[:, 0]) ** 2)
                                    + torch.mean((om_g - lab[:, 1]) ** 2))
        if w_phys > 0:
            loss = loss + w_phys * P1.physics_loss(om_r, om_g, kld_t)
        loss.backward()
        opt.step()
        sched.step()

    def closure():
        opt2.zero_grad()
        om_r, om_g = model(u_tr)
        l = P1.physics_loss(om_r, om_g, kld_t)
        l.backward()
        return l
    opt2 = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=200,
                             line_search_fn="strong_wolfe")
    opt2.step(closure)
    return model, time.perf_counter() - t0


def train_p3(mode, seed=0, epochs=2500, lgamma=1.0):
    """Frozen-recipe P3 training (mirrors p3_parallel_em, returns model)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    grid_kc = np.geomspace(0.5, 3.0, 20).astype(np.float64)
    labels = P3.make_labels(grid_kc)
    d_med = P3.compute_d_med(grid_kc, labels)
    u_tr = torch.as_tensor(2.0 * (np.log10(grid_kc) - np.log10(0.5)) /
                           (np.log10(3.0) - np.log10(0.5)) - 1.0, dtype=torch.float64)
    k_tr = torch.as_tensor(grid_kc * P3.WP / P3.C, dtype=torch.float64)
    lab = {b: torch.as_tensor(labels[b], dtype=torch.float64) for b in P3.BRANCHES}
    model = P3.BranchMLP().double()
    with torch.no_grad():
        outs0 = model(u_tr)
        w_bal = {}
        for b, br in P3.BRANCHES.items():
            om_r, om_g = outs0[b]
            D0 = P3.disp_RL_torch(om_r * P3.WP, om_g * P3.WP, k_tr, P3.SP, P3.B0,
                                  P3.C, br["sign"])
            mag = float(torch.median(torch.real(D0) ** 2 + torch.imag(D0) ** 2))
            w_bal[b] = 1.0 / max(mag, 1e-12)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    anchor_epochs = epochs // 20

    def lam_data(ep):
        if mode == "supervised":
            return 1.0, 0.0
        if mode in ("physics", "physics_anchor"):
            return 0.0, 1.0
        t = min(1.0, ep / max(1, epochs // 2))
        return 1.0 - t, 1.0

    t0 = time.perf_counter()
    for ep in range(epochs):
        opt.zero_grad()
        outs = model(u_tr)
        wd, wp_ = lam_data(ep)
        loss = torch.zeros((), dtype=torch.float64)
        for b, br in P3.BRANCHES.items():
            om_r, om_g = outs[b]
            if wd > 0:
                loss = loss + wd * (torch.mean(((om_r - lab[b][:, 0]) / lab[b][:, 0]) ** 2)
                                    + lgamma * torch.mean((torch.asinh(om_g / P3.G_REF)
                                                           - torch.asinh(lab[b][:, 1] / P3.G_REF)) ** 2))
            if wp_ > 0:
                loss = loss + wp_ * w_bal[b] * P3.disp_RL_fixed_loss(
                    om_r * P3.WP, om_g * P3.WP, k_tr, P3.SP, P3.B0, P3.C,
                    br["sign"], d_med=d_med[b])
        if mode == "physics_anchor" and ep < anchor_epochs:
            for b in P3.BRANCHES:
                loss = loss + lgamma * torch.mean((torch.asinh(outs[b][1] / P3.G_REF)
                                                   - torch.asinh(lab[b][:, 1] / P3.G_REF)) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()

    def closure():
        opt2.zero_grad()
        l = torch.zeros((), dtype=torch.float64)
        outs = model(u_tr)
        for b, br in P3.BRANCHES.items():
            om_r, om_g = outs[b]
            l = l + w_bal[b] * P3.disp_RL_fixed_loss(
                om_r * P3.WP, om_g * P3.WP, k_tr, P3.SP, P3.B0, P3.C,
                br["sign"], d_med=d_med[b])
        l.backward()
        return l
    opt2 = torch.optim.LBFGS(model.parameters(), max_iter=200,
                             line_search_fn="strong_wolfe")
    opt2.step(closure)
    return model, time.perf_counter() - t0


def time_infer_p1(model, n):
    grid = np.geomspace(0.25, 0.8, n)
    u = P1.normalize_u(torch.as_tensor(grid, dtype=torch.float64))
    with torch.no_grad():
        model(u)  # warm-up
        t0 = time.perf_counter()
        for i in range(0, n, 100000):
            model(u[i:i + 100000])
        return time.perf_counter() - t0


def time_infer_p3(model, n):
    grid = np.geomspace(0.5, 3.0, n)
    u = torch.as_tensor(2.0 * (np.log10(grid) - np.log10(0.5)) /
                        (np.log10(3.0) - np.log10(0.5)) - 1.0, dtype=torch.float64)
    with torch.no_grad():
        model(u)  # warm-up
        t0 = time.perf_counter()
        for i in range(0, n, 100000):
            model(u[i:i + 100000])
        return time.perf_counter() - t0


def main():
    report = {}

    # ---- P1 ----
    n_solve = 2000
    grid_p1 = np.geomspace(0.25, 0.8, n_solve)
    time_solve_p1 = time_solver_p1(grid_p1)
    model_p1, t_train_p1 = train_p1("curriculum")
    n_inf = 10 ** 6
    time_inf_p1 = time_infer_p1(model_p1, n_inf)
    report["p1"] = {
        "solver_chain": "asymptotic guess + damped complex Newton",
        "n_solve": n_solve,
        "t_solve_total_s": time_solve_p1,
        "t_solve_per_point_s": time_solve_p1 / n_solve,
        "train_mode": "curriculum",
        "t_train_s": t_train_p1,
        "n_infer": n_inf,
        "t_infer_total_s": time_inf_p1,
        "t_infer_per_point_s": time_inf_p1 / n_inf,
        "ratio": (time_solve_p1 / n_solve) / (time_inf_p1 / n_inf),
        "n_breakeven": t_train_p1 / max(time_solve_p1 / n_solve - time_inf_p1 / n_inf, 1e-12),
    }
    r = report["p1"]
    print(f"[P1] solver {r['t_solve_per_point_s']*1e3:.2f} ms/point "
          f"({n_solve} pts), PINN {r['t_infer_per_point_s']*1e6:.2f} us/point "
          f"({n_inf} pts), ratio {r['ratio']:.0f}x, "
          f"T_train {r['t_train_s']:.1f} s, N_breakeven {r['n_breakeven']:.0f}",
          flush=True)

    # ---- P3 ----
    n_solve = 200
    grid_p3 = np.geomspace(0.5, 3.0, n_solve)
    time_solve_p3 = time_solver_p3(grid_p3)  # 3 branches per point
    model_p3, t_train_p3 = train_p3("physics_anchor", lgamma=1.0)
    n_inf3 = 10 ** 6
    time_inf_p3 = time_infer_p3(model_p3, n_inf3)
    per_point_solve = time_solve_p3 / n_solve  # one forward gives all 3 branches
    per_point_inf = time_inf_p3 / n_inf3
    report["p3"] = {
        "solver_chain": "real-axis Brentq + complex Newton, 3 branches",
        "n_solve": n_solve,
        "t_solve_total_s": time_solve_p3,
        "t_solve_per_point_s": per_point_solve,
        "train_mode": "physics_anchor (frozen recipe, lgamma=1)",
        "t_train_s": t_train_p3,
        "n_infer": n_inf3,
        "t_infer_total_s": time_inf_p3,
        "t_infer_per_point_s": per_point_inf,
        "ratio": per_point_solve / max(per_point_inf, 1e-12),
        "n_breakeven": t_train_p3 / max(per_point_solve - per_point_inf, 1e-12),
    }
    r = report["p3"]
    print(f"[P3] solver {r['t_solve_per_point_s']*1e3:.1f} ms/point "
          f"({n_solve} pts x 3 branches), PINN {r['t_infer_per_point_s']*1e6:.2f} us/point "
          f"({n_inf3} pts, 3 heads), ratio {r['ratio']:.0f}x, "
          f"T_train {r['t_train_s']:.1f} s, N_breakeven {r['n_breakeven']:.0f}",
          flush=True)

    # ---- amortized projection for a 1e6-point scan ----
    for key in ("p1", "p3"):
        r = report[key]
        n_scan = 10 ** 6
        t_solve_scan = n_scan * r["t_solve_per_point_s"]
        t_pinn_scan = r["t_train_s"] + n_scan * r["t_infer_per_point_s"]
        r["scan_1e6_solver_s"] = t_solve_scan
        r["scan_1e6_pinn_amortized_s"] = t_pinn_scan
        print(f"[{key}] 1e6-point scan: solver {t_solve_scan:.0f} s vs "
              f"PINN amortized {t_pinn_scan:.0f} s", flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "g7_ledger.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("[g7] DONE", flush=True)


if __name__ == "__main__":
    main()
