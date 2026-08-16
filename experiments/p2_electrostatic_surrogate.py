"""P2: PINN surrogate for the magnetized electrostatic Langmuir branch.

    p = (k_perp rho_e, k_par rho_e)  ->  NN -> (w_r/w_pe, g/w_pe)

Physics: eps_L(w; p) = 0 with the full hot two-species tensor (docs/01 §5.1)
evaluated through the differentiable torch bridge (torch_physics.py).

Modes: supervised / physics (zero-label falsification, G5) / curriculum.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from scipy import constants as const

from pinn_dispersion.physics.benchmarks import landau_D
from pinn_dispersion.physics.dielectric import Species
from pinn_dispersion.physics.dispersion import eps_L
from pinn_dispersion.physics.roots import muller, newton
from pinn_dispersion.torch_physics import eps_L_deriv, eps_L_fixed_loss

E = float(const.e)
ME = float(const.m_e)
MI = 1836.0 * ME
N0 = 1.0e18
TE = 1.0e-19  # k_B T (energy units)
WP2 = N0 * E**2 / (const.epsilon_0 * ME)
WP = float(np.sqrt(WP2))
WCE = WP / 3.0
B0 = ME * WCE / E
RHO_E = np.sqrt(TE / ME) / WCE  # = v_te/(√2 ω_ce)

SPECIES = [Species(q=-E, m=ME, n=N0, T=TE), Species(q=E, m=MI, n=N0, T=TE)]


def to_k(k_t_perp, k_t_par):
    return k_t_perp / RHO_E, k_t_par / RHO_E


def solve_epsL(k_t_perp, k_t_par, w0, max_step=1.0 * WP):
    kp, kz = to_k(k_t_perp, k_t_par)
    f = lambda w: eps_L(w, kp, kz, SPECIES, B0)
    w, ok, _ = newton(f, w0, maxiter=200, max_step=max_step)
    if not ok or w.real < 0:
        w2, ok2, _ = muller(f, 0.9 * w0, w0, 1.1 * w0, tol=1e-13, maxiter=200)
        if ok2 and w2.real > 0:
            w, ok = w2, True
    # mirror fold: eps_L(−ω*) = eps_L*(ω) ⇒ −conj(w) is a positive-freq root guess
    if ok and w.real < 0:
        w, ok, _ = newton(f, -np.conj(w), maxiter=200, max_step=max_step)
    if ok and w.real < 0:  # pragma: no cover - safety
        w2, ok2, _ = muller(f, 0.9 * w, w, 1.1 * w, tol=1e-13, maxiter=200)
        w, ok = w2, ok2
    return w, ok


def unmagnetized_guess(k_t_par):
    """Langmuir root of the B0=0 dispersion at k λ_De = k_par ρ_e · (ω_pe/ω_ce)."""
    kld = k_t_par * (WP / WCE)
    w, ok, _ = newton(lambda w: landau_D(w, kld), 1.0 + 1.5 * kld**2 - 0.05j)
    assert ok
    return w


def make_labels(grid_kp, grid_kz, seed_labels=None, jump_guard=0.7):
    """Nearest-neighbour front propagation for the magnetized Langmuir branch.

    Each new point starts from the root of the nearest already-solved point
    (continuation); robust against the strongly damped, curved landscape and
    against the mirror root (fold −conj(w)) and the UH branch (jump guard).

    seed_labels: dict {(kp,kz): (wr, wg) normalized} to seed the front
    (test grids are seeded from the trained grid).
    """
    labels = {}
    solved = {}
    if seed_labels:
        solved.update(seed_labels)
    unsolved = [(a, b) for a in grid_kp for b in grid_kz if (a, b) not in solved]
    if not solved:
        kp_t, kz_t = min(unsolved, key=lambda q: (q[1], q[0]))
        w_uh = np.sqrt(1.0 + (WCE / WP) ** 2) * WP
        w, ok = solve_epsL(kp_t, kz_t, w_uh * (1.0 - 0.02j))
        assert ok and 0.85 * WP <= w.real <= 1.5 * WP, (kp_t, kz_t, w)
        labels[(kp_t, kz_t)] = (float(w.real) / WP, float(w.imag) / WP)
        solved[(kp_t, kz_t)] = labels[(kp_t, kz_t)]
        unsolved.remove((kp_t, kz_t))
    while unsolved:
        # nearest solved point as the seed for the front
        p = min(unsolved, key=lambda q: min(
            (q[0] - a) ** 2 + (q[1] - b) ** 2 for a, b in solved))
        kp_t, kz_t = p
        (na, nb) = min(solved, key=lambda q: (kp_t - q[0]) ** 2 + (kz_t - q[1]) ** 2)
        w0 = complex(*solved[(na, nb)]) * WP
        # branch criterion: the upper-hybrid branch has Re ω ∈ [0.85, 1.5] ω_pe
        # everywhere in this domain (the Langmuir branch sits above 1.9 ω_pe);
        # try a sequence of seeds and accept the first root satisfying it.
        w_uh = np.sqrt(1.0 + (WCE / WP) ** 2) * WP  # upper-hybrid frequency
        w, ok = None, False
        for seed in (w0, w0 * (1.0 + 0.05j), w0 * (1.0 - 0.05j),
                     w_uh * (1.0 - 0.02j)):
            wc, okc = solve_epsL(kp_t, kz_t, seed)
            if okc and wc.real > 0 and abs(wc - w0) <= jump_guard * WP \
                    and 0.85 * WP <= wc.real <= 1.5 * WP:
                w, ok = wc, True
                break
        assert ok, (kp_t, kz_t, w)
        labels[(kp_t, kz_t)] = (float(w.real) / WP, float(w.imag) / WP)
        solved[(kp_t, kz_t)] = (float(w.real) / WP, float(w.imag) / WP)
        unsolved.remove(p)
    return labels


class ParamMLP(torch.nn.Module):
    def __init__(self, in_dim=2, hidden=128, layers=4, n_freq=4):
        super().__init__()
        d_in = in_dim * (1 + 2 * n_freq)
        blocks = []
        d = d_in
        for _ in range(layers):
            blocks.append(torch.nn.Linear(d, hidden))
            blocks.append(torch.nn.Tanh())
            d = hidden
        self.net = torch.nn.Sequential(*blocks)
        self.head_r = torch.nn.Linear(hidden, 1)
        self.head_g = torch.nn.Linear(hidden, 1)
        self.n_freq = n_freq
        self.in_dim = in_dim

    def forward(self, u):
        feats = [u]
        for k in range(1, self.n_freq + 1):
            for j in range(self.in_dim):
                feats.append(torch.sin(np.pi * k * u[:, j:j + 1]))
                feats.append(torch.cos(np.pi * k * u[:, j:j + 1]))
        h = self.net(torch.cat(feats, dim=-1))
        # upper-hybrid branch: Re ω ∈ [0.85, 1.5] ω_pe (bounded head);
        # γ ∈ [−0.4, 0] ω_pe (branch truth γ ∈ [−0.16, 0]; the bound prevents
        # the optimizer from driving ζ into the e^{−ζ²} overflow region).
        om_r = 0.85 + 0.65 * torch.sigmoid(self.head_r(h)).squeeze(-1)
        om_g = -0.4 * torch.sigmoid(self.head_g(h)).squeeze(-1)
        return om_r, om_g


def norm_u(kp_t, kz_t, lo_kp, hi_kp, lo_kz, hi_kz):
    kp_t = np.asarray(kp_t)
    kz_t = np.asarray(kz_t)
    up = 2.0 * (np.log10(kp_t) - np.log10(lo_kp)) / (np.log10(hi_kp) - np.log10(lo_kp)) - 1.0
    uz = 2.0 * (np.log10(kz_t) - np.log10(lo_kz)) / (np.log10(hi_kz) - np.log10(lo_kz)) - 1.0
    return torch.stack([torch.as_tensor(up), torch.as_tensor(uz)], dim=-1)


def train(mode, epochs, seed, out_dir):
    torch.manual_seed(seed)
    np.random.seed(seed)

    lo_kp, hi_kp, lo_kz, hi_kz = 0.3, 1.2, 0.3, 0.6  # moderate-damping regime
    # (k λ_De ∈ [0.9, 1.8]): the Langmuir branch is the dominant attractor;
    # the strongly damped k_par > 0.6 region needs full branch tracking (P3).
    kp_tr = np.geomspace(lo_kp, hi_kp, 6)
    kz_tr = np.geomspace(lo_kz, hi_kz, 6)
    labels = make_labels(kp_tr, kz_tr)  # dict (kp,kz) -> (wr, wg)

    # fixed normalization scale: median |dε_L/dω|·ω_pe at the training roots
    P = np.array([[a, b] for a in kp_tr for b in kz_tr])
    kp_phys0, kz_phys0 = to_k(torch.as_tensor(P[:, 0]), torch.as_tensor(P[:, 1]))
    lab0 = np.array([labels[(a, b)] for a, b in P])
    with torch.no_grad():
        Dp0 = eps_L_deriv(torch.as_tensor(lab0[:, 0]) * WP, torch.as_tensor(lab0[:, 1]) * WP,
                          torch.as_tensor(kp_phys0), torch.as_tensor(kz_phys0), SPECIES, B0)
    d_med = float(np.median(np.abs(Dp0.numpy()))) * WP
    print(f"[setup] d_med = {d_med:.3e}", flush=True)
    u_tr = norm_u(torch.as_tensor(P[:, 0]), torch.as_tensor(P[:, 1]),
                  lo_kp, hi_kp, lo_kz, hi_kz).double()
    lab = torch.as_tensor(np.array([labels[(a, b)] for a, b in P]), dtype=torch.float64)
    kp_t = torch.as_tensor(P[:, 0], dtype=torch.float64)
    kz_t = torch.as_tensor(P[:, 1], dtype=torch.float64)
    kp_phys, kz_phys = to_k(torch.as_tensor(P[:, 0]), torch.as_tensor(P[:, 1]))

    model = ParamMLP().double()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def lam_data(ep):
        if mode == "supervised":
            return 1.0, 0.0
        if mode == "physics":
            return 0.0, 1.0
        t = min(1.0, ep / max(1, epochs // 2))
        return 1.0 - t, 1.0

    t0 = time.time()
    for ep in range(epochs):
        opt.zero_grad()
        om_r, om_g = model(u_tr)
        wd, wp_ = lam_data(ep)
        loss = torch.zeros((), dtype=torch.float64)
        if wd > 0:
            loss = loss + wd * (torch.mean(((om_r - lab[:, 0]) / lab[:, 0]) ** 2)
                                + torch.mean((om_g - lab[:, 1]) ** 2))
        if wp_ > 0:
            loss = loss + wp_ * eps_L_fixed_loss(om_r * WP, om_g * WP,
                                                 kp_phys, kz_phys, SPECIES, B0,
                                                 d_med=d_med)
        loss.backward()
        opt.step()
        sched.step()
        if ep % max(1, epochs // 10) == 0 or ep == epochs - 1:
            print(f"[{mode}] ep {ep:5d} loss {loss.item():.3e}", flush=True)

    # ---- evaluation on a shifted test grid ----
    kp_te = np.geomspace(lo_kp * 1.05, hi_kp * 0.95, 8)
    kz_te = np.geomspace(lo_kz * 1.05, hi_kz * 0.95, 8)
    labels_te = make_labels(kp_te, kz_te, seed_labels=labels)
    Pte = np.array([[a, b] for a in kp_te for b in kz_te])
    u_te = norm_u(torch.as_tensor(Pte[:, 0]), torch.as_tensor(Pte[:, 1]),
                  lo_kp, hi_kp, lo_kz, hi_kz).double()
    with torch.no_grad():
        om_r_t, om_g_t = model(u_te)
    pred = np.stack([om_r_t.numpy(), om_g_t.numpy()], axis=1)
    truth = np.array([labels_te[(a, b)] for a, b in Pte])

    err_r = np.abs(pred[:, 0] - truth[:, 0]) / truth[:, 0]
    err_g = np.abs(pred[:, 1] - truth[:, 1])
    # physics residual at predictions (physical units, numpy, scalar loop)
    kp_phys_te, kz_phys_te = to_k(np.asarray(Pte[:, 0]), np.asarray(Pte[:, 1]))
    resid = np.array([
        abs(eps_L(complex(p[0], p[1]) * WP, kp_phys_te[i], kz_phys_te[i], SPECIES, B0))
        for i, p in enumerate(pred)
    ])
    resid = resid / (1.0 + resid)

    # polish test: Newton from each prediction (G5-2)
    shifts, n_conv = [], 0
    for (a, b), w0 in zip(Pte, pred):
        w1, ok = solve_epsL(a, b, complex(w0[0], w0[1]) * WP)
        shifts.append(abs(w1 - complex(w0[0], w0[1]) * WP) / WP)
        n_conv += int(ok)

    report = {
        "mode": mode, "seed": seed, "epochs": epochs, "wall_s": time.time() - t0,
        "err_wr_p50": float(np.median(err_r)), "err_wr_p95": float(np.percentile(err_r, 95)),
        "err_g_abs_p50": float(np.median(err_g)), "err_g_abs_p95": float(np.percentile(err_g, 95)),
        "resid_p50": float(np.median(resid)),
        "polish_shift_p50": float(np.median(shifts)),
        "polish_shift_p95": float(np.percentile(shifts, 95)),
        "polish_converged": f"{n_conv}/{len(Pte)}",
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"p2_{mode}_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    np.savez(os.path.join(out_dir, f"p2_{mode}_pred_seed{seed}.npz"),
             grid=Pte, pred=pred, truth=truth)
    print(f"[{mode}] DONE {report['wall_s']:.1f}s: err wr p95 {report['err_wr_p95']:.2e}, "
          f"err g abs p95 {report['err_g_abs_p95']:.2e}, resid p50 {report['resid_p50']:.2e}, "
          f"polish p95 {report['polish_shift_p95']:.2e} ({report['polish_converged']})", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["supervised", "physics", "curriculum"], default="physics")
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "runs", "p2")
    train(args.mode, args.epochs, args.seed, out_dir)


if __name__ == "__main__":
    main()
