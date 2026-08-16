"""P3-C: whistler branch in the near-cyclotron damping regime (kc up to 400).

Independent single-variable experiment (per the ablation chain, audit §14):
does the whistler's PURE-physics learning recover once the cyclotron damping
is physically active (γ ~ −0.2 ω_pe near ω_ce, versus γ ≈ 0 for kc ≤ 3)?

Design (frozen from the current chain state): γ soft-bound asinh (A),
γ-only anchor for the pure-physics mode (B), fixed-scale loss, LBFGS.
Single branch: D_R = ε_xx + iε_xy − n∥², kc = k∥c/ω_pe ∈ [0.5, 400].
The ωr head bound extends to ω_ce (the root hugs ω_ce at high kc).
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
from scipy.optimize import brentq

from pinn_dispersion.physics.dielectric import Species
from pinn_dispersion.physics.dispersion import dielectric
from pinn_dispersion.physics.roots import newton
from pinn_dispersion.torch_physics import disp_RL_fixed_loss, disp_RL_torch

E = float(const.e)
ME = float(const.m_e)
MI = 1836.0 * ME
N0 = 1.0e18
TE = 1.0e-19
WP2 = N0 * E**2 / (const.epsilon_0 * ME)
WP = float(np.sqrt(WP2))
WCE = WP / 3.0
B0 = ME * WCE / E
C = float(const.c)
SP = [Species(q=-E, m=ME, n=N0, T=TE), Species(q=E, m=MI, n=N0, T=TE)]

WR_LO, WR_HI = 0.28, (1.0 - 1e-12) * WCE / WP  # whistler ωr ∈ [0.28, ω_ce) ω_pe units
# (domain kc ∈ [3, 400]: the root spans [0.889, 1) ω_ce; it hugs ω_ce at high kc)
G_SCALE = 0.4
G_REF = 1e-3  # E: asinh-space reference scale for γ (data loss + metric)


def D_R_np(w, k):
    eps = dielectric(w, 0.0, k, SP, B0)
    return eps[0, 0] + 1j * eps[0, 1] - (C * k / w) ** 2


def solve_whistler(kc, w_prev=None):
    """Whistler root: brentq for the first point, kc-front continuation for the
    rest (the near-ω_ce root becomes a strongly damped complex root — the
    finite-T resonance thermalizes the real-axis crossing, so brentq only
    works at the lowest kc)."""
    k = kc * WP / C
    w_cold = WCE * (1.0 - 1.0 / kc**2)
    if w_prev is None:
        w0 = brentq(lambda w: D_R_np(w, k).real, 0.5 * WCE, 0.98 * WCE)
        w, ok, _ = newton(lambda w: D_R_np(w, k), w0, maxiter=300)
        assert ok and w.real > 0, kc
        return w
    for g0 in [w_prev, w_cold * (1.0 - 0.05j), w_cold * (1.0 - 0.1j),
               w_cold * (1.0 - 0.2j), w_cold * (1.0 - 0.3j)]:
        w, ok, _ = newton(lambda w: D_R_np(w, k), g0, maxiter=300, max_step=0.05 * WCE)
        if ok and w.real > 0 and abs(w.real - w_cold) < 0.2 * WCE:
            return w
    raise RuntimeError(f"no whistler root at kc={kc}")


def make_labels(grid_kc, verbose=True):
    out = []
    w_prev = None
    for kc in grid_kc:
        w = solve_whistler(kc, w_prev)
        out.append((float(w.real) / WP, float(w.imag) / WP))
        w_prev = w
    if verbose:
        print("  labels (wr, g) in w_pe units:",
              [(f"{r[0]:.4f}", f"{r[1]:.2e}") for r in out], flush=True)
    return out


class WhistlerMLP(torch.nn.Module):
    def __init__(self, hidden=128, layers=4, n_freq=8):
        super().__init__()
        blocks = []
        d = 1 + 2 * n_freq
        for _ in range(layers):
            blocks.append(torch.nn.Linear(d, hidden))
            blocks.append(torch.nn.Tanh())
            d = hidden
        self.net = torch.nn.Sequential(*blocks)
        self.head = torch.nn.Linear(hidden, 2)
        self.n_freq = n_freq

    def forward(self, u):
        u = u.reshape(-1, 1)
        feats = [u]
        for k in range(1, self.n_freq + 1):
            feats.append(torch.sin(np.pi * k * u))
            feats.append(torch.cos(np.pi * k * u))
        h = self.net(torch.cat(feats, dim=-1))
        raw = self.head(h)
        om_r = WR_LO + (WR_HI - WR_LO) * torch.sigmoid(raw[:, 0])
        # soft-bound asinh (A config, frozen)
        s = torch.sinh(raw[:, 1])
        om_g = -G_SCALE * s / torch.sqrt(1.0 + (s / G_SCALE) ** 2)
        return om_r, om_g


def train(mode, epochs, seed, out_dir):
    torch.manual_seed(seed)
    np.random.seed(seed)
    grid_kc = np.geomspace(3.0, 100.0, 24).astype(np.float64)
    labels = make_labels(grid_kc)
    lab = torch.as_tensor(labels, dtype=torch.float64)

    u_tr = torch.as_tensor(2.0 * (np.log10(grid_kc) - np.log10(3.0)) /
                           (np.log10(100.0) - np.log10(3.0)) - 1.0, dtype=torch.float64)
    k_tr = torch.as_tensor(grid_kc * WP / C, dtype=torch.float64)

    # fixed normalization scale at the roots
    with torch.no_grad():
        D = disp_RL_torch(lab[:, 0] * WP, lab[:, 1] * WP, k_tr, SP, B0, C, +1)
        h = 1e-6 * (1.0 + torch.abs(lab[:, 0] * WP) + torch.abs(lab[:, 1] * WP))
        Dp = (disp_RL_torch(lab[:, 0] * WP, lab[:, 1] * WP + h, k_tr, SP, B0, C, +1) - D) / (1j * h)
    d_med = float(np.median(np.abs(Dp.numpy()))) * WP
    print(f"[setup] d_med = {d_med:.3e}", flush=True)

    model = WhistlerMLP().double()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def phys_loss():
        om_r, om_g = model(u_tr)
        return disp_RL_fixed_loss(om_r * WP, om_g * WP, k_tr, SP, B0, C, +1, d_med=d_med)

    def data_loss():
        om_r, om_g = model(u_tr)
        # E: γ data term in asinh space (γ spans 20 decades; linear MSE is
        # dominated by the extremes — C's finding)
        return (torch.mean(((om_r - lab[:, 0]) / lab[:, 0]) ** 2)
                + torch.mean((torch.asinh(om_g / G_REF) - torch.asinh(lab[:, 1] / G_REF)) ** 2))

    anchor_epochs = epochs // 20
    t0 = time.time()
    for ep in range(epochs):
        opt.zero_grad()
        om_r, om_g = model(u_tr)
        if mode == "supervised":
            loss = data_loss()
        elif mode == "curriculum":
            t = min(1.0, ep / max(1, epochs // 2))
            loss = (1.0 - t) * data_loss() + phys_loss()
        else:  # physics_anchor
            loss = phys_loss()
            if ep < anchor_epochs:
                loss = loss + torch.mean((torch.asinh(om_g / G_REF)
                                          - torch.asinh(lab[:, 1] / G_REF)) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if ep % max(1, epochs // 8) == 0 or ep == epochs - 1:
            print(f"[{mode}] ep {ep:4d} loss {loss.item():.3e}", flush=True)

    def closure():
        opt2.zero_grad()
        l = data_loss() if mode == "supervised" else phys_loss()
        l.backward()
        return l
    opt2 = torch.optim.LBFGS(model.parameters(), max_iter=200, line_search_fn="strong_wolfe")
    opt2.step(closure)

    # ---- evaluation ----
    grid_te = np.geomspace(3.0 * 1.05, 100.0 * 0.95, 14)
    labels_te = make_labels(grid_te, verbose=False)
    u_te = torch.as_tensor(2.0 * (np.log10(grid_te) - np.log10(3.0)) /
                           (np.log10(100.0) - np.log10(3.0)) - 1.0, dtype=torch.float64)
    with torch.no_grad():
        om_r_t, om_g_t = model(u_te)
    pred = torch.stack([om_r_t, om_g_t], dim=1).numpy()
    truth = np.array(labels_te)
    err_r = np.abs(pred[:, 0] - truth[:, 0]) / truth[:, 0]
    # E: γ metric in asinh space (units ≈ decades; 1 unit ≈ factor e in |γ|)
    err_g_asinh = np.abs(np.arcsinh(pred[:, 1] / G_REF) - np.arcsinh(truth[:, 1] / G_REF))
    err_g = np.abs(pred[:, 1] - truth[:, 1])
    shifts, n_conv = [], 0
    for kc, p in zip(grid_te, pred):
        k = kc * WP / C
        try:
            w1, ok, _ = newton(lambda w: D_R_np(w, k), complex(p[0], p[1]) * WP, maxiter=200)
        except (OverflowError, FloatingPointError):
            ok = False
            w1 = complex(p[0], p[1]) * WP
        shifts.append(abs(w1 - complex(p[0], p[1]) * WP) / WP)
        n_conv += int(ok)
    report = {
        "mode": mode, "seed": seed, "epochs": epochs, "wall_s": time.time() - t0,
        "err_wr_p95": float(np.percentile(err_r, 95)),
        "err_g_abs_p95": float(np.percentile(err_g, 95)),
        "err_g_asinh_p95": float(np.percentile(err_g_asinh, 95)),
        "err_g_asinh_p50": float(np.median(err_g_asinh)),
        "polish_p95": float(np.percentile(shifts, 95)),
        "polish_conv": f"{n_conv}/{len(grid_te)}",
        "g_range_true": [float(truth[:, 1].min()), float(truth[:, 1].max())],
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"p3c_{mode}_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    np.savez(os.path.join(out_dir, f"p3c_{mode}_pred_seed{seed}.npz"),
             grid=grid_te, pred=pred, truth=truth)
    print(f"[{mode}] DONE {report['wall_s']:.1f}s: err wr p95 {report['err_wr_p95']:.2e}, "
          f"err g asinh p95 {report['err_g_asinh_p95']:.2e} (abs {report['err_g_abs_p95']:.2e}), "
          f"polish p95 {report['polish_p95']:.2e} ({report['polish_conv']})", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["supervised", "physics_anchor", "curriculum"],
                    default="physics_anchor")
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "runs", "p3c")
    train(args.mode, args.epochs, args.seed, out_dir)


if __name__ == "__main__":
    main()
