"""P3-R3D: PINN surrogate for the full EM dispersion, parallel propagation.

Ablation chain (one variable per step):
  R1 → R2: branch balancing + LBFGS + 8→20 sampling.
  R2 → R3: γ head asinh channel (−g·sinh(u)), everything else frozen.
  R3 → B : γ-only data anchor for the first 5% of pure-physics epochs.
  B  → A : soft-bound asinh — inert (hypothesis falsified, see audit §13).
  A  → D : ωr-scale-aware branch balancing — the branch weights change from
           w_b = 1/median|D_b|²(init)  to  w_b = 1/ω_typ_b², with ω_typ_b the
           median ωr of the branch labels. This equalizes the RELATIVE root
           error across branches (diagnosis of §13: the whistler's ωr
           gradient was suppressed ~2500× by the init-based weights).
Hypothesis: with the whistler's ωr gradient restored, the pure-physics
whistler should reach ~0.02 like the R/L branches.

Branches (k⊥ = 0, detD factorizes into ε_zz·(R−n∥²)(L−n∥²)):
  head 1: R-whistler,  head 2: R-mode,  head 3: L-mode.
Per-branch physics: D_R = ε_xx + iε_xy − n∥²,  D_L = ε_xx − iε_xy − n∥²
with the fixed-normalization loss (P2-R2 recipe).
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

BRANCHES = {
    "whistler": dict(sign=+1, wr_lo=0.05, wr_hi=0.95 * WCE / WP, g_scale=0.4, d_med=None),
    "Rmode": dict(sign=+1, wr_lo=1.05, wr_hi=3.3, g_scale=0.05, d_med=None),
    "Lmode": dict(sign=-1, wr_lo=0.8, wr_hi=3.3, g_scale=0.05, d_med=None),
}
G_REF = 1e-3  # E: asinh reference scale for γ (data loss + metric)


def D_RL_np(w, k, sign):
    """ε_xx ± i ε_xy − (ck/ω)² (numpy kernel)."""
    eps = dielectric(w, 0.0, k, SP, B0)
    return eps[0, 0] + sign * 1j * eps[0, 1] - (C * k / w) ** 2


def solve_branch(k, br):
    """Brentq on the real axis + complex Newton polish for one branch."""
    f = lambda w: D_RL_np(w, k, br["sign"]).real
    lo, hi = br["wr_lo"] * WP, br["wr_hi"] * WP
    w0 = brentq(f, lo, hi)
    w, ok, _ = newton(lambda w: D_RL_np(w, k, br["sign"]), w0, maxiter=100)
    return w, ok


def make_labels(grid_kc, verbose=False):
    labels = {b: [] for b in BRANCHES}
    for kc in grid_kc:
        k = kc * WP / C
        for b, br in BRANCHES.items():
            w, ok = solve_branch(k, br)
            assert ok, (kc, b)
            labels[b].append((float(w.real) / WP, float(w.imag) / WP))
    if verbose:
        for b in BRANCHES:
            print(f"  [{b}] {[(f'{r[0]:.3f}', f'{r[1]:.2e}') for r in labels[b]]}", flush=True)
    return labels


class BranchMLP(torch.nn.Module):
    """Shared trunk + one bounded head per branch."""

    def __init__(self, hidden=128, layers=4, n_freq=6):
        super().__init__()
        blocks = []
        d = 1 + 2 * n_freq
        for _ in range(layers):
            blocks.append(torch.nn.Linear(d, hidden))
            blocks.append(torch.nn.Tanh())
            d = hidden
        self.net = torch.nn.Sequential(*blocks)
        self.n_freq = n_freq
        self.heads = torch.nn.ModuleDict({
            b: torch.nn.Linear(hidden, 2) for b in BRANCHES})

    def forward(self, u):
        u = u.reshape(-1, 1)
        feats = [u]
        for k in range(1, self.n_freq + 1):
            feats.append(torch.sin(np.pi * k * u))
            feats.append(torch.cos(np.pi * k * u))
        h = self.net(torch.cat(feats, dim=-1))
        out = {}
        for b, br in BRANCHES.items():
            raw = self.heads[b](h)
            om_r = (br["wr_lo"] + (br["wr_hi"] - br["wr_lo"]) * torch.sigmoid(raw[:, 0]))
            # A: soft-bound asinh — smooth through 0, saturates at ±g_scale.
            s = torch.sinh(raw[:, 1])
            om_g = -br["g_scale"] * s / torch.sqrt(1.0 + (s / br["g_scale"]) ** 2)
            out[b] = (om_r, om_g)
        return out


def compute_d_med(grid_kc, labels):
    """Per-branch fixed normalization = median |dD/dω|·ω_pe at the roots."""
    d_med = {}
    for b, br in BRANCHES.items():
        kc_t = torch.as_tensor(grid_kc, dtype=torch.float64)
        k_t = kc_t * WP / C
        lab = torch.as_tensor(labels[b], dtype=torch.float64)
        om_r = lab[:, 0] * WP
        om_g = lab[:, 1] * WP
        h = 1e-6 * (1.0 + torch.abs(om_r) + torch.abs(om_g))
        with torch.no_grad():
            D = disp_RL_torch(om_r, om_g, k_t, SP, B0, C, br["sign"])
            Dp = (disp_RL_torch(om_r, om_g + h, k_t, SP, B0, C, br["sign"]) - D) / (1j * h)
        d_med[b] = float(np.median(np.abs(Dp.numpy()))) * WP
    return d_med


def train(mode, epochs, seed, out_dir, lgamma=1.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    grid_kc = np.geomspace(0.5, 3.0, 20).astype(np.float64)  # R2: denser sampling
    labels = make_labels(grid_kc, verbose=False)
    d_med = compute_d_med(grid_kc, labels)
    print(f"[setup] d_med = { {b: f'{v:.2e}' for b, v in d_med.items()} }", flush=True)

    u_tr = torch.as_tensor(2.0 * (np.log10(grid_kc) - np.log10(0.5)) /
                           (np.log10(3.0) - np.log10(0.5)) - 1.0, dtype=torch.float64)
    k_tr = torch.as_tensor(grid_kc * WP / C, dtype=torch.float64)
    lab = {b: torch.as_tensor(labels[b], dtype=torch.float64) for b in BRANCHES}

    model = BranchMLP().double()

    # R2/B balancing restored (F baseline; D's ω_typ² weights reverted):
    # init-time per-branch weights w_b = 1/median|D_b|²(init).
    with torch.no_grad():
        outs0 = model(u_tr)
        w_bal = {}
        for b, br in BRANCHES.items():
            om_r, om_g = outs0[b]
            D0 = disp_RL_torch(om_r * WP, om_g * WP, k_tr, SP, B0, C, br["sign"])
            mag = float(torch.median(torch.real(D0) ** 2 + torch.imag(D0) ** 2))
            w_bal[b] = 1.0 / max(mag, 1e-12)
    print(f"[setup] w_bal = { {b: f'{v:.2e}' for b, v in w_bal.items()} }", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def physics_total():
        outs = model(u_tr)
        loss = torch.zeros((), dtype=torch.float64)
        for b, br in BRANCHES.items():
            om_r, om_g = outs[b]
            loss = loss + w_bal[b] * disp_RL_fixed_loss(
                om_r * WP, om_g * WP, k_tr, SP, B0, C, br["sign"], d_med=d_med[b])
        return loss

    def data_total():
        outs = model(u_tr)
        loss = torch.zeros((), dtype=torch.float64)
        for b in BRANCHES:
            om_r, om_g = outs[b]
            # E: γ data term in asinh space; F: gradient scale λ_γ
            loss = loss + (torch.mean(((om_r - lab[b][:, 0]) / lab[b][:, 0]) ** 2)
                           + lgamma * torch.mean((torch.asinh(om_g / G_REF)
                                                  - torch.asinh(lab[b][:, 1] / G_REF)) ** 2))
        return loss

    def lam_data(ep):
        if mode == "supervised":
            return 1.0, 0.0
        if mode in ("physics", "physics_anchor"):
            return 0.0, 1.0
        t = min(1.0, ep / max(1, epochs // 2))
        return 1.0 - t, 1.0

    anchor_epochs = epochs // 20  # 5% γ-only anchor window for physics_anchor

    t0 = time.time()
    for ep in range(epochs):
        opt.zero_grad()
        outs = model(u_tr)
        wd, wp_ = lam_data(ep)
        loss = torch.zeros((), dtype=torch.float64)
        for b, br in BRANCHES.items():
            om_r, om_g = outs[b]
            if wd > 0:
                loss = loss + wd * (torch.mean(((om_r - lab[b][:, 0]) / lab[b][:, 0]) ** 2)
                                    + lgamma * torch.mean((torch.asinh(om_g / G_REF)
                                                           - torch.asinh(lab[b][:, 1] / G_REF)) ** 2))
            if wp_ > 0:
                loss = loss + wp_ * w_bal[b] * disp_RL_fixed_loss(
                    om_r * WP, om_g * WP, k_tr, SP, B0, C, br["sign"], d_med=d_med[b])
        if mode == "physics_anchor" and ep < anchor_epochs:
            # B: γ-only data anchor (ωr remains physics-only); E/F asinh × λ_γ
            for b in BRANCHES:
                loss = loss + lgamma * torch.mean((torch.asinh(outs[b][1] / G_REF)
                                                   - torch.asinh(lab[b][:, 1] / G_REF)) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if ep % max(1, epochs // 8) == 0 or ep == epochs - 1:
            print(f"[{mode}] ep {ep:4d} loss {loss.item():.3e}", flush=True)

    # R2: LBFGS refinement (physics loss for physics/curriculum, data for supervised)
    def closure():
        opt2.zero_grad()
        l = physics_total() if mode != "supervised" else data_total()
        l.backward()
        return l
    opt2 = torch.optim.LBFGS(model.parameters(), max_iter=200,
                             line_search_fn="strong_wolfe")
    opt2.step(closure)
    print(f"[{mode}] LBFGS done", flush=True)

    # ---- F mechanism probe: gradient-norm ratio |∇L_γ|/|∇L_ωr| on the trunk ----
    with torch.enable_grad():
        outs_p = model(u_tr)
        L_wr = torch.zeros((), dtype=torch.float64)
        L_g = torch.zeros((), dtype=torch.float64)
        for b in BRANCHES:
            om_r, om_g = outs_p[b]
            L_wr = L_wr + torch.mean(((om_r - lab[b][:, 0]) / lab[b][:, 0]) ** 2)
            L_g = L_g + torch.mean((torch.asinh(om_g / G_REF)
                                    - torch.asinh(lab[b][:, 1] / G_REF)) ** 2)
        trunk = list(model.net.parameters())
        g_wr = torch.autograd.grad(L_wr, trunk, retain_graph=True, allow_unused=True)
        g_g = torch.autograd.grad(L_g, trunk, allow_unused=True)
        n_wr = float(np.sqrt(sum(float((g ** 2).sum()) for g in g_wr if g is not None)))
        n_g = float(np.sqrt(sum(float((g ** 2).sum()) for g in g_g if g is not None)))
        grad_ratio = n_g / max(n_wr, 1e-300)
    print(f"[{mode}] grad ratio |dLg|/|dLwr| = {grad_ratio:.3f}", flush=True)

    # ---- evaluation ----
    grid_te = np.geomspace(0.5 * 1.03, 3.0 * 0.97, 10)
    labels_te = make_labels(grid_te)
    u_te = torch.as_tensor(2.0 * (np.log10(grid_te) - np.log10(0.5)) /
                           (np.log10(3.0) - np.log10(0.5)) - 1.0, dtype=torch.float64)
    with torch.no_grad():
        outs_te = model(u_te)
    report = {"mode": mode, "seed": seed, "epochs": epochs, "wall_s": time.time() - t0,
              "grad_ratio": grad_ratio, "lgamma": lgamma}
    for b in BRANCHES:
        pred = torch.stack(outs_te[b], dim=1).numpy()
        truth = np.array(labels_te[b])
        err_r = np.abs(pred[:, 0] - truth[:, 0]) / truth[:, 0]
        err_g = np.abs(pred[:, 1] - truth[:, 1])
        err_g_asinh = np.abs(np.arcsinh(pred[:, 1] / G_REF) - np.arcsinh(truth[:, 1] / G_REF))
        # polish: Newton from prediction (guarded against bad predictions)
        shifts, n_conv = [], 0
        for kc, p in zip(grid_te, pred):
            k = kc * WP / C
            try:
                w1, ok, _ = newton(lambda w: D_RL_np(w, k, BRANCHES[b]["sign"]),
                                   complex(p[0], p[1]) * WP, maxiter=100)
            except (OverflowError, FloatingPointError):
                ok = False
                w1 = complex(p[0], p[1]) * WP
            shifts.append(abs(w1 - complex(p[0], p[1]) * WP) / WP)
            n_conv += int(ok)
        report[b] = {
            "err_wr_p95": float(np.percentile(err_r, 95)),
            "err_g_abs_p95": float(np.percentile(err_g, 95)),
            "err_g_asinh_p95": float(np.percentile(err_g_asinh, 95)),
            "polish_p95": float(np.percentile(shifts, 95)),
            "polish_conv": f"{n_conv}/{len(grid_te)}",
        }
        print(f"[{mode}] {b:9s}: err wr p95 {report[b]['err_wr_p95']:.2e}, "
              f"err g asinh p95 {report[b]['err_g_asinh_p95']:.2e}, "
              f"polish p95 {report[b]['polish_p95']:.2e} ({report[b]['polish_conv']})", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"p3_{mode}_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    npz = {"grid": grid_te}
    for b in BRANCHES:
        npz[f"pred_{b}"] = torch.stack(outs_te[b], dim=1).numpy()
        npz[f"truth_{b}"] = np.array(labels_te[b])
    np.savez(os.path.join(out_dir, f"p3_{mode}_pred_seed{seed}.npz"), **npz)
    print(f"[{mode}] DONE {report['wall_s']:.1f}s", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["supervised", "physics", "curriculum", "physics_anchor"],
                    default="physics")
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lgamma", type=float, default=1.0,
                    help="F: gradient scale of the γ data loss (1.0 = E baseline)")
    args = ap.parse_args()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "runs", "p3")
    train(args.mode, args.epochs, args.seed, out_dir, lgamma=args.lgamma)


if __name__ == "__main__":
    main()
