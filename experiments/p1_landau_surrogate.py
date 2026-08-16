"""P1 minimal falsification experiment: PINN surrogate for the unmagnetized
electrostatic (Landau) dispersion relation.

    p = k λ_D  ->  NN -> (ω_r/ω_p, γ/ω_p)

Physics loss (docs/01 §7.2):
    L_phys = E_p[ |D_L(ω̂)|² / (|D_L'(ω̂)|² + η²) ],
    D_L = 1 + (k²λ_D²)^{-1} [1 + ζ Z(ζ)],  ζ = ω/(√2 k λ_D).

Three modes:
    supervised : pure data fit (gate G4 baseline)
    physics    : pure physics loss, no labels (the falsification test, G5)
    curriculum : λ_data annealed 1 -> 0

Run:  python experiments/p1_landau_surrogate.py [--mode physics] [--epochs 4000]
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

from pinn_dispersion.physics.benchmarks import landau_D, landau_initial_guess
from pinn_dispersion.physics.roots import newton
from pinn_dispersion.physics.zfunc import Z as Z_numpy

SQRT2 = float(np.sqrt(2.0))


# --------------------------------------------------------------------------
# Differentiable Z function: real (x, y) -> (Re Z, Im Z), analytic backward.
# --------------------------------------------------------------------------
class _PlasmaZPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):  # ζ = x + i y
        xnp = x.detach().cpu().numpy().astype(np.float64)
        ynp = y.detach().cpu().numpy().astype(np.float64)
        Zv = Z_numpy(xnp + 1j * ynp)
        Zr = torch.as_tensor(Zv.real, dtype=x.dtype, device=x.device)
        Zi = torch.as_tensor(Zv.imag, dtype=x.dtype, device=x.device)
        ctx.save_for_backward(x, y, Zr, Zi)
        return Zr, Zi

    @staticmethod
    def backward(ctx, gZr, gZi):
        x, y, Zr, Zi = ctx.saved_tensors
        # Z'(ζ) = −2(1+ζZ):  Z'r = −2(1 + x Zr − y Zi),  Z'i = −2(x Zi + y Zr)
        Zpr = -2.0 * (1.0 + x * Zr - y * Zi)
        Zpi = -2.0 * (x * Zi + y * Zr)
        gx = gZr * Zpr + gZi * Zpi      # ∂L/∂x
        gy = -gZr * Zpi + gZi * Zpr     # ∂L/∂y (Cauchy–Riemann)
        return gx, gy


def Z_pair(x, y):
    return _PlasmaZPair.apply(x, y)


def landau_D_torch(om_r, om_g, kld):
    """D_L(ω) and dD_L/dω for Landau dispersion, all real arithmetic.

    om_r, om_g: tensors; kld: tensor (broadcastable).
    """
    a = 1.0 / (SQRT2 * kld)
    x = a * om_r
    y = a * om_g
    Zr, Zi = Z_pair(x, y)
    A = 1.0 / (kld * kld)
    # D = 1 + A(1 + ζ Z) = 1 + A(1 + x Zr − y Zi) + i A(x Zi + y Zr)
    ReD = 1.0 + A * (1.0 + x * Zr - y * Zi)
    ImD = A * (x * Zi + y * Zr)
    # D' = dD/dω = A a (Z + ζ Z')
    Zpr = -2.0 * (1.0 + x * Zr - y * Zi)
    Zpi = -2.0 * (x * Zi + y * Zr)
    ReDp = A * a * (Zr + x * Zpr - y * Zpi)
    ImDp = A * a * (Zi + x * Zpi + y * Zpr)
    return ReD, ImD, ReDp, ImDp


def physics_loss(om_r, om_g, kld, eta=1e-6):
    ReD, ImD, ReDp, ImDp = landau_D_torch(om_r, om_g, kld)
    num = ReD**2 + ImD**2
    den = ReDp**2 + ImDp**2 + eta**2
    return torch.mean(num / den)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class LandauMLP(torch.nn.Module):
    def __init__(self, hidden=64, layers=3, n_freq=6):
        super().__init__()
        self.n_freq = n_freq
        in_dim = 1 + 2 * n_freq
        blocks = []
        d0 = in_dim
        for _ in range(layers):
            blocks.append(torch.nn.Linear(d0, hidden))
            blocks.append(torch.nn.Tanh())
            d0 = hidden
        self.net = torch.nn.Sequential(*blocks)
        self.head_r = torch.nn.Linear(hidden, 1)   # raw ωr
        self.head_g = torch.nn.Linear(hidden, 1)   # raw γ

    def forward(self, u):
        # u: (N,) or (N,1) in [-1,1] (log10 kλ_D mapped); Fourier features
        u = u.reshape(-1, 1)
        feats = [u]
        for k in range(1, self.n_freq + 1):
            feats.append(torch.sin(np.pi * k * u))
            feats.append(torch.cos(np.pi * k * u))
        h = self.net(torch.cat(feats, dim=-1))
        raw_r = self.head_r(h).squeeze(-1)
        raw_g = self.head_g(h).squeeze(-1)
        om_r = 1.0 + torch.nn.functional.softplus(raw_r)   # ωr ≥ ωp
        om_g = -torch.nn.functional.softplus(raw_g)        # γ ≤ 0 (stable branch)
        return om_r, om_g


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def make_labels(klds):
    rows = []
    for kld in klds:
        w, ok, _ = newton(lambda om: landau_D(om, kld), landau_initial_guess(kld))
        assert ok, kld
        rows.append((float(w.real), float(w.imag)))
    return np.array(rows)


def normalize_u(kld):
    return 2.0 * (torch.log10(kld) - (-1.0)) / (0.0 - (-1.0)) - 1.0  # kld∈[0.1,1] -> [-1,1]


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(mode, epochs, seed, out_dir, lbfgs=False):
    torch.manual_seed(seed)
    np.random.seed(seed)

    kld_train = np.geomspace(0.25, 0.8, 64).astype(np.float64)
    kld_test = np.geomspace(0.25, 0.8, 100).astype(np.float64)
    labels = make_labels(kld_train)  # (N,2): ωr, γ  in units of ω_p

    u_train = normalize_u(torch.as_tensor(kld_train, dtype=torch.float64))
    kld_t = torch.as_tensor(kld_train, dtype=torch.float64)
    lab = torch.as_tensor(labels, dtype=torch.float64)

    model = LandauMLP(hidden=64, layers=3, n_freq=6).double()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def lam_data(ep):
        if mode == "supervised":
            return 1.0, 1.0
        if mode == "physics":
            return 0.0, 1.0
        if mode == "curriculum":
            t = min(1.0, ep / max(1, epochs // 2))
            return 1.0 - t, 1.0
        raise ValueError(mode)

    history = []
    t0 = time.time()
    for ep in range(epochs):
        opt.zero_grad()
        om_r, om_g = model(u_train)
        w_data, w_phys = lam_data(ep)
        loss = torch.zeros((), dtype=torch.float64)
        if w_data > 0:
            l_r = torch.mean(((om_r - lab[:, 0]) / lab[:, 0]) ** 2)
            l_g = torch.mean((om_g - lab[:, 1]) ** 2)
            loss = loss + w_data * (l_r + l_g)
        if w_phys > 0:
            loss = loss + w_phys * physics_loss(om_r, om_g, kld_t)
        loss.backward()
        opt.step()
        sched.step()
        if ep % max(1, epochs // 10) == 0 or ep == epochs - 1:
            with torch.no_grad():
                om_r_t, om_g_t = model(normalize_u(torch.as_tensor(kld_test, dtype=torch.float64)))
                ReD, ImD, ReDp, ImDp = landau_D_torch(om_r_t, om_g_t, torch.as_tensor(kld_test, dtype=torch.float64))
                res = (ReD**2 + ImD**2) / (ReDp**2 + ImDp**2 + 1e-12)
                lab_t = make_labels(kld_test)
                err_r = np.abs(om_r_t.detach().numpy() - lab_t[:, 0]) / lab_t[:, 0]
                # absolute γ error (relative is meaningless for tiny γ)
                err_g_abs = np.abs(om_g_t.detach().numpy() - lab_t[:, 1])
                history.append({
                    "epoch": ep,
                    "loss": float(loss.item()),
                    "resid_p50": float(np.median(res.numpy())),
                    "err_wr_p50": float(np.median(err_r)),
                    "err_wr_p95": float(np.percentile(err_r, 95)),
                    "err_g_abs_p50": float(np.median(err_g_abs)),
                    "err_g_abs_p95": float(np.percentile(err_g_abs, 95)),
                })
                print(f"[{mode}] ep {ep:5d} loss {loss.item():.3e} "
                      f"|D|^2-scale p50 {history[-1]['resid_p50']:.2e} "
                      f"err wr p95 {history[-1]['err_wr_p95']:.2e} "
                      f"err g abs p95 {history[-1]['err_g_abs_p95']:.2e}", flush=True)

    if lbfgs:
        def closure():
            opt2.zero_grad()
            om_r, om_g = model(u_train)
            loss = physics_loss(om_r, om_g, kld_t)
            loss.backward()
            return loss
        opt2 = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=200,
                                 line_search_fn="strong_wolfe")
        opt2.step(closure)
        print(f"[{mode}] LBFGS polish done", flush=True)

    # final evaluation
    with torch.no_grad():
        om_r_t, om_g_t = model(normalize_u(torch.as_tensor(kld_test, dtype=torch.float64)))
    pred = np.stack([om_r_t.numpy(), om_g_t.numpy()], axis=1)
    lab_t = make_labels(kld_test)

    # polish test (G5-2): one Newton step from the prediction
    polish_shift = []
    n_converged = 0
    for w0, kld in zip(pred, kld_test):
        w0c = complex(w0[0], w0[1])
        w1, ok, _ = newton(lambda om: landau_D(om, kld), w0c)
        polish_shift.append(abs(w1 - w0c))
        n_converged += int(ok)

    report = {
        "mode": mode,
        "seed": seed,
        "epochs": epochs,
        "wall_s": time.time() - t0,
        "final": history[-1],
        "polish_shift_p50": float(np.median(polish_shift)),
        "polish_shift_p95": float(np.percentile(polish_shift, 95)),
        "polish_converged": n_converged,
        "n_test": len(kld_test),
        "history": history,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"p1_{mode}_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    np.savez(os.path.join(out_dir, f"p1_{mode}_pred_seed{seed}.npz"),
             grid=kld_test, pred=pred, truth=lab_t)
    print(f"\n[{mode}] DONE in {report['wall_s']:.1f}s; "
          f"final err wr p95 {history[-1]['err_wr_p95']:.2e}, "
          f"err g abs p95 {history[-1]['err_g_abs_p95']:.2e}, "
          f"polish shift p95 {report['polish_shift_p95']:.2e}, "
          f"polish converged {n_converged}/{len(kld_test)}", flush=True)
    return report


def gradcheck():
    """Validate the custom Z backward against finite differences (F6 gate)."""
    torch.manual_seed(0)
    x = torch.tensor([0.7, -1.2], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([-0.3, 0.5], dtype=torch.float64, requires_grad=True)
    Zr, Zi = Z_pair(x, y)
    L = (Zr**2 + Zi**2).sum()
    L.backward()
    for name, t, g in [("x", x, x.grad), ("y", y, y.grad)]:
        for i in range(t.numel()):
            eps = 1e-6
            tp = t.detach().clone(); tp[i] += eps
            tm = t.detach().clone(); tm[i] -= eps
            if name == "x":
                Lp = ((Z_pair(tp, y.detach())[0])**2 + (Z_pair(tp, y.detach())[1])**2).sum()
                Lm = ((Z_pair(tm, y.detach())[0])**2 + (Z_pair(tm, y.detach())[1])**2).sum()
            else:
                Lp = ((Z_pair(x.detach(), tp)[0])**2 + (Z_pair(x.detach(), tp)[1])**2).sum()
                Lm = ((Z_pair(x.detach(), tm)[0])**2 + (Z_pair(x.detach(), tm)[1])**2).sum()
            gnum = (Lp - Lm).item() / (2 * eps)
            gauto = g[i].item()
            assert abs(gnum - gauto) < 1e-6 * max(1.0, abs(gnum)), (name, i, gnum, gauto)
    print("gradcheck OK: custom Z backward matches finite differences", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["supervised", "physics", "curriculum", "gradcheck"], default="physics")
    ap.add_argument("--epochs", type=int, default=8000)
    ap.add_argument("--lbfgs", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "runs", "p1")
    if args.mode == "gradcheck":
        gradcheck()
        return
    train(args.mode, args.epochs, args.seed, out_dir, lbfgs=args.lbfgs)


if __name__ == "__main__":
    main()
