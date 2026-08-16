"""Differentiable (torch) physics bridge: Z(ζ), scaled Bessel G_n(λ), and the
magnetized electrostatic ε_L — mirroring `physics/dielectric.py` exactly.

Real arithmetic in/out of custom autograd Functions; complex algebra done
with torch complex tensors (no complex special functions involved).
"""

from __future__ import annotations

import numpy as np
import torch

from .physics.dielectric import EPS0, Species, _n_max
from .physics.zfunc import Z as _Z_np

try:
    from scipy.special import ive as _ive_np
except ImportError:  # pragma: no cover
    _ive_np = None


class _PlasmaZPair(torch.autograd.Function):
    """Z(ζ) for real (x, y) with analytic backward Z' = −2(1+ζZ)."""

    @staticmethod
    def forward(ctx, x, y):
        xnp = x.detach().cpu().numpy().astype(np.float64)
        ynp = y.detach().cpu().numpy().astype(np.float64)
        z = xnp + 1j * ynp
        Zv = np.empty_like(z)
        big = np.abs(z) >= 50.0
        if np.any(~big):
            Zv[~big] = _Z_np(z[~big])
        if np.any(big):
            zb = z[big]
            inv = 1.0 / zb
            alg = -inv - 0.5 * inv**3 - 0.75 * inv**5 - 1.875 * inv**7
            Zv[big] = alg
            im_neg = np.broadcast_to(ynp, z.shape)[big] < 0
            if np.any(im_neg):
                with np.errstate(over="ignore", invalid="ignore"):
                    expo = 2j * np.sqrt(np.pi) * np.exp(-(zb[im_neg] ** 2))
                expo = np.nan_to_num(expo, nan=0.0, posinf=1e100, neginf=-1e100)
                Zv[big][im_neg] = alg[im_neg] + expo
        # hard clip: physical Z is far below this; prevents inf·0 → NaN in the
        # downstream Bessel sums (e.g., the λ=0 branch has exact-zero weights)
        Zv = np.clip(Zv.real, -1e100, 1e100) + 1j * np.clip(Zv.imag, -1e100, 1e100)
        Zr = torch.as_tensor(Zv.real, dtype=x.dtype, device=x.device)
        Zi = torch.as_tensor(Zv.imag, dtype=x.dtype, device=x.device)
        ctx.save_for_backward(x, y, Zr, Zi)
        return Zr, Zi

    @staticmethod
    def backward(ctx, gZr, gZi):
        x, y, Zr, Zi = ctx.saved_tensors
        Zpr = -2.0 * (1.0 + x * Zr - y * Zi)
        Zpi = -2.0 * (x * Zi + y * Zr)
        gx = gZr * Zpr + gZi * Zpi
        gy = -gZr * Zpi + gZi * Zpr
        return gx, gy


def Z_pair(x, y):
    return _PlasmaZPair.apply(x, y)


class _IveScaled(torch.autograd.Function):
    """G_n(λ) = e^{−λ} I_n(λ) on an (n-vector × λ-batch) grid.

    Backward w.r.t. λ uses G'_n = (G_{n−1} + G_{n+1})/2 − G_n (exact recurrence).
    """

    @staticmethod
    def forward(ctx, ns, lam):
        if _ive_np is None:  # pragma: no cover
            raise ImportError("scipy.special.ive required")
        ns_np = ns.detach().cpu().numpy().astype(np.int64)
        lam_np = lam.detach().cpu().numpy().astype(np.float64)
        G = _ive_np(ns_np[:, None], lam_np[None, :])
        out = torch.as_tensor(G, dtype=lam.dtype, device=lam.device)
        ctx.save_for_backward(ns, lam, out)
        return out

    @staticmethod
    def backward(ctx, gG):
        ns, lam, G = ctx.saved_tensors
        ns_np = ns.detach().cpu().numpy().astype(np.int64)
        lam_np = lam.detach().cpu().numpy().astype(np.float64)
        Gp = 0.5 * (_ive_np(ns_np - 1, lam_np[None, :]) + _ive_np(ns_np + 1, lam_np[None, :])) \
            - _ive_np(ns_np, lam_np[None, :])
        dlam = torch.sum(gG * torch.as_tensor(Gp, dtype=gG.dtype, device=gG.device), dim=0)
        return None, dlam


def ive_scaled(ns, lam):
    return _IveScaled.apply(ns, lam)


def eps_L_torch(om_r, om_g, k_perp, k_par, species, B0, n_max=None):
    """Magnetized electrostatic ε_L (complex) for batches of (ω, k).

    Mirrors physics/dielectric.py formulas (docs/01 §5.1):
        ε_xx = 1 + Σ_s (ωp²/ω²) Σ_n (n²G_n/λ) ζ0 Z(ζ_n)
        ε_xz = Σ_s (2ωp²/ω²) Σ_n (nΩ/(k⊥vt)) G_n ζ0[1+ζ_n Z(ζ_n)]
        ε_zz = 1 + Σ_s (2ωp²/ω²) Σ_n G_n ζ0 ζ_n[1+ζ_n Z(ζ_n)]
    ε_L = (k⊥²ε_xx + 2k⊥k∥ε_xz + k∥²ε_zz)/k².
    """
    om_r = torch.as_tensor(om_r, dtype=torch.float64)
    om_g = torch.as_tensor(om_g, dtype=torch.float64)
    k_perp = torch.as_tensor(k_perp, dtype=torch.float64)
    k_par = torch.as_tensor(k_par, dtype=torch.float64)
    Nb = om_r.shape
    om = torch.complex(om_r, om_g)
    k2 = k_perp**2 + k_par**2
    eps = torch.zeros(Nb, dtype=torch.complex128)

    for sp in species:
        wp2 = sp.q**2 * sp.n / (EPS0 * sp.m)
        Om = sp.q * B0 / sp.m
        vt2 = 2.0 * sp.T / sp.m
        vt = np.sqrt(vt2)
        lam = k_perp**2 * vt2 / (2.0 * Om**2)
        nmax = _n_max(float(torch.max(lam))) if n_max is None else n_max
        ns = torch.arange(-nmax, nmax + 1, dtype=torch.float64)
        G = ive_scaled(ns, lam)                       # (Nn, Nb)
        Gp = 0.5 * (ive_scaled(ns - 1.0, lam) + ive_scaled(ns + 1.0, lam)) - G
        n2G_lam = ns[:, None] ** 2 * G / lam[None, :]  # λ > 0 on the domain

        # ζ_n = (ω − nΩ)/(k∥ vt)
        zr = (om_r[None, :] - ns[:, None] * Om) / (k_par * vt)[None, :]
        zi = om_g[None, :] / (k_par * vt)[None, :]
        Zr, Zi = Z_pair(zr, zi)
        zeta = torch.complex(zr, zi)
        zeta0 = torch.complex(om_r / (k_par * vt), om_g / (k_par * vt))
        Zv = torch.complex(Zr, Zi)
        zA = zeta0[None, :] * Zv                      # ζ0 Z(ζ_n)
        one_plus = 1.0 + zeta * Zv
        zC = zeta0[None, :] * one_plus                # ζ0[1+ζ_n Z]
        zB = zeta0[None, :] * zeta * one_plus         # ζ0 ζ_n[1+ζ_n Z]

        c = wp2 / om**2                              # (Nb,)
        xx = torch.sum(n2G_lam * zA, dim=0) * c
        xz = 2.0 * torch.sum((ns[:, None] * Om / (k_perp * vt)[None, :]) * G * zC, dim=0) * c
        zz = 2.0 * torch.sum(G * zB, dim=0) * c
        eps = eps + (k_perp**2 * xx + 2.0 * k_perp * k_par * xz + k_par**2 * zz) / k2

    return eps + 1.0


def eps_L_deriv(om_r, om_g, k_perp, k_par, species, B0, h=1e-6):
    """dε_L/dω via imaginary-step finite difference (valid for complex ω)."""
    scale = 1.0 + torch.abs(om_r) + torch.abs(om_g)
    hh = h * scale
    return (eps_L_torch(om_r, om_g + hh, k_perp, k_par, species, B0)
            - eps_L_torch(om_r, om_g, k_perp, k_par, species, B0)) / (1j * hh)


def eps_L_physics_loss(om_r, om_g, k_perp, k_par, species, B0, eta=1e-6, scale=1.0):
    """Root-distance-normalized physics loss.

    |D|²/(|D'·scale|² + η²) ≈ |ω − ω*|²/scale², where D' = dD/dω has units
    1/(rad/s); pass scale = ω_pe to make the loss dimensionless O(1).

    NOTE (P2-R1 negative result): the pointwise |D'| normalization is
    pathological when |D'| spans many orders of magnitude across the domain
    (denominator inflation hijacks the loss). Prefer eps_L_fixed_loss.
    """
    D = eps_L_torch(om_r, om_g, k_perp, k_par, species, B0)
    Dp = eps_L_deriv(om_r, om_g, k_perp, k_par, species, B0)
    num = torch.real(D) ** 2 + torch.imag(D) ** 2
    den = (torch.real(Dp) ** 2 + torch.imag(Dp) ** 2) * scale**2 + eta**2
    loss = num / den
    return torch.mean(torch.clamp(loss, max=1e8))


def eps_L_fixed_loss(om_r, om_g, k_perp, k_par, species, B0, d_med=1.0, eta=1e-6):
    """Fixed-normalization physics loss for ε_L (P2-R2 recipe)."""
    D = eps_L_torch(om_r, om_g, k_perp, k_par, species, B0)
    num = torch.real(D) ** 2 + torch.imag(D) ** 2
    return torch.mean(torch.clamp(num, max=1e12) / (d_med**2 + eta**2))


def disp_RL_torch(om_r, om_g, k_par, species, B0, c_light, sign):
    """Parallel EM dispersion factor: D_R/L = ε_xx ± i ε_xy − (c k∥/ω)².

    sign = +1 → R branch, sign = −1 → L branch (docs/01 §6, k⊥ = 0).
    """
    om_r = torch.as_tensor(om_r, dtype=torch.float64)
    om_g = torch.as_tensor(om_g, dtype=torch.float64)
    k_par = torch.as_tensor(k_par, dtype=torch.float64)
    om = torch.complex(om_r, om_g)
    n2 = (c_light * k_par / om) ** 2
    exx = torch.zeros(om_r.shape, dtype=torch.complex128)
    exy = torch.zeros(om_r.shape, dtype=torch.complex128)
    for sp in species:
        wp2 = sp.q**2 * sp.n / (EPS0 * sp.m)
        Om = sp.q * B0 / sp.m
        vt2 = 2.0 * sp.T / sp.m
        vt = np.sqrt(vt2)
        lam = torch.zeros_like(om_r)  # k⊥ = 0
        nmax = 8  # λ=0: only |n| ≤ 1 terms survive; 8 covers the ζ_n sums safely
        ns = torch.arange(-nmax, nmax + 1, dtype=torch.float64)
        G = ive_scaled(ns, lam)                       # (Nn, Nb), λ=0 → δ_n0
        Gp = 0.5 * (ive_scaled(ns - 1.0, lam) + ive_scaled(ns + 1.0, lam)) - G
        n2G_lam = torch.where(torch.abs(ns[:, None]) == 1,
                              torch.full_like(G, 0.5), torch.zeros_like(G))
        zr = (om_r[None, :] - ns[:, None] * Om) / (k_par * vt)[None, :]
        zi = om_g[None, :] / (k_par * vt)[None, :]
        Zr, Zi = Z_pair(zr, zi)
        zeta = torch.complex(zr, zi)
        zeta0 = torch.complex(om_r / (k_par * vt), om_g / (k_par * vt))
        zA = zeta0[None, :] * torch.complex(Zr, Zi)
        c = wp2 / om**2
        exx = exx + torch.sum(n2G_lam * zA, dim=0) * c
        exy = exy + 1j * torch.sum(ns[:, None] * Gp * zA, dim=0) * c
    return 1.0 + exx + sign * 1j * exy - n2


def disp_RL_fixed_loss(om_r, om_g, k_par, species, B0, c_light, sign, d_med=1.0, eta=1e-6):
    """Fixed-normalization physics loss for the R/L factor (P2-R2 recipe)."""
    D = disp_RL_torch(om_r, om_g, k_par, species, B0, c_light, sign)
    num = torch.real(D) ** 2 + torch.imag(D) ** 2
    return torch.mean(torch.clamp(num, max=1e12) / (d_med**2 + eta**2))
