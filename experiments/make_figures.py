"""Publication figures styled with the local SciencePlots copy.

Figures (saved to figures/ as PNG 300dpi + PDF):
  fig01_dispersion_branches : parallel EM branches (whistler/R/L) from the kernel
  fig02_p1_landau           : P1 pure-physics PINN vs Fried-Conte roots
  fig03_p2_uh               : P2 UH branch surface + physics-mode error map
  fig04_p3_branches         : P3 three branches, true vs physics-anchor PINN
  fig05_p3c_damping         : P3-C whistler near-cyclotron damping (roots only
                              in the γ panel; PINN γ omitted by design)
  fig06_ablation            : whistler ωr p95 across the single-variable chain

Prediction caches (runs/*/*_pred_seed0.npz) are produced by the experiment
scripts; run them first if a cache is missing.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy import constants as const
from scipy.optimize import brentq

import matplotlib.pyplot as plt

from pinn_dispersion import plotting
from pinn_dispersion.physics.dielectric import Species
from pinn_dispersion.physics.dispersion import dielectric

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

ROOT = os.path.join(os.path.dirname(__file__), "..")
RUNS = os.path.join(ROOT, "runs")
FIGDIR = os.path.join(ROOT, "figures")


def _cache(rel, names):
    for n in names:
        p = os.path.join(RUNS, rel, n)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"missing cache: {rel}/{names[0]}; run the experiment first")


def fig01_dispersion_branches():
    plotting.use_science("paper")
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    # kc ≤ 2.8 keeps the R-mode bracket single-crossing (above that the UH
    # crossing and the R root swap the endpoint signs; see audit doc)
    kcs = np.geomspace(0.3, 2.8, 200)

    def DR(w, kc):
        k = kc * WP / C
        eps = dielectric(w, 0.0, k, SP, B0)
        return (eps[0, 0] + 1j * eps[0, 1] - (C * k / w) ** 2).real

    def DL(w, kc):
        k = kc * WP / C
        eps = dielectric(w, 0.0, k, SP, B0)
        return (eps[0, 0] - 1j * eps[0, 1] - (C * k / w) ** 2).real

    w_w, w_r, w_l = [], [], []
    for kc in kcs:
        w_w.append(brentq(lambda w: DR(w, kc), 0.02 * WCE, 0.95 * WCE) / WP)
        w_r.append(brentq(lambda w: DR(w, kc), 1.05 * WP, 3.6 * WP) / WP)
        w_l.append(brentq(lambda w: DL(w, kc), 0.85 * WP, 3.6 * WP) / WP)
    ax.plot(kcs, w_w, label="whistler (R)")
    ax.plot(kcs, w_r, label="R-mode")
    ax.plot(kcs, w_l, label="L-mode")
    ax.axhline(WCE / WP, color="0.5", lw=0.6, ls="--")
    ax.text(0.04, 0.72, r"$\omega_{ce}/\omega_{pe}=1/3$", fontsize=6,
            transform=ax.transAxes)
    # linear axis: kc ∈ [0.3, 2.8] spans < 1 decade; log would crowd the
    # tick labels (0.3/0.5 overlap); linear gives clean decimal ticks.
    ax.set_xlim(0.3, 2.8)
    ax.set_xlabel(r"$k_\parallel c/\omega_{pe}$")
    ax.set_ylabel(r"$\omega_r/\omega_{pe}$")
    ax.legend(frameon=True, fontsize=6)
    plotting.save_figure(fig, FIGDIR, "fig01_dispersion_branches")


def fig02_p1_landau():
    plotting.use_science("paper")
    d = np.load(_cache("p1", ["p1_physics_pred_seed0.npz"]))
    grid, pred, truth = d["grid"], d["pred"], d["truth"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    axs[0].plot(grid, truth[:, 0], "o", ms=4, label="Fried–Conte roots")
    axs[0].plot(grid, pred[:, 0], "-", lw=1.2, label="PINN (physics loss only)")
    axs[0].set_xlabel(r"$k\lambda_D$")
    axs[0].set_ylabel(r"$\omega_r/\omega_p$")
    axs[0].legend(fontsize=6)
    axs[1].plot(grid, truth[:, 1], "o", ms=4, label="Fried–Conte roots")
    axs[1].plot(grid, pred[:, 1], "-", lw=1.2, label="PINN (physics loss only)")
    axs[1].set_xlabel(r"$k\lambda_D$")
    axs[1].set_ylabel(r"$\gamma/\omega_p$")
    axs[1].legend(fontsize=6)
    fig.tight_layout()
    plotting.save_figure(fig, FIGDIR, "fig02_p1_landau")


def fig03_p2_uh():
    plotting.use_science("paper")
    d = np.load(_cache("p2", ["p2_supervised_pred_seed0.npz"]))
    grid, pred, truth = d["grid"], d["pred"], d["truth"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    # branch surface on the train/test grid: k_perp, k_par in rho_e units
    kp, kz = grid[:, 0], grid[:, 1]
    sc0 = axs[0].tricontourf(kp, kz, truth[:, 0], levels=14, cmap="viridis")
    axs[0].set_xlabel(r"$k_\perp \rho_e$")
    axs[0].set_ylabel(r"$k_\parallel \rho_e$")
    fig.colorbar(sc0, ax=axs[0], label=r"$\omega_r/\omega_{pe}$")
    err = np.abs(pred[:, 0] - truth[:, 0]) / truth[:, 0]
    sc1 = axs[1].tricontourf(kp, kz, err, levels=14, cmap="magma")
    axs[1].set_xlabel(r"$k_\perp \rho_e$")
    axs[1].set_ylabel(r"$k_\parallel \rho_e$")
    fig.colorbar(sc1, ax=axs[1], label="rel. error")
    fig.tight_layout()
    plotting.save_figure(fig, FIGDIR, "fig03_p2_uh")


def fig04_p3_branches():
    plotting.use_science("paper")
    d = np.load(_cache("p3", ["p3_physics_anchor_pred_seed0.npz"]))
    grid = d["grid"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for ax, b, ylab in zip(axs, ["whistler", "Rmode", "Lmode"],
                           [r"$\omega_r/\omega_{pe}$", "", ""]):
        pred, truth = d[f"pred_{b}"], d[f"truth_{b}"]
        ax.plot(grid, truth[:, 0], "o", ms=4, label="roots")
        ax.plot(grid, pred[:, 0], "-", lw=1.2, label="PINN")
        ax.set_xlabel(r"$k_\parallel c/\omega_{pe}$")
        if ylab:
            ax.set_ylabel(ylab)
    axs[0].set_title("whistler", fontsize=8)
    axs[1].set_title("R-mode", fontsize=8)
    axs[2].set_title("L-mode", fontsize=8)
    axs[0].legend(fontsize=6)
    fig.tight_layout()
    plotting.save_figure(fig, FIGDIR, "fig04_p3_branches")


def fig05_p3c_damping():
    plotting.use_science("paper")
    d = np.load(_cache("p3c", ["p3c_supervised_pred_seed0.npz"]))
    grid, pred, truth = d["grid"], d["pred"], d["truth"]
    # display from kc = 10: below it γ_true < ~1e-3 sits below the head
    # resolution and only produced log-scale artifacts (see audit doc §16)
    m = grid >= 10.0
    grid, pred, truth = grid[m], pred[m], truth[m]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlim(10.0, 60.0)
        ax.set_xticks([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v:g}"))
        ax.set_xlabel(r"$k_\parallel c/\omega_{pe}$")
    axs[0].plot(grid, truth[:, 0], "o", ms=4, label="roots")
    axs[0].plot(grid, pred[:, 0], "-", lw=1.2, label="PINN")
    axs[0].axhline(WCE / WP, color="0.5", lw=0.6, ls="--")
    axs[0].set_ylabel(r"$\omega_r/\omega_{pe}$")
    axs[0].legend(fontsize=6)
    # γ panel: kc ≥ 10 keeps γ_true ≳ 1e-3 (meaningful); symlog still guards
    # against any residual near-zero prediction.
    axs[1].plot(grid, -truth[:, 1], "o", ms=4, label="roots")
    axs[1].plot(grid, -pred[:, 1], "-", lw=1.2, label="PINN")
    axs[1].set_yscale("symlog", linthresh=1e-3)
    axs[1].set_ylim(1e-3, 1.0)
    axs[1].set_ylabel(r"$-\gamma/\omega_{pe}$")
    axs[1].legend(fontsize=6)
    fig.tight_layout()
    plotting.save_figure(fig, FIGDIR, "fig05_p3c_damping")


def fig06_ablation():
    plotting.use_science("paper")
    # whistler ωr p95 across the single-variable chain (audit doc §12–§17)
    labels = ["R1", "R2", "R3", "B", "A", "D", "F(λ=1)", "F(1e-2)", "F(1e-4)"]
    physics = [0.76, 0.18, np.nan, 0.43, 0.433, 3.07, 0.122, 0.339, 0.455]
    curriculum = [0.43, 0.081, 0.024, np.nan, 0.023, 3.06, np.nan, np.nan, np.nan]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.bar(x - 0.2, physics, 0.38, label="pure physics")
    ax.bar(x + 0.2, [v if not np.isnan(v) else 0 for v in curriculum], 0.38,
           label="curriculum")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6, rotation=45)
    ax.set_ylabel(r"whistler $\omega_r$ rel. err. p95")
    ax.set_yscale("log")
    ax.legend(fontsize=6)
    fig.tight_layout()
    plotting.save_figure(fig, FIGDIR, "fig06_ablation")


def main():
    for fn in [fig01_dispersion_branches, fig02_p1_landau, fig03_p2_uh,
               fig04_p3_branches, fig05_p3c_damping, fig06_ablation]:
        try:
            fn()
        except FileNotFoundError as e:
            print(f"[skip] {e}", flush=True)


if __name__ == "__main__":
    main()
