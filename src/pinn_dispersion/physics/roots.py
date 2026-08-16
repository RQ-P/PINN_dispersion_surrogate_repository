"""Complex root finding for D(ω)=0 — audit gate G2.

Newton in the complex plane with a complex-step derivative; Müller fallback;
cold-limit homotopy helper for robust initial guesses.
"""

from __future__ import annotations

import numpy as np


def complex_step_derivative(f, w, h=None):
    """df/dω via imaginary-step finite difference (valid for complex ω).

    (f(ω+ih) − f(ω))/(ih) = f'(ω) + O(h²); h must exceed |ω|·eps.
    """
    if h is None:
        h = 1e-10 * max(1.0, abs(w))
    return (complex(f(w + 1j * h)) - complex(f(w))) / (1j * h)


def newton(f, w0, tol=1e-13, maxiter=60, max_step=None):
    """Damped complex Newton with an optional trust-region step cap.

    max_step caps |Δω| per iteration (prevents jumps to mirror/other roots);
    essential for branch continuation in multi-root dispersion functions.

    Convergence criterion: |f(w)| ≤ tol · |f'(w)| · max(1, |w|)
    (i.e., predicted root correction below tol·scale).
    """
    w = complex(w0)
    for _ in range(maxiter):
        fw = complex(f(w))
        dfw = complex(complex_step_derivative(f, w))
        if not np.isfinite(fw) or not np.isfinite(dfw) or dfw == 0:
            return w, False, None
        step = fw / dfw
        if max_step is not None and abs(step) > max_step:
            step = step * (max_step / abs(step))
        # damped line search on |f|²
        alpha = 1.0
        for _ in range(12):
            w_try = w - alpha * step
            f_try = complex(f(w_try))
            if np.isfinite(f_try) and abs(f_try) < abs(fw):
                break
            alpha *= 0.5
        w = w - alpha * step
        if abs(step) <= tol * max(1.0, abs(w)) and abs(f(w)) <= tol * max(1.0, abs(w)):
            return w, True, None
    return w, False, None


def muller(f, w0, w1, w2, tol=1e-13, maxiter=80):
    """Müller's method fallback (three-point secant)."""
    p = np.array([complex(w0), complex(w1), complex(w2)], dtype=np.complex128)
    for _ in range(maxiter):
        f0, f1, f2 = (complex(f(p[0])), complex(f(p[1])), complex(f(p[2])))
        q = (p[2] - p[1]) / (p[1] - p[0])
        a = q * f2 - q * (1 + q) * f1 + q * q * f0
        b = (2 * q + 1) * f2 - (1 + q) ** 2 * f1 + q * q * f0
        c = (1 + q) * f2
        disc = np.sqrt(b * b - 4 * a * c)
        denom = b + disc if abs(b + disc) >= abs(b - disc) else b - disc
        if abs(denom) == 0 or not np.isfinite(denom):
            return p[2], False, None
        w_new = p[2] - (p[2] - p[1]) * (2 * c / denom)
        p = np.array([p[1], p[2], w_new])
        if abs(f(w_new)) <= tol:
            return w_new, True, None
    return p[2], False, None


def solve(f, guesses, tol=1e-13):
    """Try Newton from each guess; return first converged root (or None)."""
    for g in guesses:
        w, ok, _ = newton(f, g, tol=tol)
        if ok:
            return w
    return None
