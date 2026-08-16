"""Gate G0 — plasma dispersion function Z(ζ)."""

import numpy as np

from pinn_dispersion.physics.zfunc import Z, Z_asymptotic, dZ

SQRT_PI = float(np.sqrt(np.pi))


def test_z_zero():
    assert abs(Z(0.0) - 1j * SQRT_PI) < 1e-14


def test_imag_part_on_real_axis():
    x = np.linspace(-5.0, 5.0, 201)
    err = np.max(np.abs(Z(x).imag - SQRT_PI * np.exp(-(x**2))))
    assert err < 1e-12


def test_negative_argument_identity():
    # correct identity: Z(−ζ) = −Z(ζ) + 2 i √π e^{−ζ²}
    z = np.array([0.3 + 0.2j, -1.2 - 0.7j, 2.0 + 0.0j, 4.5 - 1.5j])
    lhs = Z(-z) + Z(z)
    rhs = 2j * SQRT_PI * np.exp(-(z**2))
    assert np.max(np.abs(lhs - rhs)) < 1e-12


def test_derivative_identity():
    for z in [0.5 + 0.3j, -1.2 - 0.7j, 2.0 + 0.0j, 3.1 + 1.4j]:
        dz_num = (Z(z + 1e-7) - Z(z - 1e-7)) / 2e-7
        assert abs(dZ(z) - dz_num) < 1e-8, (z, dZ(z), dz_num)


def test_power_series_overlap():
    # Z(ζ) = i√π e^{−ζ²} − 2ζ Σ_n (−2ζ²)^n n!/(2n+1)!!
    for z, tol in [(0.3 + 0.2j, 1e-10), (0.5 - 0.4j, 1e-6),
                   (-0.6 + 0.1j, 1e-6), (1.0 - 0.5j, 2e-3)]:  # series slow for |ζ|>1
        series = 1j * SQRT_PI * np.exp(-(z**2)) - 2.0 * z * (
            1.0 - 2.0 * z**2 / 3.0 + 4.0 * z**4 / 15.0 - 8.0 * z**6 / 105.0
            + 16.0 * z**8 / 945.0 - 32.0 * z**10 / 10395.0 + 64.0 * z**12 / 135135.0
        )
        assert abs(series - Z(z)) < tol, z


def test_asymptotic_overlap():
    # algebraic asymptotic valid for Im ζ ≥ 0; on the real axis the Landau
    # exponential term i√π e^{−ζ²} is negligible for |ζ| ≥ 6.
    for z in [6.0 + 2.0j, 5.0 + 5.0j, -7.0 + 1.0j, 8.0 + 0.0j]:
        assert abs(Z_asymptotic(z, n_terms=12) - Z(z)) < 1e-10, z


def test_z_overflow_regression():
    """Regression: the 1j·inf → NaN (0·inf) wofz-overflow path found in P3-R1.

    For Im ζ ≪ 0 the true |Z| ~ √π e^{y²−x²} overflows float64; the
    implementation must return a FINITE clipped value (≤ 1e100), never NaN.
    This guards the complex-frequency training loops in P3/P4.
    """
    # Im ζ → −∞ (Landau exponential overflow path)
    for x in [5.0, 10.0, 50.0]:
        for y in [30.0, 100.0, 300.0, 1000.0]:
            v = Z(x - 1j * y)
            assert np.all(np.isfinite(v)), (x, y)
            assert np.max(np.abs(v)) <= 3e100, (x, y)  # √2·√π × 1e100 clip
    # Im ζ → +∞ (decaying side: stays finite; |Z| ~ 1/|ζ|)
    for x in [5.0, 50.0]:
        v = Z(x + 1000j)
        assert np.all(np.isfinite(v))
        assert np.max(np.abs(v)) < 1.0
    # real axis, large |ζ|
    assert np.all(np.isfinite(Z(1e3)))
    assert np.all(np.isfinite(Z(-1e3)))
