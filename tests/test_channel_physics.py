"""Unit tests for the Phase A channel physics modules.

Covers :mod:`fso_dt.channel.turbulence` analytical formulas and the
``TurbulenceProfile`` class. The full-propagator tests (realisation runs,
seed reproducibility, Fresnel kernel) are added with the screens module.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

# Make ``src`` importable without installing the package.
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from fso_dt import config  # noqa: E402
from fso_dt.channel import turbulence as turb  # noqa: E402


# ---------------------------------------------------------------------------
# compute_turbulence_params
# ---------------------------------------------------------------------------


def test_compute_turbulence_params_weak_regime_r0_matches_hand_calculation() -> None:
    """Fried parameter for the weak regime matches a hand calculation.

    For a plane wave over a uniform horizontal path,
        r0 = (0.423 * k^2 * Cn2 * L)^(-3/5).
    With Cn2 = 5e-16 m^(-2/3), lambda = 1550 nm, L = 800 m, this gives
    r0 approximately 0.348 m (consistent with a near-diffraction-limited
    link in weak turbulence).
    """
    Cn2 = config.STATIONARY_REGIMES["weak"]["Cn2"]
    v = config.STATIONARY_REGIMES["weak"]["wind_mean"]
    params = turb.compute_turbulence_params(Cn2, v)

    k = config.WAVENUMBER_M
    L = config.LINK_DISTANCE_M
    expected_r0 = (0.423 * k ** 2 * Cn2 * L) ** (-3.0 / 5.0)
    assert params["r0"] == pytest.approx(expected_r0, rel=1e-12)
    # Sanity: weak regime r0 should be much larger than the aperture.
    assert params["r0"] > config.RX_APERTURE_DIAMETER_M


def test_compute_turbulence_params_all_regimes_produce_positive_quantities() -> None:
    for name, spec in config.STATIONARY_REGIMES.items():
        params = turb.compute_turbulence_params(spec["Cn2"], spec["wind_mean"])
        for key in ("sigma2_R", "sigma2_R_VK", "r0", "tau0", "f_G", "alpha", "beta"):
            assert params[key] > 0.0, f"{name}: {key} non-positive"
        assert 0.0 < params["aperture_avg"] <= 1.0
        # Monotone: r0 shrinks as Cn2 grows, so r0(weak) > r0(very_strong).
    r0_weak = turb.compute_turbulence_params(5e-16, 2.0)["r0"]
    r0_very = turb.compute_turbulence_params(5e-13, 10.0)["r0"]
    assert r0_weak > r0_very


def test_compute_turbulence_params_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        turb.compute_turbulence_params(0.0, 2.0)
    with pytest.raises(ValueError):
        turb.compute_turbulence_params(5e-16, 0.0)


# ---------------------------------------------------------------------------
# compute_screen_count
# ---------------------------------------------------------------------------


def test_compute_screen_count_weak_returns_one() -> None:
    """Weak regime Rytov budget fits in a single screen.

    Even though the v3 non-negotiable forbids single-screen propagation as a
    modelling choice, when the total Rytov variance is well below the target
    the split-step criterion genuinely admits ``N = 1``. We return it
    honestly rather than forcing more screens.
    """
    Cn2 = config.STATIONARY_REGIMES["weak"]["Cn2"]
    assert turb.compute_screen_count(Cn2) == 1


def test_compute_screen_count_very_strong_requires_multiple_screens() -> None:
    Cn2 = config.STATIONARY_REGIMES["very_strong"]["Cn2"]
    n = turb.compute_screen_count(Cn2)
    # From the closed-form estimate, expect roughly 10 screens for
    # Cn2 = 5e-13 at 800 m and 1550 nm.
    assert n >= 5
    assert n <= 20


def test_compute_screen_count_monotone_in_Cn2() -> None:
    counts = [
        turb.compute_screen_count(spec["Cn2"])
        for spec in (
            config.STATIONARY_REGIMES["weak"],
            config.STATIONARY_REGIMES["moderate"],
            config.STATIONARY_REGIMES["strong"],
            config.STATIONARY_REGIMES["very_strong"],
        )
    ]
    # Non-decreasing as Cn2 rises.
    assert all(counts[i] <= counts[i + 1] for i in range(len(counts) - 1))


def test_compute_screen_count_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        turb.compute_screen_count(0.0)
    with pytest.raises(ValueError):
        turb.compute_screen_count(5e-16, target_per_screen_sigma2R=0.0)


# ---------------------------------------------------------------------------
# TurbulenceProfile
# ---------------------------------------------------------------------------


def test_profile_stationary_returns_constant_Cn2() -> None:
    rng = np.random.default_rng(0)
    for name, spec in config.STATIONARY_REGIMES.items():
        profile = turb.TurbulenceProfile(name, rng)
        expected = spec["Cn2"]
        assert profile.is_stationary
        for t in (0.0, 1.0, 100.0, 1e6):
            assert profile.Cn2_at(t) == pytest.approx(expected, rel=1e-15)
        arr = profile.Cn2_at(np.array([0.0, 10.0, 100.0]))
        assert np.allclose(arr, expected)


def test_profile_transitioning_is_bounded_and_nonstationary() -> None:
    rng = np.random.default_rng(42)
    profile = turb.TurbulenceProfile("transitioning", rng)
    assert not profile.is_stationary

    # Sample densely across several full periods.
    t = np.linspace(0.0, 4.0 * config.TRANSITIONING_SWEEP_S, 2001)
    Cn2 = profile.Cn2_at(t)
    assert np.all(Cn2 >= config.TRANSITIONING_CN2_LOW * (1.0 - 1e-9))
    assert np.all(Cn2 <= config.TRANSITIONING_CN2_HIGH * (1.0 + 1e-9))

    # Endpoints are hit (approximately) at t=0 and t=sweep.
    assert profile.Cn2_at(0.0) == pytest.approx(config.TRANSITIONING_CN2_LOW, rel=1e-6)
    assert profile.Cn2_at(config.TRANSITIONING_SWEEP_S) == pytest.approx(
        config.TRANSITIONING_CN2_HIGH, rel=1e-6
    )

    # Not constant.
    assert Cn2.max() > 10.0 * Cn2.min()


def test_profile_unknown_regime_raises() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        turb.TurbulenceProfile("sunny", rng)


def test_profile_wind_is_clamped_and_finite() -> None:
    rng = np.random.default_rng(1234)
    for name in list(config.STATIONARY_REGIMES.keys()) + ["transitioning"]:
        profile = turb.TurbulenceProfile(name, rng)
        assert math.isfinite(profile.wind_speed)
        assert profile.wind_speed >= 0.5
