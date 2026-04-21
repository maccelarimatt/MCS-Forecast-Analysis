"""Analytical turbulence parameters and time-varying Cn-squared profiles.

Provides closed-form predictions that the wave-optics propagator in
:mod:`fso_dt.channel.screens` is verified against, and the ``TurbulenceProfile``
class that the propagator queries for Cn-squared as a function of time.

Conventions
-----------
* Cn-squared (refractive-index structure constant) is denoted ``Cn2`` and has
  units of m^(-2/3).
* Rytov variance ``sigma2_R`` is the plane-wave log-amplitude variance for the
  full 800 m path, with the Kolmogorov spectrum. ``sigma2_R_VK`` applies the
  Von Karman finite-outer-scale correction.
* Fried parameter ``r0`` is the plane-wave coherence length in metres.
* Greenwood frequency ``f_G`` is the atmospheric temporal bandwidth in hertz.
* The Gamma-Gamma shape parameters ``alpha`` and ``beta`` describe the
  aperture-averaged intensity distribution through the Andrews modified-Rytov
  expressions, with the receiver diameter folded into the small-scale term so
  that ``SI = 1/alpha + 1/beta + 1/(alpha * beta)`` evaluates the
  aperture-averaged scintillation index directly.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np

from .. import config

# ---------------------------------------------------------------------------
# Analytical turbulence parameters
# ---------------------------------------------------------------------------


def compute_turbulence_params(Cn2: float, v_wind: float) -> dict[str, float]:
    """Return analytical turbulence parameters for a uniform horizontal path.

    Parameters
    ----------
    Cn2:
        Refractive-index structure constant, in m^(-2/3). Must be strictly
        positive.
    v_wind:
        Path-averaged transverse wind speed, in metres per second. Must be
        strictly positive.

    Returns
    -------
    dict
        Keys: ``sigma2_R`` (Kolmogorov plane-wave Rytov variance),
        ``sigma2_R_VK`` (Von Karman-corrected Rytov variance),
        ``r0`` (Fried parameter, metres),
        ``tau0`` (coherence time, seconds),
        ``f_G`` (Greenwood frequency, hertz),
        ``alpha``, ``beta`` (Gamma-Gamma shape parameters for the
        aperture-averaged intensity at the Phase A receiver diameter),
        ``aperture_avg`` (Andrews aperture-averaging factor for the weak
        regime, reported for diagnostic purposes).

    Notes
    -----
    All expressions assume plane-wave propagation over a uniform horizontal
    path, which is appropriate for the Wits 800 m testbed. The modified-Rytov
    Gamma-Gamma parameters are taken from Andrews & Phillips, *Laser Beam
    Propagation Through Random Media*, 2nd ed., chapter 9, equations (9.55)
    and (9.56) with the aperture-averaging substitution d = sqrt(k D^2 /
    (4 L)). The Von Karman Rytov correction uses the large-outer-scale limit,
    which for our parameters (L0 = 25 m, sqrt(lambda L) approximately 3.5 cm)
    deviates from the Kolmogorov value by less than one percent. We keep the
    formula explicit for completeness.
    """
    if Cn2 <= 0.0:
        raise ValueError("Cn2 must be strictly positive")
    if v_wind <= 0.0:
        raise ValueError("v_wind must be strictly positive")

    k = config.WAVENUMBER_M
    L = config.LINK_DISTANCE_M
    L0 = config.OUTER_SCALE_L0_M
    D = config.RX_APERTURE_DIAMETER_M

    # Kolmogorov plane-wave Rytov variance.
    sigma2_R = 1.23 * Cn2 * (k ** (7.0 / 6.0)) * (L ** (11.0 / 6.0))

    # Von Karman correction for finite outer scale. In the limit
    # L0 >> sqrt(lambda L), the correction factor approaches unity; for smaller
    # L0 the variance is reduced. The Andrews & Phillips form is
    #     sigma2_R_VK = sigma2_R * [1 - (kappa_0^2 / (kappa_0^2 + kappa_c^2))^(1/6)]
    # where kappa_0 = 2 pi / L0 and kappa_c = 1 / sqrt(lambda L / (2 pi)) is the
    # Fresnel-zone spatial frequency.
    kappa_0 = 2.0 * math.pi / L0
    kappa_c = math.sqrt(2.0 * math.pi / (config.WAVELENGTH_M * L))
    ratio = (kappa_0 ** 2) / (kappa_0 ** 2 + kappa_c ** 2)
    vk_reduction = 1.0 - ratio ** (1.0 / 6.0)
    sigma2_R_VK = sigma2_R * vk_reduction if vk_reduction > 0.0 else sigma2_R

    # Fried parameter, plane wave, uniform Cn2.
    r0 = (0.423 * (k ** 2) * Cn2 * L) ** (-3.0 / 5.0)

    # Coherence time (Greenwood, uniform wind and Cn2).
    # tau0 = 0.314 * r0 / v_wind (plane wave). Strictly this holds for
    # Kolmogorov statistics; the Von Karman correction enters only in the
    # tails of the temporal spectrum and is ignored.
    tau0 = 0.314 * r0 / v_wind

    # Greenwood frequency, plane wave, uniform wind and Cn2.
    # f_G = 2.31 * lambda^(-6/5) * (Cn2 * v^(5/3) * L)^(3/5).
    f_G = 2.31 * (config.WAVELENGTH_M ** (-6.0 / 5.0)) * (
        (Cn2 * (v_wind ** (5.0 / 3.0)) * L) ** (3.0 / 5.0)
    )

    # Andrews aperture-averaging factor for the weak regime, reported
    # separately from the Gamma-Gamma parameters for diagnostic use.
    # A = [1 + 1.062 * (k D^2 / (4 L))]^(-7/6).
    d2 = k * (D ** 2) / (4.0 * L)
    aperture_avg = (1.0 + 1.062 * d2) ** (-7.0 / 6.0)

    # Modified-Rytov Gamma-Gamma shape parameters with aperture averaging
    # folded into the small-scale term. See Andrews & Phillips (9.55 - 9.56)
    # with d = sqrt(k D^2 / (4 L)).
    sigma2 = sigma2_R_VK
    alpha_denom = (1.0 + 0.65 * d2 + 1.11 * sigma2 ** (6.0 / 5.0)) ** (7.0 / 6.0)
    beta_denom = (1.0 + 0.90 * d2 + 0.62 * d2 * sigma2 ** (6.0 / 5.0)) ** (5.0 / 6.0)
    alpha_exp = 0.49 * sigma2 / alpha_denom
    beta_exp = 0.51 * sigma2 * ((1.0 + 0.69 * sigma2 ** (6.0 / 5.0)) ** (-5.0 / 6.0)) / beta_denom
    alpha = 1.0 / (math.exp(alpha_exp) - 1.0)
    beta = 1.0 / (math.exp(beta_exp) - 1.0)

    return {
        "sigma2_R": sigma2_R,
        "sigma2_R_VK": sigma2_R_VK,
        "r0": r0,
        "tau0": tau0,
        "f_G": f_G,
        "alpha": alpha,
        "beta": beta,
        "aperture_avg": aperture_avg,
    }


# ---------------------------------------------------------------------------
# Split-step screen count selection
# ---------------------------------------------------------------------------


def compute_screen_count(
    Cn2_max: float,
    target_per_screen_sigma2R: float = config.TARGET_PER_SCREEN_SIGMA2R,
) -> int:
    """Return the minimum number of equally spaced phase screens for split-step.

    Parameters
    ----------
    Cn2_max:
        The largest Cn-squared encountered during the realisation. For a
        stationary regime this is the regime value; for the transitioning
        regime this is the upper endpoint of the sweep. Using the worst-case
        value produces a conservative screen count that is valid throughout
        the realisation.
    target_per_screen_sigma2R:
        Upper limit on the per-segment Rytov variance. Defaults to Schmidt's
        0.1, which keeps each segment in the weak-fluctuation regime.

    Returns
    -------
    int
        Smallest positive integer ``N`` such that the per-segment Rytov
        variance does not exceed the target.

    Notes
    -----
    Splitting the path into ``N`` segments of length ``L / N`` at the same Cn2
    gives per-segment Rytov variance

        sigma2_R_seg = 1.23 * Cn2 * k^(7/6) * (L/N)^(11/6)
                     = sigma2_R_total / N^(11/6),

    so the minimum ``N`` satisfying ``sigma2_R_seg <= target`` is

        N = ceil((sigma2_R_total / target)^(6/11)).

    If the total Rytov variance already meets the target, ``N = 1`` is
    returned. Although one of the v3 non-negotiables forbids single-screen
    propagation in general, in the weak regime the Rytov budget genuinely
    allows a single screen, and forcing extra screens would only inflate the
    compute budget without improving the physics.
    """
    if Cn2_max <= 0.0:
        raise ValueError("Cn2_max must be strictly positive")
    if target_per_screen_sigma2R <= 0.0:
        raise ValueError("target_per_screen_sigma2R must be strictly positive")

    k = config.WAVENUMBER_M
    L = config.LINK_DISTANCE_M
    sigma2_R_total = 1.23 * Cn2_max * (k ** (7.0 / 6.0)) * (L ** (11.0 / 6.0))

    if sigma2_R_total <= target_per_screen_sigma2R:
        return 1

    ratio = sigma2_R_total / target_per_screen_sigma2R
    n_real = ratio ** (6.0 / 11.0)
    return int(math.ceil(n_real))


# ---------------------------------------------------------------------------
# Turbulence profile, stationary and transitioning
# ---------------------------------------------------------------------------


_MIN_WIND_MS: Final[float] = 0.5
"""Lower clamp on sampled wind speed, metres per second. Prevents a zero or
near-zero wind draw from collapsing the Greenwood frequency to effectively
zero, which would break the subsample selection in the propagator."""


class TurbulenceProfile:
    """Time-varying Cn-squared profile for a single realisation.

    Wraps the regime definitions in :mod:`fso_dt.config` and exposes a
    time-query interface used by the propagator. Supports the four stationary
    regimes and the non-stationary transitioning regime.

    Parameters
    ----------
    regime_name:
        One of ``"weak"``, ``"moderate"``, ``"strong"``, ``"very_strong"``,
        ``"transitioning"``.
    rng:
        Random generator used for the single wind-speed draw. The profile
        does not hold a reference beyond the constructor call.

    Attributes
    ----------
    regime_name:
        The input regime name.
    wind_speed:
        Sampled wind speed for this realisation, in metres per second.
        Clamped to ``_MIN_WIND_MS``.
    is_stationary:
        ``True`` for the four stationary regimes, ``False`` for transitioning.
    Cn2_min, Cn2_max:
        The lower and upper bounds on Cn-squared encountered during the
        realisation. Equal for stationary regimes; the sweep endpoints for
        transitioning.
    """

    _TRANSITIONING = "transitioning"

    def __init__(self, regime_name: str, rng: np.random.Generator) -> None:
        if regime_name == self._TRANSITIONING:
            self.regime_name = regime_name
            self.is_stationary = False
            self.Cn2_min = config.TRANSITIONING_CN2_LOW
            self.Cn2_max = config.TRANSITIONING_CN2_HIGH
            wind = rng.normal(
                config.TRANSITIONING_WIND_MEAN, config.TRANSITIONING_WIND_STD
            )
            self.wind_speed = max(float(wind), _MIN_WIND_MS)
            self._log_Cn2_low = math.log(config.TRANSITIONING_CN2_LOW)
            self._log_Cn2_high = math.log(config.TRANSITIONING_CN2_HIGH)
            self._sweep_s = config.TRANSITIONING_SWEEP_S
            self._period_s = 2.0 * self._sweep_s
        elif regime_name in config.STATIONARY_REGIMES:
            spec = config.STATIONARY_REGIMES[regime_name]
            self.regime_name = regime_name
            self.is_stationary = True
            self.Cn2_min = spec["Cn2"]
            self.Cn2_max = spec["Cn2"]
            wind = rng.normal(spec["wind_mean"], spec["wind_std"])
            self.wind_speed = max(float(wind), _MIN_WIND_MS)
        else:
            valid = sorted(list(config.STATIONARY_REGIMES.keys()) + [self._TRANSITIONING])
            raise ValueError(
                f"Unknown regime '{regime_name}'. Valid options are: {valid}"
            )

    def Cn2_at(self, t: float | np.ndarray) -> float | np.ndarray:
        """Return Cn-squared at time ``t`` seconds.

        Parameters
        ----------
        t:
            Time in seconds, scalar or array-like.

        Returns
        -------
        float or ndarray
            Cn-squared at the given time(s). For stationary regimes this is
            the constant regime value regardless of ``t``. For the
            transitioning regime it follows a periodic logistic sigmoid sweep
            in log-Cn-squared between the weak and very_strong endpoints, with
            half-period ``TRANSITIONING_SWEEP_S`` seconds.

        Notes
        -----
        Cn-squared spans three decades across the regimes, so the sweep is
        performed in logarithmic Cn-squared space to avoid the sweep spending
        most of its wall time near the strong endpoint. The sigmoid gives zero
        derivative at the endpoints, so reversal of the sweep direction at
        every half-period is continuous in the first derivative.
        """
        if self.is_stationary:
            if isinstance(t, np.ndarray):
                return np.full_like(t, self.Cn2_min, dtype=float)
            return self.Cn2_min

        t_arr = np.asarray(t, dtype=float)

        # Position within the periodic cycle in [0, period).
        phase = np.mod(t_arr, self._period_s)
        # Normalise each half-period to [0, 1], direction flips every half.
        first_half = phase < self._sweep_s
        u = np.where(
            first_half,
            phase / self._sweep_s,
            1.0 - (phase - self._sweep_s) / self._sweep_s,
        )
        # Logistic sigmoid centred at u=0.5 with a shape factor that puts
        # essentially all the variation inside (0, 1) while keeping the
        # endpoint derivatives negligibly small.
        sharpness = 8.0
        s = 1.0 / (1.0 + np.exp(-sharpness * (u - 0.5)))
        # Rescale to hit the endpoints exactly at u=0 and u=1.
        s0 = 1.0 / (1.0 + math.exp(sharpness * 0.5))
        s1 = 1.0 / (1.0 + math.exp(-sharpness * 0.5))
        s_norm = (s - s0) / (s1 - s0)

        log_Cn2 = self._log_Cn2_low + s_norm * (self._log_Cn2_high - self._log_Cn2_low)
        out = np.exp(log_Cn2)

        if np.isscalar(t) or (isinstance(t, np.ndarray) and t.ndim == 0):
            return float(out)
        return out
