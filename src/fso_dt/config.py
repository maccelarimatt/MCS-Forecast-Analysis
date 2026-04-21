"""Physical constants, link parameters, and turbulence regime definitions.

Single source of truth for numerical values used across the Phase A channel
model. No other module in the package should define physical constants or
regime parameters they should import from here instead.

All quantities are in SI units unless the name carries an explicit unit suffix
(for example ``TX_POWER_DBM``). Distances are in metres, wavelengths in metres,
wind speeds in metres per second, and times in seconds.
"""

from __future__ import annotations

import math
from typing import Final

# ---------------------------------------------------------------------------
# Free-space optical link parameters
# ---------------------------------------------------------------------------

WAVELENGTH_M: Final[float] = 1550e-9
"""Laser wavelength in metres (1550 nm, standard telecoms band)."""

LINK_DISTANCE_M: Final[float] = 800.0
"""Horizontal path length in metres (Wits testbed nominal)."""

TX_POWER_DBM: Final[float] = 9.0
"""Transmit optical power in dBm (9 dBm equals 8 mW, which is the canonical
value for the testbed collimator)."""

TX_POWER_MW: Final[float] = 10.0 ** (TX_POWER_DBM / 10.0)

RX_APERTURE_DIAMETER_M: Final[float] = 75e-3
"""Receiver aperture clear diameter in metres."""

PEAK_RX_POWER_DBM: Final[float] = -3.0
"""Peak received optical power in dBm, used as the upper clip in the dynamic
range. Corresponds to the lossless channel fade minus alignment and coupling
budget, and sets the upper rail for the mean-power sampler."""

LINK_FAILURE_POWER_DBM: Final[float] = -27.0
"""Link failure threshold in dBm. Below this power, the forward link is
declared outage. Used as the lower clip for the mean-power sampler."""

FADE_MARGIN_DB: Final[float] = 24.0
"""Link fade margin in dB. Equals PEAK_RX_POWER_DBM minus
LINK_FAILURE_POWER_DBM."""

SAMPLE_RATE_HZ: Final[float] = 10_000.0
"""Target output sample rate for the interpolated channel series."""

DT_S: Final[float] = 1.0 / SAMPLE_RATE_HZ
"""Output sample period in seconds."""

WAVENUMBER_M: Final[float] = 2.0 * math.pi / WAVELENGTH_M
"""Optical wavenumber k = 2 pi / lambda, used across turbulence formulas."""

# ---------------------------------------------------------------------------
# Empirical SNR model (Dindar et al., J. Lightwave Technol.)
# ---------------------------------------------------------------------------

SNR_SLOPE_DB_PER_DBM: Final[float] = 0.92
"""Slope of SNR_dB vs received-power-dBm regression from the reference paper."""
"""(29-7)/(-3-(-27)) = 0.92"""

SNR_INTERCEPT_DB: Final[float] = 31.76
"""Intercept of the empirical SNR regression, in dB."""
"""29-0.92(-3) = 31.76"""

# ---------------------------------------------------------------------------
# Turbulence outer scale
# ---------------------------------------------------------------------------

OUTER_SCALE_M: Final[float] = 25.0
"""Von Kármán outer scale of turbulence in metres.

The Wits 800 m link uses rooftop mounts on 4- and 5-storey
buildings, placing the beam approximately 12-18 m above ground in
the atmospheric boundary layer. For near-horizontal paths at this
height, Lüdi and Magun (Radio Science 37(2), 2002) measured
horizontal outer scales typically between 10 and 100 m, with
strong dependence on atmospheric stability. Building geometry
contributes additional turbulence at scales set by the structures
themselves (mechanical wakes, convective plumes from heated roof
surfaces), which also falls within this range.

The chosen value of 25 m represents a median estimate across
typical diurnal conditions. Sensitivity to this parameter is
second-order for aperture-averaged scintillation at 1550 nm over
800 m (see Phase A verification, Figure X).

Reference: A. Lüdi and A. Magun, 'Near-horizontal line-of-sight
millimeter-wave propagation measurements for the determination of
outer length scales and anisotropy of turbulent refractive index
fluctuations in the lower troposphere,' Radio Science 37(2), 2002."""

# ---------------------------------------------------------------------------
# Mean received power sampling distribution (decoupled from turbulence regime)
# ---------------------------------------------------------------------------

MEAN_POWER_DIST_MEAN_DBM: Final[float] = -15.0
"""Centre of the per-realisation mean-power distribution, in dBm. This is the
v2 moderate-regime value, chosen as the midpoint of the usable dynamic range."""

MEAN_POWER_DIST_STD_DB: Final[float] = 4.0
"""Standard deviation of the per-realisation mean-power distribution.
Chosen to match the order of magnitude of session-to-session
variation in received optical power reported in Dindar et al.
(Fig. 4, ~10 dB within-session drift from thermal and mechanical
effects) and such that the ±3σ distribution spread (24 dB) fills
the available fade margin without routinely hitting the clip bounds."""

MEAN_POWER_CLIP_LOW_DBM: Final[float] = LINK_FAILURE_POWER_DBM + 3.0
"""Lower clip for the sampled mean power, 3 dB above link failure."""

MEAN_POWER_CLIP_HIGH_DBM: Final[float] = PEAK_RX_POWER_DBM
"""Upper clip for the sampled mean power, at peak receive power."""

# ---------------------------------------------------------------------------
# Stationary turbulence regimes
# ---------------------------------------------------------------------------

STATIONARY_REGIMES: Final[dict[str, dict[str, float]]] = {
    "weak": {
        "Cn2": 5e-16,
        "wind_mean": 2.0,
        "wind_std": 0.5,
    },
    "moderate": {
        "Cn2": 5e-15,
        "wind_mean": 5.0,
        "wind_std": 1.5,
    },
    "strong": {
        "Cn2": 5e-14,
        "wind_mean": 8.0,
        "wind_std": 2.0,
    },
    "very_strong": {
        "Cn2": 5e-13,
        "wind_mean": 10.0,
        "wind_std": 3.0,
    },
}
"""Four stationary turbulence regimes spanning the operational range of Cn2
for a near-ground horizontal atmospheric path.

The four values are logarithmically spaced from 5e-16 to 5e-13 m^(-2/3), 
covering the central portion of the Andrews-Phillips turbulence classification
(weak: Cn2 <= 1e-17; strong: Cn2 >= 1e-13; Andrews and Phillips, Laser Beam
Propagation through Random Media, 2nd ed., 2005). The chosen range samples
four decades of Cn2, which span the typical diurnal variation observed at
near-ground horizontal paths over a temperate site.

Note on naming: the regime labels (weak, moderate, strong, very_strong)
refer to the relative Cn2 magnitude within the simulation, not to the
Andrews-Phillips weak-fluctuation (sigma^2_R << 1) versus strong-fluctuation
(sigma^2_R >> 1) classification. For an 800 m link at 1550 nm, even the
"weak" regime produces sigma^2_R > 1 and the "strong" regimes are in the
scintillation saturation regime. The labels distinguish the simulated
regimes from each other rather than mapping to textbook terminology."""

"""                     Wind speed values are chosen to produce a wide range of coherence times
(tau_0 = 0.314 * r0 / v_wind) across the four regimes, spanning roughly
two-and-a-half orders of magnitude (~80 ms in the weak regime to ~0.26 ms
in the very_strong regime). This range is required so the neural network
architecture comparison sees prediction tasks of varying difficulty.

The regime-wind coupling is a stylised representation of typical
conditions: the weak regime corresponds to a calm, clear evening;
moderate to a mild afternoon; strong to a windy sunny day; very_strong
to gusty daytime conditions. For Johannesburg, the annual-average surface
wind speed is approximately 4-6 m/s (South African Weather Service data
for O. R. Tambo International Airport), so the moderate regime matches
climatological mean conditions while weak and strong regimes represent
lower and upper percentiles of typical daily variation.

Note that in reality, Cn2 and wind speed are not strongly correlated;
the coupling here is a simulation convenience that bundles both
parameters into a single regime label. The transitioning regime
(in TRANSITIONING_PARAMS) varies Cn2 continuously while wind remains
constant, to test the predictor's sensitivity to Cn2 changes alone."""

# ---------------------------------------------------------------------------
# Transitioning (non-stationary Cn2) regime
# ---------------------------------------------------------------------------

TRANSITIONING_SWEEP_S: Final[float] = 60.0
"""Duration in seconds of one half-period (weak to very_strong). A full period
of the periodic sigmoid sweep is therefore 2 times this value."""

TRANSITIONING_PROFILE: Final[str] = "sigmoid"
"""Shape of the Cn2 sweep. A logistic sigmoid has zero derivative at both
endpoints, which avoids discontinuities when the profile reverses direction."""

TRANSITIONING_CN2_LOW: Final[float] = STATIONARY_REGIMES["weak"]["Cn2"]
TRANSITIONING_CN2_HIGH: Final[float] = STATIONARY_REGIMES["very_strong"]["Cn2"]
TRANSITIONING_WIND_MEAN: Final[float] = STATIONARY_REGIMES["moderate"]["wind_mean"]
TRANSITIONING_WIND_STD: Final[float] = STATIONARY_REGIMES["moderate"]["wind_std"]
"""For the transitioning regime we sample wind once per realisation from the
moderate distribution, since wind is an independent atmospheric property and
should not be correlated with the Cn2 sweep."""

# ---------------------------------------------------------------------------
# Grid parameter bounds for the split-step propagator
# ---------------------------------------------------------------------------

DX_MIN_M: Final[float] = 3e-3
DX_MAX_M: Final[float] = 8e-3
"""Bounds on the pixel scale for the wave-optics grid, in metres."""

N_MIN: Final[int] = 32
N_MAX: Final[int] = 256
"""Bounds on the grid side length in pixels. The upper bound was raised from
the v2 cap of 128 because strong-regime r0 values of a few millimetres require
finer sampling to resolve phase gradients without aliasing."""

# ---------------------------------------------------------------------------
# Screen selection target
# ---------------------------------------------------------------------------

TARGET_PER_SCREEN_SIGMA2R: Final[float] = 0.1
"""Per-segment Rytov variance target used by ``compute_screen_count`` in
``channel.turbulence``. Follows Schmidt's split-step recommendation that each
segment remains in the weak-fluctuation regime so that the single-screen
assumption per segment is defensible."""
