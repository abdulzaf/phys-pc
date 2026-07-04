from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from .parameters import CapacityCurve, GDrainParameters
from .states import g_input_from_power


def _finite(values: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def estimate_mp95_reference(power_wkg: np.ndarray | list[float], quantile: float = 0.95) -> float:
    """Estimate an MP95 reference from prepared metabolic-power samples."""

    finite = _finite(power_wkg)
    if finite.size == 0:
        raise ValueError("power_wkg contains no finite values.")
    return float(np.quantile(finite, quantile))


def rolling_mean_power(power_wkg: np.ndarray | list[float], sample_rate_hz: float, duration_s: float) -> np.ndarray:
    """Rolling mean power for one uniformly sampled player trajectory."""

    values = np.asarray(power_wkg, dtype=float)
    if values.ndim != 1:
        raise ValueError("power_wkg must be one-dimensional.")
    if sample_rate_hz <= 0 or duration_s <= 0:
        raise ValueError("sample_rate_hz and duration_s must be positive.")
    window = max(1, int(round(float(sample_rate_hz) * float(duration_s))))
    if window > values.size:
        return np.asarray([], dtype=float)

    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)
    sums = np.convolve(filled, np.ones(window, dtype=float), mode="valid")
    counts = np.convolve(finite.astype(float), np.ones(window, dtype=float), mode="valid")
    out = np.full(sums.shape, np.nan, dtype=float)
    valid = counts == window
    out[valid] = sums[valid] / float(window)
    return out


def maximal_mean_power(
    power_wkg: np.ndarray | list[float],
    sample_rate_hz: float,
    durations_s: np.ndarray | list[float],
) -> np.ndarray:
    """Compute a maximal mean-power vector for one player trajectory."""

    output = []
    for duration in np.asarray(durations_s, dtype=float):
        rolling = rolling_mean_power(power_wkg, sample_rate_hz, float(duration))
        finite = rolling[np.isfinite(rolling)]
        output.append(float(np.max(finite)) if finite.size else np.nan)
    return np.asarray(output, dtype=float)


def estimate_power_duration_envelope(
    mmp_by_player: np.ndarray,
    quantile: float = 0.995,
) -> np.ndarray:
    """Pool player-level MMP curves into a robust role/cohort envelope."""

    matrix = np.asarray(mmp_by_player, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("mmp_by_player must be a 2D array: players x durations.")
    return np.nanquantile(matrix, quantile, axis=0)


def fit_power_duration_curve(
    durations_s: np.ndarray | list[float],
    mmp_wkg: np.ndarray | list[float],
) -> CapacityCurve:
    """Fit C_PD(T) = theta1 + theta2 / (T + theta3)."""

    durations = np.asarray(durations_s, dtype=float)
    power = np.asarray(mmp_wkg, dtype=float)
    mask = np.isfinite(durations) & np.isfinite(power) & (durations > 0) & (power > 0)
    if np.count_nonzero(mask) < 3:
        raise ValueError("At least three finite duration/power points are required.")
    durations = durations[mask]
    power = power[mask]

    def curve(duration: np.ndarray, theta1: float, theta2: float, theta3: float) -> np.ndarray:
        return theta1 + theta2 / (duration + theta3)

    theta1_0 = max(0.1, float(np.min(power) * 0.85))
    theta2_0 = max(0.1, float((np.max(power) - theta1_0) * (np.min(durations) + 10.0)))
    theta3_0 = 10.0
    params, _ = curve_fit(
        curve,
        durations,
        power,
        p0=[theta1_0, theta2_0, theta3_0],
        bounds=([0.0, 0.0, 0.0], [np.inf, np.inf, np.inf]),
        maxfev=20000,
    )
    return CapacityCurve(
        theta1_wkg=float(params[0]),
        theta2_wkg_s=float(params[1]),
        theta3_s=float(params[2]),
    )


def lti_burden_cv(
    durations_s: np.ndarray | list[float],
    power_wkg: np.ndarray | list[float],
    tau_s: float,
    duration_range_s: tuple[float, float] = (10.0, 180.0),
) -> float:
    """Coefficient of variation of B_tau(T) = Pmax(T) * (1 - exp(-T/tau))."""

    durations = np.asarray(durations_s, dtype=float)
    power = np.asarray(power_wkg, dtype=float)
    lo, hi = duration_range_s
    mask = np.isfinite(durations) & np.isfinite(power) & (durations >= lo) & (durations <= hi)
    if np.count_nonzero(mask) < 2:
        raise ValueError("At least two finite points are required in duration_range_s.")
    burden = power[mask] * (1.0 - np.exp(-durations[mask] / float(tau_s)))
    mean = float(np.mean(burden))
    if mean <= 0:
        raise ValueError("Mean burden must be positive.")
    return float(np.std(burden, ddof=0) / mean)


def derive_lti_tau(
    durations_s: np.ndarray | list[float],
    mmp_wkg: np.ndarray | list[float],
    candidate_tau_s: np.ndarray | list[float] | None = None,
    duration_range_s: tuple[float, float] = (10.0, 180.0),
) -> float:
    """Select tau that minimizes burden-space CV over candidate values."""

    if candidate_tau_s is None:
        candidate_tau_s = np.arange(5.0, 61.0, 0.5)
    candidates = np.asarray(candidate_tau_s, dtype=float)
    candidates = candidates[np.isfinite(candidates) & (candidates > 0)]
    if candidates.size == 0:
        raise ValueError("candidate_tau_s must contain at least one positive finite value.")
    scores = np.asarray(
        [lti_burden_cv(durations_s, mmp_wkg, tau, duration_range_s) for tau in candidates],
        dtype=float,
    )
    return float(candidates[int(np.argmin(scores))])


def estimate_zcrit(z_series: np.ndarray | list[float], quantile: float = 0.95) -> float:
    """Estimate the transient-burden threshold Zcrit from prepared Z samples."""

    finite = _finite(z_series)
    if finite.size == 0:
        raise ValueError("z_series contains no finite values.")
    return float(np.quantile(finite, quantile))


def cumulative_g_load_from_power(
    power_wkg: np.ndarray | list[float],
    time_s: np.ndarray | list[float],
    params: GDrainParameters = GDrainParameters(),
) -> float:
    """Compute L = integral max(0, min(MP/MP0, g_cap) - 1) dt."""

    time = np.asarray(time_s, dtype=float)
    g_input = g_input_from_power(power_wkg, params)
    if time.ndim != 1 or g_input.shape != time.shape:
        raise ValueError("power_wkg and time_s must be one-dimensional arrays with matching shape.")
    if np.any(np.diff(time) < 0):
        raise ValueError("time_s must be non-decreasing.")
    excess = np.maximum(0.0, g_input - 1.0)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(excess, time))
    return float(np.trapz(excess, time))


def calibrate_g_drain_rate(
    cumulative_load_end: np.ndarray | list[float],
    anchor_quantile: float = 0.75,
) -> float:
    """Set k_G = 1 / L_ref for a chosen final-load anchor quantile."""

    finite = _finite(cumulative_load_end)
    finite = finite[finite > 0]
    if finite.size == 0:
        raise ValueError("cumulative_load_end must contain positive finite values.")
    l_ref = float(np.quantile(finite, anchor_quantile))
    if l_ref <= 0:
        raise ValueError("Anchor load must be positive.")
    return float(1.0 / l_ref)

