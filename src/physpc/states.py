from __future__ import annotations

import numpy as np

from .parameters import AccessScaleParameters, GDrainParameters


def update_z(z: float, q: float, dt_s: float, tau_s: float) -> float:
    """One exponential LTI update for transient burden Z."""

    if tau_s <= 0:
        raise ValueError("tau_s must be positive.")
    dt = max(0.0, float(dt_s))
    alpha = np.exp(-dt / float(tau_s))
    return float(alpha * float(z) + (1.0 - alpha) * float(q))


def compute_z_series(
    q: np.ndarray | list[float],
    time_s: np.ndarray | list[float],
    tau_s: float,
    z0: float = 0.0,
) -> np.ndarray:
    """Compute transient burden Z over a prepared demand series."""

    demand = np.asarray(q, dtype=float)
    time = np.asarray(time_s, dtype=float)
    if demand.ndim != 1 or time.shape != demand.shape:
        raise ValueError("q and time_s must be one-dimensional arrays with matching shape.")
    if tau_s <= 0:
        raise ValueError("tau_s must be positive.")
    if np.any(np.diff(time) < 0):
        raise ValueError("time_s must be non-decreasing.")

    z = np.empty_like(demand, dtype=float)
    z[0] = float(z0)
    for idx in range(1, demand.size):
        dt = max(0.0, float(time[idx] - time[idx - 1]))
        q_mid = 0.5 * (float(demand[idx]) + float(demand[idx - 1]))
        z[idx] = update_z(float(z[idx - 1]), q_mid, dt, tau_s)
    return z


def g_input_from_power(
    power_wkg: np.ndarray | list[float] | float,
    params: GDrainParameters = GDrainParameters(),
) -> np.ndarray:
    """Compute capped G-channel input min(MP/MP0, g_cap)."""

    if params.mp0_wkg <= 0:
        raise ValueError("params.mp0_wkg must be positive.")
    raw = np.asarray(power_wkg, dtype=float) / float(params.mp0_wkg)
    return np.minimum(raw, float(params.g_cap))


def update_g(g: float, power_wkg: float, dt_s: float, params: GDrainParameters = GDrainParameters()) -> float:
    """One cumulative G update."""

    dt = max(0.0, float(dt_s))
    g_star = float(g_input_from_power(power_wkg, params))
    return float(g + params.k_g * max(0.0, g_star - 1.0) * dt)


def compute_g_series_from_power(
    power_wkg: np.ndarray | list[float],
    time_s: np.ndarray | list[float],
    params: GDrainParameters = GDrainParameters(),
    g0: float = 0.0,
) -> np.ndarray:
    """Compute cumulative non-recoverable drain G from metabolic power."""

    power = np.asarray(power_wkg, dtype=float)
    time = np.asarray(time_s, dtype=float)
    if power.ndim != 1 or time.shape != power.shape:
        raise ValueError("power_wkg and time_s must be one-dimensional arrays with matching shape.")
    if np.any(np.diff(time) < 0):
        raise ValueError("time_s must be non-decreasing.")

    g = np.empty_like(power, dtype=float)
    g[0] = float(g0)
    for idx in range(1, power.size):
        dt = max(0.0, float(time[idx] - time[idx - 1]))
        p_mid = 0.5 * (float(power[idx]) + float(power[idx - 1]))
        g[idx] = update_g(float(g[idx - 1]), p_mid, dt, params)
    return g


def capacity_scale_from_g(
    g: np.ndarray | list[float] | float,
    params: GDrainParameters = GDrainParameters(),
) -> np.ndarray:
    """Capacity ceiling phi(G) = max(phi_min, 1 - c * G^gamma)."""

    g_arr = np.maximum(0.0, np.asarray(g, dtype=float))
    phi = 1.0 - float(params.capacity_c) * np.power(g_arr, float(params.capacity_gamma))
    return np.maximum(float(params.capacity_floor), phi)


def compute_access_scale(
    z: np.ndarray | list[float] | float,
    zcrit: float,
    capacity_scale: np.ndarray | list[float] | float,
    params: AccessScaleParameters = AccessScaleParameters(),
) -> np.ndarray:
    """Compute bounded access scale rho from Z and G-derived capacity scale."""

    if zcrit <= 0:
        raise ValueError("zcrit must be positive.")
    sharpness = max(float(params.acute_sharpness), 1e-9)
    z_arr = np.maximum(0.0, np.asarray(z, dtype=float))
    cap = np.clip(np.asarray(capacity_scale, dtype=float), 0.0, 1.0)
    acute_util = z_arr / float(zcrit)
    acute_excess = np.logaddexp(0.0, sharpness * (acute_util - float(params.acute_onset))) / sharpness
    g_loss = np.maximum(0.0, 1.0 - cap)
    raw = 1.0 - float(params.g_weight) * g_loss - float(params.acute_weight) * acute_excess
    return np.minimum(1.0, np.maximum(float(params.floor), raw))

