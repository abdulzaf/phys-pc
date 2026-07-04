from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .parameters import MovementParameters


@dataclass(frozen=True)
class TTAResult:
    """Kinematic and physiology-adjusted time-to-arrive result."""

    tta_kin_s: float
    tta_phys_s: float
    rho: float
    distance_m: float
    projected_start_speed_mps: float
    effective_vmax_mps: float
    effective_accel_mps2: float


def _ceil_to_step(value: float, step: float) -> float:
    if step <= 0 or not math.isfinite(value):
        return float(value)
    return float(math.ceil((value - 1e-12) / step) * step)


def arrival_time_accel_coast(
    distance_m: float,
    start_speed_mps: float,
    vmax_mps: float,
    accel_max_mps2: float,
) -> float:
    """Analytic accel-coast arrival time for a straight-line target."""

    distance = max(0.0, float(distance_m))
    if distance <= 1e-9:
        return 0.0
    vmax = max(float(vmax_mps), 1e-9)
    accel = max(float(accel_max_mps2), 1e-9)
    v0 = min(max(0.0, float(start_speed_mps)), vmax)

    t_to_vmax = max(0.0, (vmax - v0) / accel)
    d_accel = v0 * t_to_vmax + 0.5 * accel * t_to_vmax**2
    if distance <= d_accel:
        return float((-v0 + math.sqrt(v0**2 + 2.0 * accel * distance)) / accel)
    return float(t_to_vmax + (distance - d_accel) / vmax)


def compute_tta_phys(
    distance_m: float,
    projected_start_speed_mps: float,
    rho: float,
    movement: MovementParameters = MovementParameters(),
) -> TTAResult:
    """Compute TTAkin and TTAphys for a distance and projected start speed."""

    rho_clean = min(1.0, max(0.0, float(rho)))
    kin_move = arrival_time_accel_coast(
        distance_m=distance_m,
        start_speed_mps=projected_start_speed_mps,
        vmax_mps=movement.vmax_mps,
        accel_max_mps2=movement.accel_max_mps2,
    )
    effective_vmax = max(1e-9, float(movement.vmax_mps) * rho_clean)
    effective_accel = max(1e-9, float(movement.accel_max_mps2) * rho_clean)
    effective_start = min(max(0.0, float(projected_start_speed_mps)), effective_vmax)
    phys_move = arrival_time_accel_coast(
        distance_m=distance_m,
        start_speed_mps=effective_start,
        vmax_mps=effective_vmax,
        accel_max_mps2=effective_accel,
    )
    kin_total = float(movement.reaction_time_s) + kin_move
    phys_total = float(movement.reaction_time_s) + phys_move
    kin_total = _ceil_to_step(kin_total, float(movement.scan_step_s))
    phys_total = _ceil_to_step(phys_total, float(movement.scan_step_s))
    if kin_total > movement.max_time_s:
        kin_total = float("inf")
    if phys_total > movement.max_time_s:
        phys_total = float("inf")
    return TTAResult(
        tta_kin_s=kin_total,
        tta_phys_s=phys_total,
        rho=rho_clean,
        distance_m=float(distance_m),
        projected_start_speed_mps=float(projected_start_speed_mps),
        effective_vmax_mps=effective_vmax,
        effective_accel_mps2=effective_accel,
    )


def compute_tta_phys_to_target(
    player_xy: tuple[float, float] | np.ndarray,
    target_xy: tuple[float, float] | np.ndarray,
    velocity_xy: tuple[float, float] | np.ndarray,
    rho: float,
    movement: MovementParameters = MovementParameters(),
) -> TTAResult:
    """Compute TTAphys from a player state to one target point."""

    player = np.asarray(player_xy, dtype=float)
    target = np.asarray(target_xy, dtype=float)
    velocity = np.asarray(velocity_xy, dtype=float)
    if player.shape != (2,) or target.shape != (2,) or velocity.shape != (2,):
        raise ValueError("player_xy, target_xy, and velocity_xy must contain two values each.")
    delta = target - player
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-9:
        projected_speed = 0.0
    else:
        direction = delta / distance
        projected_speed = max(0.0, float(np.dot(velocity, direction)))
    return compute_tta_phys(
        distance_m=distance,
        projected_start_speed_mps=projected_speed,
        rho=rho,
        movement=movement,
    )

