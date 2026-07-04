from __future__ import annotations

import math

import numpy as np

from .parameters import PitchControlParameters


def pitch_control_sigmoid_probability(T: float, tta: np.ndarray, tti_sigma: float) -> np.ndarray:
    scale = math.pi / math.sqrt(3.0) / float(tti_sigma)
    return 1.0 / (1.0 + np.exp(-np.clip(scale * (float(T) - tta), -60.0, 60.0)))


def compute_pc_from_tta(
    att_tta: np.ndarray | list[float],
    def_tta: np.ndarray | list[float],
    ball_travel_time_s: float = 0.0,
    att_is_gk: np.ndarray | list[bool] | None = None,
    def_is_gk: np.ndarray | list[bool] | None = None,
    params: PitchControlParameters = PitchControlParameters(),
) -> tuple[float, float, bool]:
    """Compute attacker and defender pitch-control probabilities from TTA arrays."""

    att = np.asarray(att_tta, dtype=float)
    deff = np.asarray(def_tta, dtype=float)
    if att_is_gk is None:
        att_gk = np.zeros(att.shape, dtype=bool)
    else:
        att_gk = np.asarray(att_is_gk, dtype=bool)
    if def_is_gk is None:
        def_gk = np.zeros(deff.shape, dtype=bool)
    else:
        def_gk = np.asarray(def_is_gk, dtype=bool)
    if att_gk.shape != att.shape:
        raise ValueError("att_is_gk must have the same shape as att_tta.")
    if def_gk.shape != deff.shape:
        raise ValueError("def_is_gk must have the same shape as def_tta.")

    att_mask = np.isfinite(att)
    def_mask = np.isfinite(deff)
    att = att[att_mask]
    deff = deff[def_mask]
    att_gk = att_gk[att_mask]
    def_gk = def_gk[def_mask]
    if att.size == 0 and deff.size == 0:
        return float("nan"), float("nan"), False
    if att.size == 0:
        return 0.0, 1.0, True
    if deff.size == 0:
        return 1.0, 0.0, True

    tau_min_att = float(np.nanmin(att))
    tau_min_def = float(np.nanmin(deff))
    ball_time = float(ball_travel_time_s)
    if tau_min_att - max(ball_time, tau_min_def) >= params.time_to_control_def:
        return 0.0, 1.0, True
    if tau_min_def - max(ball_time, tau_min_att) >= params.time_to_control_att:
        return 1.0, 0.0, True

    att_keep = att - tau_min_att < params.time_to_control_att
    def_keep = deff - tau_min_def < params.time_to_control_def
    att_lambda = np.where(att_gk[att_keep], params.lambda_gk, params.lambda_att).astype(float)
    def_lambda = np.where(def_gk[def_keep], params.lambda_gk, params.lambda_def).astype(float)
    att = att[att_keep]
    deff = deff[def_keep]

    p_att = 0.0
    p_def = 0.0
    converged = False
    for T in np.arange(ball_time, ball_time + params.max_int_time_s, params.int_dt_s):
        remaining = max(0.0, 1.0 - p_att - p_def)
        if remaining <= params.model_converge_tol:
            converged = True
            break
        p_att += (
            remaining
            * float(np.sum(pitch_control_sigmoid_probability(float(T), att, params.tti_sigma) * att_lambda))
            * params.int_dt_s
        )
        p_def += (
            remaining
            * float(np.sum(pitch_control_sigmoid_probability(float(T), deff, params.tti_sigma) * def_lambda))
            * params.int_dt_s
        )
    total = p_att + p_def
    if total > 1.0:
        p_att /= total
        p_def /= total
    return float(p_att), float(p_def), converged

