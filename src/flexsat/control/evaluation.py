from collections.abc import Callable
from dataclasses import dataclass
import math
import numpy as np

from flexsat.flexible.components import (
    ClosedLoopResult,
    GyroParams,
    WheelActuatorParams,
    simulate_single_axis_closed_loop,
)
from flexsat.flexible.hybrid_model import FlexibleSpacecraftParams

RAD_TO_ARCSEC = (180.0 / math.pi) * 3600.0


@dataclass(frozen=True, slots=True)
class SlewMetrics:
    stable:              bool
    settled:             bool
    settling_time_s:     float
    residual_modal_amp:  float
    pointing_rms_arcsec: float
    jitter_arcsec:       float
    peak_torque_nm:      float
    saturation_fraction: float
    peak_momentum_nms:   float


@dataclass(frozen=True, slots=True)
class MonteCarloSummary:
    n_trials:                 int
    stability_rate:           float
    settling_time_median_s:   float
    settling_time_p95_s:      float
    residual_modal_median:    float
    residual_modal_p95:       float
    pointing_rms_median_asec: float
    pointing_rms_p95_asec:    float
    jitter_median_asec:       float
    jitter_p95_asec:          float
    worst_peak_momentum_nms:  float
    trials:                   tuple[SlewMetrics, ...]


def compute_slew_metrics(
    res: ClosedLoopResult,
    theta_ref: float,
    tail_start_s: float,
    settle_tol_rad: float = math.radians(0.1),
    max_torque: float | None = None,
    stable_err_limit_rad: float = math.radians(2.0),
) -> SlewMetrics:
  if not (math.isfinite(theta_ref) and math.isfinite(tail_start_s) and settle_tol_rad > 0.0):
    raise ValueError

  err = res.theta - float(theta_ref)
  tail_mask = res.t >= tail_start_s
  if not np.any(tail_mask):
    raise ValueError("tail_start_s exceeds simulation duration.")

  finite_ok = bool(np.all(np.isfinite(res.x)) and np.all(np.isfinite(res.u_act)))
  above = np.where(np.abs(err) > settle_tol_rad)[0]
  if above.size == 0:
    settled, t_settle = True, float(res.t[0])
  elif int(above[-1]) + 1 < res.t.size:
    settled, t_settle = True, float(res.t[int(above[-1]) + 1])
  else:
    settled, t_settle = False, math.inf
  err_tail = err[tail_mask]
  th_tail  = res.theta[tail_mask]
  eta_tail = res.eta[:, tail_mask]

  rms_asec    = float(np.sqrt(np.mean(err_tail ** 2))) * RAD_TO_ARCSEC
  jitter_asec = float(np.std(th_tail)) * RAD_TO_ARCSEC
  res_modal   = float(np.max(np.abs(eta_tail)))
  peak_u = float(np.max(np.abs(res.u_act)))
  peak_h = float(np.max(np.abs(res.h_w)))
  if max_torque is not None and max_torque > 0.0:
    sat_frac = float(np.mean(np.abs(res.u_cmd) > max_torque))
  else:
    sat_frac = 0.0
  u_tail_mask = res.t[:-1] >= tail_start_s
  u_tail_max  = float(np.max(np.abs(res.u_act[u_tail_mask]))) if np.any(u_tail_mask) else 0.0
  torque_bound = (0.5 * max_torque) if (max_torque is not None and max_torque > 0.0) else 1e6
  stable = bool(
    finite_ok
    and float(np.max(np.abs(err_tail))) < stable_err_limit_rad
    and u_tail_max < torque_bound
  )

  return SlewMetrics(
    stable=stable,
    settled=settled,
    settling_time_s=t_settle,
    residual_modal_amp=res_modal,
    pointing_rms_arcsec=rms_asec,
    jitter_arcsec=jitter_asec,
    peak_torque_nm=peak_u,
    saturation_fraction=sat_frac,
    peak_momentum_nms=peak_h,
  )


def sample_perturbed_plant(
    nominal_params: FlexibleSpacecraftParams,
    rng: np.random.Generator,
    omega_rel_bounds: tuple[float, float] = (-0.20, 0.20),
    zeta_bounds: tuple[float, float] = (0.002, 0.02),
) -> FlexibleSpacecraftParams:
  lo_w, hi_w = omega_rel_bounds
  lo_z, hi_z = zeta_bounds
  if lo_w <= -1.0 or lo_w > hi_w or lo_z < 0.0 or lo_z > hi_z : raise ValueError

  m = nominal_params.n_modes
  w_scales  = rng.uniform(1.0 + lo_w, 1.0 + hi_w, size=m)
  new_omega = nominal_params.omega * w_scales
  new_zeta  = rng.uniform(lo_z, hi_z, size=m)

  return FlexibleSpacecraftParams(
    inertia=nominal_params.inertia,
    omega=new_omega,
    zeta=new_zeta,
    delta=nominal_params.delta.copy(),
  )


def _safe_percentile(arr: np.ndarray, q: float) -> float:
  if np.all(np.isfinite(arr)):
    return float(np.percentile(arr, q))
  sorted_arr = np.sort(arr)
  idx = int(math.ceil((q / 100.0) * (sorted_arr.size - 1)))
  idx = max(0, min(sorted_arr.size - 1, idx))
  return float(sorted_arr[idx])


def run_monte_carlo(
    nominal_truth_params: FlexibleSpacecraftParams,
    controller_factory: Callable[[], Callable[[float, float, float], float]],
    n_trials: int,
    dt: float,
    n_steps: int,
    theta_ref: float,
    tail_start_s: float,
    settle_tol_rad: float = math.radians(0.1),
    wheel_params: WheelActuatorParams | None = None,
    gyro_params: GyroParams | None = None,
    angle_delay_s: float = 0.0,
    omega_rel_bounds: tuple[float, float] = (-0.20, 0.20),
    zeta_bounds: tuple[float, float] = (0.002, 0.02),
    seed: int = 42,
) -> MonteCarloSummary:
  if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1 : raise ValueError

  rng        = np.random.default_rng(seed)
  max_torque = None if wheel_params is None else wheel_params.max_torque
  trial_list = []

  for _ in range(n_trials):
    pert_plant = sample_perturbed_plant(nominal_truth_params, rng, omega_rel_bounds, zeta_bounds)
    ctrl       = controller_factory()
    res        = simulate_single_axis_closed_loop(
      pert_plant, dt, n_steps, ctrl,
      wheel_params=wheel_params, gyro_params=gyro_params,
      angle_delay_s=angle_delay_s, rng=rng,
    )
    metrics = compute_slew_metrics(res, theta_ref, tail_start_s, settle_tol_rad, max_torque=max_torque)
    trial_list.append(metrics)

  stab_rate = float(np.mean([1.0 if m.stable else 0.0 for m in trial_list]))
  ts_arr    = np.array([m.settling_time_s     for m in trial_list], dtype=float)
  mod_arr   = np.array([m.residual_modal_amp  for m in trial_list], dtype=float)
  rms_arr   = np.array([m.pointing_rms_arcsec for m in trial_list], dtype=float)
  jit_arr   = np.array([m.jitter_arcsec       for m in trial_list], dtype=float)
  mom_arr   = np.array([m.peak_momentum_nms   for m in trial_list], dtype=float)

  return MonteCarloSummary(
    n_trials=n_trials,
    stability_rate=stab_rate,
    settling_time_median_s=_safe_percentile(ts_arr, 50.0),
    settling_time_p95_s=_safe_percentile(ts_arr, 95.0),
    residual_modal_median=_safe_percentile(mod_arr, 50.0),
    residual_modal_p95=_safe_percentile(mod_arr, 95.0),
    pointing_rms_median_asec=_safe_percentile(rms_arr, 50.0),
    pointing_rms_p95_asec=_safe_percentile(rms_arr, 95.0),
    jitter_median_asec=_safe_percentile(jit_arr, 50.0),
    jitter_p95_asec=_safe_percentile(jit_arr, 95.0),
    worst_peak_momentum_nms=float(np.max(mom_arr)),
    trials=tuple(trial_list),
  )