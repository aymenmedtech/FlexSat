from dataclasses import dataclass
import math
import control as ct
import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_discrete_are

from flexsat.control.pd_notch import BiquadFilter, design_lowpass_biquad
from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    StateSpaceModel,
    build_hybrid_state_space,
    discretize_zoh,
)


@dataclass(frozen=True, slots=True)
class LQGDesign:
    discrete_model: StateSpaceModel
    k_lqr:          np.ndarray
    l_kalman:       np.ndarray


def _validate_symmetric_psd(mat: ArrayLike, n: int, name: str, strict_pd: bool = False) -> np.ndarray:
  m = np.asarray(mat, dtype=float)
  if m.shape != (n, n) or not np.all(np.isfinite(m)):
    raise ValueError(f"{name} must be a finite ({n}, {n}) matrix.")
  if not np.allclose(m, m.T, atol=1e-10, rtol=1e-10):
    raise ValueError(f"{name} must be symmetric.")
  m_sym = 0.5 * (m + m.T)
  min_eig = float(np.linalg.eigvalsh(m_sym)[0])
  if strict_pd and min_eig <= 0.0:
    raise ValueError(f"{name} must be positive definite.")
  if not strict_pd and min_eig < -1e-12:
    raise ValueError(f"{name} must be positive semidefinite.")
  return m_sym


def design_dlqr(
    discrete_model: StateSpaceModel,
    q_cost: ArrayLike,
    r_cost: float,
) -> np.ndarray:
  if discrete_model.dt is None : raise ValueError("Expected discrete-time StateSpaceModel.")
  if not (math.isfinite(r_cost) and r_cost > 0.0) : raise ValueError("r_cost must be > 0.")

  a_d = discrete_model.a
  b_d = discrete_model.b
  n_x = a_d.shape[0]
  q_m = _validate_symmetric_psd(q_cost, n_x, "q_cost", strict_pd=False)
  r_m = np.array([[float(r_cost)]], dtype=float)

  p_mat = solve_discrete_are(a_d, b_d, q_m, r_m)
  k_lqr = np.linalg.solve(r_m + b_d.T @ p_mat @ b_d, b_d.T @ p_mat @ a_d)
  return k_lqr


def design_kalman_observer(
    discrete_model: StateSpaceModel,
    q_process: ArrayLike,
    r_meas: ArrayLike,
) -> np.ndarray:
  if discrete_model.dt is None : raise ValueError("Expected discrete-time StateSpaceModel.")
  a_d = discrete_model.a
  c_m = discrete_model.c
  n_x = a_d.shape[0]
  n_y = c_m.shape[0]

  q_n = _validate_symmetric_psd(q_process, n_x, "q_process", strict_pd=False)
  r_n = _validate_symmetric_psd(r_meas,    n_y, "r_meas",    strict_pd=True)
  p_prior = solve_discrete_are(a_d.T, c_m.T, q_n, r_n)
  s_innov = c_m @ p_prior @ c_m.T + r_n
  l_gain  = np.linalg.solve(s_innov.T, (p_prior @ c_m.T).T).T
  return l_gain


def design_lqg(
    plant_params: FlexibleSpacecraftParams,
    dt: float,
    q_cost: ArrayLike,
    r_cost: float,
    q_process: ArrayLike,
    r_meas: ArrayLike,
) -> LQGDesign:
  ss_d  = discretize_zoh(build_hybrid_state_space(plant_params), dt)
  k_lqr = design_dlqr(ss_d, q_cost, r_cost)
  l_kal = design_kalman_observer(ss_d, q_process, r_meas)
  return LQGDesign(discrete_model=ss_d, k_lqr=k_lqr, l_kalman=l_kal)


class LQGController:
  def __init__(
      self,    
      design: LQGDesign,
      theta_ref: float,
      x_hat0: ArrayLike | None = None,
      torque_limit: float | None = None,
      lowpass_omega: float | None = None,
      lowpass_zeta: float = math.sqrt(0.5),
  ):
    if not math.isfinite(theta_ref) : raise ValueError
    if torque_limit is not None and (not math.isfinite(torque_limit) or torque_limit <= 0.0):
      raise ValueError

    self.design       = design
    self.theta_ref    = float(theta_ref)
    self.torque_limit = torque_limit
    self.lowpass_omega = lowpass_omega
    self.lowpass_zeta  = float(lowpass_zeta)

    ss_d     = design.discrete_model
    n_x      = ss_d.a.shape[0]
    self._a  = ss_d.a
    self._b  = ss_d.b[:, 0]
    self._c  = ss_d.c
    self._k  = design.k_lqr[0, :]
    self._l  = design.l_kalman

    self._x_ref = np.zeros(n_x, dtype=float)
    self._x_ref[0] = self.theta_ref

    self._x_hat0 = np.zeros(n_x, dtype=float) if x_hat0 is None else np.asarray(x_hat0, dtype=float).copy()
    if self._x_hat0.shape != (n_x,) or not np.all(np.isfinite(self._x_hat0)) : raise ValueError
    self.x_hat_prior = self._x_hat0.copy()
    self.x_hat_post  = self._x_hat0.copy()

    dt = ss_d.dt
    assert dt is not None
    self._lp = None if lowpass_omega is None else BiquadFilter(design_lowpass_biquad(lowpass_omega, dt, lowpass_zeta))

  def reset(self, x_hat0: ArrayLike | None = None) -> None:
    if x_hat0 is not None:
      arr = np.asarray(x_hat0, dtype=float).copy()
      if arr.shape != self._x_hat0.shape or not np.all(np.isfinite(arr)) : raise ValueError
      self._x_hat0 = arr
    self.x_hat_prior = self._x_hat0.copy()
    self.x_hat_post  = self._x_hat0.copy()
    if self._lp is not None : self._lp.reset()

  def __call__(self, _t: float, theta_meas: float, rate_meas: float) -> float:
    y_k = np.array([float(theta_meas), float(rate_meas)], dtype=float)
    innov = y_k - (self._c @ self.x_hat_prior)
    self.x_hat_post = self.x_hat_prior + (self._l @ innov)
    self._x_ref[0] = self.theta_ref
    u_cmd = -float(np.dot(self._k, self.x_hat_post - self._x_ref))
    if self._lp is not None:
      u_cmd = self._lp.step(u_cmd)

    u_pred = u_cmd
    if self.torque_limit is not None:
      u_pred = max(-self.torque_limit, min(self.torque_limit, u_cmd))
    self.x_hat_prior = (self._a @ self.x_hat_post) + (self._b * u_pred)
    return u_cmd

  def to_discrete_compensator_ss(self) -> ct.StateSpace:
    ss_d = self.design.discrete_model
    a_d, b_d, c_m = ss_d.a, ss_d.b, ss_d.c
    k_m, l_m      = self.design.k_lqr, self.design.l_kalman
    i_lc = np.eye(a_d.shape[0]) - l_m @ c_m

    if self._lp is None:
      a_cl = a_d - b_d @ k_m
      a_c = a_cl @ i_lc
      b_c = a_cl @ l_m
      c_c = k_m @ i_lc
      d_c = k_m @ l_m
      return ct.StateSpace(a_c, b_c, c_c, d_c, ss_d.dt)

    # Exact augmented compensator including Direct Form II Transposed low-pass
    # filter on u_cmd, with post-filter torque fed back into the observer prediction.
    lp = self._lp.coeffs
    a_f = np.array([[-lp.a1, 1.0], [-lp.a2, 0.0]], dtype=float)
    b_f = np.array([[lp.b1 - lp.a1 * lp.b0], [lp.b2 - lp.a2 * lp.b0]], dtype=float)
    c_f = np.array([[1.0, 0.0]], dtype=float)
    d_f = float(lp.b0)

    a_cl = a_d - (d_f * (b_d @ k_m))
    a_c = np.block([
      [a_cl @ i_lc,     -b_d @ c_f],
      [b_f @ k_m @ i_lc, a_f],
    ])
    b_c = np.vstack([a_cl @ l_m, b_f @ k_m @ l_m])
    c_c = np.hstack([d_f * (k_m @ i_lc), c_f])
    d_c = d_f * (k_m @ l_m)
    return ct.StateSpace(a_c, b_c, c_c, d_c, ss_d.dt)