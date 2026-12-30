from collections.abc import Callable
from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp

from flexsat.attitude.kinematics import quat_derivative
from flexsat.attitude.quaternions import quat_normalize, quat_rotate_vector
from flexsat.attitude.rigid_body import RigidBodyParams


@dataclass(frozen=True, slots=True)
class ReactionWheelParams:
    max_torque:    float          
    max_momentum:  float          
    time_constant: float = 0.0   

    def __post_init__(self) -> None:
        if not all(math.isfinite(val) for val in (self.max_torque, self.max_momentum, self.time_constant)): raise ValueError
        if self.max_torque <= 0.0    : raise ValueError
        if self.max_momentum <= 0.0  : raise ValueError
        if self.time_constant < 0.0  : raise ValueError


@dataclass(frozen=True, slots=True)
class WheelSimResult:
    t:     np.ndarray   
    q:     np.ndarray   
    omega: np.ndarray   
    h_w:   np.ndarray   
    u_act: np.ndarray   


def gate_momentum_limit(
    u_raw: ArrayLike,
    h_w: ArrayLike,
    max_momentum: float,
) -> np.ndarray:

  u = np.asarray(u_raw, dtype=float).copy()
  h = np.asarray(h_w, dtype=float)
  if u.shape != (3,) or h.shape != (3,) : raise ValueError

  blocked_pos = (h >=  max_momentum) & (u < 0.0)
  blocked_neg = (h <= -max_momentum) & (u > 0.0)
  u[blocked_pos | blocked_neg] = 0.0
  return u


def saturate_wheel_torque(
    u_cmd: ArrayLike,
    h_w: ArrayLike,
    rw_params: ReactionWheelParams,
) -> np.ndarray:
  u = np.asarray(u_cmd, dtype=float)
  if u.shape != (3,) or not np.all(np.isfinite(u)) : raise ValueError
  u_clipped = np.clip(u, -rw_params.max_torque, rw_params.max_torque)
  return gate_momentum_limit(u_clipped, h_w, rw_params.max_momentum)


def total_angular_momentum_inertial(
    body_params: RigidBodyParams,
    q: ArrayLike,
    omega_body: ArrayLike,
    h_w: ArrayLike,
) -> np.ndarray:

  w_arr = np.asarray(omega_body, dtype=float)
  h_arr = np.asarray(h_w, dtype=float)
  q_arr = np.asarray(q, dtype=float)

  if w_arr.shape != h_arr.shape or w_arr.ndim not in (1, 2) or w_arr.shape[0] != 3:
    raise ValueError("omega_body and h_w must share shape (3,) or (3, T).")

  h_total_body = body_params.inertia @ w_arr + h_arr

  if q_arr.ndim == 1 and h_total_body.ndim == 1:
    return quat_rotate_vector(q_arr, h_total_body)

  if q_arr.ndim == 2 and h_total_body.ndim == 2 and q_arr.shape[0] == 4 and q_arr.shape[1] == h_total_body.shape[1]:
    n_steps = q_arr.shape[1]
    h_inert = np.empty((3, n_steps), dtype=float)
    for k in range(n_steps):
      h_inert[:, k] = quat_rotate_vector(q_arr[:, k], h_total_body[:, k])
    return h_inert

  raise ValueError("Incompatible shapes for q, omega_body, and h_w.")


def simulate_spacecraft_with_wheels(
    body_params: RigidBodyParams,
    rw_params: ReactionWheelParams,
    q0: ArrayLike,
    omega0: ArrayLike,
    t_eval: ArrayLike,
    h_w0: ArrayLike | None = None,
    control_fn: Callable[[float, np.ndarray, np.ndarray], ArrayLike] | None = None,
    ext_torque_fn: Callable[[float, np.ndarray, np.ndarray], ArrayLike] | None = None,
    method: str = "RK45",
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_step: float = 0.05,
    renormalize: bool = False,
) -> WheelSimResult:

  q0_unit = quat_normalize(q0)
  w0_arr  = np.asarray(omega0, dtype=float)
  h0_arr  = np.zeros(3, dtype=float) if h_w0 is None else np.asarray(h_w0, dtype=float)
  t_arr   = np.asarray(t_eval, dtype=float)

  if w0_arr.shape != (3,) or not np.all(np.isfinite(w0_arr)):
    raise ValueError("omega0 must be a finite 3-element vector.")
  if h0_arr.shape != (3,) or not np.all(np.isfinite(h0_arr)):
    raise ValueError("h_w0 must be a finite 3-element vector.")
  if (
      t_arr.ndim != 1
      or t_arr.size < 2
      or not np.all(np.isfinite(t_arr))
      or not np.all(np.diff(t_arr) > 0.0)
  ):
    raise ValueError("t_eval must be a finite, strictly increasing 1D array with >= 2 points.")

  j_mat   = body_params.inertia
  j_inv   = body_params.inertia_inv
  has_lag = rw_params.time_constant > 0.0
  zeros3  = np.zeros(3, dtype=float)

  def get_u_cmd(t: float, q: np.ndarray, w: np.ndarray) -> np.ndarray:
    if control_fn is None:
      return zeros3
    u = np.asarray(control_fn(t, q, w), dtype=float)
    if u.shape != (3,) or not np.all(np.isfinite(u)) : raise ValueError
    return u

  def get_tau_ext(t: float, q: np.ndarray, w: np.ndarray) -> np.ndarray:
    if ext_torque_fn is None:
      return zeros3
    tau = np.asarray(ext_torque_fn(t, q, w), dtype=float)
    if tau.shape != (3,) or not np.all(np.isfinite(tau)) : raise ValueError
    return tau

  def rhs(t: float, y: np.ndarray) -> np.ndarray:
    q   = y[0:4]
    w   = y[4:7]
    h_w = y[7:10]

    u_cmd   = get_u_cmd(t, q, w)
    u_sat   = np.clip(u_cmd, -rw_params.max_torque, rw_params.max_torque)
    tau_dot = zeros3
    tau_ext = get_tau_ext(t, q, w)

    if has_lag:
      tau_state = y[10:13]
      u_act     = saturate_wheel_torque(tau_state, h_w, rw_params)
      tau_dot   = (u_sat - tau_state) / rw_params.time_constant
    else:
      u_act     = gate_momentum_limit(u_sat, h_w, rw_params.max_momentum)

    q_dot = quat_derivative(q, w)
    h_tot = j_mat @ w + h_w
    w_dot = j_inv @ (u_act + tau_ext - np.cross(w, h_tot))
    h_dot = -u_act

    if has_lag:
      return np.concatenate([q_dot, w_dot, h_dot, tau_dot])
    return np.concatenate([q_dot, w_dot, h_dot])

  if has_lag:
    y0 = np.concatenate([q0_unit, w0_arr, h0_arr, zeros3])
  else:
    y0 = np.concatenate([q0_unit, w0_arr, h0_arr])

  sol = solve_ivp(rhs, (float(t_arr[0]), float(t_arr[-1])), y0,
                   method=method, t_eval=t_arr, rtol=rtol, atol=atol, max_step=max_step)
  if not sol.success:
    raise RuntimeError(f"Spacecraft-wheel ODE integration failed: {sol.message}")

  q_traj = sol.y[0:4, :]
  w_traj = sol.y[4:7, :]
  h_traj = sol.y[7:10, :]
  if renormalize:
    q_traj = q_traj / np.linalg.norm(q_traj, axis=0, keepdims=True)

  n_steps = sol.t.size
  u_traj  = np.empty((3, n_steps), dtype=float)
  for k in range(n_steps):
    if has_lag:
      u_traj[:, k] = saturate_wheel_torque(sol.y[10:13, k], h_traj[:, k], rw_params)
    else:
      u_cmd_k      = get_u_cmd(float(sol.t[k]), q_traj[:, k], w_traj[:, k])
      u_traj[:, k] = saturate_wheel_torque(u_cmd_k, h_traj[:, k], rw_params)

  return WheelSimResult(t=sol.t, q=q_traj, omega=w_traj, h_w=h_traj, u_act=u_traj)