from collections.abc import Callable
import math
import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp
from flexsat.attitude.quaternions import quat_multiply, quat_normalize


def quat_derivative(q: ArrayLike, omega_body: ArrayLike) -> np.ndarray:
  q_arr = np.asarray(q, dtype=float)
  w_arr = np.asarray(omega_body, dtype=float)
  if q_arr.shape != (4,) or not np.all(np.isfinite(q_arr)):
    raise ValueError("q must be a finite 4-element quaternion [x, y, z, w].")
  if w_arr.shape != (3,) or not np.all(np.isfinite(w_arr)):
    raise ValueError("omega_body must be a finite 3-element vector.")

  omega_quat = np.array([w_arr[0], w_arr[1], w_arr[2], 0.0], dtype=float)
  return 0.5 * quat_multiply(q_arr, omega_quat)


def propagate_quat_step(
    q: ArrayLike,
    omega_body: ArrayLike,
    dt: float,
) -> np.ndarray:
  if not math.isfinite(dt):
    raise ValueError("dt must be finite.")
  q_unit = quat_normalize(q)
  w_arr  = np.asarray(omega_body, dtype=float)
  if w_arr.shape != (3,) or not np.all(np.isfinite(w_arr)):
    raise ValueError("omega_body must be a finite 3-element vector.")

  rot_vec = w_arr * dt
  theta   = float(np.linalg.norm(rot_vec))

  if theta < 1e-8:
    half_sinc = 0.5 * (1.0 - (theta * theta) / 24.0)
    w_delta   = 1.0 - (theta * theta) / 8.0
  else:
    half_sinc = math.sin(0.5 * theta) / theta
    w_delta   = math.cos(0.5 * theta)

  v_delta = rot_vec * half_sinc
  dq      = np.array([v_delta[0], v_delta[1], v_delta[2], w_delta], dtype=float)
  return quat_normalize(quat_multiply(q_unit, dq))


def simulate_quat_kinematics(
    q0: ArrayLike,
    omega_fn: Callable[[float], ArrayLike],
    t_eval: ArrayLike,
    method: str = "DOP853",
    rtol: float = 1e-9,
    atol: float = 1e-12,
    max_step: float = math.inf,
    renormalize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:

  q0_unit = quat_normalize(q0)
  t_arr   = np.asarray(t_eval, dtype=float)

  if t_arr.ndim != 1 or t_arr.size < 2:
    raise ValueError("t_eval must be a 1D array with at least two timestamps.")
  if not np.all(np.isfinite(t_arr)) or not np.all(np.diff(t_arr) > 0.0):
    raise ValueError("t_eval must be finite and strictly increasing.")

  def rhs(t: float, y: np.ndarray) -> np.ndarray:
    return quat_derivative(y, omega_fn(t))

  sol = solve_ivp(
    rhs,
    (float(t_arr[0]), float(t_arr[-1])),
    q0_unit,
    method=method,
    t_eval=t_arr,
    rtol=rtol,
    atol=atol,
    max_step=max_step,
  )
  if not sol.success:
    raise RuntimeError(f"Quaternion kinematics integration failed: {sol.message}")

  q_traj = sol.y  
  if renormalize:
    norms  = np.linalg.norm(q_traj, axis=0, keepdims=True)
    q_traj = q_traj / norms

  return sol.t, q_traj