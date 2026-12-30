from collections.abc import Callable
from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp

from flexsat.attitude.kinematics import quat_derivative
from flexsat.attitude.quaternions import quat_normalize, quat_rotate_vector


def validate_inertia_tensor(inertia: ArrayLike, sym_tol: float = 1e-10) -> np.ndarray:
  j_mat = np.asarray(inertia, dtype=float)
  if j_mat.shape != (3, 3) or not np.all(np.isfinite(j_mat)):
    raise ValueError("Inertia tensor J must be a finite 3x3 matrix.")
  if not np.allclose(j_mat, j_mat.T, atol=sym_tol, rtol=sym_tol):
    raise ValueError("Inertia tensor J must be symmetric.")

  j_sym = 0.5 * (j_mat + j_mat.T)
  eigvals = np.linalg.eigvalsh(j_sym)   
  if eigvals[0] <= 0.0:
    raise ValueError("Inertia tensor J must be positive definite.")
  if eigvals[0] + eigvals[1] < eigvals[2] - 1e-10 * eigvals[2]:
    raise ValueError("Principal inertias violate the triangle inequality (I1 + I2 >= I3).")

  return j_sym


@dataclass (frozen=True, slots=True)
class RigidBodyParams:
    inertia: np.ndarray

    def __post_init__(self) -> None:
        j_valid = validate_inertia_tensor(self.inertia)
        object.__setattr__(self, "inertia", j_valid)

    @property 
    def inertia_inv(self) -> np.ndarray:
        return np.linalg.inv(self.inertia)

    @property 
    def principal_inertias(self) -> np.ndarray:
        return np.linalg.eigvalsh(self.inertia)


def euler_omega_derivative(
    inertia: ArrayLike,
    omega_body: ArrayLike,
    torque_body: ArrayLike | None = None,
    inertia_inv: np.ndarray | None = None,
) -> np.ndarray:
  j_mat = np.asarray(inertia, dtype=float)
  w     = np.asarray(omega_body, dtype=float)
  if w.shape != (3,) or not np.all(np.isfinite(w)):
    raise ValueError("omega_body must be a finite 3-element vector.")

  if torque_body is None:
    tau = np.zeros(3, dtype=float)
  else:
    tau = np.asarray(torque_body, dtype=float)
    if tau.shape != (3,) or not np.all(np.isfinite(tau)):
      raise ValueError("torque_body must be a finite 3-element vector.")

  rhs = tau - np.cross(w, j_mat @ w)
  if inertia_inv is not None:
    return inertia_inv @ rhs
  return np.linalg.solve(j_mat, rhs)


def rotational_kinetic_energy(inertia: ArrayLike, omega_body: ArrayLike) -> float | np.ndarray:
  j_mat = validate_inertia_tensor(inertia)
  w     = np.asarray(omega_body, dtype=float)
  if w.ndim == 1 and w.shape == (3,):
    return 0.5 * float(w @ (j_mat @ w))
  if w.ndim == 2 and w.shape[0] == 3:
    return 0.5 * np.sum(w * (j_mat @ w), axis=0)
  raise ValueError("omega_body must have shape (3,) or (3, T).")


def angular_momentum_body(inertia: ArrayLike, omega_body: ArrayLike) -> np.ndarray:
  j_mat = validate_inertia_tensor(inertia)
  w     = np.asarray(omega_body, dtype=float)
  if w.ndim not in (1, 2) or w.shape[0] != 3:
    raise ValueError("omega_body must have shape (3,) or (3, T).")
  return j_mat @ w


def angular_momentum_inertial(
    inertia: ArrayLike,
    q: ArrayLike,
    omega_body: ArrayLike,
) -> np.ndarray:

  h_body = angular_momentum_body(inertia, omega_body)
  q_arr  = np.asarray(q, dtype=float)

  if q_arr.ndim == 1 and h_body.ndim == 1:
    return quat_rotate_vector(q_arr, h_body)

  if q_arr.ndim == 2 and h_body.ndim == 2 and q_arr.shape[0] == 4 and q_arr.shape[1] == h_body.shape[1]:
    n_steps = q_arr.shape[1]
    h_inert = np.empty((3, n_steps), dtype=float)
    for k in range(n_steps):
      h_inert[:, k] = quat_rotate_vector(q_arr[:, k], h_body[:, k])
    return h_inert

  raise ValueError("q and omega_body shapes must be (4,)/(3,) or (4, T)/(3, T).")


def simulate_rigid_body(
    params: RigidBodyParams,
    q0: ArrayLike,
    omega0: ArrayLike,
    t_eval: ArrayLike,
    torque_fn: Callable[[float, np.ndarray, np.ndarray], ArrayLike] | None = None,
    method: str = "DOP853",
    rtol: float = 1e-9,
    atol: float = 1e-12,
    max_step: float = math.inf,
    renormalize: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

  q0_unit = quat_normalize(q0)
  w0_arr  = np.asarray(omega0, dtype=float)
  t_arr   = np.asarray(t_eval, dtype=float)

  if w0_arr.shape != (3,) or not np.all(np.isfinite(w0_arr)):
    raise ValueError("omega0 must be a finite 3-element vector.")
  if t_arr.ndim != 1 or t_arr.size < 2 or not np.all(np.isfinite(t_arr)) or not np.all(np.diff(t_arr) > 0.0):
    raise ValueError("t_eval must be a finite, strictly increasing 1D array with >= 2 points.")

  j_mat = params.inertia
  j_inv = params.inertia_inv

  def rhs(t: float, y: np.ndarray) -> np.ndarray:
    q = y[:4]
    w = y[4:]
    tau = None if torque_fn is None else torque_fn(t, q, w)
    q_dot = quat_derivative(q, w)
    w_dot = euler_omega_derivative(j_mat, w, torque_body=tau, inertia_inv=j_inv)
    return np.concatenate([q_dot, w_dot])

  y0  = np.concatenate([q0_unit, w0_arr])
  sol = solve_ivp(rhs, (float(t_arr[0]), float(t_arr[-1])), y0,
                   method=method, t_eval=t_arr, rtol=rtol, atol=atol, max_step=max_step)
  if not sol.success:
    raise RuntimeError(f"Rigid-body ODE integration failed: {sol.message}")

  q_traj = sol.y[:4, :]
  w_traj = sol.y[4:, :]
  if renormalize:
    q_traj = q_traj / np.linalg.norm(q_traj, axis=0, keepdims=True)

  return sol.t, q_traj, w_traj