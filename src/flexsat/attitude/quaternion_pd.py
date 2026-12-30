from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike
from flexsat.attitude.quaternions import quat_error, quat_to_axis_angle
from flexsat.attitude.rigid_body import validate_inertia_tensor


def _validate_gain_matrix(gain: ArrayLike, name: str) -> np.ndarray:
  arr = np.asarray(gain, dtype=float)
  if not np.all(np.isfinite(arr)):
    raise ValueError(f"{name} must contain only finite numbers.")

  if arr.ndim == 0:
    val = float(arr)
    if val <= 0.0 : raise ValueError(f"{name} must be strictly positive.")
    return val * np.eye(3, dtype=float)

  if arr.shape == (3,):
    if np.any(arr <= 0.0) : raise ValueError(f"{name} entries must be strictly positive.")
    return np.diag(arr)

  if arr.shape == (3, 3):
    if not np.allclose(arr, arr.T, atol=1e-10, rtol=1e-10):
      raise ValueError(f"{name} matrix must be symmetric.")
    g_sym = 0.5 * (arr + arr.T)
    if np.linalg.eigvalsh(g_sym)[0] <= 0.0:
      raise ValueError(f"{name} matrix must be positive definite.")
    return g_sym

  raise ValueError(f"{name} must be a scalar, shape (3,), or shape (3, 3).")


@dataclass(frozen=True, slots=True)
class QuaternionPDGains:
    kp: np.ndarray   
    kd: np.ndarray   

    def __post_init__(self) -> None:
        object.__setattr__(self, "kp", _validate_gain_matrix(self.kp, "kp"))
        object.__setattr__(self, "kd", _validate_gain_matrix(self.kd, "kd"))

    @classmethod
    def from_bandwidth(cls, inertia: ArrayLike, omega_c: float, zeta_c: float = 0.8) -> "QuaternionPDGains":
        if not (math.isfinite(omega_c) and omega_c > 0.0) : raise ValueError
        if not (math.isfinite(zeta_c)  and zeta_c  > 0.0) : raise ValueError
        j_mat = validate_inertia_tensor(inertia)
        return cls(kp=(omega_c**2) * j_mat, kd=(2.0 * zeta_c * omega_c) * j_mat)


def quaternion_pd_torque(
    q_current: ArrayLike,
    omega_body: ArrayLike,
    q_target: ArrayLike,
    gains: QuaternionPDGains,
    omega_target: ArrayLike | None = None,
) -> np.ndarray:
  w_arr = np.asarray(omega_body, dtype=float)
  if w_arr.shape != (3,) or not np.all(np.isfinite(w_arr)):
    raise ValueError("omega_body must be a finite 3-element vector.")

  if omega_target is None:
    w_err = w_arr
  else:
    wt_arr = np.asarray(omega_target, dtype=float)
    if wt_arr.shape != (3,) or not np.all(np.isfinite(wt_arr)):
      raise ValueError("omega_target must be a finite 3-element vector.")
    w_err = w_arr - wt_arr

  q_err = quat_error(q_target, q_current)   
  e_vec = q_err[:3]
  return 2.0 * (gains.kp @ e_vec) - (gains.kd @ w_err)


def pointing_error_angle(q_target: ArrayLike, q_current: ArrayLike) -> float | np.ndarray:
  qc = np.asarray(q_current, dtype=float)
  if qc.ndim == 1 and qc.shape == (4,):
    q_err = quat_error(q_target, qc)
    _, angle = quat_to_axis_angle(q_err)
    return angle

  if qc.ndim == 2 and qc.shape[0] == 4:
    n_steps = qc.shape[1]
    angles  = np.empty(n_steps, dtype=float)
    for k in range(n_steps):
      q_err        = quat_error(q_target, qc[:, k])
      _, angles[k] = quat_to_axis_angle(q_err)
    return angles

  raise ValueError("q_current must have shape (4,) or (4, T).")