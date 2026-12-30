import math
import numpy as np
from numpy.typing import ArrayLike
from flexsat.attitude.rotations import dcm_to_euler_zyx, is_rotation_matrix


def _as_quat_array(q: ArrayLike) -> np.ndarray:
  arr = np.asarray(q, dtype=float)
  if arr.shape != (4,) or not np.all(np.isfinite(arr)):
    raise ValueError("Quaternion must be a finite 4-element vector [x, y, z, w].")
  return arr


def quat_identity() -> np.ndarray:
  return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)


def quat_normalize(q: ArrayLike, canonical: bool = False) -> np.ndarray:
  q_arr = _as_quat_array(q)
  norm  = float(np.linalg.norm(q_arr))
  if norm == 0.0:
    raise ValueError("Cannot normalize the zero quaternion.")
  q_unit = q_arr / norm
  if canonical and q_unit[3] < 0.0:
    q_unit = -q_unit
  return q_unit


def quat_conjugate(q: ArrayLike) -> np.ndarray:
  q_arr = _as_quat_array(q)
  return np.array([-q_arr[0], -q_arr[1], -q_arr[2], q_arr[3]], dtype=float)


def quat_inverse(q: ArrayLike) -> np.ndarray:
  q_arr   = _as_quat_array(q)
  norm_sq = float(np.dot(q_arr, q_arr))
  if norm_sq == 0.0:
    raise ValueError("Cannot invert the zero quaternion.")
  return quat_conjugate(q_arr) / norm_sq


def quat_multiply(q1: ArrayLike, q2: ArrayLike) -> np.ndarray:
  a = _as_quat_array(q1)
  b = _as_quat_array(q2)
  v1, w1 = a[:3], float(a[3])
  v2, w2 = b[:3], float(b[3])

  v_out = w1 * v2 + w2 * v1 + np.cross(v1, v2)
  w_out = w1 * w2 - float(np.dot(v1, v2))
  return np.array([v_out[0], v_out[1], v_out[2], w_out], dtype=float)


def quat_rotate_vector(q: ArrayLike, vec: ArrayLike) -> np.ndarray:
  q_unit = quat_normalize(q)
  v_arr  = np.asarray(vec, dtype=float)
  if v_arr.shape != (3,) or not np.all(np.isfinite(v_arr)):
    raise ValueError("Vector must be a finite 3-element array.")
  v_q, w_q = q_unit[:3], float(q_unit[3])
  t = 2.0 * np.cross(v_q, v_arr)
  return v_arr + w_q * t + np.cross(v_q, t)


def axis_angle_to_quat(axis: ArrayLike, angle: float) -> np.ndarray:
  if not math.isfinite(angle):
    raise ValueError
  u = np.asarray(axis, dtype=float)
  if u.shape != (3,) or not np.all(np.isfinite(u)):
    raise ValueError
  norm = float(np.linalg.norm(u))
  if norm == 0.0:
    raise ValueError("Rotation axis cannot be zero.")
  u_hat = u / norm
  half  = 0.5 * angle
  s, c  = math.sin(half), math.cos(half)
  return np.array([u_hat[0] * s, u_hat[1] * s, u_hat[2] * s, c], dtype=float)


def quat_to_axis_angle(q: ArrayLike, tol: float = 1e-12) -> tuple[np.ndarray, float]:
  q_unit = quat_normalize(q, canonical=True)   
  v_q, w_q = q_unit[:3], float(q_unit[3])
  v_norm = float(np.linalg.norm(v_q))
  angle  = 2.0 * math.atan2(v_norm, w_q)
  if v_norm < tol:
    return (np.array([1.0, 0.0, 0.0], dtype=float), 0.0)
  return (v_q / v_norm, angle)


def quat_to_dcm(q: ArrayLike) -> np.ndarray:
  x, y, z, w = quat_normalize(q)
  return np.array([
    [1.0 - 2.0 * (y*y + z*z), 2.0 * (x*y - w*z),       2.0 * (x*z + w*y)      ],
    [2.0 * (x*y + w*z),       1.0 - 2.0 * (x*x + z*z), 2.0 * (y*z - w*x)      ],
    [2.0 * (x*z - w*y),       2.0 * (y*z + w*x),       1.0 - 2.0 * (x*x + y*y)],
  ], dtype=float)


def dcm_to_quat(dcm: ArrayLike) -> np.ndarray:
  r = np.asarray(dcm, dtype=float)
  if not is_rotation_matrix(r):
    raise ValueError("Input is not a valid SO(3) rotation matrix.")

  tr = float(r[0, 0] + r[1, 1] + r[2, 2])
  if tr > 0.0:
    s = 2.0 * math.sqrt(1.0 + tr)
    w = 0.25 * s
    x = float(r[2, 1] - r[1, 2]) / s
    y = float(r[0, 2] - r[2, 0]) / s
    z = float(r[1, 0] - r[0, 1]) / s
  elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
    s = 2.0 * math.sqrt(1.0 + float(r[0, 0] - r[1, 1] - r[2, 2]))
    x = 0.25 * s
    w = float(r[2, 1] - r[1, 2]) / s
    y = float(r[0, 1] + r[1, 0]) / s
    z = float(r[0, 2] + r[2, 0]) / s
  elif r[1, 1] >= r[2, 2]:
    s = 2.0 * math.sqrt(1.0 + float(r[1, 1] - r[0, 0] - r[2, 2]))
    y = 0.25 * s
    w = float(r[0, 2] - r[2, 0]) / s
    x = float(r[0, 1] + r[1, 0]) / s
    z = float(r[1, 2] + r[2, 1]) / s
  else:
    s = 2.0 * math.sqrt(1.0 + float(r[2, 2] - r[0, 0] - r[1, 1]))
    z = 0.25 * s
    w = float(r[1, 0] - r[0, 1]) / s
    x = float(r[0, 2] + r[2, 0]) / s
    y = float(r[1, 2] + r[2, 1]) / s

  return quat_normalize([x, y, z, w], canonical=True)


def euler_zyx_to_quat(yaw: float, pitch: float, roll: float) -> np.ndarray:
  if not np.all(np.isfinite([yaw, pitch, roll])):
    raise ValueError
  qz = axis_angle_to_quat([0.0, 0.0, 1.0], yaw)
  qy = axis_angle_to_quat([0.0, 1.0, 0.0], pitch)
  qx = axis_angle_to_quat([1.0, 0.0, 0.0], roll)
  return quat_normalize(quat_multiply(quat_multiply(qz, qy), qx))


def quat_to_euler_zyx(q: ArrayLike) -> tuple[float, float, float]:
  return dcm_to_euler_zyx(quat_to_dcm(q))


def quat_error(q_target: ArrayLike, q_current: ArrayLike) -> np.ndarray:
  qc = quat_normalize(q_current)
  qt = quat_normalize(q_target)
  return quat_normalize(quat_multiply(quat_conjugate(qc), qt), canonical=True)