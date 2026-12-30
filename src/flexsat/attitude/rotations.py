import math
import numpy as np
from numpy.typing import ArrayLike


def skew(vec: ArrayLike) -> np.ndarray:
  v = np.asarray(vec, dtype=float)
  if v.shape != (3,) or not np.all(np.isfinite(v)):
    raise ValueError
  vx, vy, vz = v[0], v[1], v[2]
  return np.array([
    [ 0.0, -vz,  vy],
    [  vz, 0.0, -vx],
    [ -vy,  vx, 0.0],
  ], dtype=float)


def is_rotation_matrix(dcm: ArrayLike, tol: float = 1e-9) -> bool:
  r_mat = np.asarray(dcm, dtype=float)
  if r_mat.shape != (3, 3) or not np.all(np.isfinite(r_mat)):
    return False
  orth_ok = np.allclose(r_mat.T @ r_mat, np.eye(3), atol=tol, rtol=0.0)
  det_ok  = abs(float(np.linalg.det(r_mat)) - 1.0) <= tol
  return bool(orth_ok and det_ok)


def rot_x(angle: float) -> np.ndarray:
  if not np.isfinite(angle):
    raise ValueError
  c, s = math.cos(angle), math.sin(angle)
  return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(angle: float) -> np.ndarray:
  if not np.isfinite(angle):
    raise ValueError
  c, s = math.cos(angle), math.sin(angle)
  return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)

def rot_z(angle: float) -> np.ndarray:
  if not np.isfinite(angle):
    raise ValueError
  c, s = math.cos(angle), math.sin(angle)
  return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def axis_angle_to_dcm(axis: ArrayLike, angle: float) -> np.ndarray:
  if not np.isfinite(angle):
    raise ValueError
  u = np.asarray(axis, dtype=float)
  if u.shape != (3,) or not np.all(np.isfinite(u)):
    raise ValueError
  norm = float(np.linalg.norm(u))
  if norm == 0.0:
    raise ValueError("Rotation axis cannot be the zero vector.")
  u_hat = u / norm
  k_skew = skew(u_hat)
  return np.eye(3) + math.sin(angle) * k_skew + (1.0 - math.cos(angle)) * (k_skew @ k_skew)


def euler_zyx_to_dcm(yaw: float, pitch: float, roll: float) -> np.ndarray:
  if not np.all(np.isfinite([yaw, pitch, roll])):
    raise ValueError
  return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def dcm_to_euler_zyx(dcm: ArrayLike, gimbal_tol: float = 1e-9) -> tuple[float, float, float]:
  r_mat = np.asarray(dcm, dtype=float)
  if not is_rotation_matrix(r_mat):
    raise ValueError("Input is not a valid SO(3) rotation matrix.")

  sin_pitch = max(-1.0, min(1.0, float(-r_mat[2, 0])))
  pitch     = math.asin(sin_pitch)
  cos_pitch = math.cos(pitch)

  if abs(cos_pitch) > gimbal_tol:
    yaw  = math.atan2(float(r_mat[1, 0]), float(r_mat[0, 0]))
    roll = math.atan2(float(r_mat[2, 1]), float(r_mat[2, 2]))
  else:
    roll = 0.0
    yaw  = math.atan2(float(-r_mat[0, 1]), float(r_mat[1, 1]))

  return (yaw, pitch, roll)


def euler_zyx_rates(
    yaw: float,
    pitch: float,
    roll: float,
    omega_body: ArrayLike,
    gimbal_tol: float = 1e-9,
) -> tuple[float, float, float]:

  if not np.all(np.isfinite([yaw, pitch, roll])):
    raise ValueError
  w = np.asarray(omega_body, dtype=float)
  if w.shape != (3,) or not np.all(np.isfinite(w)):
    raise ValueError

  cos_p = math.cos(pitch)
  if abs(cos_p) <= gimbal_tol:
    raise ValueError("Gimbal lock singularity at pitch = +/- pi/2 (cos(pitch) ~ 0).")

  sin_r, cos_r = math.sin(roll), math.cos(roll)
  wx, wy, wz   = float(w[0]), float(w[1]), float(w[2])

  pitch_dot = cos_r * wy - sin_r * wz
  yaw_dot   = (sin_r * wy + cos_r * wz) / cos_p
  roll_dot  = wx + math.sin(pitch) * yaw_dot
  return (yaw_dot, pitch_dot, roll_dot)