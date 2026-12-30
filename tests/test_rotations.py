import math
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from flexsat.attitude.rotations import (
    axis_angle_to_dcm,
    dcm_to_euler_zyx,
    euler_zyx_rates,
    euler_zyx_to_dcm,
    is_rotation_matrix,
    rot_x,
    rot_y,
    rot_z,
    skew,
)


def test_skew_matches_cross_product():
  a = np.array([1.2, -3.4, 5.6])
  b = np.array([-0.5, 2.0, 0.7])
  s = skew(a)

  assert np.allclose(s @ b, np.cross(a, b), atol=1e-12)
  assert np.allclose(s.T, -s, atol=1e-12)


def test_is_rotation_matrix_guards():
  assert is_rotation_matrix(np.eye(3)) is True
  assert is_rotation_matrix(rot_z(0.7)) is True

  assert is_rotation_matrix(np.diag([1.0, 1.0, -1.0])) is False
  assert is_rotation_matrix(2.0 * np.eye(3)) is False
  assert is_rotation_matrix(np.zeros((2, 2))) is False


def test_elementary_and_axis_angle_match_scipy():
  angle = 0.83
  assert np.allclose(rot_x(angle), Rotation.from_euler("x", angle).as_matrix(), atol=1e-12)
  assert np.allclose(rot_y(angle), Rotation.from_euler("y", angle).as_matrix(), atol=1e-12)
  assert np.allclose(rot_z(angle), Rotation.from_euler("z", angle).as_matrix(), atol=1e-12)

  v_body = np.array([1.0, 0.0, 0.0])
  assert np.allclose(rot_z(math.pi / 2.0) @ v_body, np.array([0.0, 1.0, 0.0]), atol=1e-12)

  axis  = np.array([2.0, -1.0, 3.0])
  u_hat = axis / np.linalg.norm(axis)
  r_own = axis_angle_to_dcm(axis, angle)
  r_ref = Rotation.from_rotvec(u_hat * angle).as_matrix()

  assert is_rotation_matrix(r_own)
  assert np.allclose(r_own, r_ref, atol=1e-12)


def test_euler_zyx_matches_scipy_and_round_trips():
  yaw, pitch, roll = 0.7, -0.4, 1.1
  r_own = euler_zyx_to_dcm(yaw, pitch, roll)
  r_ref = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()

  assert np.allclose(r_own, r_ref, atol=1e-12)

  yaw2, pitch2, roll2 = dcm_to_euler_zyx(r_own)
  assert yaw2   == pytest.approx(yaw, abs=1e-12)
  assert pitch2 == pytest.approx(pitch, abs=1e-12)
  assert roll2  == pytest.approx(roll, abs=1e-12)


def test_gimbal_lock_degeneracy_and_rate_singularity():

  r1 = euler_zyx_to_dcm(yaw=0.6, pitch=math.pi / 2.0, roll=0.2)
  r2 = euler_zyx_to_dcm(yaw=1.1, pitch=math.pi / 2.0, roll=0.7)
  assert np.allclose(r1, r2, atol=1e-12)

  for sign in (+1.0, -1.0):
    r_pole = euler_zyx_to_dcm(yaw=0.6, pitch=sign * math.pi / 2.0, roll=0.2)
    y_rec, p_rec, r_rec = dcm_to_euler_zyx(r_pole)
    assert np.allclose(euler_zyx_to_dcm(y_rec, p_rec, r_rec), r_pole, atol=1e-12)

  omega = np.array([0.0, 0.0, 0.1])   
  with pytest.raises(ValueError):
    euler_zyx_rates(0.2, math.pi / 2.0, 0.0, omega)

  yaw_dot_near, _, roll_dot_near = euler_zyx_rates(0.2, math.pi / 2.0 - 1e-5, 0.0, omega)
  assert abs(yaw_dot_near)  > 9e3      
  assert abs(roll_dot_near) > 9e3


def test_euler_rates_match_dcm_kinematics():

  yaw, pitch, roll = 0.5, -0.3, 0.8
  omega            = np.array([0.3, -0.5, 0.2])
  eps              = 1e-7

  y_dot, p_dot, r_dot = euler_zyx_rates(yaw, pitch, roll, omega)
  r_now   = euler_zyx_to_dcm(yaw, pitch, roll)
  r_plus  = euler_zyx_to_dcm(yaw + eps * y_dot, pitch + eps * p_dot, roll + eps * r_dot)
  r_minus = euler_zyx_to_dcm(yaw - eps * y_dot, pitch - eps * p_dot, roll - eps * r_dot)

  dr_dt_fd    = (r_plus - r_minus) / (2.0 * eps)
  dr_dt_exact = r_now @ skew(omega)
  assert np.allclose(dr_dt_fd, dr_dt_exact, atol=1e-8)


def test_rotations_validation_guards():
  with pytest.raises(ValueError): skew([1.0, 2.0])
  with pytest.raises(ValueError): axis_angle_to_dcm([0.0, 0.0, 0.0], 0.5)
  with pytest.raises(ValueError): dcm_to_euler_zyx(np.diag([1.0, 1.0, -1.0]))
  with pytest.raises(ValueError): rot_x(math.nan)