import math
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from flexsat.attitude.quaternions import (
    axis_angle_to_quat,
    dcm_to_quat,
    euler_zyx_to_quat,
    quat_conjugate,
    quat_error,
    quat_identity,
    quat_inverse,
    quat_multiply,
    quat_normalize,
    quat_rotate_vector,
    quat_to_axis_angle,
    quat_to_dcm,
    quat_to_euler_zyx,
)


def assert_same_rotation_quat(q1, q2, atol=1e-12):
  q1_u = quat_normalize(q1)
  q2_u = quat_normalize(q2)
  assert abs(float(np.dot(q1_u, q2_u))) == pytest.approx(1.0, abs=atol)


def test_hamilton_basis_and_inverse():
  qi = np.array([1.0, 0.0, 0.0, 0.0])
  qj = np.array([0.0, 1.0, 0.0, 0.0])
  qk = np.array([0.0, 0.0, 1.0, 0.0])

  assert np.allclose(quat_multiply(qi, qj),  qk)
  assert np.allclose(quat_multiply(qj, qk),  qi)
  assert np.allclose(quat_multiply(qk, qi),  qj)
  assert np.allclose(quat_multiply(qj, qi), -qk)
  assert np.allclose(quat_multiply(qi, qi), np.array([0.0, 0.0, 0.0, -1.0]))

  q_raw = np.array([1.0, -2.0, 3.0, -4.0])
  assert np.allclose(quat_conjugate(q_raw), np.array([-1.0, 2.0, -3.0, -4.0]))
  assert np.allclose(quat_multiply(q_raw, quat_inverse(q_raw)), quat_identity(), atol=1e-12)


def test_composition_and_vector_rotation_match_scipy():
  rng = np.random.default_rng(42)
  for _ in range(25):
    r1  = Rotation.random(rng=rng)
    r2  = Rotation.random(rng=rng)
    q1  = r1.as_quat()     
    q2  = r2.as_quat()
    vec = rng.normal(size=3)

    q12_own = quat_multiply(q1, q2)
    q12_ref = (r1 * r2).as_quat()
    assert_same_rotation_quat(q12_own, q12_ref)

    v_own = quat_rotate_vector(q1, vec)
    v_ref = r1.apply(vec)
    assert np.allclose(v_own, v_ref, atol=1e-12)
    assert np.allclose(quat_to_dcm(q1) @ vec, v_ref, atol=1e-12)

    assert np.allclose(quat_rotate_vector(-q1, vec), v_ref, atol=1e-12)


def test_dcm_round_trip_all_four_shepperd_branches():
  test_cases = [
    ([1.0, 0.0, 0.0], 0.0),
    ([1.0, 0.0, 0.0], math.pi),
    ([0.0, 1.0, 0.0], math.pi),
    ([0.0, 0.0, 1.0], math.pi),
    ([1.0, -2.0, 3.0], 2.1),
  ]
  for axis, angle in test_cases:
    q_in  = axis_angle_to_quat(axis, angle)
    r_mat = quat_to_dcm(q_in)
    q_out = dcm_to_quat(r_mat)

    assert np.linalg.norm(q_out) == pytest.approx(1.0, abs=1e-12)
    assert q_out[3] >= -1e-12                     # canonical w >= 0
    assert_same_rotation_quat(q_in, q_out)
    assert np.allclose(quat_to_dcm(q_out), r_mat, atol=1e-12)


def test_axis_angle_and_euler_conversions_match_scipy():
  axis  = np.array([0.0, 3.0, 4.0])
  angle = 1.25
  q     = axis_angle_to_quat(axis, angle)
  q_ref = Rotation.from_rotvec((axis / np.linalg.norm(axis)) * angle).as_quat()
  assert_same_rotation_quat(q, q_ref)

  u_rec, a_rec = quat_to_axis_angle(q)
  assert np.allclose(u_rec, axis / np.linalg.norm(axis), atol=1e-12)
  assert a_rec == pytest.approx(angle, abs=1e-12)

  _, a_zero = quat_to_axis_angle(quat_identity())
  assert a_zero == pytest.approx(0.0, abs=1e-12)

  yaw, pitch, roll = 0.6, -0.35, 0.9
  q_eul     = euler_zyx_to_quat(yaw, pitch, roll)
  q_eul_ref = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_quat()
  assert_same_rotation_quat(q_eul, q_eul_ref)

  y2, p2, r2 = quat_to_euler_zyx(q_eul)
  assert np.allclose([y2, p2, r2], [yaw, pitch, roll], atol=1e-12)


def test_quat_error_shortest_path_no_unwinding():
  q_cur = axis_angle_to_quat([0.0, 0.0, 1.0], 0.2)
  q_tgt = axis_angle_to_quat([0.0, 0.0, 1.0], 0.7)   

  for tgt in (q_tgt, -q_tgt):
    q_err = quat_error(tgt, q_cur)
    assert q_err[3] >= 0.0
    _, err_angle = quat_to_axis_angle(q_err)
    assert err_angle == pytest.approx(0.5, abs=1e-12)
    assert_same_rotation_quat(quat_multiply(q_cur, q_err), tgt)


def test_quaternion_validation_guards():
  with pytest.raises(ValueError): quat_normalize([0.0, 0.0, 0.0, 0.0])
  with pytest.raises(ValueError): quat_inverse([0.0, 0.0, 0.0, 0.0])
  with pytest.raises(ValueError): quat_multiply([1.0, 0.0, 0.0], quat_identity())
  with pytest.raises(ValueError): axis_angle_to_quat([0.0, 0.0, 0.0], 1.0)
  with pytest.raises(ValueError): dcm_to_quat(np.diag([1.0, 1.0, -1.0]))