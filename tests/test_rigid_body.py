import math
import numpy as np
import pytest

from flexsat.attitude.quaternions import axis_angle_to_quat, quat_identity, quat_to_axis_angle
from flexsat.attitude.rigid_body import (
    RigidBodyParams,
    angular_momentum_inertial,
    rotational_kinetic_energy,
    simulate_rigid_body,
    validate_inertia_tensor,
)
from flexsat.attitude.rotations import euler_zyx_to_dcm


def test_inertia_tensor_validation():
  p_flat = RigidBodyParams(np.diag([2.0, 3.0, 5.0]))
  assert np.allclose(p_flat.principal_inertias, [2.0, 3.0, 5.0])

  r_rot  = euler_zyx_to_dcm(0.5, -0.3, 0.8)
  j_full = r_rot @ np.diag([4.0, 7.0, 9.0]) @ r_rot.T
  p_full = RigidBodyParams(j_full)
  assert np.allclose(p_full.principal_inertias, [4.0, 7.0, 9.0], atol=1e-12)

  with pytest.raises(ValueError): validate_inertia_tensor(np.array([[2, 1, 0], [0, 3, 0], [0, 0, 4]]))
  with pytest.raises(ValueError): validate_inertia_tensor(np.diag([-1.0, 2.0, 2.0]))
  with pytest.raises(ValueError): validate_inertia_tensor(np.diag([1.0, 1.0, 5.0]))


def test_torque_free_energy_and_angular_momentum_conservation():
  r_rot  = euler_zyx_to_dcm(0.4, 0.2, -0.6)
  j_mat  = r_rot @ np.diag([10.0, 15.0, 20.0]) @ r_rot.T
  params = RigidBodyParams(j_mat)

  q0     = axis_angle_to_quat([1.0, -1.0, 2.0], 0.8)
  w0     = np.array([0.7, -0.4, 0.9])
  t_eval = np.linspace(0.0, 30.0, 1501)

  _, q_traj, w_traj = simulate_rigid_body(params, q0, w0, t_eval)

  t_energy = rotational_kinetic_energy(params.inertia, w_traj)
  t0       = rotational_kinetic_energy(params.inertia, w0)
  assert isinstance(t0, float)
  assert isinstance(t_energy, np.ndarray)
  assert float(np.max(np.abs(t_energy - t0)) / t0) < 1e-8

  h_inert = angular_momentum_inertial(params.inertia, q_traj, w_traj)
  h0      = angular_momentum_inertial(params.inertia, q0, w0)
  max_h_err = float(np.max(np.linalg.norm(h_inert - h0[:, None], axis=0)))
  assert max_h_err < 1e-7

  assert float(np.max(np.abs(np.linalg.norm(q_traj, axis=0) - 1.0))) < 1e-8


def test_axisymmetric_torque_free_nutation_matches_analytic():
  i_t, i_a = 8.0, 14.0
  params   = RigidBodyParams(np.diag([i_t, i_t, i_a]))
  q0       = quat_identity()
  w0       = np.array([0.4, -0.2, 1.2])
  t_eval   = np.linspace(0.0, 20.0, 1001)

  _, _, w_traj = simulate_rigid_body(params, q0, w0, t_eval)

  omega_p = ((i_a - i_t) / i_t) * w0[2]
  wx_ana  = w0[0] * np.cos(omega_p * t_eval) - w0[1] * np.sin(omega_p * t_eval)
  wy_ana  = w0[0] * np.sin(omega_p * t_eval) + w0[1] * np.cos(omega_p * t_eval)
  wz_ana  = np.full_like(t_eval, w0[2])

  assert np.allclose(w_traj[0], wx_ana, atol=1e-7, rtol=1e-7)
  assert np.allclose(w_traj[1], wy_ana, atol=1e-7, rtol=1e-7)
  assert np.allclose(w_traj[2], wz_ana, atol=1e-9, rtol=1e-9)


def test_dzhanibekov_intermediate_axis_instability():
  params = RigidBodyParams(np.diag([2.0, 5.0, 6.0]))
  t_eval = np.linspace(0.0, 25.0, 1251)

  _, _, w_major = simulate_rigid_body(params, quat_identity(), [0.05, 0.0, 2.0], t_eval)
  assert float(np.min(w_major[2])) > 1.95

  _, _, w_inter = simulate_rigid_body(params, quat_identity(), [0.05, 2.0, 0.0], t_eval)
  assert float(np.min(w_inter[1])) < -1.5


def test_constant_principal_axis_torque():
  params = RigidBodyParams(np.diag([5.0, 8.0, 10.0]))
  tau_z  = 0.5   
  t_end  = 6.0   
  t_eval = np.linspace(0.0, t_end, 601)

  def const_torque(_t, _q, _w):
    return np.array([0.0, 0.0, tau_z])

  _, q_traj, w_traj = simulate_rigid_body(
    params, quat_identity(), [0.0, 0.0, 0.0], t_eval, torque_fn=const_torque
  )

  alpha_z = tau_z / 10.0
  assert np.allclose(w_traj[2], alpha_z * t_eval, atol=1e-9)
  axis_end, angle_end = quat_to_axis_angle(q_traj[:, -1])
  assert np.allclose(axis_end, [0.0, 0.0, 1.0], atol=1e-8)
  assert angle_end == pytest.approx(0.5 * alpha_z * t_end**2, abs=1e-8)