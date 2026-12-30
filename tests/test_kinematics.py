import math
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from flexsat.attitude.kinematics import (
    propagate_quat_step,
    quat_derivative,
    simulate_quat_kinematics,
)
from flexsat.attitude.quaternions import (
    axis_angle_to_quat,
    quat_identity,
    quat_to_dcm,
)
from flexsat.attitude.rotations import axis_angle_to_dcm, skew


def test_quat_derivative_orthogonal_to_q():
  rng = np.random.default_rng(7)
  for _ in range(20):
    q     = Rotation.random(rng=rng).as_quat()
    omega = rng.normal(size=3)
    q_dot = quat_derivative(q, omega)
    assert float(np.dot(q, q_dot)) == pytest.approx(0.0, abs=1e-14)


def test_constant_omega_matches_analytic_and_preserves_norm():
  q0     = axis_angle_to_quat([1.0, -2.0, 0.5], 0.9)
  omega  = np.array([0.4, -0.7, 0.5])    
  t_eval = np.linspace(0.0, 20.0, 1001)

  t_out, q_traj = simulate_quat_kinematics(q0, lambda _t: omega, t_eval)
  assert np.allclose(t_out, t_eval)

  norms = np.linalg.norm(q_traj, axis=0)
  assert float(np.max(np.abs(norms - 1.0))) < 1e-8

  r0        = quat_to_dcm(q0)
  w_mag     = float(np.linalg.norm(omega))
  for idx in [0, 250, 500, 1000]:
    t_i     = float(t_eval[idx])
    q_exact = propagate_quat_step(q0, omega, t_i)
    assert abs(float(np.dot(q_traj[:, idx], q_exact))) == pytest.approx(1.0, abs=1e-8)

    r_exact = r0 @ axis_angle_to_dcm(omega, w_mag * t_i)
    assert np.allclose(quat_to_dcm(q_traj[:, idx]), r_exact, atol=1e-7)


def test_time_varying_tumble_matches_dcm_ode_and_preserves_norm():
  q0     = axis_angle_to_quat([0.0, 1.0, 1.0], 0.6)
  t_eval = np.linspace(0.0, 15.0, 751)

  def omega_fn(t: float) -> np.ndarray:
    return np.array([0.8 * math.sin(t), 0.5 * math.cos(1.3 * t), -0.6 * math.sin(0.7 * t)])

  _, q_raw  = simulate_quat_kinematics(q0, omega_fn, t_eval, renormalize=False)
  _, q_norm = simulate_quat_kinematics(q0, omega_fn, t_eval, renormalize=True)

  assert float(np.max(np.abs(np.linalg.norm(q_raw, axis=0) - 1.0))) < 1e-8
  assert float(np.max(np.abs(np.linalg.norm(q_norm, axis=0) - 1.0))) < 1e-14

  r0 = quat_to_dcm(q0)
  def dcm_rhs(t: float, y: np.ndarray) -> np.ndarray:
    r_mat = y.reshape(3, 3)
    return (r_mat @ skew(omega_fn(t))).reshape(9)

  sol_r = solve_ivp(dcm_rhs, (0.0, 15.0), r0.reshape(9), method="DOP853",
                     t_eval=t_eval, rtol=1e-9, atol=1e-12)
  assert sol_r.success

  for idx in [100, 350, 750]:
    r_from_quat = quat_to_dcm(q_raw[:, idx])
    r_from_ode  = sol_r.y[:, idx].reshape(3, 3)
    assert np.allclose(r_from_quat, r_from_ode, atol=1e-7)


def test_pitch_through_90_deg_no_gimbal_lock():
  q0     = quat_identity()
  omega  = np.array([0.0, 0.5, 0.0])
  t_end  = 2.0 * math.pi         
  t_eval = np.linspace(0.0, t_end, 401)

  _, q_traj = simulate_quat_kinematics(q0, lambda _t: omega, t_eval)

  assert np.all(np.isfinite(q_traj))
  assert float(np.max(np.abs(np.linalg.norm(q_traj, axis=0) - 1.0))) < 1e-8

  q_mid_expected = axis_angle_to_quat([0.0, 1.0, 0.0], math.pi / 2.0)
  q_end_expected = axis_angle_to_quat([0.0, 1.0, 0.0], math.pi)
  assert abs(float(np.dot(q_traj[:, 200], q_mid_expected))) == pytest.approx(1.0, abs=1e-8)
  assert abs(float(np.dot(q_traj[:, -1],  q_end_expected))) == pytest.approx(1.0, abs=1e-8)


def test_propagate_quat_step_small_angle_and_zero_spin():
  q0 = axis_angle_to_quat([1.0, 1.0, 1.0], 0.4)

  q_zero = propagate_quat_step(q0, [0.0, 0.0, 0.0], 0.1)
  assert np.allclose(q_zero, q0, atol=1e-14)

  q_tiny = propagate_quat_step(q0, [0.0, 0.0, 1e-11], 0.1)
  assert np.all(np.isfinite(q_tiny))
  assert float(np.linalg.norm(q_tiny)) == pytest.approx(1.0, abs=1e-15)


def test_kinematics_validation_guards():
  with pytest.raises(ValueError): quat_derivative([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
  with pytest.raises(ValueError): propagate_quat_step([0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.1)
  with pytest.raises(ValueError): propagate_quat_step(quat_identity(), [1.0, 0.0, 0.0], math.nan)
  with pytest.raises(ValueError): simulate_quat_kinematics(quat_identity(), lambda _t: [0.0, 0.0, 0.0], [0.0, 1.0, 1.0])