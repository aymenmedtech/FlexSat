import math
import numpy as np
import pytest

from flexsat.attitude.quaternion_pd import (
    QuaternionPDGains,
    pointing_error_angle,
    quaternion_pd_torque,
)
from flexsat.attitude.quaternions import axis_angle_to_quat, quat_identity
from flexsat.attitude.reaction_wheels import (
    ReactionWheelParams,
    simulate_spacecraft_with_wheels,
    total_angular_momentum_inertial,
)
from flexsat.attitude.rigid_body import RigidBodyParams, simulate_rigid_body
from flexsat.vibration.single_dof import SingleDofParams, free_response_analytic


def test_small_angle_pd_matches_linear_1dof_analytic():
  j_z     = 12.0
  omega_c = 0.5
  zeta_c  = 0.7
  body    = RigidBodyParams(np.diag([8.0, 10.0, j_z]))
  gains   = QuaternionPDGains.from_bandwidth(body.inertia, omega_c=omega_c, zeta_c=zeta_c)

  theta0  = 0.01   
  q0      = axis_angle_to_quat([0.0, 0.0, 1.0], theta0)
  q_tgt   = quat_identity()
  t_eval  = np.linspace(0.0, 20.0, 1001)

  def ctrl(_t, q, w):
    return quaternion_pd_torque(q, w, q_tgt, gains)

  _, q_traj, _ = simulate_rigid_body(body, q0, [0.0, 0.0, 0.0], t_eval, torque_fn=ctrl)
  err_sim      = pointing_error_angle(q_tgt, q_traj)
  assert isinstance(err_sim, np.ndarray)

  dof1        = SingleDofParams(mass=1.0, damping=2.0 * zeta_c * omega_c, stiffness=omega_c**2)
  theta_ana, _ = free_response_analytic(dof1, x0=theta0, v0=0.0, t=t_eval)
  assert np.allclose(err_sim, np.abs(theta_ana), atol=1e-5)


def test_90deg_3axis_slew_with_reaction_wheels():
  body   = RigidBodyParams(np.diag([12.0, 18.0, 24.0]))
  rw     = ReactionWheelParams(max_torque=0.2, max_momentum=2.0, time_constant=0.05)
  gains  = QuaternionPDGains.from_bandwidth(body.inertia, omega_c=0.25, zeta_c=0.9)

  q0     = quat_identity()
  q_tgt  = axis_angle_to_quat([1.0, -2.0, 1.5], math.pi / 2.0)  
  t_eval = np.linspace(0.0, 60.0, 1201)

  def ctrl(_t, q, w):
    return quaternion_pd_torque(q, w, q_tgt, gains)

  res = simulate_spacecraft_with_wheels(body, rw, q0, [0.0, 0.0, 0.0], t_eval, control_fn=ctrl)

  err = pointing_error_angle(q_tgt, res.q)
  assert isinstance(err, np.ndarray)

  assert err[0]  == pytest.approx(math.pi / 2.0, abs=1e-9)
  assert err[-1] < math.radians(0.01)
  assert float(np.linalg.norm(res.omega[:, -1])) < 1e-4

  assert float(np.max(np.abs(res.u_act))) <= rw.max_torque + 1e-12
  assert float(np.max(np.abs(res.h_w)))   <  rw.max_momentum
  h_inert = total_angular_momentum_inertial(body, res.q, res.omega, res.h_w)
  assert float(np.max(np.linalg.norm(h_inert, axis=0))) < 1e-5


def test_pd_no_unwinding_under_negated_target():
  gains  = QuaternionPDGains.from_bandwidth(np.diag([10.0, 12.0, 15.0]), omega_c=0.3)
  q_cur  = axis_angle_to_quat([1.0, 0.0, 0.0], 0.3)
  q_tgt  = axis_angle_to_quat([1.0, 0.0, 0.0], 0.8)
  w_cur  = np.array([0.02, -0.01, 0.03])

  u_pos = quaternion_pd_torque(q_cur, w_cur,  q_tgt, gains)
  u_neg = quaternion_pd_torque(q_cur, w_cur, -q_tgt, gains)
  assert np.allclose(u_pos, u_neg, atol=1e-14)


def test_pd_gains_validation_guards():
  with pytest.raises(ValueError): QuaternionPDGains(kp=np.diag([-1.0, 1.0, 1.0]), kd=np.eye(3))
  with pytest.raises(ValueError): QuaternionPDGains.from_bandwidth(np.eye(3), omega_c=0.0)
  with pytest.raises(ValueError): QuaternionPDGains.from_bandwidth(np.eye(3), omega_c=0.3, zeta_c=-0.5)