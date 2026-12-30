import math
import numpy as np
import pytest

from flexsat.attitude.quaternions import axis_angle_to_quat, quat_identity
from flexsat.attitude.reaction_wheels import (
    ReactionWheelParams,
    saturate_wheel_torque,
    simulate_spacecraft_with_wheels,
    total_angular_momentum_inertial,
)
from flexsat.attitude.rigid_body import RigidBodyParams


def test_params_and_saturation_gating():
  rw = ReactionWheelParams(max_torque=0.2, max_momentum=1.0, time_constant=0.05)

  u = saturate_wheel_torque([0.5, -0.5, 0.1], [0.0, 0.0, 0.0], rw)
  assert np.allclose(u, [0.2, -0.2, 0.1])


  u_blocked = saturate_wheel_torque([-0.1, 0.1, 0.0], [1.0, -1.0, 0.0], rw)
  assert np.allclose(u_blocked, [0.0, 0.0, 0.0])

  u_desat = saturate_wheel_torque([0.1, -0.1, 0.0], [1.0, -1.0, 0.0], rw)
  assert np.allclose(u_desat, [0.1, -0.1, 0.0])

  with pytest.raises(ValueError): ReactionWheelParams(0.0, 1.0)
  with pytest.raises(ValueError): ReactionWheelParams(0.2, -1.0)
  with pytest.raises(ValueError): ReactionWheelParams(0.2, 1.0, -0.01)
  with pytest.raises(ValueError): ReactionWheelParams(math.nan, 1.0)


@pytest.mark.parametrize("time_constant", [0.0, 0.2])
def test_total_inertial_angular_momentum_conserved(time_constant):
  body = RigidBodyParams(np.diag([10.0, 15.0, 20.0]))
  rw   = ReactionWheelParams(max_torque=0.15, max_momentum=5.0, time_constant=time_constant)

  q0     = axis_angle_to_quat([1.0, -2.0, 1.0], 0.7)
  w0     = np.array([0.05, -0.08, 0.04])
  h_w0   = np.array([0.3, -0.2, 0.4])
  t_eval = np.linspace(0.0, 15.0, 301)

  def cmd_fn(t: float, _q: np.ndarray, _w: np.ndarray) -> np.ndarray:
    return np.array([0.4 * math.sin(0.8 * t), -0.3 * math.cos(0.5 * t), 0.25])

  res = simulate_spacecraft_with_wheels(body, rw, q0, w0, t_eval, h_w0=h_w0, control_fn=cmd_fn)

  assert float(np.max(np.abs(res.u_act))) <= rw.max_torque + 1e-12

  h_inert = total_angular_momentum_inertial(body, res.q, res.omega, res.h_w)
  h0      = total_angular_momentum_inertial(body, q0, w0, h_w0)
  max_err = float(np.max(np.linalg.norm(h_inert - h0[:, None], axis=0)))
  assert max_err < 1e-5


def test_first_order_wheel_torque_lag_matches_analytic():
  body = RigidBodyParams(np.diag([10.0, 10.0, 10.0]))
  tau_lag = 0.5
  u0      = 0.1
  rw   = ReactionWheelParams(max_torque=0.2, max_momentum=5.0, time_constant=tau_lag)
  t_eval = np.linspace(0.0, 4.0, 401)

  res = simulate_spacecraft_with_wheels(
    body, rw, quat_identity(), [0.0, 0.0, 0.0], t_eval,
    control_fn=lambda _t, _q, _w: [0.0, 0.0, u0],
    max_step=0.02,
  )

  expected_uz = u0 * (1.0 - np.exp(-t_eval / tau_lag))
  assert np.allclose(res.u_act[2], expected_uz, atol=1e-6)


def test_wheel_momentum_saturation_stops_torque_and_conserves_momentum():
  body   = RigidBodyParams(np.diag([10.0, 10.0, 10.0]))
  rw     = ReactionWheelParams(max_torque=0.2, max_momentum=0.6, time_constant=0.0)
  t_eval = np.linspace(0.0, 6.0, 601)

  res = simulate_spacecraft_with_wheels(
    body, rw, quat_identity(), [0.0, 0.0, 0.0], t_eval,
    control_fn=lambda _t, _q, _w: [0.0, 0.0, 0.2],
    max_step=0.01,
  )

  assert res.h_w[2, -1]   == pytest.approx(-0.6, abs=1e-2)
  assert res.u_act[2, -1] == pytest.approx(0.0, abs=1e-9)
  assert res.omega[2, -1] == pytest.approx(0.06, abs=1e-3)
  h_inert = total_angular_momentum_inertial(body, res.q, res.omega, res.h_w)
  assert float(np.max(np.linalg.norm(h_inert, axis=0))) < 1e-6