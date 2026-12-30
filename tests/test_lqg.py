import math
import control as ct
import numpy as np
import pytest

from flexsat.control.lqg import (
    LQGController,
    design_dlqr,
    design_kalman_observer,
    design_lqg,
)
from flexsat.flexible.components import (
    GyroParams,
    WheelActuatorParams,
    simulate_single_axis_closed_loop,
)
from flexsat.flexible.frequency import compute_loop_margins
from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    build_hybrid_state_space,
    discretize_zoh,
)


def test_lqg_separation_principle_schur_stability():
  params = FlexibleSpacecraftParams(
    inertia=25.0,
    omega=np.array([2.5, 10.0]),
    zeta=np.array([0.005, 0.005]),
    delta=np.array([3.5, 1.5]),
  )
  dt = 0.01
  q_cost = np.diag([200.0, 20.0, 400.0, 100.0, 40.0, 10.0])
  r_cost = 1.0
  q_proc = np.diag([1e-8, 1e-6, 1e-5, 1e-5, 1e-4, 1e-4])
  r_meas = np.diag([1e-8, 1e-6])

  design = design_lqg(params, dt, q_cost, r_cost, q_proc, r_meas)
  ss_d   = design.discrete_model
  reg_eigs = np.linalg.eigvals(ss_d.a - ss_d.b @ design.k_lqr)
  assert float(np.max(np.abs(reg_eigs))) < 1.0
  i_lc     = np.eye(ss_d.a.shape[0]) - design.l_kalman @ ss_d.c
  obs_eigs = np.linalg.eigvals(ss_d.a @ i_lc)
  assert float(np.max(np.abs(obs_eigs))) < 1.0
  ctrl  = LQGController(design, theta_ref=0.0)
  c_ss  = ctrl.to_discrete_compensator_ss()
  g_ss  = ct.StateSpace(ss_d.a, ss_d.b, ss_d.c, ss_d.d, dt)
  loop  = c_ss * g_ss
  margins = compute_loop_margins(loop)
  assert margins.gm > 1.5
  assert margins.pm_deg > 25.0


def test_modal_kalman_observer_tracks_unmeasured_flexible_state():
  params = FlexibleSpacecraftParams(
    inertia=25.0,
    omega=np.array([3.0]),
    zeta=np.array([0.005]),
    delta=np.array([3.5]),
  )
  dt = 0.005
  q_cost = np.diag([100.0, 10.0, 200.0, 20.0])
  r_cost = 1.0
  q_proc = np.diag([1e-8, 1e-6, 1e-4, 1e-3])
  r_meas = np.diag([1e-9, 1e-7])

  design = design_lqg(params, dt, q_cost, r_cost, q_proc, r_meas)
  ctrl   = LQGController(design, theta_ref=0.0)

  n_steps = 2000
  x0 = np.array([0.0, 0.0, 0.05, 0.0])
  eta_hat_log = []
  def logged_ctrl(t: float, th_m: float, rt_m: float) -> float:
    u = ctrl(t, th_m, rt_m)
    eta_hat_log.append(float(ctrl.x_hat_post[2]))
    return u

  res = simulate_single_axis_closed_loop(params, dt, n_steps, logged_ctrl, x0=x0)
  eta_hat = np.array(eta_hat_log)
  est_err = np.abs(eta_hat[400:] - res.eta[0, 400:-1])
  assert float(np.max(est_err)) < 1e-3
  assert float(np.max(np.abs(res.eta[0, 1600:]))) < 5e-4


def test_lqg_10deg_slew_with_noise_and_wheel_saturation():
  params = FlexibleSpacecraftParams(
    inertia=25.0,
    omega=np.array([2.5]),
    zeta=np.array([0.005]),
    delta=np.array([3.5]),
  )
  dt = 0.01
  q_cost = np.diag([50.0, 15.0, 300.0, 30.0])
  r_cost = 2.0
  q_proc = np.diag([1e-8, 1e-6, 1e-5, 1e-4])
  r_meas = np.diag([1e-8, 1e-6])

  design = design_lqg(params, dt, q_cost, r_cost, q_proc, r_meas)
  wheel  = WheelActuatorParams(max_torque=0.5, max_momentum=10.0, time_constant=0.02)
  gyro   = GyroParams(noise_std=1e-4)
  theta_ref = math.radians(10.0)

  ctrl = LQGController(design, theta_ref=theta_ref, torque_limit=wheel.max_torque)
  res  = simulate_single_axis_closed_loop(
    params, dt, n_steps=3000, controller_fn=ctrl,
    wheel_params=wheel, gyro_params=gyro, rng=np.random.default_rng(7),
  )
  assert res.theta[-1] == pytest.approx(theta_ref, abs=math.radians(0.05))
  assert float(np.max(np.abs(res.eta[0, 2000:]))) < 5e-4
  assert float(np.max(np.abs(res.u_act))) <= wheel.max_torque + 1e-12


def test_lqg_validation_guards():
  params = FlexibleSpacecraftParams(inertia=10.0, omega=np.array([2.0]), zeta=np.array([0.01]), delta=np.array([1.0]))
  ss_c   = build_hybrid_state_space(params)
  ss_d   = discretize_zoh(ss_c, dt=0.01)

  with pytest.raises(ValueError): design_dlqr(ss_c, np.eye(4), 1.0)
  with pytest.raises(ValueError): design_dlqr(ss_d, np.eye(4), 0.0)
  with pytest.raises(ValueError): design_kalman_observer(ss_d, np.eye(4), np.diag([1.0, 0.0]))