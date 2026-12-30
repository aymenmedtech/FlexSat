import math
import numpy as np
import pytest

from flexsat.control.evaluation import (
    RAD_TO_ARCSEC,
    compute_slew_metrics,
    run_monte_carlo,
    sample_perturbed_plant,
)
from flexsat.control.pd_notch import NotchSpec, PDNotchController
from flexsat.flexible.components import (
    GyroParams,
    WheelActuatorParams,
    simulate_single_axis_closed_loop,
)
from flexsat.flexible.frequency import analyze_poles_and_zeros
from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    build_params_from_cantilever_wings,
)


def test_sample_perturbed_plant_respects_bounds_and_spd():
  nom = FlexibleSpacecraftParams(
    inertia=25.0,
    omega=np.array([2.0, 10.0, 30.0]),
    zeta=np.array([0.005, 0.005, 0.005]),
    delta=np.array([3.0, 1.5, 0.5]),
  )
  rng = np.random.default_rng(123)
  for _ in range(30):
    p = sample_perturbed_plant(nom, rng, omega_rel_bounds=(-0.20, 0.20), zeta_bounds=(0.002, 0.02))
    assert np.all(p.omega >= 0.80 * nom.omega) and np.all(p.omega <= 1.20 * nom.omega)
    assert np.all(p.zeta  >= 0.002) and np.all(p.zeta <= 0.02)
    assert p.inertia == nom.inertia
    assert np.allclose(p.delta, nom.delta)


def test_compute_slew_metrics_and_monte_carlo_summary():
  truth = build_params_from_cantilever_wings(
    hub_inertia=15.0, hub_radius=0.5, wing_length=4.0, wing_mass=6.0,
    wing_ei=250.0, n_nodes=12, n_modes=3, zeta=0.005, n_wings=2,
  )
  pz = analyze_poles_and_zeros(truth)

  dt        = 0.01
  n_steps   = 2500
  theta_ref = math.radians(10.0)
  wc, zc    = 0.5, 0.8
  kp = truth.inertia * (wc ** 2)
  kd = truth.inertia * (2.0 * zc * wc)

  wheel = WheelActuatorParams(max_torque=2.0, max_momentum=20.0, time_constant=0.03)
  gyro  = GyroParams(noise_std=1e-4, delay_s=0.02)
  notch_m2 = NotchSpec(omega_0=float(pz.flexible_pole_freqs[1]), zeta_num=0.02, zeta_den=0.25)

  def make_ctrl() -> PDNotchController:
    return PDNotchController(kp, kd, theta_ref, dt, notches=(notch_m2,), lowpass_omega=25.0)
  res_nom = simulate_single_axis_closed_loop(
    truth, dt, n_steps, make_ctrl(), wheel_params=wheel, gyro_params=gyro,
    angle_delay_s=0.02, rng=np.random.default_rng(1),
  )
  m_nom = compute_slew_metrics(res_nom, theta_ref, tail_start_s=18.0, max_torque=wheel.max_torque)
  assert m_nom.stable is True
  assert m_nom.settled is True
  assert m_nom.settling_time_s < 18.0
  assert m_nom.pointing_rms_arcsec < 200.0
  assert m_nom.jitter_arcsec >= 0.0
  assert 0.0 <= m_nom.saturation_fraction <= 1.0
  mc = run_monte_carlo(
    truth, make_ctrl, n_trials=8, dt=dt, n_steps=n_steps,
    theta_ref=theta_ref, tail_start_s=18.0,
    wheel_params=wheel, gyro_params=gyro, angle_delay_s=0.02, seed=99,
  )
  assert mc.n_trials == 8
  assert len(mc.trials) == 8
  assert mc.stability_rate == 1.0
  assert mc.settling_time_p95_s >= mc.settling_time_median_s
  assert mc.pointing_rms_p95_asec >= mc.pointing_rms_median_asec