import math
import numpy as np
import pytest

from flexsat.control.pd_notch import (
    BiquadCoeffs,
    BiquadFilter,
    NotchSpec,
    PDNotchController,
    design_lowpass_biquad,
    design_notch_biquad,
)
from flexsat.flexible.components import (
    GyroParams,
    WheelActuatorParams,
    simulate_single_axis_closed_loop,
)
from flexsat.flexible.frequency import analyze_poles_and_zeros
from flexsat.flexible.hybrid_model import build_params_from_cantilever_wings


def eval_biquad_frf(c: BiquadCoeffs, w: float, dt: float) -> complex:
  z_inv  = complex(math.cos(w * dt), -math.sin(w * dt))
  z_inv2 = z_inv * z_inv
  return (c.b0 + c.b1 * z_inv + c.b2 * z_inv2) / (1.0 + c.a1 * z_inv + c.a2 * z_inv2)


def test_notch_biquad_exact_dc_and_center_depth():
  dt   = 0.005
  spec = NotchSpec(omega_0=20.0, zeta_num=0.01, zeta_den=0.25)
  c    = design_notch_biquad(spec, dt)
  h_dc = eval_biquad_frf(c, 0.0, dt)
  assert abs(h_dc) == pytest.approx(1.0, abs=1e-12)
  h_w0 = eval_biquad_frf(c, spec.omega_0, dt)
  assert abs(h_w0) == pytest.approx(spec.zeta_num / spec.zeta_den, abs=1e-12)
  flt = BiquadFilter(c)
  n_steps = 4000
  t = np.arange(n_steps, dtype=float) * dt
  y = np.array([flt.step(math.sin(spec.omega_0 * float(tk))) for tk in t])
  peak_ss = float(np.max(np.abs(y[-1000:])))
  assert peak_ss == pytest.approx(spec.zeta_num / spec.zeta_den, rel=1e-2)


def test_lowpass_biquad_dc_cutoff_and_nyquist_zero():
  dt   = 0.005
  w_lp = 15.0
  c    = design_lowpass_biquad(w_lp, dt)

  assert abs(eval_biquad_frf(c, 0.0, dt))          == pytest.approx(1.0, abs=1e-12)
  assert abs(eval_biquad_frf(c, w_lp, dt))         == pytest.approx(math.sqrt(0.5), abs=1e-12)
  assert abs(eval_biquad_frf(c, math.pi / dt, dt)) == pytest.approx(0.0, abs=1e-12)


def test_pd_notch_eliminates_phase4_scenario_b_spillover():
  flex = build_params_from_cantilever_wings(
    hub_inertia=15.0, hub_radius=0.5, wing_length=4.0, wing_mass=6.0,
    wing_ei=250.0, n_nodes=12, n_modes=3, zeta=0.005, n_wings=2,
  )
  pz = analyze_poles_and_zeros(flex)

  dt        = 0.005
  n_steps   = 5000
  theta_ref = math.radians(10.0)
  wc, zc    = 0.7, 0.7
  kp = flex.inertia * (wc ** 2)
  kd = flex.inertia * (2.0 * zc * wc)

  wheel = WheelActuatorParams(max_torque=2.0, max_momentum=20.0, time_constant=0.05)
  gyro  = GyroParams(delay_s=0.06)
  bare_pd = PDNotchController(kp, kd, theta_ref, dt)
  res_bare = simulate_single_axis_closed_loop(
    flex, dt, n_steps, bare_pd, wheel_params=wheel, gyro_params=gyro, angle_delay_s=0.06
  )
  notch_m2 = NotchSpec(omega_0=float(pz.flexible_pole_freqs[1]), zeta_num=0.01, zeta_den=0.15)
  pd_notch = PDNotchController(kp, kd, theta_ref, dt, notches=(notch_m2,), lowpass_omega=35.0)
  res_filt = simulate_single_axis_closed_loop(
    flex, dt, n_steps, pd_notch, wheel_params=wheel, gyro_params=gyro, angle_delay_s=0.06
  )
  bare_tail_u = float(np.max(np.abs(res_bare.u_act[-1000:])))
  filt_tail_u = float(np.max(np.abs(res_filt.u_act[-1000:])))
  assert bare_tail_u > 0.5
  assert filt_tail_u < 0.02
  assert res_filt.theta[-1] == pytest.approx(theta_ref, abs=math.radians(0.05))


def test_pd_notch_validation_guards():
  with pytest.raises(ValueError): NotchSpec(omega_0=10.0, zeta_num=0.3, zeta_den=0.2)
  with pytest.raises(ValueError): design_notch_biquad(NotchSpec(omega_0=400.0, zeta_num=0.01, zeta_den=0.2), dt=0.01)
  with pytest.raises(ValueError): design_lowpass_biquad(omega_lp=400.0, dt=0.01)
  with pytest.raises(ValueError): PDNotchController(kp=-1.0, kd=1.0, theta_ref=0.0, dt=0.01)