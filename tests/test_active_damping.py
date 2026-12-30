import math
import numpy as np
import pytest

from flexsat.control.active_damping import (
    ActiveDampingController,
    BandpassDamperSpec,
    PPFSpec,
    design_bandpass_damping_biquad,
    design_ppf_biquad,
)
from flexsat.control.pd_notch import BiquadCoeffs
from flexsat.flexible.components import GyroParams, simulate_single_axis_closed_loop
from flexsat.flexible.frequency import analyze_poles_and_zeros
from flexsat.flexible.hybrid_model import FlexibleSpacecraftParams


def eval_biquad_frf(c: BiquadCoeffs, w: float, dt: float) -> complex:
  z_inv  = complex(math.cos(w * dt), -math.sin(w * dt))
  z_inv2 = z_inv * z_inv
  return (c.b0 + c.b1 * z_inv + c.b2 * z_inv2) / (1.0 + c.a1 * z_inv + c.a2 * z_inv2)


def test_ppf_biquad_dc_resonance_phase_and_rolloff():
  dt   = 0.005
  spec = PPFSpec(gain=2.5, omega_f=5.0, zeta_f=0.4)
  c    = design_ppf_biquad(spec, dt)
  assert eval_biquad_frf(c, 0.0, dt) == pytest.approx(spec.gain, abs=1e-12)
  h_res = eval_biquad_frf(c, spec.omega_f, dt)
  assert h_res.real == pytest.approx(0.0, abs=1e-12)
  assert h_res.imag == pytest.approx(-spec.gain / (2.0 * spec.zeta_f), abs=1e-12)
  assert abs(eval_biquad_frf(c, math.pi / dt, dt)) == pytest.approx(0.0, abs=1e-12)


def test_bandpass_rate_damper_blocks_dc_bias_and_peaks_at_omega_f():
  dt   = 0.005
  spec = BandpassDamperSpec(gain=12.0, omega_f=6.0, zeta_f=0.4)
  c    = design_bandpass_damping_biquad(spec, dt)
  assert abs(eval_biquad_frf(c, 0.0, dt))          == pytest.approx(0.0, abs=1e-12)
  assert abs(eval_biquad_frf(c, math.pi / dt, dt)) == pytest.approx(0.0, abs=1e-12)
  h_res = eval_biquad_frf(c, spec.omega_f, dt)
  assert h_res.real == pytest.approx(spec.gain, abs=1e-10)
  assert h_res.imag == pytest.approx(0.0, abs=1e-10)


def test_ppf_and_bandpass_damper_accelerate_flexible_mode_decay():
  params = FlexibleSpacecraftParams(
    inertia=25.0,
    omega=np.array([3.0]),
    zeta=np.array([0.003]),
    delta=np.array([3.5]),
  )
  pz   = analyze_poles_and_zeros(params)
  w_p1 = float(pz.flexible_pole_freqs[0])

  dt      = 0.005
  n_steps = 4000
  x0      = np.array([0.0, 0.0, 0.05, 0.0])
  kp = 25.0
  kd = 2.0
  ctrl_base = ActiveDampingController(kp, kd, theta_ref=0.0, dt=dt)
  ppf_spec = PPFSpec(gain=18.0, omega_f=w_p1, zeta_f=0.35)
  ctrl_ppf = ActiveDampingController(kp, kd, theta_ref=0.0, dt=dt, ppf_modes=(ppf_spec,))
  bp_spec = BandpassDamperSpec(gain=15.0, omega_f=w_p1, zeta_f=0.4)
  ctrl_bp = ActiveDampingController(kp, kd, theta_ref=0.0, dt=dt, rate_dampers=(bp_spec,))

  res_base = simulate_single_axis_closed_loop(params, dt, n_steps, ctrl_base, x0=x0)
  res_ppf  = simulate_single_axis_closed_loop(params, dt, n_steps, ctrl_ppf,  x0=x0)
  res_bp   = simulate_single_axis_closed_loop(params, dt, n_steps, ctrl_bp,   x0=x0)
  tail_base = float(np.max(np.abs(res_base.eta[0, 3000:])))
  tail_ppf  = float(np.max(np.abs(res_ppf.eta[0, 3000:])))
  tail_bp   = float(np.max(np.abs(res_bp.eta[0, 3000:])))

  assert tail_ppf < 0.4 * tail_base
  assert tail_bp  < 0.1 * tail_base
  ctrl_ppf_slew = ActiveDampingController(kp=10.0, kd=15.0, theta_ref=math.radians(10.0), dt=dt,
                                           ppf_modes=(PPFSpec(gain=4.0, omega_f=w_p1, zeta_f=0.35),))
  res_slew = simulate_single_axis_closed_loop(params, dt, 6000, ctrl_ppf_slew)
  assert res_slew.theta[-1] == pytest.approx(math.radians(10.0), abs=math.radians(0.05))


def test_active_damping_validation_guards():
  with pytest.raises(ValueError):
    ActiveDampingController(kp=5.0, kd=2.0, theta_ref=0.0, dt=0.01,
                            ppf_modes=(PPFSpec(gain=5.0, omega_f=4.0, zeta_f=0.4),))
  with pytest.raises(ValueError):
    ActiveDampingController(kp=5.0, kd=2.0, theta_ref=0.0, dt=0.01,
                            ppf_modes=(PPFSpec(3.0, 4.0, 0.4), PPFSpec(2.5, 8.0, 0.4)))
  with pytest.raises(ValueError): PPFSpec(gain=-1.0, omega_f=4.0, zeta_f=0.4)
  with pytest.raises(ValueError): BandpassDamperSpec(gain=5.0, omega_f=0.0, zeta_f=0.4)
  with pytest.raises(ValueError): design_bandpass_damping_biquad(BandpassDamperSpec(5.0, 400.0, 0.4), dt=0.01)