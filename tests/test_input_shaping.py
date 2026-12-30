import math
import numpy as np
import pytest

from flexsat.control.input_shaping import (
    ShapedReferenceController,
    convolve_shapers,
    design_ei_shaper,
    design_zv_shaper,
    design_zvd_shaper,
    residual_vibration_ratio,
    shape_signal_discrete,
)
from flexsat.flexible.components import simulate_single_axis_closed_loop
from flexsat.flexible.frequency import analyze_poles_and_zeros
from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    build_hybrid_state_space,
    discretize_zoh,
    simulate_discrete_zoh,
)


def test_zv_zvd_ei_analytic_properties_and_convolution():
  wn, zeta = 4.0, 0.01
  zv  = design_zv_shaper(wn, zeta)
  zvd = design_zvd_shaper(wn, zeta)
  ei  = design_ei_shaper(wn, zeta, v_tol=0.05)

  assert zv.n_impulses == 2 and zvd.n_impulses == 3 and ei.n_impulses == 3
  assert residual_vibration_ratio(zv,  wn, zeta) == pytest.approx(0.0,  abs=1e-12)
  assert residual_vibration_ratio(zvd, wn, zeta) == pytest.approx(0.0,  abs=1e-12)
  assert residual_vibration_ratio(ei,  wn, zeta) == pytest.approx(0.05, abs=1e-12)
  zv_conv = convolve_shapers(zv, zv)
  assert np.allclose(zv_conv.amplitudes, zvd.amplitudes, atol=1e-12)
  assert np.allclose(zv_conv.times,      zvd.times,      atol=1e-12)

  ei0 = design_ei_shaper(wn, zeta, v_tol=0.0)
  assert np.allclose(ei0.amplitudes, zvd.amplitudes, atol=1e-12)


def test_robustness_hierarchy_at_plus_minus_20_percent():
  wn, zeta = 5.0, 0.005
  zv  = design_zv_shaper(wn, zeta)
  zvd = design_zvd_shaper(wn, zeta)
  ei  = design_ei_shaper(wn, zeta, v_tol=0.05)

  for scale in (0.8, 1.2):
    w_act = wn * scale
    v_zv  = residual_vibration_ratio(zv,  w_act, zeta)
    v_zvd = residual_vibration_ratio(zvd, w_act, zeta)
    v_ei  = residual_vibration_ratio(ei,  w_act, zeta)
    assert v_ei < v_zvd < v_zv
    assert v_zvd < 0.12
    assert v_ei  < 0.06


def test_open_loop_zvd_torque_shaping_cancels_flexible_mode():
  params = FlexibleSpacecraftParams(
    inertia=20.0,
    omega=np.array([3.0]),
    zeta=np.array([0.005]),
    delta=np.array([3.0]),
  )
  pz   = analyze_poles_and_zeros(params)
  w_p1 = float(pz.flexible_pole_freqs[0])

  dt = 0.005
  n_steps = 3000
  ss_d = discretize_zoh(build_hybrid_state_space(params), dt)
  u_raw = np.zeros(n_steps, dtype=float)
  u_raw[0:200]   =  0.5
  u_raw[200:400] = -0.5

  zvd     = design_zvd_shaper(w_p1, zeta=0.005)
  u_shape = shape_signal_discrete(zvd, u_raw, dt)

  _, x_raw,   _ = simulate_discrete_zoh(ss_d, u_raw)
  _, x_shape, _ = simulate_discrete_zoh(ss_d, u_shape)
  res_raw   = float(np.max(np.abs(x_raw[2, 1000:])))
  res_shape = float(np.max(np.abs(x_shape[2, 1000:])))
  assert res_raw > 1e-3
  assert res_shape < 0.05 * res_raw


def test_closed_loop_shaped_reference_reduces_vibration_even_with_mismatch():
  w_nom  = 3.0
  params_nom = FlexibleSpacecraftParams(
    inertia=25.0, omega=np.array([w_nom]), zeta=np.array([0.005]), delta=np.array([3.0])
  )
  params_pert = FlexibleSpacecraftParams(
    inertia=25.0, omega=np.array([w_nom * 1.15]), zeta=np.array([0.005]), delta=np.array([3.0])
  )
  pz_nom = analyze_poles_and_zeros(params_nom)
  ei     = design_ei_shaper(float(pz_nom.flexible_pole_freqs[0]), zeta=0.005, v_tol=0.05)

  dt = 0.01
  n_steps = 2500
  theta_ref = math.radians(10.0)
  wc, zc = 0.3, 0.8
  kp = params_nom.inertia * (wc ** 2)
  kd = params_nom.inertia * (2.0 * zc * wc)

  def pd_step(_t: float, ref_t: float, th_m: float, rt_m: float) -> float:
    return kp * (ref_t - th_m) - kd * rt_m

  ctrl_unshaped = lambda t, th, rt: pd_step(t, theta_ref, th, rt)
  ctrl_shaped   = ShapedReferenceController(ei, theta_ref, pd_step)

  res_un = simulate_single_axis_closed_loop(params_pert, dt, n_steps, ctrl_unshaped)
  res_sh = simulate_single_axis_closed_loop(params_pert, dt, n_steps, ctrl_shaped)
  assert res_sh.theta[-1] == pytest.approx(theta_ref, abs=math.radians(0.05))
  vib_un = float(np.max(np.abs(res_un.eta[0, 1500:])))
  vib_sh = float(np.max(np.abs(res_sh.eta[0, 1500:])))
  assert vib_sh < 0.6 * vib_un
  assert float(np.max(np.abs(res_sh.eta[0]))) < 0.65 * float(np.max(np.abs(res_un.eta[0])))


def test_input_shaping_validation_guards():
  with pytest.raises(ValueError): design_zv_shaper(0.0, 0.01)
  with pytest.raises(ValueError): design_zvd_shaper(3.0, 1.0)
  with pytest.raises(ValueError): design_ei_shaper(3.0, 0.01, v_tol=1.0)