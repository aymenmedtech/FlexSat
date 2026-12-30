import math
import control as ct
import numpy as np
import pytest

from flexsat.flexible.frequency import (
    analyze_poles_and_zeros,
    bode_mag_db_phase_deg,
    compute_loop_margins,
    eval_flexible_frf,
    eval_rigid_frf,
    to_control_ss,
)
from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    build_hybrid_state_space,
    build_params_from_cantilever_wings,
)


def test_collocated_pole_zero_interlacing_3mode_cantilever():
  params = build_params_from_cantilever_wings(
    hub_inertia=15.0,
    hub_radius=0.5,
    wing_length=4.0,
    wing_mass=6.0,
    wing_ei=250.0,
    n_nodes=10,
    n_modes=3,
    zeta=0.005,
    n_wings=2,
  )
  pz = analyze_poles_and_zeros(params)
  assert pz.interlacing_ok is True
  assert pz.flexible_zero_freqs.size == 3
  assert pz.flexible_pole_freqs.size == 3
  assert np.allclose(pz.flexible_zero_freqs, params.omega, rtol=1e-6)
  assert np.all(pz.flexible_pole_freqs > pz.flexible_zero_freqs)


def test_uncoupled_mode_fails_strict_interlacing():
  params = FlexibleSpacecraftParams(
    inertia=20.0,
    omega=np.array([1.5, 4.0]),
    zeta=np.array([0.01, 0.01]),
    delta=np.array([2.0, 0.0]),
  )
  pz = analyze_poles_and_zeros(params)
  assert pz.interlacing_ok is False


def test_flexible_frf_matches_control_ss_and_asymptotes():
  params = FlexibleSpacecraftParams(
    inertia=25.0,
    omega=np.array([1.5, 5.0]),
    zeta=np.array([0.01, 0.01]),
    delta=np.array([3.0, 1.5]),
  )
  ss_c = build_hybrid_state_space(params)
  sys  = to_control_ss(ss_c, output="angle")
  w_grid  = np.logspace(-2, 2, 200)
  h_ana   = eval_flexible_frf(params, w_grid)
  h_ct    = sys.frequency_response(w_grid).frdata[0, 0, :]
  assert np.allclose(h_ana, h_ct, rtol=1e-8, atol=1e-10)
  h_low_flex  = eval_flexible_frf(params, [1e-3])[0]
  h_low_rigid = eval_rigid_frf(params.inertia, [1e-3])[0]
  assert abs(h_low_flex) == pytest.approx(abs(h_low_rigid), rel=1e-4)
  h_hi_flex  = eval_flexible_frf(params, [1e3])[0]
  h_hi_resid = eval_rigid_frf(params.residual_inertia, [1e3])[0]
  assert abs(h_hi_flex) == pytest.approx(abs(h_hi_resid), rel=1e-3)
  _, phase_deg = bode_mag_db_phase_deg(h_ana, ref_start_phase_deg=-180.0)
  assert phase_deg[0] == pytest.approx(-180.0, abs=1.0)
  assert float(np.min(phase_deg)) >= -180.5


def test_compute_loop_margins_rigid_pd_vs_lagged_pd():
  j_tot   = 20.0
  omega_c = 0.5
  zeta_c  = 0.7
  kp      = j_tot * (omega_c ** 2)
  kd      = j_tot * (2.0 * zeta_c * omega_c)

  s       = ct.TransferFunction([1.0, 0.0], [1.0])
  g_rigid = 1.0 / (j_tot * s * s)
  c_pd    = kd * s + kp
  m_ideal = compute_loop_margins(c_pd * g_rigid)

  assert math.isinf(m_ideal.gm)
  assert m_ideal.pm_deg > 60.0
  assert m_ideal.delay_margin_s > 0.0
  g_lag   = 1.0 / (0.2 * s + 1.0)
  m_lag   = compute_loop_margins(c_pd * g_lag * g_rigid)
  assert m_lag.pm_deg < m_ideal.pm_deg