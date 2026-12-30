import math
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    build_hybrid_state_space,
    build_params_from_cantilever_wings,
    discretize_zoh,
    hybrid_mechanical_energy,
    simulate_discrete_zoh,
)


def test_single_mode_free_free_pole_matches_analytic():
  j_tot  = 20.0
  w1     = 2.5
  delta1 = 3.0
  params = FlexibleSpacecraftParams(
    inertia=j_tot,
    omega=np.array([w1]),
    zeta=np.array([0.0]),
    delta=np.array([delta1]),
  )
  ss = build_hybrid_state_space(params)

  eigs = np.linalg.eigvals(ss.a)
  imag_parts = np.sort(np.abs(np.imag(eigs)))
  real_parts = np.abs(np.real(eigs))

  w_free_exact = w1 * math.sqrt(j_tot / (j_tot - delta1**2))
  assert float(np.max(real_parts)) < 1e-12
  assert np.allclose(imag_parts, [0.0, 0.0, w_free_exact, w_free_exact], atol=1e-11)


def test_zoh_maps_poles_exactly_and_matches_continuous_ode():
  params = FlexibleSpacecraftParams(
    inertia=25.0,
    omega=np.array([1.5, 4.8]),
    zeta=np.array([0.005, 0.01]),
    delta=np.array([2.5, 1.2]),
  )
  ss_c = build_hybrid_state_space(params)
  dt   = 0.05
  ss_d = discretize_zoh(ss_c, dt)

  eigs_c = np.linalg.eigvals(ss_c.a)
  eigs_d = np.linalg.eigvals(ss_d.a)
  expected_d = np.exp(eigs_c * dt)
  for z_exp in expected_d:
    assert float(np.min(np.abs(eigs_d - z_exp))) < 1e-12

  n_steps = 200
  u_val   = 0.15
  u_seq   = np.full(n_steps, u_val)
  t_d, x_d, y_d = simulate_discrete_zoh(ss_d, u_seq)

  def cont_rhs(_t: float, x: np.ndarray) -> np.ndarray:
    return ss_c.a @ x + ss_c.b[:, 0] * u_val

  sol = solve_ivp(cont_rhs, (0.0, n_steps * dt), np.zeros(ss_c.a.shape[0]),
                   method="DOP853", t_eval=t_d, rtol=1e-10, atol=1e-12)
  assert sol.success
  assert np.allclose(x_d, sol.y, atol=1e-8, rtol=1e-8)
  assert np.allclose(y_d, ss_c.c @ sol.y, atol=1e-8)


def test_torque_free_undamped_energy_conservation():
  params = FlexibleSpacecraftParams(
    inertia=18.0,
    omega=np.array([1.2, 3.8, 7.1]),
    zeta=np.array([0.0, 0.0, 0.0]),
    delta=np.array([2.2, -1.1, 0.6]),
  )
  ss_d = discretize_zoh(build_hybrid_state_space(params), dt=0.01)

  x0 = np.array([0.0, 0.25, 0.05, -0.02, 0.01, -0.1, 0.15, -0.05])
  _, x_traj, _ = simulate_discrete_zoh(ss_d, np.zeros(2000), x0=x0)

  energy = hybrid_mechanical_energy(params, x_traj)
  e0     = hybrid_mechanical_energy(params, x0)
  assert isinstance(e0, float)
  assert isinstance(energy, np.ndarray)
  assert float(np.max(np.abs(energy - e0)) / e0) < 1e-11


def test_cantilever_wings_full_modal_completeness_identity():
  hub_j  = 15.0
  params = build_params_from_cantilever_wings(
    hub_inertia=hub_j,
    hub_radius=0.5,
    wing_length=4.0,
    wing_mass=6.0,
    wing_ei=300.0,
    n_nodes=8,
    n_modes=8,
    zeta=0.005,
    n_wings=2,
  )
  assert params.residual_inertia == pytest.approx(hub_j, rel=1e-11)
  assert params.inertia > hub_j
  assert np.all(np.diff(params.omega) > 0.0)


def test_hybrid_model_validation_guards():
  with pytest.raises(ValueError):
    FlexibleSpacecraftParams(inertia=5.0, omega=np.array([1.0]), zeta=np.array([0.01]), delta=np.array([3.0]))
  with pytest.raises(ValueError):
    FlexibleSpacecraftParams(inertia=10.0, omega=np.array([0.0]), zeta=np.array([0.01]), delta=np.array([1.0]))
  with pytest.raises(ValueError):
    FlexibleSpacecraftParams(inertia=10.0, omega=np.array([1.0]), zeta=np.array([-0.01]), delta=np.array([1.0]))

  params = FlexibleSpacecraftParams(inertia=10.0, omega=np.array([1.0]), zeta=np.array([0.01]), delta=np.array([1.0]))
  ss_c = build_hybrid_state_space(params)
  with pytest.raises(ValueError): discretize_zoh(ss_c, dt=0.0)
  with pytest.raises(ValueError): discretize_zoh(discretize_zoh(ss_c, dt=0.01), dt=0.01)