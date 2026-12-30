import math
import numpy as np
import pytest

from flexsat.vibration.chain import (
    build_lumped_cantilever_beam,
    build_uniform_chain,
)
from flexsat.vibration.modal import (
    build_modal_damping_matrix,
    solve_modal_analysis,
)
from flexsat.vibration.simulate import (
    mechanical_energy_ndof,
    simulate_direct,
    simulate_modal,
)

def test_5dof_damped_free_response_modal_matches_direct():
  m_mat, k_mat = build_uniform_chain(5, mass=1.0, stiffness=25.0, boundary="fixed-free")
  sys          = solve_modal_analysis(m_mat, k_mat)
  zeta         = np.array([0.005, 0.01, 0.015, 0.02, 0.03])
  c_mat        = build_modal_damping_matrix(sys, zeta)

  x0     = np.array([0.0, 0.1, -0.05, 0.2, -0.3])
  v0     = np.array([0.2, 0.0, 0.1, -0.1, 0.05])
  t_eval = np.linspace(0.0, 15.0, 1501)

  t_dir, x_dir, v_dir       = simulate_direct(m_mat, c_mat, k_mat, x0, v0, t_eval)
  t_mod, x_mod, v_mod, _, _ = simulate_modal(sys, zeta, x0, v0, t_eval)

  assert np.allclose(t_mod, t_dir)
  assert np.allclose(x_mod, x_dir, atol=1e-7, rtol=1e-7)
  assert np.allclose(v_mod, v_dir, atol=1e-7, rtol=1e-7)


def test_5dof_forced_response_modal_matches_direct():
  m_mat, k_mat = build_uniform_chain(5, mass=1.5, stiffness=20.0, boundary="fixed-free")
  sys          = solve_modal_analysis(m_mat, k_mat)
  zeta         = 0.01
  c_mat        = build_modal_damping_matrix(sys, zeta)

  x0     = np.zeros(5)
  v0     = np.zeros(5)
  t_eval = np.linspace(0.0, 12.0, 1201)

  def tip_force(t: float) -> np.ndarray:
    f     = np.zeros(5)
    f[-1] = 2.0 * math.sin(1.7 * t) + 0.5 * math.cos(5.3 * t)
    return f

  _, x_dir, v_dir       = simulate_direct(m_mat, c_mat, k_mat, x0, v0, t_eval, force_fn=tip_force)
  _, x_mod, v_mod, _, _ = simulate_modal(sys, zeta, x0, v0, t_eval, force_fn=tip_force)

  assert np.allclose(x_mod, x_dir, atol=1e-7, rtol=1e-7)
  assert np.allclose(v_mod, v_dir, atol=1e-7, rtol=1e-7)


def test_undamped_5dof_energy_conservation():
  m_mat, k_mat = build_uniform_chain(5, mass=1.0, stiffness=15.0, boundary="fixed-free")
  c_mat        = np.zeros_like(m_mat)

  x0     = np.array([0.1, -0.2, 0.3, -0.1, 0.4])
  v0     = np.array([0.0, 0.2, -0.1, 0.3, -0.2])
  t_eval = np.linspace(0.0, 20.0, 2001)

  _, x, v = simulate_direct(m_mat, c_mat, k_mat, x0, v0, t_eval)
  energy  = mechanical_energy_ndof(m_mat, k_mat, x, v)
  e0      = mechanical_energy_ndof(m_mat, k_mat, x0, v0)

  assert isinstance(e0, float)
  assert isinstance(energy, np.ndarray)
  max_rel_err = np.max(np.abs(energy - e0)) / e0
  assert max_rel_err < 1e-7


def test_free_free_chain_with_rigid_body_mode():
  m_mat, k_mat = build_uniform_chain(3, mass=2.0, stiffness=10.0, boundary="free-free")
  sys          = solve_modal_analysis(m_mat, k_mat)
  zeta         = 0.02
  c_mat        = build_modal_damping_matrix(sys, zeta)

  x0     = np.zeros(3)
  v0     = np.zeros(3)
  t_eval = np.linspace(0.0, 8.0, 801)

  def push_force(_t: float) -> np.ndarray:
    return np.array([1.0, 0.0, 0.0])

  _, x_dir, v_dir       = simulate_direct(m_mat, c_mat, k_mat, x0, v0, t_eval, force_fn=push_force)
  _, x_mod, v_mod, _, _ = simulate_modal(sys, zeta, x0, v0, t_eval, force_fn=push_force)

  assert np.allclose(x_mod, x_dir, atol=1e-7, rtol=1e-7)
  assert np.allclose(v_mod, v_dir, atol=1e-7, rtol=1e-7)

  com_end      = float(np.mean(x_dir[:, -1]))
  expected_com = 0.5 * (1.0 / 6.0) * (8.0 ** 2)
  assert com_end == pytest.approx(expected_com, rel=1e-6)


def test_lumped_cantilever_beam_modal_matches_direct():
  m_mat, k_mat, _ = build_lumped_cantilever_beam(
                       6, length=3.0, total_mass=6.0, flexural_rigidity=200.0
                     )
  sys   = solve_modal_analysis(m_mat, k_mat)
  zeta  = 0.005
  c_mat = build_modal_damping_matrix(sys, zeta)

  x0     = np.linspace(0.0, 0.05, 6)
  v0     = np.zeros(6)
  t_eval = np.linspace(0.0, 5.0, 1001)

  _, x_dir, v_dir       = simulate_direct(m_mat, c_mat, k_mat, x0, v0, t_eval)
  _, x_mod, v_mod, _, _ = simulate_modal(sys, zeta, x0, v0, t_eval)

  assert np.allclose(x_mod, x_dir, atol=1e-7, rtol=1e-7)
  assert np.allclose(v_mod, v_dir, atol=1e-7, rtol=1e-7)