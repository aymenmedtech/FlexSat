import math, numpy as np, pytest
from flexsat.vibration.chain import build_mass_spring_chain, build_uniform_chain, build_lumped_cantilever_beam
from flexsat.vibration.modal import solve_modal_analysis

@pytest.mark.parametrize("n", [1, 5, 10])
def test_uniform_fixed_free_chain_matches_analytic(n):
  m = 1.5 
  k = 12.0
  M, K = build_uniform_chain(n, m, k, boundary="fixed-free")
  sys  = solve_modal_analysis(M, K)

  r = np.arange(1, n + 1, dtype=float)
  expected_w = 2.0 * math.sqrt(k / m) * np.sin((2.0 * r - 1.0) * np.pi / (2.0 * (2 * n + 1)))
  assert np.allclose(sys.omega_n, expected_w, atol=1e-11, rtol=1e-11)

def test_uniform_fixed_fixed_chain_matches_analytic():
  n = 6 
  m = 2.0 
  k = 10.0
  M, K = build_uniform_chain(n, m, k, boundary="fixed-fixed")
  sys  = solve_modal_analysis(M, K)

  r = np.arange(1, n + 1, dtype=float)
  expected_w = 2.0 * math.sqrt(k / m) * np.sin(r * np.pi / (2.0 * (n + 1)))
  assert np.allclose(sys.omega_n, expected_w, atol=1e-11, rtol=1e-11)

def test_uniform_free_free_chain_matches_analytic():
  n = 5 
  m = 1.2 
  k = 8.0
  M, K = build_uniform_chain(n, m, k, boundary="free-free")
  sys  = solve_modal_analysis(M, K)

  r = np.arange(1, n + 1, dtype=float)
  expected_w = 2.0 * math.sqrt(k / m) * np.sin((r - 1.0) * np.pi / (2.0 * n))
  assert sys.omega_n[0] == pytest.approx(0.0, abs=1e-12)
  assert np.allclose(sys.omega_n, expected_w, atol=1e-11, rtol=1e-11)

def test_nonuniform_fixed_free_matrix_entries():
  M, K = build_mass_spring_chain([1.0, 2.0, 3.0], [10.0, 20.0, 30.0], boundary="fixed-free")
  expected_M = np.diag([1.0, 2.0, 3.0])
  expected_K = np.array([
    [ 30.0, -20.0,   0.0],
    [-20.0,  50.0, -30.0],
    [  0.0, -30.0,  30.0],
  ])
  assert np.allclose(M, expected_M)
  assert np.allclose(K, expected_K)

def test_lumped_cantilever_beam_converges_to_euler_bernoulli():
  L = 4.0 
  total_mass = 8.0
  EI = 500.0
  scale = math.sqrt(EI / (total_mass * L**3))
  w1_exact = 3.516015 * scale
  w2_exact = 22.03449 * scale

  M10, K10, _ = build_lumped_cantilever_beam(10, L, total_mass, EI)
  M20, K20, pos20 = build_lumped_cantilever_beam(20, L, total_mass, EI)

  sys10 = solve_modal_analysis(M10, K10)
  sys20 = solve_modal_analysis(M20, K20)

  assert len(pos20) == 20 and pos20[0] > 0 and pos20[-1] < L
  assert sys20.omega_n[0] == pytest.approx(w1_exact, rel=1e-2)
  assert sys20.omega_n[1] == pytest.approx(w2_exact, rel=2e-2)

  err10 = abs(sys10.omega_n[0] - w1_exact) / w1_exact
  err20 = abs(sys20.omega_n[0] - w1_exact) / w1_exact
  assert err20 < err10

def test_chain_validation_guards():
  with pytest.raises(ValueError): build_mass_spring_chain([], [], boundary="fixed-free")
  with pytest.raises(ValueError): build_mass_spring_chain([1.0, 1.0], [10.0], boundary="fixed-free")
  with pytest.raises(ValueError): build_mass_spring_chain([1.0], [10.0], boundary="invalid")
  with pytest.raises(ValueError): build_uniform_chain(0, 1.0, 10.0)
  with pytest.raises(ValueError): build_uniform_chain(True, 1.0, 10.0)   
  with pytest.raises(ValueError): build_lumped_cantilever_beam(10, -1.0, 5.0, 100.0)