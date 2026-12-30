import math, numpy as np, pytest
from flexsat.vibration.modal import solve_modal_analysis, physical_to_modal, modal_to_physical, build_modal_damping_matrix

def test_symmetric_2dof_fixed_fixed():
  m = 2.0 
  k = 8.0
  M = np.array([[m, 0], [0, m]])
  K = np.array([[2*k, -k], [-k, 2*k]])
  sys = solve_modal_analysis(M, K)

  expected_w = np.array([math.sqrt(k / m), math.sqrt(3 * k / m)])
  assert np.allclose(sys.omega_n, expected_w, atol=1e-12)
  assert np.allclose(sys.frequencies_hz, expected_w / (2 * np.pi), atol=1e-12)

  direct_lam = np.sort(np.real(np.linalg.eigvals(np.linalg.inv(M) @ K)))
  assert np.allclose(sys.omega_n**2, direct_lam, atol=1e-12)

  Phi = sys.mode_shapes
  assert np.allclose(Phi.T @ M @ Phi, np.eye(2), atol=1e-12)
  assert np.allclose(Phi.T @ K @ Phi, np.diag(sys.omega_n**2), atol=1e-12)

  phi1_expected = np.array([1,  1]) / math.sqrt(2 * m)
  phi2_expected = np.array([1, -1]) / math.sqrt(2 * m)
  assert np.allclose(Phi[:, 0], phi1_expected, atol=1e-12) or np.allclose(Phi[:, 0], -phi1_expected, atol=1e-12)
  assert np.allclose(Phi[:, 1], phi2_expected, atol=1e-12) or np.allclose(Phi[:, 1], -phi2_expected, atol=1e-12)

def test_cantilever_2dof_fixed_free():
  m = 1.5
  k = 6.0
  M = [[m, 0], [0, m]]
  K = [[2*k, -k], [-k, k]]
  sys = solve_modal_analysis(M, K)

  w1 = math.sqrt(((3 - math.sqrt(5)) / 2) * (k / m))
  w2 = math.sqrt(((3 + math.sqrt(5)) / 2) * (k / m))
  assert np.allclose(sys.omega_n, [w1, w2], atol=1e-12)

def test_free_free_2dof_rigid_body_mode():
  m = 2.0
  k = 10.0
  M = [[m, 0], [0, m]]
  K = [[k, -k], [-k, k]]
  sys = solve_modal_analysis(M, K)

  assert sys.omega_n[0] == pytest.approx(0.0, abs=1e-12)
  assert sys.omega_n[1] == pytest.approx(math.sqrt(2 * k / m), rel=1e-12)
  assert np.all(np.isfinite(sys.omega_n))

def test_coordinate_transform_round_trip():
  M = [[2.0, 0.0], [0.0, 3.0]]
  K = [[5.0, -2.0], [-2.0, 4.0]]
  sys = solve_modal_analysis(M, K)

  x_vec = [0.4, -1.2]
  assert np.allclose(modal_to_physical(sys, physical_to_modal(sys, x_vec)), x_vec, atol=1e-12)

  t = np.linspace(0, 1, 50)
  x_traj = np.vstack([np.sin(t), np.cos(2 * t)])
  assert np.allclose(modal_to_physical(sys, physical_to_modal(sys, x_traj)), x_traj, atol=1e-12)

def test_modal_damping_matrix_decoupling():
  M = [[2.0, 0.0], [0.0, 1.0]]
  K = [[6.0, -2.0], [-2.0, 3.0]]
  sys = solve_modal_analysis(M, K)

  for zeta in [0.02, [0.01, 0.05]]:
    C = build_modal_damping_matrix(sys, zeta)
    assert np.allclose(C, C.T, atol=1e-12)
    zeta_vec = np.full(2, zeta) if isinstance(zeta, (int,float)) else np.asarray(zeta)
    expected_modal_C = np.diag(2.0 * zeta_vec * sys.omega_n)
    assert np.allclose(sys.mode_shapes.T @ C @ sys.mode_shapes, expected_modal_C, atol=1e-12)

def test_modal_validation_guards():
  with pytest.raises(ValueError): solve_modal_analysis([[1, 0.5], [0, 1]], [[2, -1], [-1, 2]])
  with pytest.raises(ValueError): solve_modal_analysis([[1, 0], [0, 1]], [[2, -1], [0, 2]])
  with pytest.raises(ValueError): solve_modal_analysis([[1, 0], [0, 0]], [[2, -1], [-1, 2]])
  with pytest.raises(ValueError): solve_modal_analysis([[1, 0], [0, 1]], [[-2, 0], [0, 1]])

  sys = solve_modal_analysis([[1, 0], [0, 1]], [[2, -1], [-1, 2]])
  with pytest.raises(ValueError): build_modal_damping_matrix(sys, -0.01)
  with pytest.raises(ValueError): build_modal_damping_matrix(sys, [0.01, 0.02, 0.03])