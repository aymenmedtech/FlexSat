import math 
import numpy as np
import pytest 
from flexsat.vibration.single_dof import SingleDofParams, mechanical_energy, free_response_analytic, simulate_1dof

def test_params_and_validation():
    p = SingleDofParams(mass = 2.0, damping = 0.0, stiffness = 8.0)
    assert p.omega_n == pytest.approx(2.0)
    assert p.zeta == pytest.approx(0.0)
    assert p.omega_d == pytest.approx(2.0)

    p_crit = SingleDofParams(mass = 1.0, damping = 4.0, stiffness = 4.0)
    assert p_crit.zeta == pytest.approx(1.0)
    assert p_crit.omega_d is None

    p_over = SingleDofParams(mass = 1.0, damping = 5.0, stiffness = 4.0)
    assert p_over.zeta == pytest.approx(1.25)
    assert p_over.omega_d is None 

    invalid_cases = [
        (0.0, 0.0, 1.0), 
        (-1.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        (1.0, -0.1, 1.0),
        (math.nan, 0.0, 1.0),
        (1.0, 0.0, math.inf),
    ]

    for m, c, k in invalid_cases:
        with pytest.raises(ValueError):
            SingleDofParams(m, c, k)

@pytest.mark.parametrize("damping", [0.0, 0.04, 4.0, 8.0])
def test_free_response_matches_numerical(damping):
    params = SingleDofParams(mass = 1.0, damping = damping, stiffness = 4.0)
    t_eval = np.linspace(0.0, 20.0, 2001)
    x0 = 1.0
    v0 = -0.5

    (x_ana, v_ana) = free_response_analytic(params, x0, v0, t_eval)
    (t_num, x_num, v_num) = simulate_1dof(params, x0, v0, t_eval)

    assert np.allclose(t_num, t_eval)
    assert np.allclose(x_num, x_ana, atol = 1e-7, rtol = 1e-7)
    assert np.allclose(v_num, v_ana, atol = 1e-7, rtol = 1e-7)

def test_undamped_energy_conservation():
    params = SingleDofParams(mass = 1.5, damping = 0.0, stiffness = 6.0)
    t_eval = np.linspace(0.0, 50.0, 5001)
    x0 = 0.8 
    v0 = 0.3

    (_, x, v) = simulate_1dof(params, x0, v0, t_eval)
    E = mechanical_energy(params, x, v)
    E0 = mechanical_energy(params, x0, v0)

    assert isinstance(E0, float)
    max_rel_err = np.max(np.abs(E - E0)) / E0
    assert max_rel_err < 1e-7

def test_damped_energy_monotonically_decreases():
    params = SingleDofParams(mass = 1.0, damping = 0.2, stiffness = 4.0)
    t_eval = np.linspace(0.0, 20.0, 1001)

    (_, x, v) = simulate_1dof(params, x0 = 1.0, v0 = 0.0, t_eval = t_eval)
    E = mechanical_energy(params, x, v)

    assert np.all(np.diff(E) <= 1e-12)
    assert E[-1] < 0.05 * E[0]

def test_constant_force_static_equilibrium():
    params = SingleDofParams(mass = 1.0, damping = 1.5, stiffness = 4.0)
    F0 = 10.0
    t_eval = np.linspace(0.0, 30.0, 1501)

    (_, x, v) = simulate_1dof(params, x0 = 0.0, v0 = 0.0, t_eval = t_eval, force_fn = lambda t: F0)

    assert x[-1] == pytest.approx(F0 / params.stiffness, abs = 1e-5)
    assert v[-1] == pytest.approx(0.0, abs = 1e-5)

def test_invalid_inputs_raise_value_error():
    params = SingleDofParams(mass = 1.0, damping = 0.1, stiffness = 4.0)

    with pytest.raises(ValueError):
        mechanical_energy(params, [1.0, 2.0], [1.0])

    with pytest.raises(ValueError):
        free_response_analytic(params, 1.0, 0.0, [-0.1, 0.0, 1.0])

    with pytest.raises(ValueError):
        simulate_1dof(params, 1.0, 0.0, [0.0, 1.0, 1.0])
