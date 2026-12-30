from collections.abc import Callable
import math
import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from flexsat.vibration.modal import (
    ModalSystem,
    modal_to_physical,
    physical_to_modal,
)


def mechanical_energy_ndof(
    mass_matrix: ArrayLike,
    stiffness_matrix: ArrayLike,
    x: ArrayLike,
    v: ArrayLike,
) -> float | np.ndarray:

    m_mat = np.asarray(mass_matrix, dtype=float)
    k_mat = np.asarray(stiffness_matrix, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    v_arr = np.asarray(v, dtype=float)

    if m_mat.ndim != 2 or k_mat.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays, got shapes {m_mat.shape} and {k_mat.shape}."
        )

    if m_mat.shape[0] != m_mat.shape[1] or k_mat.shape[0] != k_mat.shape[1]:
        raise ValueError(
            f"Matrices must be square, got shapes {m_mat.shape} and {k_mat.shape}."
        )

    if m_mat.shape != k_mat.shape:
        raise ValueError(
            f"Matrices must have the same size, got {m_mat.shape} and {k_mat.shape}."
        )

    if m_mat.shape[0] == 0:
        raise ValueError("Matrix size N must be greater than 0.")

    n = m_mat.shape[0]

    if x_arr.shape != v_arr.shape:
        raise ValueError(
            f"x_arr and v_arr must have the same shape, got {x_arr.shape} and"
            f" {v_arr.shape}."
        )

    if x_arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D arrays, got {x_arr.ndim}D.")

    if x_arr.shape[0] != n:
        raise ValueError(
            f"Leading dimension of x_arr ({x_arr.shape[0]}) must match N ({n})."
        )

    if x_arr.ndim == 1:
        kinetic   = 0.5 * float(v_arr @ (m_mat @ v_arr))
        potential = 0.5 * float(x_arr @ (k_mat @ x_arr))
        return kinetic + potential

    kinetic   = 0.5 * np.sum(v_arr * (m_mat @ v_arr), axis=0)
    potential = 0.5 * np.sum(x_arr * (k_mat @ x_arr), axis=0)
    return kinetic + potential


def simulate_direct(
    mass_matrix: ArrayLike,
    damping_matrix: ArrayLike,
    stiffness_matrix: ArrayLike,
    x0: ArrayLike,
    v0: ArrayLike,
    t_eval: ArrayLike,
    force_fn: Callable[[float], ArrayLike] | None = None,
    method: str = "DOP853",
    rtol: float = 1e-9,
    atol: float = 1e-12,
    max_step: float = math.inf,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    m_mat = np.asarray(mass_matrix, dtype=float)
    c_mat = np.asarray(damping_matrix, dtype=float)
    k_mat = np.asarray(stiffness_matrix, dtype=float)
    x0_arr = np.asarray(x0, dtype=float)
    v0_arr = np.asarray(v0, dtype=float)
    t_arr = np.asarray(t_eval, dtype=float)

    if m_mat.ndim != 2 or c_mat.ndim != 2 or k_mat.ndim != 2:
        raise ValueError("M, C, and K must be 2D arrays.")
    if (
        m_mat.shape[0] != m_mat.shape[1]
        or m_mat.shape != c_mat.shape
        or m_mat.shape != k_mat.shape
        or m_mat.shape[0] == 0
    ):
        raise ValueError("M, C, and K must be non-empty square matrices of the same shape.")
    if not (
        np.all(np.isfinite(m_mat))
        and np.all(np.isfinite(c_mat))
        and np.all(np.isfinite(k_mat))
    ):
        raise ValueError("M, C, and K must contain only finite numbers.")
    if not np.allclose(m_mat, m_mat.T, atol=1e-10, rtol=1e-10):
        raise ValueError("Mass matrix M must be symmetric.")

    n = int(m_mat.shape[0])
    if x0_arr.shape != (n,) or v0_arr.shape != (n,):
        raise ValueError(f"x0 and v0 must have shape ({n},), got {x0_arr.shape} and {v0_arr.shape}.")
    if not (np.all(np.isfinite(x0_arr)) and np.all(np.isfinite(v0_arr))):
        raise ValueError("x0 and v0 must contain only finite numbers.")

    if t_arr.ndim != 1 or t_arr.size < 2:
        raise ValueError("t_eval must be a 1D array with at least two timestamps.")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("All elements of t_eval must be finite numbers.")
    if not np.all(np.diff(t_arr) > 0.0):
        raise ValueError("t_eval must be strictly increasing.")

    m_sym = 0.5 * (m_mat + m_mat.T)
    try:
        m_factor = cho_factor(m_sym)
    except LinAlgError as exc:
        raise ValueError("Mass matrix M must be symmetric positive definite.") from exc

    zeros_n = np.zeros(n, dtype=float)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        x = y[:n]
        v = y[n:]
        if force_fn is None:
            f = zeros_n
        else:
            f = np.asarray(force_fn(t), dtype=float)
            if f.shape != (n,):
                raise ValueError(f"force_fn(t) must return shape ({n},), got {f.shape}.")
        accel = cho_solve(m_factor, f - c_mat @ v - k_mat @ x)
        return np.concatenate([v, accel])

    y0 = np.concatenate([x0_arr, v0_arr])
    sol = solve_ivp(
        rhs,
        (float(t_arr[0]), float(t_arr[-1])),
        y0,
        method=method,
        t_eval=t_arr,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    return sol.t, sol.y[:n, :], sol.y[n:, :]


def simulate_modal(
    modal_sys: ModalSystem,
    zeta: ArrayLike,
    x0: ArrayLike,
    v0: ArrayLike,
    t_eval: ArrayLike,
    force_fn: Callable[[float], ArrayLike] | None = None,
    method: str = "DOP853",
    rtol: float = 1e-9,
    atol: float = 1e-12,
    max_step: float = math.inf,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    n = modal_sys.n_dof

    zeta_raw = np.asarray(zeta, dtype=float)
    if zeta_raw.ndim == 0:
        zeta_arr = np.full(n, float(zeta_raw), dtype=float)
    elif zeta_raw.ndim == 1 and zeta_raw.shape[0] == n:
        zeta_arr = zeta_raw
    else:
        raise ValueError(
            f"zeta must be a scalar or 1D array of length {n}, got shape {zeta_raw.shape}."
        )
    if not np.all(np.isfinite(zeta_arr)) or np.any(zeta_arr < 0.0):
        raise ValueError("Modal damping ratios zeta must be finite and non-negative.")

    x0_arr = np.asarray(x0, dtype=float)
    v0_arr = np.asarray(v0, dtype=float)
    t_arr = np.asarray(t_eval, dtype=float)

    if x0_arr.shape != (n,) or v0_arr.shape != (n,):
        raise ValueError(f"x0 and v0 must have shape ({n},), got {x0_arr.shape} and {v0_arr.shape}.")
    if not (np.all(np.isfinite(x0_arr)) and np.all(np.isfinite(v0_arr))):
        raise ValueError("x0 and v0 must contain only finite numbers.")

    if t_arr.ndim != 1 or t_arr.size < 2:
        raise ValueError("t_eval must be a 1D array with at least two timestamps.")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("All elements of t_eval must be finite numbers.")
    if not np.all(np.diff(t_arr) > 0.0):
        raise ValueError("t_eval must be strictly increasing.")

    eta0 = physical_to_modal(modal_sys, x0_arr)
    eta_dot0 = physical_to_modal(modal_sys, v0_arr)
    phi_t = modal_sys.mode_shapes.T
    omega_sq = modal_sys.omega_n**2
    two_z_w = 2.0 * zeta_arr * modal_sys.omega_n
    zeros_n = np.zeros(n, dtype=float)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        eta = y[:n]
        eta_dot = y[n:]
        if force_fn is None:
            f_modal = zeros_n
        else:
            f = np.asarray(force_fn(t), dtype=float)
            if f.shape != (n,):
                raise ValueError(f"force_fn(t) must return shape ({n},), got {f.shape}.")
            f_modal = phi_t @ f
        eta_ddot = f_modal - two_z_w * eta_dot - omega_sq * eta
        return np.concatenate([eta_dot, eta_ddot])

    y0 = np.concatenate([eta0, eta_dot0])
    sol = solve_ivp(
        rhs,
        (float(t_arr[0]), float(t_arr[-1])),
        y0,
        method=method,
        t_eval=t_arr,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    eta = sol.y[:n, :]
    eta_dot = sol.y[n:, :]
    x = modal_to_physical(modal_sys, eta)
    v = modal_to_physical(modal_sys, eta_dot)

    return sol.t, x, v, eta, eta_dot

