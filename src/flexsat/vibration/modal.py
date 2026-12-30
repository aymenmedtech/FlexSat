from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import LinAlgError, eigh


@dataclass(frozen=True, slots=True)
class ModalSystem:
    mass_matrix: np.ndarray
    stiffness_matrix: np.ndarray
    omega_n: np.ndarray
    mode_shapes: np.ndarray

    @property
    def n_dof(self) -> int:
        return int(self.omega_n.shape[0])

    @property
    def frequencies_hz(self) -> np.ndarray:
        return self.omega_n / (2.0 * math.pi)


def solve_modal_analysis(
    mass_matrix: ArrayLike,
    stiffness_matrix: ArrayLike,
    sym_tol: float = 1e-10,
) -> ModalSystem:
    if not (math.isfinite(sym_tol) and sym_tol >= 0.0):
        raise ValueError("sym_tol must be finite and non-negative.")

    m_mat = np.asarray(mass_matrix, dtype=float)
    k_mat = np.asarray(stiffness_matrix, dtype=float)

    if m_mat.ndim != 2 or k_mat.ndim != 2:
        raise ValueError("M and K must be 2D arrays.")
    if m_mat.shape[0] != m_mat.shape[1] or m_mat.shape != k_mat.shape or m_mat.shape[0] == 0:
        raise ValueError("M and K must be non-empty square matrices of the same shape.")
    if not (np.all(np.isfinite(m_mat)) and np.all(np.isfinite(k_mat))):
        raise ValueError("M and K must contain only finite numbers.")
    if not np.allclose(m_mat, m_mat.T, atol=sym_tol, rtol=sym_tol):
        raise ValueError("Mass matrix M must be symmetric.")
    if not np.allclose(k_mat, k_mat.T, atol=sym_tol, rtol=sym_tol):
        raise ValueError("Stiffness matrix K must be symmetric.")

    m_mat = 0.5 * (m_mat + m_mat.T)
    k_mat = 0.5 * (k_mat + k_mat.T)

    try:
        eigenvalues, mode_shapes = eigh(k_mat, m_mat)
    except LinAlgError as exc:
        raise ValueError("Mass matrix M must be symmetric positive definite.") from exc

    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    neg_tol = 1e-10 * scale
    if np.any(eigenvalues < -neg_tol):
        raise ValueError("Stiffness matrix K must be positive semidefinite.")

    eigenvalues = np.maximum(eigenvalues, 0.0)
    omega_n = np.sqrt(eigenvalues)

    mode_shapes = np.array(mode_shapes, dtype=float, copy=True)
    for j in range(mode_shapes.shape[1]):
        col = mode_shapes[:, j]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0.0:
            mode_shapes[:, j] = -col

    return ModalSystem(
        mass_matrix=m_mat,
        stiffness_matrix=k_mat,
        omega_n=omega_n,
        mode_shapes=mode_shapes,
    )


def physical_to_modal(modal_sys: ModalSystem, x: ArrayLike) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim not in (1, 2) or x_arr.shape[0] != modal_sys.n_dof:
        raise ValueError(
            f"x must have shape ({modal_sys.n_dof},) or ({modal_sys.n_dof}, T), got {x_arr.shape}."
        )
    return modal_sys.mode_shapes.T @ (modal_sys.mass_matrix @ x_arr)


def modal_to_physical(modal_sys: ModalSystem, eta: ArrayLike) -> np.ndarray:
    eta_arr = np.asarray(eta, dtype=float)
    if eta_arr.ndim not in (1, 2) or eta_arr.shape[0] != modal_sys.n_dof:
        raise ValueError(
            f"eta must have shape ({modal_sys.n_dof},) or ({modal_sys.n_dof}, T), got {eta_arr.shape}."
        )
    return modal_sys.mode_shapes @ eta_arr


def build_modal_damping_matrix(
    modal_sys: ModalSystem,
    zeta: ArrayLike,
) -> np.ndarray:
    n = modal_sys.n_dof
    zeta_raw = np.asarray(zeta, dtype=float)
    if zeta_raw.ndim == 0:
        zeta_arr = np.full(n, float(zeta_raw), dtype=float)
    elif zeta_raw.ndim == 1 and zeta_raw.shape[0] == n:
        zeta_arr = zeta_raw
    else:
        raise ValueError(f"zeta must be a scalar or 1D array of length {n}, got shape {zeta_raw.shape}.")

    if not np.all(np.isfinite(zeta_arr)) or np.any(zeta_arr < 0.0):
        raise ValueError("Modal damping ratios zeta must be finite and non-negative.")

    modal_diag = 2.0 * zeta_arr * modal_sys.omega_n
    m_phi = modal_sys.mass_matrix @ modal_sys.mode_shapes
    c_mat = (m_phi * modal_diag) @ m_phi.T
    return 0.5 * (c_mat + c_mat.T)
