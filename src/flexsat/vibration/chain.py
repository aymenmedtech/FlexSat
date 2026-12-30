import math
import numpy as np
from numpy.typing import ArrayLike


def _expected_spring_count(n_masses: int, boundary: str) -> int:
    if boundary == "fixed-free":
        return n_masses
    if boundary == "fixed-fixed":
        return n_masses + 1
    if boundary == "free-free":
        return n_masses - 1
    raise ValueError("boundary must be 'fixed-free', 'fixed-fixed', or 'free-free'.")


def build_mass_spring_chain(
    masses: ArrayLike,
    stiffnesses: ArrayLike,
    boundary: str = "fixed-free",
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble (M, K) matrices for a 1D N-mass spring chain."""
    m_arr = np.asarray(masses, dtype=float)
    k_arr = np.asarray(stiffnesses, dtype=float)

    if m_arr.ndim != 1 or m_arr.size == 0:
        raise ValueError("masses must be a non-empty 1D sequence.")
    if k_arr.ndim != 1:
        raise ValueError("stiffnesses must be a 1D sequence.")
    if not np.all(np.isfinite(m_arr)) or np.any(m_arr <= 0.0):
        raise ValueError("All masses must be finite and strictly positive.")
    if not np.all(np.isfinite(k_arr)) or np.any(k_arr <= 0.0):
        raise ValueError("All stiffnesses must be finite and strictly positive.")

    n = int(m_arr.size)
    expected_k = _expected_spring_count(n, boundary)
    if k_arr.size != expected_k:
        raise ValueError(
            f"Expected {expected_k} stiffness values for boundary={boundary!r} with {n} masses, got {k_arr.size}."
        )

    m_mat = np.diag(m_arr)
    k_mat = np.zeros((n, n), dtype=float)

    if boundary == "fixed-free":
        k_mat[0, 0] += k_arr[0]
        for i in range(n - 1):
            k_val = k_arr[i + 1]
            k_mat[i, i] += k_val
            k_mat[i + 1, i + 1] += k_val
            k_mat[i, i + 1] -= k_val
            k_mat[i + 1, i] -= k_val
    elif boundary == "fixed-fixed":
        k_mat[0, 0] += k_arr[0]
        k_mat[n - 1, n - 1] += k_arr[n]
        for i in range(n - 1):
            k_val = k_arr[i + 1]
            k_mat[i, i] += k_val
            k_mat[i + 1, i + 1] += k_val
            k_mat[i, i + 1] -= k_val
            k_mat[i + 1, i] -= k_val
    else:
        for i in range(n - 1):
            k_val = k_arr[i]
            k_mat[i, i] += k_val
            k_mat[i + 1, i + 1] += k_val
            k_mat[i, i + 1] -= k_val
            k_mat[i + 1, i] -= k_val

    return m_mat, k_mat


def build_uniform_chain(
    n_masses: int,
    mass: float,
    stiffness: float,
    boundary: str = "fixed-free",
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble (M, K) for a uniform N-mass spring chain."""
    if isinstance(n_masses, bool) or not isinstance(n_masses, int) or n_masses < 1:
        raise ValueError("n_masses must be an integer >= 1.")

    expected_k = _expected_spring_count(n_masses, boundary)
    masses = np.full(n_masses, float(mass), dtype=float)
    stiffnesses = np.full(expected_k, float(stiffness), dtype=float)
    return build_mass_spring_chain(masses, stiffnesses, boundary=boundary)


def build_lumped_cantilever_beam(
    n_nodes: int,
    length: float,
    total_mass: float,
    flexural_rigidity: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble (M, K, node_positions) for a lumped-mass Euler-Bernoulli cantilever beam."""
    if isinstance(n_nodes, bool) or not isinstance(n_nodes, int) or n_nodes < 1:
        raise ValueError("n_nodes must be an integer >= 1.")
    if not all(
        math.isfinite(val) and val > 0.0
        for val in (length, total_mass, flexural_rigidity)
    ):
        raise ValueError("length, total_mass, and flexural_rigidity must be finite and strictly positive.")

    dl = length / n_nodes
    node_positions = (np.arange(n_nodes, dtype=float) + 0.5) * dl
    m_mat = np.diag(np.full(n_nodes, total_mass / n_nodes, dtype=float))

    xi = node_positions[:, None]
    xj = node_positions[None, :]
    a = np.minimum(xi, xj)
    b = np.maximum(xi, xj)
    f_mat = (a**2 * (3.0 * b - a)) / (6.0 * flexural_rigidity)

    k_mat = np.linalg.inv(f_mat)
    k_mat = 0.5 * (k_mat + k_mat.T)

    return m_mat, k_mat, node_positions
