from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import expm

from flexsat.vibration.chain import build_lumped_cantilever_beam
from flexsat.vibration.modal import solve_modal_analysis


@dataclass(frozen=True, slots=True)
class FlexibleSpacecraftParams:
    inertia:  float        
    omega:    np.ndarray   
    zeta:     np.ndarray   
    delta:    np.ndarray   

    def __post_init__(self) -> None:
        if not (math.isfinite(self.inertia) and self.inertia > 0.0):
            raise ValueError("Total inertia J must be finite and strictly positive.")

        omega_arr = np.asarray(self.omega, dtype=float)
        zeta_arr = np.asarray(self.zeta, dtype=float)
        delta_arr = np.asarray(self.delta, dtype=float)

        if omega_arr.ndim != 1 or omega_arr.size == 0:
            raise ValueError("omega must be a non-empty 1D array.")
        if zeta_arr.shape != omega_arr.shape or delta_arr.shape != omega_arr.shape:
            raise ValueError("omega, zeta, and delta must be 1D arrays of the same length.")
        if not (
            np.all(np.isfinite(omega_arr))
            and np.all(np.isfinite(zeta_arr))
            and np.all(np.isfinite(delta_arr))
        ):
            raise ValueError("omega, zeta, and delta must contain only finite numbers.")
        if np.any(omega_arr <= 0.0):
            raise ValueError("Modal frequencies omega must be > 0.")
        if np.any(zeta_arr < 0.0):
            raise ValueError("Modal damping ratios zeta must be >= 0.")

        j_residual = self.inertia - float(np.dot(delta_arr, delta_arr))
        if j_residual <= 0.0:
            raise ValueError(
                "Invalid parameters: J - delta^T delta must be > 0 (mass matrix must be SPD)."
            )

        object.__setattr__(self, "inertia", float(self.inertia))
        object.__setattr__(self, "omega", omega_arr)
        object.__setattr__(self, "zeta", zeta_arr)
        object.__setattr__(self, "delta", delta_arr)

    @property 
    def n_modes(self) -> int:
        return int(self.omega.shape[0])

    @property 
    def residual_inertia(self) -> float:
        return self.inertia - float(np.dot(self.delta, self.delta))

    @property 
    def generalized_mass_matrix(self) -> np.ndarray:
        m = self.n_modes
        m_gen = np.eye(1 + m, dtype=float)
        m_gen[0, 0]  = self.inertia
        m_gen[0, 1:] = self.delta
        m_gen[1:, 0] = self.delta
        return m_gen


@dataclass(frozen=True, slots=True)
class StateSpaceModel:
    a: np.ndarray   
    b: np.ndarray   
    c: np.ndarray   
    d: np.ndarray   
    dt: float | None = None   


def build_hybrid_state_space(params: FlexibleSpacecraftParams) -> StateSpaceModel:
  m   = params.n_modes
  n_x = 2 + 2 * m
  j_r = params.residual_inertia

  d_vec    = params.delta
  omega_sq = params.omega ** 2
  two_z_w  = 2.0 * params.zeta * params.omega
  s_mat    = np.eye(m, dtype=float) + np.outer(d_vec, d_vec) / j_r

  a_mat = np.zeros((n_x, n_x), dtype=float)
  b_mat = np.zeros((n_x, 1), dtype=float)

  a_mat[0, 1] = 1.0

  a_mat[1, 2 : 2 + m]     = (d_vec * omega_sq) / j_r
  a_mat[1, 2 + m : n_x]   = (d_vec * two_z_w) / j_r
  b_mat[1, 0]             = 1.0 / j_r

  a_mat[2 : 2 + m, 2 + m : n_x] = np.eye(m, dtype=float)

  a_mat[2 + m : n_x, 2 : 2 + m]   = -(s_mat * omega_sq)   
  a_mat[2 + m : n_x, 2 + m : n_x] = -(s_mat * two_z_w)   
  b_mat[2 + m : n_x, 0]           = -d_vec / j_r


  c_mat = np.zeros((2, n_x), dtype=float)
  c_mat[0, 0] = 1.0
  c_mat[1, 1] = 1.0
  d_mat = np.zeros((2, 1), dtype=float)

  return StateSpaceModel(a=a_mat, b=b_mat, c=c_mat, d=d_mat, dt=None)


def discretize_zoh(model: StateSpaceModel, dt: float) -> StateSpaceModel:
  if model.dt is not None : raise ValueError("Model is already discrete-time.")
  if not (math.isfinite(dt) and dt > 0.0) : raise ValueError("dt must be finite and > 0.")

  n_x = model.a.shape[0]
  n_u = model.b.shape[1]

  aug = np.zeros((n_x + n_u, n_x + n_u), dtype=float)
  aug[:n_x, :n_x] = model.a * dt
  aug[:n_x, n_x:] = model.b * dt
  m_exp = expm(aug)

  a_d = m_exp[:n_x, :n_x]
  b_d = m_exp[:n_x, n_x:]
  return StateSpaceModel(a=a_d, b=b_d, c=model.c.copy(), d=model.d.copy(), dt=dt)


def simulate_discrete_zoh(
    discrete_model: StateSpaceModel,
    u_seq: ArrayLike,
    x0: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

  if discrete_model.dt is None : raise ValueError("Expected a discrete-time StateSpaceModel.")
  u_arr = np.asarray(u_seq, dtype=float)
  if u_arr.ndim != 1 or u_arr.size == 0 or not np.all(np.isfinite(u_arr)):
    raise ValueError("u_seq must be a finite non-empty 1D array.")

  n_x     = discrete_model.a.shape[0]
  n_steps = int(u_arr.size)
  x_curr  = np.zeros(n_x, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
  if x_curr.shape != (n_x,) or not np.all(np.isfinite(x_curr)) : raise ValueError

  x_traj = np.empty((n_x, n_steps + 1), dtype=float)
  x_traj[:, 0] = x_curr
  a_d = discrete_model.a
  b_col = discrete_model.b[:, 0]

  for k in range(n_steps):
    x_curr = a_d @ x_curr + b_col * float(u_arr[k])
    x_traj[:, k + 1] = x_curr

  t      = np.arange(n_steps + 1, dtype=float) * discrete_model.dt
  y_traj = discrete_model.c @ x_traj
  return t, x_traj, y_traj


def hybrid_mechanical_energy(
    params: FlexibleSpacecraftParams,
    x_state: ArrayLike,
) -> float | np.ndarray:

  m     = params.n_modes
  n_x   = 2 + 2 * m
  x_arr = np.asarray(x_state, dtype=float)
  if x_arr.ndim not in (1, 2) or x_arr.shape[0] != n_x : raise ValueError

  m_gen    = params.generalized_mass_matrix
  omega_sq = params.omega ** 2

  if x_arr.ndim == 1:
    p_dot = np.concatenate([[x_arr[1]], x_arr[2 + m : n_x]])
    eta   = x_arr[2 : 2 + m]
    return 0.5 * float(p_dot @ (m_gen @ p_dot)) + 0.5 * float(np.sum(omega_sq * eta**2))

  p_dot = np.vstack([x_arr[1:2, :], x_arr[2 + m : n_x, :]])   
  eta   = x_arr[2 : 2 + m, :]                                  
  kinetic   = 0.5 * np.sum(p_dot * (m_gen @ p_dot), axis=0)
  potential = 0.5 * np.sum(omega_sq[:, None] * (eta**2), axis=0)
  return kinetic + potential


def build_params_from_cantilever_wings(
    hub_inertia: float,
    hub_radius: float,
    wing_length: float,
    wing_mass: float,
    wing_ei: float,
    n_nodes: int = 10,
    n_modes: int = 3,
    zeta: ArrayLike = 0.005,
    n_wings: int = 2,
) -> FlexibleSpacecraftParams:
  if not (math.isfinite(hub_inertia) and hub_inertia > 0.0):
    raise ValueError("hub_inertia must be finite and strictly positive.")
  if not (math.isfinite(hub_radius) and hub_radius >= 0.0):
    raise ValueError("hub_radius must be finite and non-negative.")
  if isinstance(n_wings, bool) or not isinstance(n_wings, int) or n_wings < 1:
    raise ValueError("n_wings must be an integer >= 1.")
  if isinstance(n_nodes, bool) or not isinstance(n_nodes, int) or n_nodes < 1:
    raise ValueError("n_nodes must be an integer >= 1.")
  if isinstance(n_modes, bool) or not isinstance(n_modes, int) or not (1 <= n_modes <= n_nodes):
    raise ValueError("n_modes must be an integer in [1, n_nodes].")
  m_w, k_w, node_x = build_lumped_cantilever_beam(n_nodes, wing_length, wing_mass, wing_ei)
  modal_w          = solve_modal_analysis(m_w, k_w)

  r_vec   = hub_radius + node_x
  j_wings = n_wings * float(r_vec @ (m_w @ r_vec))
  j_total = hub_inertia + j_wings

  omega = modal_w.omega_n[:n_modes]
  phi   = modal_w.mode_shapes[:, :n_modes]
  delta = math.sqrt(n_wings) * (phi.T @ (m_w @ r_vec))

  zeta_raw = np.asarray(zeta, dtype=float)
  zeta_arr = np.full(n_modes, float(zeta_raw)) if zeta_raw.ndim == 0 else zeta_raw
  return FlexibleSpacecraftParams(inertia=j_total, omega=omega, zeta=zeta_arr, delta=delta)