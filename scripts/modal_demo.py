import math
import matplotlib.pyplot as plt
import numpy as np

from flexsat.vibration.chain import build_uniform_chain
from flexsat.vibration.modal import build_modal_damping_matrix, solve_modal_analysis
from flexsat.vibration.simulate import simulate_direct, simulate_modal


def main() -> None:

  n_masses  = 5
  mass      = 1.0    
  stiffness = 20.0    
  zeta      = 0.01   

  m_mat, k_mat = build_uniform_chain(n_masses, mass, stiffness, boundary="fixed-free")
  modal_sys    = solve_modal_analysis(m_mat, k_mat)
  c_mat        = build_modal_damping_matrix(modal_sys, zeta)

  phi = modal_sys.mode_shapes
  orth_err  = float(np.max(np.abs(phi.T @ m_mat @ phi - np.eye(n_masses))))
  stiff_err = float(np.max(np.abs(phi.T @ k_mat @ phi - np.diag(modal_sys.omega_n**2))))

  print("Modal Analysis Demo: 5-Mass Fixed-Free Chain")
  for idx in range(n_masses):
    print(f"  Mode {idx + 1}: omega = {modal_sys.omega_n[idx]:.4f} rad/s ({modal_sys.frequencies_hz[idx]:.4f} Hz)")
  print(f"  ||Phi^T M Phi - I||_inf       = {orth_err:.2e}")
  print(f"  ||Phi^T K Phi - Omega^2||_inf = {stiff_err:.2e}")

  t_pulse = 0.5    
  f_peak  = 2.0    

  def tip_pulse(t: float) -> np.ndarray:
    f = np.zeros(n_masses, dtype=float)
    if 0.0 <= t <= t_pulse:
      f[-1] = 0.5 * f_peak * (1.0 - math.cos(2.0 * math.pi * t / t_pulse))
    return f

  x0     = np.zeros(n_masses)
  v0     = np.zeros(n_masses)
  t_eval = np.linspace(0.0, 20.0, 2001)

  t_dir, x_dir, v_dir         = simulate_direct(m_mat, c_mat, k_mat, x0, v0, t_eval, force_fn=tip_pulse, max_step=0.05)
  t_mod, x_mod, v_mod, eta, _ = simulate_modal(modal_sys, zeta, x0, v0, t_eval, force_fn=tip_pulse, max_step=0.05)

  err_t     = np.max(np.abs(x_mod - x_dir), axis=0)  
  max_x_err = float(np.max(err_t))
  max_v_err = float(np.max(np.abs(v_mod - v_dir)))
  print(f"  Max |x_modal - x_direct| = {max_x_err:.3e} m")
  print(f"  Max |v_modal - v_direct| = {max_v_err:.3e} m/s")

  fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

  ax = axes[0, 0]
  nodes = np.arange(0, n_masses + 1)
  for mode_idx in range(3):
    shape = np.concatenate([[0.0], phi[:, mode_idx]])
    ax.plot(nodes, shape, marker="o", label=f"Mode {mode_idx + 1} ({modal_sys.frequencies_hz[mode_idx]:.2f} Hz)")
  ax.axhline(0.0, color="black", linewidth=0.7, linestyle=":")
  ax.set_title("First 3 Mass-Normalized Mode Shapes")
  ax.set_xlabel("Node Index (0 = Fixed Wall)")
  ax.set_ylabel("Mode Amplitude")
  ax.legend()
  ax.grid(True, alpha=0.3)

  ax = axes[0, 1]
  ax.plot(t_dir, x_dir[-1], label="Direct (M x'' + C x' + K x = f)", linewidth=2.0)
  ax.plot(t_mod, x_mod[-1], "--", label="Modal (decoupled eta)", linewidth=1.5)
  ax.set_title("Tip Mass Displacement: Direct vs. Modal")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Tip Displacement (m)")
  ax.legend()
  ax.grid(True, alpha=0.3)

  ax = axes[1, 0]
  for mode_idx in range(3):
    ax.plot(t_mod, eta[mode_idx], label=f"eta_{mode_idx + 1}")
  ax.set_title("Modal Coordinates Response")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Modal Amplitude")
  ax.legend()
  ax.grid(True, alpha=0.3)

  ax = axes[1, 1]
  ax.semilogy(t_dir, np.maximum(err_t, 1e-16))
  ax.set_title(f"Direct vs. Modal Error (max = {max_x_err:.2e} m)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Max |x_modal - x_direct| (m)")
  ax.grid(True, which="both", alpha=0.3)

  fig.suptitle("FlexSat: N-Mass Chain Modal Analysis & Simulation Verification")
  fig.tight_layout()
  plt.show()


if __name__ == "__main__":
  main()