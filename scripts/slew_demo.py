import math
import matplotlib.pyplot as plt
import numpy as np

from flexsat.attitude.quaternion_pd import (
    QuaternionPDGains,
    pointing_error_angle,
    quaternion_pd_torque,
)
from flexsat.attitude.quaternions import axis_angle_to_quat, quat_identity
from flexsat.attitude.reaction_wheels import (
    ReactionWheelParams,
    simulate_spacecraft_with_wheels,
    total_angular_momentum_inertial,
)
from flexsat.attitude.rigid_body import RigidBodyParams


def settling_time(t: np.ndarray, err_rad: np.ndarray, threshold_rad: float) -> float | None:
  above = np.where(err_rad > threshold_rad)[0]
  if above.size == 0:
    return float(t[0])
  last_idx = int(above[-1])
  if last_idx + 1 >= t.size:
    return None
  return float(t[last_idx + 1])


def main() -> None:
  body  = RigidBodyParams(np.diag([12.0, 18.0, 24.0]))             
  rw    = ReactionWheelParams(max_torque=0.2, max_momentum=2.0, time_constant=0.05)
  gains = QuaternionPDGains.from_bandwidth(body.inertia, omega_c=0.25, zeta_c=0.9)

  q0     = quat_identity()
  q_tgt  = axis_angle_to_quat([1.0, -2.0, 1.5], math.pi / 2.0)
  w0     = np.zeros(3)
  t_eval = np.linspace(0.0, 60.0, 1201)

  def ctrl(_t: float, q: np.ndarray, w: np.ndarray) -> np.ndarray:
    return quaternion_pd_torque(q, w, q_tgt, gains)

  res = simulate_spacecraft_with_wheels(body, rw, q0, w0, t_eval, control_fn=ctrl)

  err_rad = pointing_error_angle(q_tgt, res.q)
  assert isinstance(err_rad, np.ndarray)
  err_deg = np.degrees(err_rad)
  final_arcsec = float(err_deg[-1] * 3600.0)

  ts_01deg  = settling_time(res.t, err_rad, math.radians(0.1))
  ts_10asec = settling_time(res.t, err_rad, math.radians(10.0 / 3600.0))

  h_inert   = total_angular_momentum_inertial(body, res.q, res.omega, res.h_w)
  max_h_err = float(np.max(np.linalg.norm(h_inert, axis=0)))
  max_q_err = float(np.max(np.abs(np.linalg.norm(res.q, axis=0) - 1.0)))

  print("3-Axis Rigid-Body 90-deg Slew (Quaternion PD + Reaction Wheels)")
  print(f"  Initial error       = {err_deg[0]:.2f} deg")
  print(f"  Final error (60 s)  = {final_arcsec:.3f} arcsec")
  ts_01_str = f"{ts_01deg:.2f} s" if ts_01deg is not None else "not settled"
  ts_10_str = f"{ts_10asec:.2f} s" if ts_10asec is not None else "not settled"
  print(f"  Settling (<0.1 deg) = {ts_01_str}")
  print(f"  Settling (<10 asec) = {ts_10_str}")
  print(f"  Peak |u_act|        = {float(np.max(np.abs(res.u_act))):.4f} N*m (limit = {rw.max_torque:.2f})")
  print(f"  Peak |h_w|          = {float(np.max(np.abs(res.h_w))):.4f} N*m*s (limit = {rw.max_momentum:.2f})")
  print(f"  Max ||q|| - 1       = {max_q_err:.2e}")
  print(f"  Max ||H_I|| drift   = {max_h_err:.2e} N*m*s")

  fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
  axis_labels = ("x", "y", "z")

  ax = axes[0, 0]
  ax.semilogy(res.t, np.maximum(err_deg, 1e-6), linewidth=1.8, label="Pointing error")
  ax.axhline(0.1, color="tab:orange", linestyle="--", linewidth=1.0, label="0.1 deg")
  ax.axhline(10.0 / 3600.0, color="tab:green", linestyle=":", linewidth=1.0, label="10 arcsec")
  ax.set_title("Attitude Pointing Error")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Error Angle (deg)")
  ax.legend()
  ax.grid(True, which="both", alpha=0.3)

  ax = axes[0, 1]
  w_deg = np.degrees(res.omega)
  for i, lbl in enumerate(axis_labels):
    ax.plot(res.t, w_deg[i], label=f"omega_{lbl}")
  ax.set_title("Body Angular Rates")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Angular Rate (deg/s)")
  ax.legend()
  ax.grid(True, alpha=0.3)

  ax = axes[1, 0]
  for i, lbl in enumerate(axis_labels):
    ax.plot(res.t, res.u_act[i], label=f"u_{lbl}")
  ax.axhline( rw.max_torque, color="black", linestyle="--", linewidth=0.9, label="±u_max")
  ax.axhline(-rw.max_torque, color="black", linestyle="--", linewidth=0.9)
  ax.set_title("Reaction-Wheel Applied Torque")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Torque (N·m)")
  ax.legend()
  ax.grid(True, alpha=0.3)

  ax = axes[1, 1]
  for i, lbl in enumerate(axis_labels):
    ax.plot(res.t, res.h_w[i], label=f"h_w,{lbl}")
  ax.axhline( rw.max_momentum, color="black", linestyle="--", linewidth=0.9, label="±h_max")
  ax.axhline(-rw.max_momentum, color="black", linestyle="--", linewidth=0.9)
  ax.set_title("Reaction-Wheel Angular Momentum")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Momentum (N·m·s)")
  ax.legend()
  ax.grid(True, alpha=0.3)

  fig.suptitle("FlexSat: 3-Axis Rigid-Body 90° Slew (Quaternion PD + Reaction Wheels)")
  fig.tight_layout()
  plt.show()


if __name__ == "__main__":
  main()