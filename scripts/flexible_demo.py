import math
import matplotlib.pyplot as plt
import numpy as np

from flexsat.flexible.components import (
    GyroParams,
    WheelActuatorParams,
    simulate_single_axis_closed_loop,
)
from flexsat.flexible.frequency import (
    analyze_poles_and_zeros,
    bode_mag_db_phase_deg,
    eval_flexible_frf,
    eval_rigid_frf,
)
from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    build_params_from_cantilever_wings,
)


def make_pd_controller(kp: float, kd: float, theta_ref: float):
  def ctrl(_t: float, theta_meas: float, rate_meas: float) -> float:
    return kp * (theta_ref - theta_meas) - kd * rate_meas
  return ctrl


def main() -> None:
  flex_params = build_params_from_cantilever_wings(
    hub_inertia=15.0,
    hub_radius=0.5,
    wing_length=4.0,
    wing_mass=6.0,
    wing_ei=250.0,
    n_nodes=12,
    n_modes=3,
    zeta=0.005,
    n_wings=2,
  )
  rigid_params = FlexibleSpacecraftParams(
    inertia=flex_params.inertia,
    omega=flex_params.omega.copy(),
    zeta=flex_params.zeta.copy(),
    delta=np.zeros_like(flex_params.delta),
  )
  pz = analyze_poles_and_zeros(flex_params)
  print("Single-Axis Flexible Spacecraft Demo")
  print( f"  Total inertia J       = {flex_params.inertia:.2f} kg*m^2")
  print( f"  Residual hub inertia  = {flex_params.residual_inertia:.2f} kg*m^2")
  print( f"  Pole-zero interlacing = {pz.interlacing_ok}")
  for i in range(flex_params.n_modes):
    print( f"  Mode {i + 1}: zero = {pz.flexible_zero_freqs[i]:.3f} rad/s ({pz.flexible_zero_freqs[i] / (2*math.pi):.3f} Hz), "
          f"pole = {pz.flexible_pole_freqs[i]:.3f} rad/s ({pz.flexible_pole_freqs[i] / (2*math.pi):.3f} Hz)")
  w_grid = np.logspace(-1, 2, 3000)
  mag_rigid, phase_rigid = bode_mag_db_phase_deg(eval_rigid_frf(flex_params.inertia, w_grid))
  mag_flex,  phase_flex  = bode_mag_db_phase_deg(eval_flexible_frf(flex_params, w_grid))
  dt        = 0.005
  n_steps_a = 8000
  theta_ref = math.radians(10.0)

  wc_a, zc_a = 0.35, 0.8
  kp_a = flex_params.inertia * (wc_a ** 2)
  kd_a = flex_params.inertia * (2.0 * zc_a * wc_a)
  ctrl_a = make_pd_controller(kp_a, kd_a, theta_ref)
  wheel_a = WheelActuatorParams(max_torque=2.0, max_momentum=20.0, time_constant=0.02)

  res_rigid_a = simulate_single_axis_closed_loop(rigid_params, dt, n_steps_a, ctrl_a, wheel_params=wheel_a)
  res_flex_a  = simulate_single_axis_closed_loop(flex_params,  dt, n_steps_a, ctrl_a, wheel_params=wheel_a)
  tail_mask = res_flex_a.t >= 25.0
  rms_rigid_asec = float(np.sqrt(np.mean((res_rigid_a.theta[tail_mask] - theta_ref)**2)) * (180.0 / math.pi) * 3600.0)
  rms_flex_asec  = float(np.sqrt(np.mean((res_flex_a.theta[tail_mask]  - theta_ref)**2)) * (180.0 / math.pi) * 3600.0)
  print( f"  Scenario A (25-40 s rms pointing error): rigid = {rms_rigid_asec:.2f} arcsec, flex = {rms_flex_asec:.2f} arcsec")
  n_steps_b = 4000
  wc_b, zc_b = 1.0, 0.7
  kp_b = flex_params.inertia * (wc_b ** 2)
  kd_b = flex_params.inertia * (2.0 * zc_b * wc_b)
  ctrl_b = make_pd_controller(kp_b, kd_b, theta_ref)

  wheel_b = WheelActuatorParams(max_torque=2.0, max_momentum=20.0, time_constant=0.05)
  gyro_b  = GyroParams(delay_s=0.06)

  res_rigid_b = simulate_single_axis_closed_loop(
    rigid_params, dt, n_steps_b, ctrl_b, wheel_params=wheel_b, gyro_params=gyro_b, angle_delay_s=0.06
  )
  res_flex_b = simulate_single_axis_closed_loop(
    flex_params,  dt, n_steps_b, ctrl_b, wheel_params=wheel_b, gyro_params=gyro_b, angle_delay_s=0.06
  )
  print( f"  Scenario B (final 5 s peak |theta - ref|): "
        f"rigid = {math.degrees(float(np.max(np.abs(res_rigid_b.theta[-1000:] - theta_ref)))):.3f} deg, "
        f"flex = {math.degrees(float(np.max(np.abs(res_flex_b.theta[-1000:] - theta_ref)))):.3f} deg")
  fig1, (ax_mag, ax_ph) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
  ax_mag.semilogx(w_grid, mag_rigid, "--", label="Rigid plant 1/(J s^2)", linewidth=1.6)
  ax_mag.semilogx(w_grid, mag_flex,  "-",  label="Flexible plant (3 modes)", linewidth=1.6)
  for i in range(flex_params.n_modes):
    ax_mag.axvline(pz.flexible_zero_freqs[i], color="tab:green", linestyle=":", alpha=0.6)
    ax_mag.axvline(pz.flexible_pole_freqs[i], color="tab:red",   linestyle=":", alpha=0.6)
  ax_mag.set_ylabel("Magnitude (dB)")
  ax_mag.set_title("FlexSat: Rigid vs. Flexible Spacecraft Plant Bode Plot")
  ax_mag.legend()
  ax_mag.grid(True, which="both", alpha=0.3)

  ax_ph.semilogx(w_grid, phase_rigid, "--", label="Rigid (-180 deg)", linewidth=1.6)
  ax_ph.semilogx(w_grid, phase_flex,  "-",  label="Flexible (collocated: [-180, 0] deg)", linewidth=1.6)
  ax_ph.set_xlabel("Frequency (rad/s)")
  ax_ph.set_ylabel("Phase (deg)")
  ax_ph.legend()
  ax_ph.grid(True, which="both", alpha=0.3)
  fig1.tight_layout()
  fig2, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
  ax = axes[0, 0]
  ax.plot(res_rigid_a.t, np.degrees(res_rigid_a.theta), "--", label="Rigid plant")
  ax.plot(res_flex_a.t,  np.degrees(res_flex_a.theta),  "-",  label="Flexible plant")
  ax.axhline(10.0, color="black", linestyle=":", linewidth=0.9)
  ax.set_title("Scenario A: 10° Slew (Moderate Rigid PD)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Hub Angle (deg)")
  ax.legend()
  ax.grid(True, alpha=0.3)
  ax = axes[0, 1]
  ax.plot(res_flex_a.t, res_flex_a.eta[0], label="Mode 1 modal coord eta_1")
  ax.plot(res_flex_a.t, res_flex_a.eta[1], label="Mode 2 modal coord eta_2")
  ax.set_title(f"Scenario A: Residual Vibration (Flex RMS = {rms_flex_asec:.1f} arcsec)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Modal Amplitude")
  ax.legend()
  ax.grid(True, alpha=0.3)
  ax = axes[1, 0]
  ax.plot(res_rigid_b.t, np.degrees(res_rigid_b.theta), "--", label="Rigid plant (stable)")
  ax.plot(res_flex_b.t,  np.degrees(res_flex_b.theta),  "-",  label="Flexible plant (spillover!)")
  ax.set_title("Scenario B: Aggressive PD + Lag & 60 ms Delay (Spillover)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Hub Angle (deg)")
  ax.legend()
  ax.grid(True, alpha=0.3)
  ax = axes[1, 1]
  ax.plot(res_rigid_b.t[:-1], res_rigid_b.u_act, "--", label="Rigid u_act")
  ax.plot(res_flex_b.t[:-1],  res_flex_b.u_act,  "-",  label="Flexible u_act (spillover)")
  ax.set_title("Scenario B: Wheel Control Torque")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Torque (N·m)")
  ax.legend()
  ax.grid(True, alpha=0.3)

  fig2.suptitle("FlexSat: Rigid PD on Flexible Plant — Residual Vibration & Spillover")
  fig2.tight_layout()
  plt.show()


if __name__ == "__main__":
  main()