import math
import control as ct
import matplotlib.pyplot as plt
import numpy as np

from flexsat.control.active_damping import (
    ActiveDampingController,
    BandpassDamperSpec,
    PPFSpec,
)
from flexsat.control.evaluation import (
    compute_slew_metrics,
    run_monte_carlo,
)
from flexsat.control.input_shaping import (
    ShapedReferenceController,
    design_ei_shaper,
)
from flexsat.control.lqg import LQGController, design_lqg
from flexsat.control.pd_notch import NotchSpec, PDNotchController
from flexsat.flexible.components import (
    GyroParams,
    WheelActuatorParams,
    simulate_single_axis_closed_loop,
)
from flexsat.flexible.frequency import (
    analyze_poles_and_zeros,
    compute_loop_margins,
    to_control_ss,
)
from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    build_hybrid_state_space,
    build_params_from_cantilever_wings,
    discretize_zoh,
)


def main() -> None:
  truth_params = build_params_from_cantilever_wings(
    hub_inertia=15.0, hub_radius=0.5, wing_length=4.0, wing_mass=6.0,
    wing_ei=250.0, n_nodes=12, n_modes=3, zeta=0.005, n_wings=2,
  )
  design_params = FlexibleSpacecraftParams(
    inertia=truth_params.inertia,
    omega=truth_params.omega[:2].copy(),
    zeta=truth_params.zeta[:2].copy(),
    delta=truth_params.delta[:2].copy(),
  )
  pz_design = analyze_poles_and_zeros(design_params)
  w_p1 = float(pz_design.flexible_pole_freqs[0])
  w_p2 = float(pz_design.flexible_pole_freqs[1])
  dt            = 0.005
  n_steps       = 6000
  tail_start_s  = 18.0
  theta_ref     = math.radians(10.0)
  settle_tol    = math.radians(0.1)
  loop_delay_s  = 0.02

  wheel = WheelActuatorParams(max_torque=2.0, max_momentum=20.0, time_constant=0.03)
  gyro  = GyroParams(noise_std=1e-4, bias=0.0, quantization_step=1e-5, delay_s=loop_delay_s)
  wc, zc = 0.45, 0.85
  kp = design_params.inertia * (wc ** 2)
  kd = design_params.inertia * (2.0 * zc * wc)
  # Slightly lower center + wider stopband protects Mode 2 across +/-20% shifts
  notch_m2 = NotchSpec(omega_0=0.92 * w_p2, zeta_num=0.02, zeta_den=0.45)

  def make_pd_notch():
    return PDNotchController(kp, kd, theta_ref, dt, notches=(notch_m2,), lowpass_omega=32.0)

  ei_shaper = design_ei_shaper(w_p1, zeta=0.005, v_tol=0.05)

  def make_ei_shaped():
    inner = PDNotchController(kp, kd, theta_ref, dt, notches=(notch_m2,), lowpass_omega=32.0)
    def base_fn(t: float, ref_t: float, th_m: float, rt_m: float) -> float:
      inner.theta_ref = ref_t
      return inner(t, th_m, rt_m)
    return ShapedReferenceController(ei_shaper, theta_ref, base_fn)

  # Compensate PPF DC stiffness reduction (kp_eff = kp_ad - g_ppf = kp)
  kp_ad = kp / 0.75
  ppf_m1 = PPFSpec(gain=0.25 * kp_ad, omega_f=w_p1, zeta_f=0.45)
  bp_m1  = BandpassDamperSpec(gain=12.0, omega_f=w_p1, zeta_f=0.45)

  def make_active_damping():
    return ActiveDampingController(
      kp_ad, 0.70 * kd, theta_ref, dt,
      ppf_modes=(ppf_m1,), rate_dampers=(bp_m1,),
      notches=(notch_m2,), lowpass_omega=32.0,
    )

  # Detuned LQG/Kalman for robustness against 50 ms lag+delay, unmodeled Mode 3, and +/-20% shifts
  q_cost = np.diag([350.0, 100.0, 150.0, 40.0, 20.0, 5.0])
  r_cost = 1.0
  q_proc = np.diag([1e-7, 1e-5, 2e-6, 5e-6, 1e-7, 1e-7])
  r_meas = np.diag([1e-5, 1e-4])
  lqg_design = design_lqg(design_params, dt, q_cost, r_cost, q_proc, r_meas)

  def make_lqg():
    return LQGController(
      lqg_design, theta_ref=theta_ref, torque_limit=wheel.max_torque, lowpass_omega=35.0
    )

  controllers = [
    ("PD + Notch",     make_pd_notch),
    ("EI + PD+Notch",  make_ei_shaped),
    ("Active Damping", make_active_damping),
    ("LQG + Kalman",   make_lqg),
  ]
  g_truth_c   = to_control_ss(build_hybrid_state_space(truth_params), output="angle")
  g_wheel_c   = ct.TransferFunction([1.0], [wheel.time_constant, 1.0])
  plant_lag_c = g_wheel_c * g_truth_c
  ss_truth_d  = discretize_zoh(build_hybrid_state_space(truth_params), dt)
  g_truth_d   = ct.StateSpace(ss_truth_d.a, ss_truth_d.b, ss_truth_d.c, ss_truth_d.d, dt)
  alpha_w     = math.exp(-dt / wheel.time_constant)
  g_wheel_d   = ct.StateSpace([[alpha_w]], [[1.0 - alpha_w]], [[1.0]], [[0.0]], dt)

  margins_map = {}
  c_pd_tf = make_pd_notch().to_continuous_tf()
  m_pd    = compute_loop_margins(c_pd_tf * plant_lag_c, delay_s=loop_delay_s)
  margins_map["PD + Notch"]    = m_pd
  margins_map["EI + PD+Notch"] = m_pd

  c_ad_tf = make_active_damping().to_continuous_loop_tf()
  margins_map["Active Damping"] = compute_loop_margins(c_ad_tf * plant_lag_c, delay_s=loop_delay_s)

  c_lqg_d = make_lqg().to_discrete_compensator_ss()
  margins_map["LQG + Kalman"] = compute_loop_margins(c_lqg_d * g_truth_d * g_wheel_d, delay_s=loop_delay_s)
  nom_results = {}
  nom_metrics = {}
  mc_results  = {}
  n_mc_trials = 30

  print("Running nominal slews & 30-trial Monte Carlo (omega +/-20%, varied zeta, unmodeled Mode 3)...")
  for name, factory in controllers:
    res = simulate_single_axis_closed_loop(
      truth_params, dt, n_steps, factory(),
      wheel_params=wheel, gyro_params=gyro, angle_delay_s=loop_delay_s,
      rng=np.random.default_rng(100),
    )
    nom_results[name] = res
    nom_metrics[name] = compute_slew_metrics(res, theta_ref, tail_start_s, settle_tol, max_torque=wheel.max_torque)
    mc_results[name]  = run_monte_carlo(
      truth_params, factory, n_trials=n_mc_trials, dt=dt, n_steps=n_steps,
      theta_ref=theta_ref, tail_start_s=tail_start_s, settle_tol_rad=settle_tol,
      wheel_params=wheel, gyro_params=gyro, angle_delay_s=loop_delay_s, seed=2026,
    )
  header = (
    f"{'Controller':<16} | {'Ts(s)':>6} | {'ResEta':>8} | {'RMS(\")':>7} | "
    f"{'Jit(\")':>7} | {'GM(dB)':>6} | {'PM(deg)':>7} | {'DM(ms)':>7} | "
    f"{'Sat(%)':>6} | {'MaxH':>6} | {'MC%':>5} | {'MC p95(\")':>9}"
  )
  print("\n" + header)
  print("-" * len(header))
  for name, _ in controllers:
    m  = nom_metrics[name]
    mg = margins_map[name]
    mc = mc_results[name]
    print(
      f"{name:<16} | {m.settling_time_s:6.2f} | {m.residual_modal_amp:8.2e} | "
      f"{m.pointing_rms_arcsec:7.2f} | {m.jitter_arcsec:7.2f} | {mg.gm_db:6.1f} | "
      f"{mg.pm_deg:7.1f} | {mg.delay_margin_s * 1000.0:7.1f} | "
      f"{m.saturation_fraction * 100.0:6.1f} | {m.peak_momentum_nms:6.2f} | "
      f"{mc.stability_rate * 100.0:5.1f} | {mc.pointing_rms_p95_asec:9.2f}"
    )
  fig, axes = plt.subplots(2, 2, figsize=(12, 8))
  for name, res in nom_results.items():
    axes[0, 0].plot(res.t, np.degrees(res.theta), label=name)
  axes[0, 0].axhline(10.0, color="black", linestyle=":", linewidth=0.9)
  axes[0, 0].set_title("Nominal 10° Slew Response (3-Mode Truth Plant)")
  axes[0, 0].set_xlabel("Time (s)"); axes[0, 0].set_ylabel("Hub Angle (deg)")
  axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)
  for name, res in nom_results.items():
    axes[0, 1].plot(res.t, res.eta[0], label=name)
  axes[0, 1].set_title("Mode 1 Elastic Deflection eta_1(t)")
  axes[0, 1].set_xlabel("Time (s)"); axes[0, 1].set_ylabel("Modal Amplitude")
  axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)
  for name, res in nom_results.items():
    axes[1, 0].plot(res.t[:-1], res.u_act, label=name)
  axes[1, 0].axhline( wheel.max_torque, color="black", linestyle="--", linewidth=0.8)
  axes[1, 0].axhline(-wheel.max_torque, color="black", linestyle="--", linewidth=0.8)
  axes[1, 0].set_title("Reaction-Wheel Applied Torque")
  axes[1, 0].set_xlabel("Time (s)"); axes[1, 0].set_ylabel("Torque (N·m)")
  axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)
  names   = [name for name, _ in controllers]
  p95_rms = [mc_results[n].pointing_rms_p95_asec for n in names]
  med_rms = [mc_results[n].pointing_rms_median_asec for n in names]
  x_pos   = np.arange(len(names))
  axes[1, 1].bar(x_pos - 0.18, med_rms, width=0.35, label="MC Median RMS")
  axes[1, 1].bar(x_pos + 0.18, p95_rms, width=0.35, label="MC 95th-Pct RMS")
  axes[1, 1].set_xticks(x_pos)
  axes[1, 1].set_xticklabels(names, rotation=12)
  axes[1, 1].set_title(f"Monte Carlo Robustness ({n_mc_trials} trials, ω ±20%, varied ζ)")
  axes[1, 1].set_ylabel("Tail Pointing Error RMS (arcsec)")
  axes[1, 1].legend(); axes[1, 1].grid(True, axis="y", alpha=0.3)

  fig.suptitle("FlexSat: Comparison of 4 Flexible-Spacecraft Attitude Controllers")
  fig.tight_layout()
  plt.show()


if __name__ == "__main__":
  main()