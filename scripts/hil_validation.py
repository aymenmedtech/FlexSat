import argparse
import math
import control as ct
import matplotlib.pyplot as plt
import numpy as np

from flexsat.control.evaluation import compute_slew_metrics
from flexsat.control.pd_notch import NotchSpec, PDNotchController
from flexsat.flexible.components import GyroParams, WheelActuatorParams
from flexsat.flexible.frequency import (
    analyze_poles_and_zeros,
    compute_loop_margins,
    to_control_ss,
)
from flexsat.flexible.hybrid_model import (
    build_hybrid_state_space,
    build_params_from_cantilever_wings,
)
from flexsat.hil.protocol import (
    HILTransport,
    LoopbackTransport,
    SerialTransport,
    WireFormat,
)
from flexsat.hil.runner import (
    FaultSchedule,
    run_hil_loop,
    sweep_hil_delay,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FlexSat Multi-Rate SIL/HIL Validation")
    parser.add_argument("--mode", choices=("loopback", "serial"), default="loopback")
    parser.add_argument(
        "--port", type=str, default=None, help="Serial port (e.g. COM5) for --mode serial"
    )
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--fmt", choices=("float64", "q8_24"), default="float64")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wire_fmt: WireFormat = "q8_24" if args.fmt == "q8_24" else "float64"

    truth = build_params_from_cantilever_wings(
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
    pz = analyze_poles_and_zeros(truth)
    w_p2 = float(pz.flexible_pole_freqs[1])

    dt_plant = 0.001
    dt_ctrl = 0.005
    duration_s = 25.0
    tail_start_s = 18.0
    theta_ref = math.radians(10.0)
    loop_delay_s = 0.02

    wc, zc = 0.45, 0.85
    kp = truth.inertia * (wc ** 2)
    kd = truth.inertia * (2.0 * zc * wc)
    notch_m2 = NotchSpec(omega_0=0.92 * w_p2, zeta_num=0.02, zeta_den=0.45)

    wheel = WheelActuatorParams(max_torque=2.0, max_momentum=20.0, time_constant=0.03)
    gyro = GyroParams(noise_std=1e-4, quantization_step=1e-5, delay_s=loop_delay_s)

    def make_ctrl() -> PDNotchController:
        return PDNotchController(kp, kd, theta_ref, dt_ctrl, notches=(notch_m2,), lowpass_omega=32.0)

    serial_link: SerialTransport | None = None
    if args.mode == "serial":
        if not args.port:
            raise SystemExit("--port is required when --mode serial")
        serial_link = SerialTransport(args.port, baudrate=args.baud, fmt=wire_fmt)

        def get_transport() -> HILTransport:
            assert serial_link is not None
            return serial_link
    else:
        def get_transport() -> HILTransport:
            return LoopbackTransport(make_ctrl(), fmt=wire_fmt)

    scenarios = [
        ("Nominal", FaultSchedule()),
        ("Gyro Dropout", FaultSchedule(gyro_dropout_window=(3.0, 3.3), gyro_dropout_mode="freeze")),
        ("Wheel 50% Torque", FaultSchedule(wheel_degrade_window=(0.0, 4.0), wheel_torque_scale=0.5)),
        ("Freq Shift -15%", FaultSchedule(freq_shift_time_s=4.0, freq_shift_scale=0.85)),
    ]

    results = {}
    metrics = {}
    try:
        for name, flt in scenarios:
            res = run_hil_loop(
                truth,
                get_transport(),
                dt_plant,
                dt_ctrl,
                duration_s,
                theta_ref,
                wheel_params=wheel,
                gyro_params=gyro,
                angle_delay_s=loop_delay_s,
                faults=flt,
                rng=np.random.default_rng(100),
            )
            results[name] = res
            metrics[name] = compute_slew_metrics(
                res.closed_loop, theta_ref, tail_start_s, max_torque=wheel.max_torque
            )
    finally:
        if serial_link is not None:
            serial_link.close()

    q24_diff_asec: float | None = None
    if args.mode == "loopback":
        other_fmt: WireFormat = "q8_24" if wire_fmt == "float64" else "float64"
        res_other = run_hil_loop(
            truth,
            LoopbackTransport(make_ctrl(), fmt=other_fmt),
            dt_plant,
            dt_ctrl,
            duration_s,
            theta_ref,
            wheel_params=wheel,
            gyro_params=gyro,
            angle_delay_s=loop_delay_s,
            rng=np.random.default_rng(100),
        )
        q24_diff_asec = (
            float(np.max(np.abs(results["Nominal"].closed_loop.theta - res_other.closed_loop.theta)))
            * (180.0 / math.pi)
            * 3600.0
        )

    g_c = to_control_ss(build_hybrid_state_space(truth), output="angle")
    g_w = ct.TransferFunction([1.0], [wheel.time_constant, 1.0])
    pred_dm = compute_loop_margins(
        make_ctrl().to_continuous_tf() * g_w * g_c, delay_s=loop_delay_s
    ).delay_margin_s

    delays = np.linspace(0.0, 0.10, 11)
    sweep = sweep_hil_delay(
        truth,
        make_ctrl,
        delays_s=delays,
        dt_plant=dt_plant,
        dt_ctrl=dt_ctrl,
        duration_s=22.0,
        theta_ref=theta_ref,
        tail_start_s=15.0,
        wheel_params=wheel,
        gyro_params=gyro,
        angle_delay_s=loop_delay_s,
        fmt=wire_fmt,
        predicted_delay_margin_s=pred_dm,
        seed=42,
    )

    nom_rtt_us = results["Nominal"].rtt_s * 1e6
    print(
        f"FlexSat SIL/HIL Validation "
        f"(mode={args.mode}, fmt={wire_fmt}, plant={int(round(1.0 / dt_plant))} Hz, "
        f"ctrl={int(round(1.0 / dt_ctrl))} Hz)"
    )
    print(
        f"  RTT latency  : median = {float(np.median(nom_rtt_us)):.1f} us, "
        f"p95 = {float(np.percentile(nom_rtt_us, 95)):.1f} us"
    )
    if q24_diff_asec is not None:
        print(f"  Q8.24 parity : max |theta_float64 - theta_q8_24| = {q24_diff_asec:.4f} arcsec")
    print(
        f"  Delay margin : predicted = {pred_dm * 1000.0:.1f} ms, "
        f"empirical = {sweep.empirical_delay_margin_s * 1000.0:.1f} ms"
    )

    header = (
        f"{'Scenario':<18} | {'Stable':>6} | {'Ts(s)':>6} | {'ResEta':>8} | "
        f"{'RMS(\")':>7} | {'MaxU(Nm)':>8} | {'MaxH(Nms)':>9}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, _ in scenarios:
        m = metrics[name]
        print(
            f"{name:<18} | {str(m.stable):>6} | {m.settling_time_s:6.2f} | "
            f"{m.residual_modal_amp:8.2e} | {m.pointing_rms_arcsec:7.2f} | "
            f"{m.peak_torque_nm:8.2f} | {m.peak_momentum_nms:9.2f}"
        )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for name, res in results.items():
        axes[0, 0].plot(res.closed_loop.t, np.degrees(res.closed_loop.theta), label=name)
    axes[0, 0].axhline(10.0, color="black", linestyle=":", linewidth=0.9)
    axes[0, 0].axvspan(3.0, 3.3, color="orange", alpha=0.18, label="Gyro dropout")
    axes[0, 0].axvline(4.0, color="red", linestyle="--", linewidth=0.9, label="Freq shift (-15%)")
    axes[0, 0].set_title("1 kHz / 200 Hz Slew Under Injected Faults")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Hub Angle (deg)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    for name, res in results.items():
        axes[0, 1].plot(res.closed_loop.t[:-1], res.closed_loop.u_act, label=name)
    axes[0, 1].axhline(1.0, color="gray", linestyle="--", linewidth=0.8, label="50% authority limit")
    axes[0, 1].axhline(-1.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0, 1].set_title("Reaction-Wheel Applied Torque")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Torque (N·m)")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    d_ms = sweep.delays_s * 1000.0
    rms_cap = np.clip(sweep.rms_arcsec, 1e-1, 1e5)
    colors = ["tab:green" if ok else "tab:red" for ok in sweep.stable_flags]
    axes[1, 0].semilogy(d_ms, rms_cap, color="tab:blue", linewidth=1.2, alpha=0.6)
    axes[1, 0].scatter(d_ms, rms_cap, c=colors, s=45, zorder=3)
    axes[1, 0].axvline(
        pred_dm * 1000.0,
        color="black",
        linestyle="--",
        label=f"Analytical DM = {pred_dm * 1000.0:.1f} ms",
    )
    axes[1, 0].axvline(
        sweep.empirical_delay_margin_s * 1000.0,
        color="tab:green",
        linestyle=":",
        label=f"Empirical DM = {sweep.empirical_delay_margin_s * 1000.0:.1f} ms",
    )
    axes[1, 0].set_title("Delay-Sensitivity Verification (Green=Stable, Red=Unstable)")
    axes[1, 0].set_xlabel("Added Communication Delay (ms)")
    axes[1, 0].set_ylabel("Tail Pointing RMS (arcsec)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, which="both", alpha=0.3)

    p99_us = float(np.percentile(nom_rtt_us, 99))
    axes[1, 1].hist(nom_rtt_us[nom_rtt_us <= p99_us], bins=40, color="tab:purple", alpha=0.75)
    axes[1, 1].axvline(
        float(np.median(nom_rtt_us)),
        color="black",
        linestyle="--",
        label=f"Median = {float(np.median(nom_rtt_us)):.1f} µs",
    )
    axes[1, 1].axvline(
        float(np.percentile(nom_rtt_us, 95)),
        color="tab:red",
        linestyle=":",
        label=f"p95 = {float(np.percentile(nom_rtt_us, 95)):.1f} µs",
    )
    axes[1, 1].set_title(f"Packet Round-Trip Latency ({args.mode}, {wire_fmt})")
    axes[1, 1].set_xlabel("RTT (µs)")
    axes[1, 1].set_ylabel("Packet Count")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("FlexSat: Multi-Rate SIL/HIL Validation, Fault Injection & Delay Margin")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
