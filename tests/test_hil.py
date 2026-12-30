import math
import control as ct
import numpy as np
import pytest

from flexsat.control.evaluation import compute_slew_metrics
from flexsat.control.input_shaping import design_ei_shaper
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
    build_hybrid_state_space,
    build_params_from_cantilever_wings,
)
from flexsat.hil.export import (
    export_pd_notch_manifest,
    render_c_header,
    render_verilog_params,
    write_manifest_json,
)
from flexsat.hil.protocol import (
    CommandPacket,
    LoopbackTransport,
    SensorPacket,
    command_frame_size,
    crc16_ccitt,
    decode_q8_24,
    encode_q8_24,
    pack_command_packet,
    pack_sensor_packet,
    sensor_frame_size,
    unpack_command_packet,
    unpack_sensor_packet,
)
from flexsat.hil.runner import (
    FaultSchedule,
    run_hil_loop,
    sweep_hil_delay,
)


def _benchmark_setup():
    truth = build_params_from_cantilever_wings(
        hub_inertia=15.0, hub_radius=0.5, wing_length=4.0, wing_mass=6.0,
        wing_ei=250.0, n_nodes=12, n_modes=3, zeta=0.005, n_wings=2,
    )
    pz = analyze_poles_and_zeros(truth)
    w_p2 = float(pz.flexible_pole_freqs[1])
    wc, zc = 0.45, 0.85
    kp = truth.inertia * (wc ** 2)
    kd = truth.inertia * (2.0 * zc * wc)
    notch = NotchSpec(omega_0=0.92 * w_p2, zeta_num=0.02, zeta_den=0.45)
    wheel = WheelActuatorParams(max_torque=2.0, max_momentum=20.0, time_constant=0.03)
    gyro  = GyroParams(noise_std=1e-4, delay_s=0.02)
    theta_ref = math.radians(10.0)
    dt_ctrl   = 0.005

    def make_ctrl() -> PDNotchController:
        return PDNotchController(kp, kd, theta_ref, dt_ctrl, notches=(notch,), lowpass_omega=32.0)

    return truth, make_ctrl, wheel, gyro, theta_ref, dt_ctrl


def test_crc16_and_packet_round_trip_float64_and_q8_24():
    assert crc16_ccitt(b"123456789") == 0x29B1
    assert sensor_frame_size("float64") == 38 and sensor_frame_size("q8_24") == 26
    assert command_frame_size("float64") == 22 and command_frame_size("q8_24") == 18

    sp = SensorPacket(seq=42, t_us=125000, theta_rad=0.1745329, rate_rad_s=-0.0523, theta_ref_rad=0.1745329, flags=3)
    cp = CommandPacket(seq=42, u_cmd_nm=-1.234567, exec_us=18, status=0)
    assert unpack_sensor_packet(pack_sensor_packet(sp, "float64"), "float64") == sp
    assert unpack_command_packet(pack_command_packet(cp, "float64"), "float64") == cp
    sp_q = unpack_sensor_packet(pack_sensor_packet(sp, "q8_24"), "q8_24")
    cp_q = unpack_command_packet(pack_command_packet(cp, "q8_24"), "q8_24")
    assert sp_q.seq == sp.seq and sp_q.t_us == sp.t_us and sp_q.flags == sp.flags
    assert sp_q.theta_rad == pytest.approx(sp.theta_rad, abs=1e-7)
    assert sp_q.rate_rad_s == pytest.approx(sp.rate_rad_s, abs=1e-7)
    assert cp_q.u_cmd_nm == pytest.approx(cp.u_cmd_nm, abs=1e-7)
    raw = bytearray(pack_sensor_packet(sp, "float64"))
    raw[10] ^= 0x01
    with pytest.raises(ValueError):
        unpack_sensor_packet(bytes(raw), "float64")
    with pytest.raises(ValueError):
        unpack_command_packet(pack_command_packet(cp, "float64")[:-1], "float64")
    with pytest.raises(ValueError):
        encode_q8_24(200.0, saturate=False)
    assert decode_q8_24(encode_q8_24(200.0, saturate=True)) == pytest.approx(128.0, abs=1e-6)


def test_loopback_multirate_matches_phase5_and_q8_24_wire_parity():
    truth, make_ctrl, wheel, gyro, theta_ref, dt_ctrl = _benchmark_setup()
    dt_plant, duration_s = 0.001, 20.0
    n_steps = int(round(duration_s / dt_ctrl))
    ref_res = simulate_single_axis_closed_loop(
        truth, dt_ctrl, n_steps, make_ctrl(),
        wheel_params=wheel, gyro_params=gyro, angle_delay_s=0.02, rng=np.random.default_rng(7),
    )
    hil_f64 = run_hil_loop(
        truth, LoopbackTransport(make_ctrl(), fmt="float64"),
        dt_plant, dt_ctrl, duration_s, theta_ref,
        wheel_params=wheel, gyro_params=gyro, angle_delay_s=0.02, rng=np.random.default_rng(7),
    )
    hil_q24 = run_hil_loop(
        truth, LoopbackTransport(make_ctrl(), fmt="q8_24"),
        dt_plant, dt_ctrl, duration_s, theta_ref,
        wheel_params=wheel, gyro_params=gyro, angle_delay_s=0.02, rng=np.random.default_rng(7),
    )

    assert hil_f64.substeps == 5
    assert hil_f64.rtt_s.shape == (n_steps,) and np.all(hil_f64.rtt_s > 0.0)
    assert float(np.max(np.abs(hil_f64.closed_loop.theta - ref_res.theta))) < math.radians(0.05)
    assert float(np.max(np.abs(hil_q24.closed_loop.theta - hil_f64.closed_loop.theta))) < 1e-4
    assert hil_q24.closed_loop.theta[-1] == pytest.approx(theta_ref, abs=math.radians(0.05))


def test_fault_injection_gyro_dropout_wheel_degrade_and_freq_shift():
    truth, make_ctrl, wheel, gyro, theta_ref, dt_ctrl = _benchmark_setup()
    dt_plant, duration_s, tail_start = 0.001, 25.0, 18.0
    res_gyro = run_hil_loop(
        truth, LoopbackTransport(make_ctrl()), dt_plant, dt_ctrl, duration_s, theta_ref,
        wheel_params=wheel, gyro_params=gyro, angle_delay_s=0.02,
        faults=FaultSchedule(gyro_dropout_window=(3.0, 3.3), gyro_dropout_mode="freeze"),
        rng=np.random.default_rng(11),
    )
    m_gyro = compute_slew_metrics(res_gyro.closed_loop, theta_ref, tail_start, max_torque=wheel.max_torque)
    assert m_gyro.stable is True and m_gyro.settled is True
    res_wheel = run_hil_loop(
        truth, LoopbackTransport(make_ctrl()), dt_plant, dt_ctrl, duration_s, theta_ref,
        wheel_params=wheel, gyro_params=gyro, angle_delay_s=0.02,
        faults=FaultSchedule(wheel_degrade_window=(0.0, 4.0), wheel_torque_scale=0.5),
        rng=np.random.default_rng(11),
    )
    mask_deg = res_wheel.closed_loop.t[:-1] < 4.0
    assert float(np.max(np.abs(res_wheel.closed_loop.u_act[mask_deg]))) <= 0.5 * wheel.max_torque + 1e-6
    m_wheel = compute_slew_metrics(res_wheel.closed_loop, theta_ref, tail_start, max_torque=wheel.max_torque)
    assert m_wheel.stable is True and m_wheel.settled is True
    res_shift = run_hil_loop(
        truth, LoopbackTransport(make_ctrl()), dt_plant, dt_ctrl, duration_s, theta_ref,
        wheel_params=wheel, gyro_params=gyro, angle_delay_s=0.02,
        faults=FaultSchedule(freq_shift_time_s=4.0, freq_shift_scale=0.85),
        rng=np.random.default_rng(11),
    )
    assert len(res_shift.fault_events) == 1
    m_shift = compute_slew_metrics(res_shift.closed_loop, theta_ref, tail_start, max_torque=wheel.max_torque)
    assert m_shift.stable is True and m_shift.settled is True


def test_delay_sweep_empirical_margin_tracks_predicted_margin():
    truth, make_ctrl, wheel, gyro, theta_ref, dt_ctrl = _benchmark_setup()
    g_c   = to_control_ss(build_hybrid_state_space(truth), output="angle")
    g_w   = ct.TransferFunction([1.0], [wheel.time_constant, 1.0])
    c_tf  = make_ctrl().to_continuous_tf()
    pred_dm = compute_loop_margins(c_tf * g_w * g_c, delay_s=0.02).delay_margin_s

    sweep = sweep_hil_delay(
        truth, make_ctrl,
        delays_s=[0.0, 0.02, 0.04, 0.06, 0.08, 0.10],
        dt_plant=0.001, dt_ctrl=dt_ctrl, duration_s=22.0,
        theta_ref=theta_ref, tail_start_s=15.0,
        wheel_params=wheel, gyro_params=gyro, angle_delay_s=0.02,
        predicted_delay_margin_s=pred_dm, seed=42,
    )
    assert bool(sweep.stable_flags[0]) is True
    assert bool(sweep.stable_flags[-1]) is False
    assert 0.4 * pred_dm <= sweep.empirical_delay_margin_s <= 1.8 * pred_dm


def test_hil_validation_guards():
    truth, make_ctrl, _, _, theta_ref, _ = _benchmark_setup()
    with pytest.raises(ValueError):
        run_hil_loop(truth, LoopbackTransport(make_ctrl()), 0.002, 0.003, 1.0, theta_ref)
    with pytest.raises(ValueError):
        FaultSchedule(gyro_dropout_window=(3.0, 3.0))
    with pytest.raises(ValueError):
        FaultSchedule(wheel_torque_scale=0.0)
    with pytest.raises(ValueError):
        FaultSchedule(freq_shift_scale=-0.5)
    with pytest.raises(ValueError):
        sweep_hil_delay(truth, make_ctrl, [0.05, 0.01], 0.001, 0.005, 1.0, theta_ref, 0.5)


def test_export_manifest_json_c_header_and_verilog(tmp_path):
    truth, make_ctrl, wheel, _, _, _ = _benchmark_setup()
    pz = analyze_poles_and_zeros(truth)
    shaper = design_ei_shaper(float(pz.flexible_pole_freqs[0]), zeta=0.005, v_tol=0.05)

    manifest = export_pd_notch_manifest("ei_pd_notch", make_ctrl(), wheel.max_torque, shaper=shaper)
    data = manifest.to_dict()
    assert len(data["biquads"]) == 2
    assert data["biquads"][0]["name"] == "notch_1"
    assert data["biquads"][1]["name"] == "lowpass"
    assert len(data["input_shaper"]["amplitudes"]) == 3

    out_json = write_manifest_json(manifest, tmp_path / "controller_manifest.json")
    assert out_json.exists() and "ei_pd_notch" in out_json.read_text(encoding="utf-8")

    c_hdr = render_c_header(manifest)
    assert "FLEXSAT_BIQUADS[2]" in c_hdr and "FLEXSAT_SHAPER_AMPS[3]" in c_hdr

    sv_hdr = render_verilog_params(manifest)
    assert "KP_Q8_24" in sv_hdr and "BQ0_B0_Q8_24" in sv_hdr and "BQ1_A2_Q8_24" in sv_hdr