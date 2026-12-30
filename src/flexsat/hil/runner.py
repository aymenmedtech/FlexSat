from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Literal
import numpy as np
from numpy.typing import ArrayLike

from flexsat.control.evaluation import compute_slew_metrics
from flexsat.flexible.components import (
    ClosedLoopResult,
    DelayBuffer,
    GyroModel,
    GyroParams,
    SingleAxisWheel,
    WheelActuatorParams,
)
from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    build_hybrid_state_space,
    discretize_zoh,
)
from flexsat.hil.protocol import (
    HILTransport,
    LoopbackTransport,
    SensorPacket,
    WireFormat,
)

FLAG_GYRO_FAULT  = 0x0001
FLAG_WHEEL_FAULT = 0x0002
FLAG_FREQ_SHIFT  = 0x0004


@dataclass(frozen=True, slots=True) 
class FaultSchedule:
    gyro_dropout_window: tuple[float, float] | None = None
    gyro_dropout_mode:   Literal["zero", "freeze"]  = "freeze"
    wheel_degrade_window: tuple[float, float] | None = None
    wheel_torque_scale:  float = 1.0
    freq_shift_time_s:   float | None = None
    freq_shift_scale:    float = 1.0

    def __post_init__(self) -> None:
        if self.gyro_dropout_window is not None:
            t0, t1 = self.gyro_dropout_window
            if not (math.isfinite(t0) and math.isfinite(t1) and 0.0 <= t0 < t1):
                raise ValueError("gyro_dropout_window must satisfy 0 <= t0 < t1.")
        if self.gyro_dropout_mode not in ("zero", "freeze"):
            raise ValueError("gyro_dropout_mode must be 'zero' or 'freeze'.")
        if self.wheel_degrade_window is not None:
            t0, t1 = self.wheel_degrade_window
            if not (math.isfinite(t0) and math.isfinite(t1) and 0.0 <= t0 < t1):
                raise ValueError("wheel_degrade_window must satisfy 0 <= t0 < t1.")
        if not (math.isfinite(self.wheel_torque_scale) and 0.0 < self.wheel_torque_scale <= 1.0):
            raise ValueError("wheel_torque_scale must be in (0, 1].")
        if self.freq_shift_time_s is not None:
            if not (math.isfinite(self.freq_shift_time_s) and self.freq_shift_time_s >= 0.0):
                raise ValueError("freq_shift_time_s must be finite and >= 0.")
        if not (math.isfinite(self.freq_shift_scale) and self.freq_shift_scale > 0.0):
            raise ValueError("freq_shift_scale must be finite and > 0.")


@dataclass(frozen=True, slots=True) 
class HILRunResult:
    closed_loop:  ClosedLoopResult
    dt_plant:     float
    dt_ctrl:      float
    substeps:     int
    rtt_s:        np.ndarray
    exec_us:      np.ndarray
    fault_events: tuple[str, ...]


@dataclass(frozen=True, slots=True) 
class DelaySweepResult:
    delays_s:                 np.ndarray
    stable_flags:             np.ndarray
    rms_arcsec:               np.ndarray
    settling_times_s:         np.ndarray
    empirical_delay_margin_s: float
    predicted_delay_margin_s: float | None


def run_hil_loop(
    plant_params: FlexibleSpacecraftParams,
    transport: HILTransport,
    dt_plant: float,
    dt_ctrl: float,
    duration_s: float,
    theta_ref: float | Callable[[float], float],
    wheel_params: WheelActuatorParams | None = None,
    gyro_params: GyroParams | None = None,
    angle_delay_s: float = 0.0,
    extra_delay_s: float = 0.0,
    faults: FaultSchedule | None = None,
    x0: ArrayLike | None = None,
    rng: np.random.Generator | None = None,
) -> HILRunResult:
    if not all(math.isfinite(v) and v > 0.0 for v in (dt_plant, dt_ctrl, duration_s)):
        raise ValueError("dt_plant, dt_ctrl, and duration_s must be finite and > 0.")
    if not all(math.isfinite(v) and v >= 0.0 for v in (angle_delay_s, extra_delay_s)):
        raise ValueError("angle_delay_s and extra_delay_s must be finite and >= 0.")
    substeps = int(round(dt_ctrl / dt_plant))
    if substeps < 1 or not math.isclose(substeps * dt_plant, dt_ctrl, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("dt_ctrl must be an exact positive integer multiple of dt_plant.")
    n_ctrl = int(round(duration_s / dt_ctrl))
    if n_ctrl < 1:
        raise ValueError("duration_s must cover at least one controller step.")
    ss_d  = discretize_zoh(build_hybrid_state_space(plant_params), dt_plant)
    a_d   = ss_d.a
    b_col = ss_d.b[:, 0]
    n_x   = a_d.shape[0]
    m     = plant_params.n_modes

    x_curr = np.zeros(n_x, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
    if x_curr.shape != (n_x,) or not np.all(np.isfinite(x_curr)):
        raise ValueError
    flt       = FaultSchedule() if faults is None else faults
    gyro      = GyroModel(GyroParams() if gyro_params is None else gyro_params, dt_ctrl, rng=rng)
    angle_buf = DelayBuffer(int(round(angle_delay_s / dt_ctrl)), initial_value=float(x_curr[0]))
    cmd_buf   = DelayBuffer(int(round(extra_delay_s / dt_ctrl)), initial_value=0.0)
    wheel     = None if wheel_params is None else SingleAxisWheel(wheel_params, dt_plant)
    transport.reset()
    x_log     = np.empty((n_x, n_ctrl + 1), dtype=float)
    u_cmd_log = np.empty(n_ctrl, dtype=float)
    u_act_log = np.empty(n_ctrl, dtype=float)
    h_w_log   = np.empty(n_ctrl + 1, dtype=float)
    th_m_log  = np.empty(n_ctrl, dtype=float)
    rt_m_log  = np.empty(n_ctrl, dtype=float)
    rtt_log   = np.empty(n_ctrl, dtype=float)
    exec_log  = np.empty(n_ctrl, dtype=np.int64)

    x_log[:, 0] = x_curr
    h_w_log[0]  = 0.0

    last_valid_rate = 0.0
    freq_shifted    = False
    events: list[str] = []
    for k in range(n_ctrl):
        t_k   = k * dt_ctrl
        ref_k = float(theta_ref(t_k)) if callable(theta_ref) else float(theta_ref)
        flags = 0
        theta_m = angle_buf.step(float(x_curr[0]))
        raw_rate_m = gyro.measure(float(x_curr[1]), dropout=False)

        in_gyro_drop = (
            flt.gyro_dropout_window is not None
            and flt.gyro_dropout_window[0] <= t_k < flt.gyro_dropout_window[1]
        )
        if in_gyro_drop:
            flags |= FLAG_GYRO_FAULT
            rate_m = 0.0 if flt.gyro_dropout_mode == "zero" else last_valid_rate
        else:
            rate_m = raw_rate_m
            last_valid_rate = raw_rate_m

        if flt.wheel_degrade_window is not None and flt.wheel_degrade_window[0] <= t_k < flt.wheel_degrade_window[1]:
            flags |= FLAG_WHEEL_FAULT
        if freq_shifted:
            flags |= FLAG_FREQ_SHIFT
        pkt = SensorPacket(
            seq=k,
            t_us=int(round(t_k * 1e6)),
            theta_rad=theta_m,
            rate_rad_s=rate_m,
            theta_ref_rad=ref_k,
            flags=flags,
        )
        cmd_pkt, rtt_s = transport.exchange(pkt)
        u_cmd_k   = float(cmd_pkt.u_cmd_nm)
        u_delayed = cmd_buf.step(u_cmd_k)
        u_act_sum = 0.0
        h_curr    = h_w_log[k]
        for j in range(substeps):
            t_sub = t_k + j * dt_plant
            if (not freq_shifted) and (flt.freq_shift_time_s is not None) and (t_sub >= flt.freq_shift_time_s):
                shifted_params = FlexibleSpacecraftParams(
                    inertia=plant_params.inertia,
                    omega=plant_params.omega * flt.freq_shift_scale,
                    zeta=plant_params.zeta.copy(),
                    delta=plant_params.delta.copy(),
                )
                ss_shift = discretize_zoh(build_hybrid_state_space(shifted_params), dt_plant)
                a_d      = ss_shift.a
                b_col    = ss_shift.b[:, 0]
                freq_shifted = True
                events.append(f"t={t_sub:.3f}s: modal frequencies scaled by {flt.freq_shift_scale:.3f}")
            u_to_wheel = u_delayed
            if wheel is not None and flt.wheel_degrade_window is not None:
                if flt.wheel_degrade_window[0] <= t_sub < flt.wheel_degrade_window[1]:
                    u_lim = wheel.params.max_torque * flt.wheel_torque_scale
                    u_to_wheel = max(-u_lim, min(u_lim, u_to_wheel))

            if wheel is None:
                u_act_j = u_to_wheel
                h_curr  = h_w_log[k] - (u_act_sum + u_act_j) * dt_plant
            else:
                u_act_j = wheel.step(u_to_wheel)
                h_curr  = wheel.h_w

            x_curr     = a_d @ x_curr + b_col * u_act_j
            u_act_sum += u_act_j
        x_log[:, k + 1] = x_curr
        u_cmd_log[k]    = u_cmd_k
        u_act_log[k]    = u_act_sum / substeps
        h_w_log[k + 1]  = h_curr
        th_m_log[k]     = theta_m
        rt_m_log[k]     = rate_m
        rtt_log[k]      = rtt_s
        exec_log[k]     = cmd_pkt.exec_us

    t_arr = np.arange(n_ctrl + 1, dtype=float) * dt_ctrl
    cl = ClosedLoopResult(
        t=t_arr, x=x_log, theta=x_log[0, :], theta_dot=x_log[1, :],
        eta=x_log[2 : 2 + m, :], u_cmd=u_cmd_log, u_act=u_act_log,
        h_w=h_w_log, theta_meas=th_m_log, rate_meas=rt_m_log,
    )
    return HILRunResult(
        closed_loop=cl, dt_plant=dt_plant, dt_ctrl=dt_ctrl, substeps=substeps,
        rtt_s=rtt_log, exec_us=exec_log, fault_events=tuple(events),
    )


def sweep_hil_delay(
    plant_params: FlexibleSpacecraftParams,
    controller_factory: Callable[[], Callable[[float, float, float], float]],
    delays_s: Sequence[float],
    dt_plant: float,
    dt_ctrl: float,
    duration_s: float,
    theta_ref: float,
    tail_start_s: float,
    wheel_params: WheelActuatorParams | None = None,
    gyro_params: GyroParams | None = None,
    angle_delay_s: float = 0.0,
    fmt: WireFormat = "float64",
    predicted_delay_margin_s: float | None = None,
    seed: int = 42,
) -> DelaySweepResult:
    d_arr = np.asarray(delays_s, dtype=float)
    if (
        d_arr.ndim != 1
        or d_arr.size == 0
        or not np.all(np.isfinite(d_arr))
        or np.any(d_arr < 0.0)
        or np.any(np.diff(d_arr) < 0.0)
    ):
        raise ValueError("delays_s must be non-empty, finite, non-negative, and sorted ascending.")

    max_torque = None if wheel_params is None else wheel_params.max_torque
    stable_list, rms_list, ts_list = [], [], []

    for d_val in d_arr:
        transport = LoopbackTransport(controller_factory(), fmt=fmt)
        res = run_hil_loop(
            plant_params, transport, dt_plant, dt_ctrl, duration_s, theta_ref,
            wheel_params=wheel_params, gyro_params=gyro_params,
            angle_delay_s=angle_delay_s, extra_delay_s=float(d_val),
            rng=np.random.default_rng(seed),
        )
        m = compute_slew_metrics(res.closed_loop, theta_ref, tail_start_s, max_torque=max_torque)
        stable_list.append(m.stable)
        rms_list.append(m.pointing_rms_arcsec)
        ts_list.append(m.settling_time_s)

    stable_arr = np.array(stable_list, dtype=bool)
    unstable_idx = np.where(~stable_arr)[0]
    if unstable_idx.size == 0:
        emp_dm = float(d_arr[-1])
    elif int(unstable_idx[0]) == 0:
        emp_dm = 0.0
    else:
        emp_dm = float(d_arr[int(unstable_idx[0]) - 1])

    return DelaySweepResult(
        delays_s=d_arr,
        stable_flags=stable_arr,
        rms_arcsec=np.array(rms_list, dtype=float),
        settling_times_s=np.array(ts_list, dtype=float),
        empirical_delay_margin_s=emp_dm,
        predicted_delay_margin_s=predicted_delay_margin_s,
    )