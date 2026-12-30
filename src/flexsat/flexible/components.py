from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike

from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    build_hybrid_state_space,
    discretize_zoh,
)


class DelayBuffer:

    def __init__(self, delay_steps: int, initial_value: float = 0.0) -> None:
        if isinstance(delay_steps, bool) or not isinstance(delay_steps, int) or delay_steps < 0:
            raise ValueError("delay_steps must be an integer >= 0.")
        if not math.isfinite(initial_value):
            raise ValueError("initial_value must be finite.")
        self._delay_steps = delay_steps
        self._initial = float(initial_value)
        self._buf: deque[float] = deque([self._initial] * delay_steps, maxlen=delay_steps)

    @property
    def delay_steps(self) -> int:
        return self._delay_steps

    def step(self, value: float) -> float:
        val = float(value)
        if self._delay_steps == 0:
            return val
        out = self._buf[0]
        self._buf.append(val)
        return out

    def reset(self) -> None:
        self._buf = deque([self._initial] * self._delay_steps, maxlen=self._delay_steps)


@dataclass(frozen=True, slots=True)
class GyroParams:
    noise_std: float = 0.0
    bias: float = 0.0
    quantization_step: float = 0.0
    delay_s: float = 0.0

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(val)
            for val in (self.noise_std, self.bias, self.quantization_step, self.delay_s)
        ):
            raise ValueError("All GyroParams fields must be finite.")
        if self.noise_std < 0.0 or self.quantization_step < 0.0 or self.delay_s < 0.0:
            raise ValueError("noise_std, quantization_step, and delay_s must be >= 0.")


class GyroModel:

    def __init__(
        self,
        params: GyroParams,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError("dt must be finite and strictly positive.")
        self.params = params
        self.dt = float(dt)
        self._rng = np.random.default_rng() if rng is None else rng
        delay_steps = int(round(params.delay_s / self.dt))
        self._delay = DelayBuffer(delay_steps, initial_value=0.0)

    @property
    def delay_steps(self) -> int:
        return self._delay.delay_steps

    def reset(self) -> None:
        self._delay.reset()

    def measure(self, true_rate: float, dropout: bool = False) -> float:
        raw = float(true_rate) + self.params.bias
        if self.params.noise_std > 0.0:
            raw += float(self._rng.normal(0.0, self.params.noise_std))
        if self.params.quantization_step > 0.0:
            q_step = self.params.quantization_step
            raw = round(raw / q_step) * q_step
        delayed = self._delay.step(raw)
        if dropout:
            return 0.0
        return delayed


@dataclass(frozen=True, slots=True)
class WheelActuatorParams:
    max_torque: float
    max_momentum: float
    time_constant: float = 0.0

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(val)
            for val in (self.max_torque, self.max_momentum, self.time_constant)
        ):
            raise ValueError("All WheelActuatorParams fields must be finite.")
        if self.max_torque <= 0.0 or self.max_momentum <= 0.0 or self.time_constant < 0.0:
            raise ValueError("max_torque and max_momentum must be > 0, and time_constant >= 0.")


class SingleAxisWheel:

    def __init__(
        self,
        params: WheelActuatorParams,
        dt: float,
        h_w0: float = 0.0,
    ) -> None:
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError("dt must be finite and strictly positive.")
        if not math.isfinite(h_w0) or abs(h_w0) > params.max_momentum:
            raise ValueError("h_w0 must be finite and within [-max_momentum, +max_momentum].")
        self.params = params
        self.dt = float(dt)
        self._alpha = (
            math.exp(-self.dt / params.time_constant) if params.time_constant > 0.0 else 0.0
        )
        self.tau_state = 0.0
        self.h_w = float(h_w0)

    def reset(self, h_w0: float = 0.0) -> None:
        if not math.isfinite(h_w0) or abs(h_w0) > self.params.max_momentum:
            raise ValueError("h_w0 must be finite and within [-max_momentum, +max_momentum].")
        self.tau_state = 0.0
        self.h_w = float(h_w0)

    def step(self, u_cmd: float) -> float:
        if not math.isfinite(u_cmd):
            raise ValueError("u_cmd must be finite.")
        u_sat = max(-self.params.max_torque, min(self.params.max_torque, float(u_cmd)))

        if self.params.time_constant > 0.0:
            self.tau_state = self._alpha * self.tau_state + (1.0 - self._alpha) * u_sat
        else:
            self.tau_state = u_sat

        u_raw = max(-self.params.max_torque, min(self.params.max_torque, self.tau_state))
        h_next = max(
            -self.params.max_momentum,
            min(self.params.max_momentum, self.h_w - u_raw * self.dt),
        )
        u_act = (self.h_w - h_next) / self.dt
        self.h_w = h_next
        return u_act


@dataclass(frozen=True, slots=True)
class ClosedLoopResult:
    t: np.ndarray
    x: np.ndarray
    theta: np.ndarray
    theta_dot: np.ndarray
    eta: np.ndarray
    u_cmd: np.ndarray
    u_act: np.ndarray
    h_w: np.ndarray
    theta_meas: np.ndarray
    rate_meas: np.ndarray


def simulate_single_axis_closed_loop(
    plant_params: FlexibleSpacecraftParams,
    dt: float,
    n_steps: int,
    controller_fn: Callable[[float, float, float], float],
    wheel_params: WheelActuatorParams | None = None,
    gyro_params: GyroParams | None = None,
    angle_delay_s: float = 0.0,
    x0: ArrayLike | None = None,
    rng: np.random.Generator | None = None,
    gyro_dropout_fn: Callable[[float], bool] | None = None,
) -> ClosedLoopResult:

    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError("n_steps must be an integer >= 1.")
    if not (math.isfinite(angle_delay_s) and angle_delay_s >= 0.0):
        raise ValueError("angle_delay_s must be finite and non-negative.")

    ss_d = discretize_zoh(build_hybrid_state_space(plant_params), dt)
    a_d = ss_d.a
    b_col = ss_d.b[:, 0]
    n_x = a_d.shape[0]
    m = plant_params.n_modes

    x_curr = np.zeros(n_x, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
    if x_curr.shape != (n_x,) or not np.all(np.isfinite(x_curr)):
        raise ValueError(f"x0 must be a finite 1D array of shape ({n_x},).")

    gyro = GyroModel(GyroParams() if gyro_params is None else gyro_params, dt, rng=rng)
    angle_buf = DelayBuffer(int(round(angle_delay_s / dt)), initial_value=float(x_curr[0]))
    wheel = None if wheel_params is None else SingleAxisWheel(wheel_params, dt)

    x_log = np.empty((n_x, n_steps + 1), dtype=float)
    u_cmd_log = np.empty(n_steps, dtype=float)
    u_act_log = np.empty(n_steps, dtype=float)
    h_w_log = np.empty(n_steps + 1, dtype=float)
    th_m_log = np.empty(n_steps, dtype=float)
    rt_m_log = np.empty(n_steps, dtype=float)

    x_log[:, 0] = x_curr
    h_w_log[0] = 0.0

    for k in range(n_steps):
        t_k = k * dt
        theta_m = angle_buf.step(float(x_curr[0]))
        is_dropout = False if gyro_dropout_fn is None else bool(gyro_dropout_fn(t_k))
        rate_m = gyro.measure(float(x_curr[1]), dropout=is_dropout)

        u_cmd = float(controller_fn(t_k, theta_m, rate_m))
        if wheel is None:
            u_act = u_cmd
            h_w_log[k + 1] = h_w_log[k] - u_act * dt
        else:
            u_act = wheel.step(u_cmd)
            h_w_log[k + 1] = wheel.h_w

        x_curr = a_d @ x_curr + b_col * u_act

        x_log[:, k + 1] = x_curr
        u_cmd_log[k] = u_cmd
        u_act_log[k] = u_act
        th_m_log[k] = theta_m
        rt_m_log[k] = rate_m

    t = np.arange(n_steps + 1, dtype=float) * dt
    return ClosedLoopResult(
        t=t,
        x=x_log,
        theta=x_log[0, :],
        theta_dot=x_log[1, :],
        eta=x_log[2 : 2 + m, :],
        u_cmd=u_cmd_log,
        u_act=u_act_log,
        h_w=h_w_log,
        theta_meas=th_m_log,
        rate_meas=rt_m_log,
    )
