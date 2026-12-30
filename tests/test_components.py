import math
import numpy as np
import pytest

from flexsat.flexible.components import (
    DelayBuffer,
    GyroModel,
    GyroParams,
    SingleAxisWheel,
    WheelActuatorParams,
    simulate_single_axis_closed_loop,
)
from flexsat.flexible.hybrid_model import FlexibleSpacecraftParams


def test_delay_buffer_exact_shift_and_zero_delay():
  b0 = DelayBuffer(0)
  assert [b0.step(v) for v in [1.0, 2.0, 3.0]] == [1.0, 2.0, 3.0]
  b3 = DelayBuffer(3, initial_value=-1.0)
  out = [b3.step(v) for v in [10.0, 20.0, 30.0, 40.0, 50.0]]
  assert out == [-1.0, -1.0, -1.0, 10.0, 20.0]

  b3.reset()
  assert b3.step(99.0) == -1.0


def test_gyro_bias_quantization_delay_noise_and_dropout():
  dt = 0.01
  gp = GyroParams(noise_std=0.0, bias=0.05, quantization_step=0.1, delay_s=0.02)
  gyro = GyroModel(gp, dt)
  assert gyro.delay_steps == 2
  vals = [gyro.measure(0.12) for _ in range(4)]
  assert vals[0] == 0.0 and vals[1] == 0.0
  assert vals[2] == pytest.approx(0.2) and vals[3] == pytest.approx(0.2)
  assert gyro.measure(0.12, dropout=True) == 0.0
  rng = np.random.default_rng(123)
  gyro_noisy = GyroModel(GyroParams(noise_std=1e-3), dt, rng=rng)
  samples = np.array([gyro_noisy.measure(0.0) for _ in range(4000)])
  assert abs(float(np.mean(samples))) < 1e-4
  assert float(np.std(samples)) == pytest.approx(1e-3, rel=0.08)


def test_single_axis_wheel_lag_saturation_and_momentum_conservation():
  dt = 0.01
  tau_lag = 0.1
  u0      = 0.1
  w_lag   = SingleAxisWheel(WheelActuatorParams(max_torque=0.2, max_momentum=5.0, time_constant=tau_lag), dt)
  u_out   = np.array([w_lag.step(u0) for _ in range(100)])
  t_k     = np.arange(1, 101, dtype=float) * dt
  expected = u0 * (1.0 - np.exp(-t_k / tau_lag))
  assert np.allclose(u_out, expected, atol=1e-12)
  w_lim = SingleAxisWheel(WheelActuatorParams(max_torque=0.2, max_momentum=0.5, time_constant=0.0), dt)
  h_prev = w_lim.h_w
  for _ in range(400):
    u_act = w_lim.step(1.0)
    assert abs(u_act) <= 0.2 + 1e-12
    assert abs(w_lim.h_w) <= 0.5 + 1e-12
    assert (w_lim.h_w - h_prev) == pytest.approx(-u_act * dt, abs=1e-12)
    h_prev = w_lim.h_w
  assert w_lim.h_w == pytest.approx(-0.5, abs=1e-12)
  assert w_lim.step(0.2) == pytest.approx(0.0, abs=1e-12)
  assert w_lim.step(-0.2) == pytest.approx(-0.2, abs=1e-12)


def test_closed_loop_rigid_pd_settles_and_conserves_total_momentum():
  params = FlexibleSpacecraftParams(
    inertia=20.0,
    omega=np.array([2.0]),
    zeta=np.array([0.01]),
    delta=np.array([2.5]),
  )
  dt = 0.01
  omega_c, zeta_c = 0.3, 0.8
  kp = params.inertia * (omega_c ** 2)
  kd = params.inertia * (2.0 * zeta_c * omega_c)
  theta_ref = math.radians(10.0)

  def pd_ctrl(_t: float, th_m: float, rt_m: float) -> float:
    return kp * (theta_ref - th_m) - kd * rt_m

  res = simulate_single_axis_closed_loop(
    params, dt=dt, n_steps=4000, controller_fn=pd_ctrl,
    wheel_params=WheelActuatorParams(max_torque=0.5, max_momentum=5.0, time_constant=0.02),
  )
  assert res.theta[-1] == pytest.approx(theta_ref, abs=math.radians(0.05))
  eta_dot = res.x[3:4, :]
  h_total = params.inertia * res.theta_dot + (params.delta @ eta_dot) + res.h_w
  assert float(np.max(np.abs(h_total))) < 1e-10