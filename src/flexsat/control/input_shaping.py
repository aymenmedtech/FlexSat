from collections.abc import Callable
from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class InputShaper:
    amplitudes: np.ndarray
    times:      np.ndarray

    def __post_init__(self) -> None:
        a = np.asarray(self.amplitudes, dtype=float)
        t = np.asarray(self.times, dtype=float)
        if a.ndim != 1 or a.size == 0 or a.shape != t.shape : raise ValueError
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(t))) : raise ValueError
        if np.any(a <= 0.0) : raise ValueError("Shaper amplitudes must be strictly positive.")
        if t[0] < 0.0 or np.any(np.diff(t) < 0.0) : raise ValueError("Shaper times must be non-negative and non-decreasing.")
        if not math.isclose(float(np.sum(a)), 1.0, abs_tol=1e-9) : raise ValueError("Shaper amplitudes must sum to 1.0.")
        object.__setattr__(self, "amplitudes", a)
        object.__setattr__(self, "times", t)

    @property 
    def duration(self) -> float:
        return float(self.times[-1])

    @property 
    def n_impulses(self) -> int:
        return int(self.times.size)


def _validate_mode(omega_n: float, zeta: float) -> tuple[float, float, float]:
  if not (math.isfinite(omega_n) and omega_n > 0.0) : raise ValueError
  if not (math.isfinite(zeta) and 0.0 <= zeta < 1.0) : raise ValueError
  sqrt_term   = math.sqrt(1.0 - zeta * zeta)
  omega_d     = omega_n * sqrt_term
  half_period = math.pi / omega_d
  k_decay     = math.exp(-zeta * math.pi / sqrt_term)
  return omega_d, half_period, k_decay


def design_zv_shaper(omega_n: float, zeta: float = 0.0) -> InputShaper:
  _, half_t, k = _validate_mode(omega_n, zeta)
  denom = 1.0 + k
  amps  = np.array([1.0 / denom, k / denom], dtype=float)
  times = np.array([0.0, half_t], dtype=float)
  return InputShaper(amplitudes=amps, times=times)


def design_zvd_shaper(omega_n: float, zeta: float = 0.0) -> InputShaper:
  _, half_t, k = _validate_mode(omega_n, zeta)
  denom = (1.0 + k) ** 2
  amps  = np.array([1.0 / denom, 2.0 * k / denom, (k * k) / denom], dtype=float)
  times = np.array([0.0, half_t, 2.0 * half_t], dtype=float)
  return InputShaper(amplitudes=amps, times=times)


def design_ei_shaper(omega_n: float, zeta: float = 0.0, v_tol: float = 0.05) -> InputShaper:
  if not (math.isfinite(v_tol) and 0.0 <= v_tol < 1.0) : raise ValueError
  _, half_t, k = _validate_mode(omega_n, zeta)
  denom = (1.0 + k) ** 2
  a1 = (1.0 + v_tol / k) / denom
  a3 = (k * k) * a1
  a2 = 1.0 - a1 - a3
  if a2 <= 0.0:
    raise ValueError("v_tol is too large for this damping ratio (middle impulse A2 <= 0).")
  amps  = np.array([a1, a2, a3], dtype=float)
  times = np.array([0.0, half_t, 2.0 * half_t], dtype=float)
  return InputShaper(amplitudes=amps, times=times)


def convolve_shapers(s1: InputShaper, s2: InputShaper, merge_tol: float = 1e-12) -> InputShaper:
  raw_amps  = np.outer(s1.amplitudes, s2.amplitudes).ravel()
  raw_times = (s1.times[:, None] + s2.times[None, :]).ravel()
  order     = np.argsort(raw_times)
  raw_amps  = raw_amps[order]
  raw_times = raw_times[order]

  merged_a = [float(raw_amps[0])]
  merged_t = [float(raw_times[0])]
  for a_i, t_i in zip(raw_amps[1:], raw_times[1:]):
    if abs(float(t_i) - merged_t[-1]) <= merge_tol:
      merged_a[-1] = merged_a[-1] + float(a_i)
    else:
      merged_a.append(float(a_i))
      merged_t.append(float(t_i))

  return InputShaper(amplitudes=np.array(merged_a), times=np.array(merged_t))


def residual_vibration_ratio(
    shaper: InputShaper,
    omega_actual: float,
    zeta_actual: float = 0.0,
) -> float:
  omega_d, _, _ = _validate_mode(omega_actual, zeta_actual)
  t = shaper.times
  a = shaper.amplitudes
  weights = a * np.exp(zeta_actual * omega_actual * t)
  c_sum = float(np.sum(weights * np.cos(omega_d * t)))
  s_sum = float(np.sum(weights * np.sin(omega_d * t)))
  return math.exp(-zeta_actual * omega_actual * float(t[-1])) * math.hypot(c_sum, s_sum)


def shape_step_reference(
    shaper: InputShaper,
    t: float,
    target: float,
    initial: float = 0.0,
    t_step: float = 0.0,
) -> float:
  elapsed = float(t) - float(t_step)
  if elapsed < 0.0:
    return float(initial)
  active_sum = float(np.sum(shaper.amplitudes[shaper.times <= elapsed + 1e-12]))
  return float(initial) + (float(target) - float(initial)) * active_sum


def shape_signal_discrete(
    shaper: InputShaper,
    u_seq: ArrayLike,
    dt: float,
) -> np.ndarray:
  if not (math.isfinite(dt) and dt > 0.0) : raise ValueError
  u = np.asarray(u_seq, dtype=float)
  if u.ndim != 1 or u.size == 0 : raise ValueError
  out = np.zeros_like(u)
  for a_i, t_i in zip(shaper.amplitudes, shaper.times):
    shift = int(round(float(t_i) / dt))
    if shift < u.size:
      out[shift:] = out[shift:] + float(a_i) * u[: u.size - shift]
  return out


class ShapedReferenceController:
  def __init__(  
      self,
      shaper: InputShaper,
      theta_target: float,
      base_controller: Callable[[float, float, float, float], float],
      theta_initial: float = 0.0,
      t_step: float = 0.0,
  ):
    self.shaper          = shaper
    self.theta_target    = float(theta_target)
    self.theta_initial   = float(theta_initial)
    self.t_step          = float(t_step)
    self.base_controller = base_controller

  def __call__(self, t: float, theta_meas: float, rate_meas: float) -> float:
    ref_t = shape_step_reference(self.shaper, t, self.theta_target, self.theta_initial, self.t_step)
    return float(self.base_controller(t, ref_t, theta_meas, rate_meas))