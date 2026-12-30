from dataclasses import dataclass
import math
import control as ct

from flexsat.control.pd_notch import (
    BiquadCoeffs,
    BiquadFilter,
    NotchSpec,
    design_lowpass_biquad,
    design_notch_biquad,
)


@dataclass(frozen=True, slots=True)
class PPFSpec:
    gain:    float
    omega_f: float
    zeta_f:  float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) and v > 0.0 for v in (self.gain, self.omega_f, self.zeta_f)):
            raise ValueError("ppf gain, omega_f, and zeta_f must be finite and strictly positive.")


@dataclass(frozen=True, slots=True)
class BandpassDamperSpec:
    gain:    float
    omega_f: float
    zeta_f:  float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) and v > 0.0 for v in (self.gain, self.omega_f, self.zeta_f)):
            raise ValueError("BandpassDamperSpec gain, omega_f, and zeta_f must be finite and > 0.")


def design_ppf_biquad(spec: PPFSpec, dt: float) -> BiquadCoeffs:
  base = design_lowpass_biquad(spec.omega_f, dt, zeta_lp=spec.zeta_f)
  return BiquadCoeffs(
    b0=spec.gain * base.b0,
    b1=spec.gain * base.b1,
    b2=spec.gain * base.b2,
    a1=base.a1,
    a2=base.a2,
  )


def design_bandpass_damping_biquad(spec: BandpassDamperSpec, dt: float) -> BiquadCoeffs:
  if not (math.isfinite(dt) and dt > 0.0) : raise ValueError
  if spec.omega_f * dt >= math.pi:
    raise ValueError("Filter frequency omega_f must be strictly below Nyquist.")

  wf  = spec.omega_f
  k   = wf / math.tan(0.5 * wf * dt)
  k2  = k * k
  wf2 = wf * wf
  bw  = 2.0 * spec.zeta_f * wf * k

  b0 =  spec.gain * bw
  b1 =  0.0
  b2 = -spec.gain * bw
  a0 = k2 + bw + wf2
  a1 = 2.0 * (wf2 - k2)
  a2 = k2 - bw + wf2

  return BiquadCoeffs(b0=b0 / a0, b1=0.0, b2=b2 / a0, a1=a1 / a0, a2=a2 / a0)


class ActiveDampingController:
    def __init__(
        self,
        kp: float,
        kd: float,
        theta_ref: float,
        dt: float,
        ppf_modes: tuple[PPFSpec, ...] = (),
        rate_dampers: tuple[BandpassDamperSpec, ...] = (),
        notches: tuple[NotchSpec, ...] = (),
        lowpass_omega: float | None = None,
        lowpass_zeta: float = math.sqrt(0.5),
    ):
        if not (math.isfinite(kp) and kp > 0.0):
            raise ValueError("kp must be finite and strictly positive.")
        if not (math.isfinite(kd) and kd >= 0.0):
            raise ValueError("kd must be finite and non-negative.")
        if not math.isfinite(theta_ref):
            raise ValueError("theta_ref must be finite.")
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError("dt must be finite and strictly positive.")
        if sum(spec.gain for spec in ppf_modes) >= kp:
            raise ValueError("Static stability violation: sum of PPF gains must be strictly less than kp.")

        self.kp            = float(kp)
        self.kd            = float(kd)
        self.theta_ref     = float(theta_ref)
        self.dt            = float(dt)
        self.ppf_modes     = tuple(ppf_modes)
        self.rate_dampers  = tuple(rate_dampers)
        self.notches       = tuple(notches)
        self.lowpass_omega = lowpass_omega
        self.lowpass_zeta  = float(lowpass_zeta)

        self._pd_notches   = [BiquadFilter(design_notch_biquad(spec, dt)) for spec in self.notches]
        self._pd_lp        = None if lowpass_omega is None else BiquadFilter(design_lowpass_biquad(lowpass_omega, dt, lowpass_zeta))
        self._ppf_filters  = [BiquadFilter(design_ppf_biquad(spec, dt)) for spec in self.ppf_modes]
        self._rate_filters = [BiquadFilter(design_bandpass_damping_biquad(spec, dt)) for spec in self.rate_dampers]

    def reset(self) -> None:
        for flt in self._pd_notches   : flt.reset()
        if self._pd_lp is not None    : self._pd_lp.reset()
        for flt in self._ppf_filters  : flt.reset()
        for flt in self._rate_filters : flt.reset()

    def __call__(self, _t: float, theta_meas: float, rate_meas: float) -> float:
        u_pd = self.kp * (self.theta_ref - theta_meas) - self.kd * rate_meas
        for flt in self._pd_notches:
            u_pd = flt.step(u_pd)
        if self._pd_lp is not None:
            u_pd = self._pd_lp.step(u_pd)

        u_ppf = 0.0
        pos_err = theta_meas - self.theta_ref
        for flt in self._ppf_filters:
            u_ppf += flt.step(pos_err)

        u_bp = 0.0
        for flt in self._rate_filters:
            u_bp -= flt.step(rate_meas)

        return u_pd + u_ppf + u_bp

    def to_continuous_loop_tf(self) -> ct.TransferFunction:
        c_pd = ct.TransferFunction([self.kd, self.kp], [1.0])
        for spec in self.notches:
            w0 = spec.omega_0
            c_pd = c_pd * ct.TransferFunction(
                [1.0, 2.0 * spec.zeta_num * w0, w0 * w0],
                [1.0, 2.0 * spec.zeta_den * w0, w0 * w0],
            )
        if self.lowpass_omega is not None:        
            wl = self.lowpass_omega
            c_pd = c_pd * ct.TransferFunction([wl * wl], [1.0, 2.0 * self.lowpass_zeta * wl, wl * wl])

        c_tot = c_pd
        for spec in self.ppf_modes:
            wf = spec.omega_f
            h_ppf = ct.TransferFunction([spec.gain * wf * wf], [1.0, 2.0 * spec.zeta_f * wf, wf * wf])
            c_tot = c_tot - h_ppf

        for spec in self.rate_dampers:
            wf = spec.omega_f
            s_h_bp = ct.TransferFunction([2.0 * spec.zeta_f * wf * spec.gain, 0.0, 0.0],
                                            [1.0, 2.0 * spec.zeta_f * wf, wf * wf])
            c_tot = c_tot + s_h_bp

        return c_tot