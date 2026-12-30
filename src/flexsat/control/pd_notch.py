from dataclasses import dataclass
import math
import control as ct


@dataclass(frozen=True, slots=True)
class BiquadCoeffs:
    """Normalized discrete biquad H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)."""

    b0: float
    b1: float
    b2: float
    a1: float
    a2: float


class BiquadFilter:
    """Direct Form II Transposed discrete second-order filter."""

    def __init__(self, coeffs: BiquadCoeffs) -> None:
        self.coeffs = coeffs
        self._w1 = 0.0
        self._w2 = 0.0

    def reset(self) -> None:
        self._w1 = 0.0
        self._w2 = 0.0

    def step(self, u: float) -> float:
        c = self.coeffs
        x = float(u)
        y = c.b0 * x + self._w1
        self._w1 = c.b1 * x - c.a1 * y + self._w2
        self._w2 = c.b2 * x - c.a2 * y
        return y


@dataclass(frozen=True, slots=True)
class NotchSpec:
    omega_0: float
    zeta_num: float
    zeta_den: float

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(val) for val in (self.omega_0, self.zeta_num, self.zeta_den)
        ):
            raise ValueError("omega_0, zeta_num, and zeta_den must be finite.")
        if self.omega_0 <= 0.0 or self.zeta_num < 0.0 or self.zeta_den <= self.zeta_num:
            raise ValueError("Require omega_0 > 0 and 0 <= zeta_num < zeta_den.")


def design_notch_biquad(spec: NotchSpec, dt: float) -> BiquadCoeffs:
    """Design a pre-warped bilinear discrete notch filter with exact center frequency omega_0."""
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError("dt must be finite and strictly positive.")
    if spec.omega_0 * dt >= math.pi:
        raise ValueError("Notch frequency must be strictly below Nyquist (omega_0 * dt < pi).")

    w0 = spec.omega_0
    k = w0 / math.tan(0.5 * w0 * dt)
    k2 = k * k
    w02 = w0 * w0

    b0 = k2 + 2.0 * spec.zeta_num * w0 * k + w02
    b1 = 2.0 * (w02 - k2)
    b2 = k2 - 2.0 * spec.zeta_num * w0 * k + w02
    a0 = k2 + 2.0 * spec.zeta_den * w0 * k + w02
    a1 = 2.0 * (w02 - k2)
    a2 = k2 - 2.0 * spec.zeta_den * w0 * k + w02

    return BiquadCoeffs(b0=b0 / a0, b1=b1 / a0, b2=b2 / a0, a1=a1 / a0, a2=a2 / a0)


def design_lowpass_biquad(
    omega_lp: float,
    dt: float,
    zeta_lp: float = math.sqrt(0.5),
) -> BiquadCoeffs:
    """Design a pre-warped bilinear discrete 2nd-order low-pass roll-off filter."""
    if not all(math.isfinite(val) and val > 0.0 for val in (omega_lp, dt, zeta_lp)):
        raise ValueError("omega_lp, dt, and zeta_lp must be finite and strictly positive.")
    if omega_lp * dt >= math.pi:
        raise ValueError("Low-pass cutoff must be strictly below Nyquist (omega_lp * dt < pi).")

    k = omega_lp / math.tan(0.5 * omega_lp * dt)
    k2 = k * k
    w2 = omega_lp * omega_lp

    b0 = w2
    b1 = 2.0 * w2
    b2 = w2
    a0 = k2 + 2.0 * zeta_lp * omega_lp * k + w2
    a1 = 2.0 * (w2 - k2)
    a2 = k2 - 2.0 * zeta_lp * omega_lp * k + w2

    return BiquadCoeffs(b0=b0 / a0, b1=b1 / a0, b2=b2 / a0, a1=a1 / a0, a2=a2 / a0)


class PDNotchController:
    """Single-axis PD controller cascaded with optional notch and 2nd-order low-pass roll-off filters."""

    def __init__(
        self,
        kp: float,
        kd: float,
        theta_ref: float,
        dt: float,
        notches: tuple[NotchSpec, ...] = (),
        lowpass_omega: float | None = None,
        lowpass_zeta: float = math.sqrt(0.5),
    ) -> None:
        if not (math.isfinite(kp) and kp > 0.0 and math.isfinite(kd) and kd > 0.0):
            raise ValueError("kp and kd must be finite and strictly positive.")
        if not math.isfinite(theta_ref):
            raise ValueError("theta_ref must be finite.")
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError("dt must be finite and strictly positive.")

        self.kp = float(kp)
        self.kd = float(kd)
        self.theta_ref = float(theta_ref)
        self.dt = float(dt)
        self.notches = tuple(notches)
        self.lowpass_omega = lowpass_omega
        self.lowpass_zeta = float(lowpass_zeta)

        self._filters = [BiquadFilter(design_notch_biquad(spec, dt)) for spec in self.notches]
        if lowpass_omega is not None:
            self._filters.append(
                BiquadFilter(design_lowpass_biquad(lowpass_omega, dt, lowpass_zeta))
            )

    def reset(self) -> None:
        for flt in self._filters:
            flt.reset()

    def __call__(self, _t: float, theta_meas: float, rate_meas: float) -> float:
        u = self.kp * (self.theta_ref - theta_meas) - self.kd * rate_meas
        for flt in self._filters:
            u = flt.step(u)
        return u

    def to_continuous_tf(self) -> ct.TransferFunction:
        """Return continuous-time C(s) = (kd*s + kp) * prod(H_notch) * H_lp for margin analysis."""
        c_tf = ct.TransferFunction([self.kd, self.kp], [1.0])
        for spec in self.notches:
            w0 = spec.omega_0
            h_n = ct.TransferFunction(
                [1.0, 2.0 * spec.zeta_num * w0, w0 * w0],
                [1.0, 2.0 * spec.zeta_den * w0, w0 * w0],
            )
            c_tf = c_tf * h_n
        if self.lowpass_omega is not None:
            wl = self.lowpass_omega
            h_lp = ct.TransferFunction([wl * wl], [1.0, 2.0 * self.lowpass_zeta * wl, wl * wl])
            c_tf = c_tf * h_lp
        return c_tf
