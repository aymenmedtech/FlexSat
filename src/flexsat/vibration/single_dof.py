from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import overload
import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp


@dataclass(frozen=True, slots=True)
class SingleDofParams:
    mass: float
    damping: float
    stiffness: float

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.mass)
            and math.isfinite(self.damping)
            and math.isfinite(self.stiffness)
        ):
            raise ValueError("Mass, damping, and stiffness must be finite numbers.")
        if self.mass <= 0:
            raise ValueError("Mass cannot be negative nor zero!")
        if self.stiffness <= 0:
            raise ValueError("Stiffness cannot be negative nor zero!")
        if self.damping < 0:
            raise ValueError("Damping cannot be negative!")

    @property
    def omega_n(self) -> float:
        return math.sqrt(self.stiffness / self.mass)

    @property
    def zeta(self) -> float:
        return self.damping / (2.0 * math.sqrt(self.stiffness * self.mass))

    @property
    def omega_d(self) -> float | None:
        if self.zeta >= 1.0:
            return None
        return self.omega_n * math.sqrt(1.0 - self.zeta**2)


@overload
def mechanical_energy(params: SingleDofParams, x: float, v: float) -> float: ...


@overload
def mechanical_energy(params: SingleDofParams, x: np.ndarray, v: np.ndarray) -> np.ndarray: ...


@overload
def mechanical_energy(params: SingleDofParams, x: ArrayLike, v: ArrayLike) -> float | np.ndarray: ...


def mechanical_energy(params: SingleDofParams, x: ArrayLike, v: ArrayLike) -> float | np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    v_arr = np.asarray(v, dtype=float)

    if x_arr.shape != v_arr.shape:
        raise ValueError(f"x and v must have the same shape, got {x_arr.shape} and {v_arr.shape}.")
    
    kinetic = 0.5 * params.mass * v_arr**2
    potential = 0.5 * params.stiffness * x_arr**2
    total = kinetic + potential
    
    if total.ndim == 0:
        return float(total)
    return total


def free_response_analytic(params: SingleDofParams, x0: float, v0: float, t: ArrayLike,) -> tuple[np.ndarray, np.ndarray]:
    if not (math.isfinite(x0) and math.isfinite(v0)):
        raise ValueError("Initial conditions x0 and v0 must be finite numbers.")

    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    if t_arr.ndim != 1:
        raise ValueError(f"t must be a 1D array or scalar, got {t_arr.ndim}D.")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("All elements of t must be finite numbers.")
    if np.any(t_arr < 0.0):
        raise ValueError("t must be non-negative.")

    wn = params.omega_n
    zeta = params.zeta
    tol = 1e-12

    if zeta < 1.0 - tol:
        wd = wn * math.sqrt(1.0 - zeta**2)
        decay = np.exp(-zeta * wn * t_arr)
        cos_t = np.cos(wd * t_arr)
        sin_t = np.sin(wd * t_arr)

        A = x0
        B = (v0 + zeta * wn * x0) / wd
        x = decay * (A * cos_t + B * sin_t)
        v = decay * (v0 * cos_t - ((zeta * wn * v0 + wn**2 * x0) / wd) * sin_t)

    elif abs(zeta - 1.0) <= tol:
        decay = np.exp(-wn * t_arr)
        C = v0 + wn * x0
        x = decay * (x0 + C * t_arr)
        v = decay * (v0 - wn * C * t_arr)

    else:
        alpha = wn * math.sqrt(zeta**2 - 1.0)
        r1 = -zeta * wn + alpha
        r2 = -zeta * wn - alpha
        c1 = (v0 - r2 * x0) / (r1 - r2)
        c2 = (r1 * x0 - v0) / (r1 - r2)

        e1 = np.exp(r1 * t_arr)
        e2 = np.exp(r2 * t_arr)
        x = c1 * e1 + c2 * e2
        v = c1 * r1 * e1 + c2 * r2 * e2

    return x, v


def simulate_1dof(
    params: SingleDofParams,
    x0: float,
    v0: float,
    t_eval: ArrayLike,
    force_fn: Callable[[float], float] | None = None,
    method: str = "DOP853",
    rtol: float = 1e-9,
    atol: float = 1e-12,
    max_step: float = math.inf,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not (math.isfinite(x0) and math.isfinite(v0)):
        raise ValueError("Initial conditions x0 and v0 must be finite numbers.")

    t_arr = np.asarray(t_eval, dtype=float)
    if t_arr.ndim != 1 or t_arr.size < 2:
        raise ValueError("t_eval must be a 1D array with at least two timestamps.")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("All elements of t_eval must be finite numbers.")
    if not np.all(np.diff(t_arr) > 0.0):
        raise ValueError("t_eval must be strictly increasing.")

    def _zero_force(_t: float) -> float:
        return 0.0

    force = _zero_force if force_fn is None else force_fn

    def rhs(t: float, y: np.ndarray) -> list[float]:
        x, v = y[0], y[1]
        f = float(force(t))
        dx = v
        dv = (f - params.damping * v - params.stiffness * x) / params.mass
        return [dx, dv]

    sol = solve_ivp(
        rhs,
        t_span=(float(t_arr[0]), float(t_arr[-1])),
        y0=[float(x0), float(v0)],
        method=method,
        t_eval=t_arr,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    return sol.t, sol.y[0], sol.y[1]
