from dataclasses import dataclass
import math
import control as ct
import numpy as np
from numpy.typing import ArrayLike

from flexsat.flexible.hybrid_model import (
    FlexibleSpacecraftParams,
    StateSpaceModel,
    build_hybrid_state_space,
)


@dataclass(frozen=True, slots=True)
class PoleZeroAnalysis:
    poles: np.ndarray
    zeros: np.ndarray
    flexible_zero_freqs: np.ndarray
    flexible_pole_freqs: np.ndarray
    interlacing_ok: bool


@dataclass(frozen=True, slots=True)
class StabilityMargins:
    gm: float
    gm_db: float
    pm_deg: float
    w_pc: float
    w_gc: float
    delay_margin_s: float


def to_control_ss(model: StateSpaceModel, output: str = "angle") -> ct.StateSpace:
    if output == "angle":
        c_row = model.c[0:1, :]
        d_row = model.d[0:1, :]
    elif output == "rate":
        c_row = model.c[1:2, :]
        d_row = model.d[1:2, :]
    else:
        raise ValueError("output must be 'angle' or 'rate'.")

    if model.dt is None:
        return ct.StateSpace(model.a, model.b, c_row, d_row)
    return ct.StateSpace(model.a, model.b, c_row, d_row, model.dt)


def analyze_poles_and_zeros(params: FlexibleSpacecraftParams) -> PoleZeroAnalysis:
    ss_c = build_hybrid_state_space(params)
    sys = to_control_ss(ss_c, output="angle")

    poles = np.asarray(ct.poles(sys), dtype=complex)
    zeros = np.asarray(ct.zeros(sys), dtype=complex)
    flex_p = np.sort(np.abs(poles[np.imag(poles) > 1e-8]))
    flex_z = np.sort(np.abs(zeros[np.imag(zeros) > 1e-8]))
    m = params.n_modes
    interlacing = (flex_z.size == m) and (flex_p.size == m)
    if interlacing:
        interlacing = bool(flex_z[0] > 0.0 and np.all(flex_z < flex_p))
        if m > 1:
            interlacing = bool(interlacing and np.all(flex_p[:-1] < flex_z[1:]))

    return PoleZeroAnalysis(
        poles=poles,
        zeros=zeros,
        flexible_zero_freqs=flex_z,
        flexible_pole_freqs=flex_p,
        interlacing_ok=interlacing,
    )


def eval_rigid_frf(inertia: float, omega_rad: ArrayLike) -> np.ndarray:
    if not (math.isfinite(inertia) and inertia > 0.0):
        raise ValueError("inertia must be finite and strictly positive.")
    w = np.asarray(omega_rad, dtype=float)
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise ValueError("omega_rad must be a non-empty 1D array of positive frequencies.")
    s = 1j * w
    return 1.0 / (inertia * (s**2))


def eval_flexible_frf(params: FlexibleSpacecraftParams, omega_rad: ArrayLike) -> np.ndarray:
    w = np.asarray(omega_rad, dtype=float)
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise ValueError("omega_rad must be a non-empty 1D array of positive frequencies.")

    s = 1j * w
    s_sq = s**2
    j_eff = np.full(w.shape, complex(params.inertia), dtype=complex)
    for i in range(params.n_modes):
        wi = float(params.omega[i])
        zi = float(params.zeta[i])
        di = float(params.delta[i])
        j_eff = j_eff - (di * di * s_sq) / (s_sq + 2.0 * zi * wi * s + wi * wi)

    return 1.0 / (s_sq * j_eff)


def bode_mag_db_phase_deg(
    frf: ArrayLike,
    ref_start_phase_deg: float = -180.0,
) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(frf, dtype=complex)
    if h.ndim != 1 or h.size == 0:
        raise ValueError("frf must be a non-empty 1D complex array.")

    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-300))
    phase_deg = np.degrees(np.unwrap(np.angle(h)))
    shift = 360.0 * round((ref_start_phase_deg - float(phase_deg[0])) / 360.0)
    phase_deg = phase_deg + shift
    return mag_db, phase_deg


def compute_loop_margins(
    loop_sys: ct.LTI,
    omega_grid: ArrayLike | None = None,
    delay_s: float = 0.0,
) -> StabilityMargins:
    """Compute gain, phase, and delay margins (evaluating directly in FRD for DT or delayed loops)."""
    if not (math.isfinite(delay_s) and delay_s >= 0.0):
        raise ValueError("delay_s must be finite and non-negative.")

    use_frd = bool(loop_sys.isdtime()) or (omega_grid is not None) or (delay_s > 0.0)
    if use_frd:
        if omega_grid is None:
            if loop_sys.isdtime():
                if not isinstance(loop_sys.dt, (int, float)) or isinstance(loop_sys.dt, bool) or loop_sys.dt <= 0.0:
                    raise ValueError("Discrete-time loop_sys must have a positive numeric dt.")
                w_max = 0.99 * math.pi / float(loop_sys.dt)
            else:
                w_max = 1e3
            w_arr = np.logspace(-2, math.log10(w_max), 4000)
        else:
            w_arr = np.asarray(omega_grid, dtype=float)
            if w_arr.ndim != 1 or w_arr.size < 2 or not np.all(np.isfinite(w_arr)) or np.any(w_arr <= 0.0):
                raise ValueError("omega_grid must be a 1D array of >= 2 positive frequencies.")

        resp = loop_sys.frequency_response(w_arr)
        h = np.asarray(resp.frdata, dtype=complex).ravel()
        if delay_s > 0.0:
            h = h * np.exp(-1j * w_arr * delay_s)

        gm, pm_deg, w_pc, w_gc = ct.margin(np.abs(h), np.degrees(np.angle(h)), w_arr)
    else:
        gm, pm_deg, w_pc, w_gc = ct.margin(loop_sys)

    gm_f = float(gm)
    pm_f = float(pm_deg)
    w_pc_f = float(w_pc)
    w_gc_f = float(w_gc)

    if math.isfinite(gm_f) and gm_f > 0.0:
        gm_db = 20.0 * math.log10(gm_f)
    elif math.isinf(gm_f):
        gm_db = math.inf
    else:
        gm_db = -math.inf

    if not math.isfinite(w_gc_f) or w_gc_f <= 0.0:
        delay_margin = math.inf
    elif pm_f <= 0.0:
        delay_margin = 0.0
    else:
        delay_margin = math.radians(pm_f) / w_gc_f

    return StabilityMargins(
        gm=gm_f,
        gm_db=gm_db,
        pm_deg=pm_f,
        w_pc=w_pc_f,
        w_gc=w_gc_f,
        delay_margin_s=delay_margin,
    )
