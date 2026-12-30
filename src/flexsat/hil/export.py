from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from flexsat.control.input_shaping import InputShaper
from flexsat.control.pd_notch import (
    BiquadCoeffs,
    PDNotchController,
    design_lowpass_biquad,
    design_notch_biquad,
)
from flexsat.hil.protocol import COMMAND_SYNC, Q24_SHIFT, SENSOR_SYNC, encode_q8_24


@dataclass(frozen=True, slots=True)
class BiquadStageExport:
    name: str
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float

    def to_q8_24(self) -> dict[str, int]:
        return {
            "b0": encode_q8_24(self.b0, saturate=False),
            "b1": encode_q8_24(self.b1, saturate=False),
            "b2": encode_q8_24(self.b2, saturate=False),
            "a1": encode_q8_24(self.a1, saturate=False),
            "a2": encode_q8_24(self.a2, saturate=False),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "float64": {
                "b0": self.b0,
                "b1": self.b1,
                "b2": self.b2,
                "a1": self.a1,
                "a2": self.a2,
            },
            "q8_24": self.to_q8_24(),
        }


@dataclass(frozen=True, slots=True)
class ControllerManifest:
    name: str
    dt_ctrl_s: float
    kp: float
    kd: float
    torque_limit_nm: float
    biquads: tuple[BiquadStageExport, ...]
    shaper_amplitudes: tuple[float, ...] = ()
    shaper_times_s: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "wire_protocol": {
                "sensor_sync_hex": SENSOR_SYNC.hex().upper(),
                "command_sync_hex": COMMAND_SYNC.hex().upper(),
                "crc16_poly": "0x1021",
                "crc16_init": "0xFFFF",
                "fixed_point_format": "Q8.24",
                "q_shift": Q24_SHIFT,
            },
            "dt_ctrl_s": self.dt_ctrl_s,
            "gains_float64": {
                "kp": self.kp,
                "kd": self.kd,
                "torque_limit_nm": self.torque_limit_nm,
            },
            "gains_q8_24": {
                "kp": encode_q8_24(self.kp, saturate=True),
                "kd": encode_q8_24(self.kd, saturate=True),
                "torque_limit_nm": encode_q8_24(self.torque_limit_nm, saturate=True),
            },
            "biquads": [stage.to_dict() for stage in self.biquads],
            "input_shaper": {
                "amplitudes": list(self.shaper_amplitudes),
                "times_s": list(self.shaper_times_s),
            },
        }


def _stage_from_coeffs(name: str, coeffs: BiquadCoeffs) -> BiquadStageExport:
    return BiquadStageExport(
        name=name,
        b0=coeffs.b0,
        b1=coeffs.b1,
        b2=coeffs.b2,
        a1=coeffs.a1,
        a2=coeffs.a2,
    )


def export_pd_notch_manifest(
    name: str,
    controller: PDNotchController,
    torque_limit_nm: float,
    shaper: InputShaper | None = None,
) -> ControllerManifest:
    if not (math.isfinite(torque_limit_nm) and torque_limit_nm > 0.0):
        raise ValueError("torque_limit_nm must be finite and > 0.")

    stages: list[BiquadStageExport] = []
    for idx, spec in enumerate(controller.notches):
        c = design_notch_biquad(spec, controller.dt)
        stages.append(_stage_from_coeffs(f"notch_{idx + 1}", c))
    if controller.lowpass_omega is not None:
        c_lp = design_lowpass_biquad(controller.lowpass_omega, controller.dt, controller.lowpass_zeta)
        stages.append(_stage_from_coeffs("lowpass", c_lp))

    amps = () if shaper is None else tuple(float(a) for a in shaper.amplitudes)
    times = () if shaper is None else tuple(float(t) for t in shaper.times)

    return ControllerManifest(
        name=name,
        dt_ctrl_s=controller.dt,
        kp=controller.kp,
        kd=controller.kd,
        torque_limit_nm=float(torque_limit_nm),
        biquads=tuple(stages),
        shaper_amplitudes=amps,
        shaper_times_s=times,
    )


def write_manifest_json(manifest: ControllerManifest, path: Path | str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out_path


def render_c_header(
    manifest: ControllerManifest,
    guard: str = "FLEXSAT_CONTROLLER_PARAMS_H",
) -> str:
    lines = [
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        "",
        f"// Auto-generated from FlexSat controller manifest: {manifest.name}",
        f"static constexpr double   FLEXSAT_DT_CTRL_S      = {manifest.dt_ctrl_s:.17g};",
        f"static constexpr double   FLEXSAT_KP             = {manifest.kp:.17g};",
        f"static constexpr double   FLEXSAT_KD             = {manifest.kd:.17g};",
        f"static constexpr double   FLEXSAT_TORQUE_LIMIT   = {manifest.torque_limit_nm:.17g};",
        f"static constexpr uint16_t FLEXSAT_CRC16_POLY     = 0x1021u;",
        f"static constexpr uint16_t FLEXSAT_CRC16_INIT     = 0xFFFFu;",
        f"static constexpr int      FLEXSAT_NUM_BIQUADS    = {len(manifest.biquads)};",
        "",
        "typedef struct {",
        "    double b0, b1, b2, a1, a2;",
        "} FlexSatBiquadCoeffs;",
        "",
    ]
    if manifest.biquads:
        lines.append(f"static constexpr FlexSatBiquadCoeffs FLEXSAT_BIQUADS[{len(manifest.biquads)}] = {{")
        for st in manifest.biquads:
            lines.append(
                f"    {{{st.b0:.17g}, {st.b1:.17g}, {st.b2:.17g}, {st.a1:.17g}, {st.a2:.17g}}}, // {st.name}"
            )
        lines.append("};")
    if manifest.shaper_amplitudes:
        n_imp = len(manifest.shaper_amplitudes)
        amps_str = ", ".join(f"{a:.17g}" for a in manifest.shaper_amplitudes)
        times_str = ", ".join(f"{t:.17g}" for t in manifest.shaper_times_s)
        lines += [
            "",
            f"static constexpr int    FLEXSAT_SHAPER_LEN       = {n_imp};",
            f"static constexpr double FLEXSAT_SHAPER_AMPS[{n_imp}]   = {{{amps_str}}};",
            f"static constexpr double FLEXSAT_SHAPER_TIMES[{n_imp}]  = {{{times_str}}};",
        ]
    lines += ["", f"#endif // {guard}", ""]
    return "\n".join(lines)


def _fmt_sv_int32(val: int) -> str:
    sign = "-" if val < 0 else ""
    return f"{sign}32'sd{abs(val)}"


def render_verilog_params(manifest: ControllerManifest) -> str:
    lines = [
        f"// Auto-generated Q8.24 fixed-point parameters for FlexSat-HIL FPGA: {manifest.name}",
        f"localparam integer Q_SHIFT              = {Q24_SHIFT};",
        "localparam [15:0]  CRC16_POLY           = 16'h1021;",
        "localparam [15:0]  CRC16_INIT           = 16'hFFFF;",
        "localparam [7:0]   SENSOR_SYNC_0        = 8'hAA;",
        "localparam [7:0]   SENSOR_SYNC_1        = 8'h55;",
        "localparam [7:0]   COMMAND_SYNC_0       = 8'h55;",
        "localparam [7:0]   COMMAND_SYNC_1       = 8'hAA;",
        f"localparam signed [31:0] KP_Q8_24       = {_fmt_sv_int32(encode_q8_24(manifest.kp, saturate=True))};",
        f"localparam signed [31:0] KD_Q8_24       = {_fmt_sv_int32(encode_q8_24(manifest.kd, saturate=True))};",
        f"localparam signed [31:0] U_MAX_Q8_24    = {_fmt_sv_int32(encode_q8_24(manifest.torque_limit_nm, saturate=True))};",
        f"localparam integer NUM_BIQUADS          = {len(manifest.biquads)};",
        "",
    ]
    for idx, st in enumerate(manifest.biquads):
        q = st.to_q8_24()
        prefix = f"BQ{idx}"
        lines += [
            f"// Stage {idx}: {st.name}",
            f"localparam signed [31:0] {prefix}_B0_Q8_24 = {_fmt_sv_int32(q['b0'])};",
            f"localparam signed [31:0] {prefix}_B1_Q8_24 = {_fmt_sv_int32(q['b1'])};",
            f"localparam signed [31:0] {prefix}_B2_Q8_24 = {_fmt_sv_int32(q['b2'])};",
            f"localparam signed [31:0] {prefix}_A1_Q8_24 = {_fmt_sv_int32(q['a1'])};",
            f"localparam signed [31:0] {prefix}_A2_Q8_24 = {_fmt_sv_int32(q['a2'])};",
            "",
        ]
    return "\n".join(lines)
