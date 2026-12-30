from collections.abc import Callable
from dataclasses import dataclass
import importlib
import math
import struct
import time
from typing import Any, Literal, Protocol
import numpy as np

WireFormat   = Literal["float64", "q8_24"]
SENSOR_SYNC  = b"\xAA\x55"
COMMAND_SYNC = b"\x55\xAA"

Q24_SHIFT = 24
Q24_SCALE = float(1 << Q24_SHIFT)
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

_SENSOR_STRUCTS  = {"float64": struct.Struct("<2sII3dH"), "q8_24": struct.Struct("<2sII3iH")}
_COMMAND_STRUCTS = {"float64": struct.Struct("<2sIdIH"),  "q8_24": struct.Struct("<2sIiIH")}
_CRC_STRUCT      = struct.Struct("<H")


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def encode_q8_24(value: float, saturate: bool = True) -> int:
    if not math.isfinite(value):
        raise ValueError("Q8.24 value must be finite.")
    raw = int(round(value * Q24_SCALE))
    if raw < INT32_MIN or raw > INT32_MAX:
        if not saturate:
            raise ValueError("Value exceeds signed Q8.24 range [-128, +128).")
        raw = max(INT32_MIN, min(INT32_MAX, raw))
    return raw


def decode_q8_24(raw: int) -> float:
    if raw < INT32_MIN or raw > INT32_MAX:
        raise ValueError("raw must fit in signed int32.")
    return float(raw) / Q24_SCALE


def sensor_frame_size(fmt: WireFormat = "float64") -> int:
    if fmt not in _SENSOR_STRUCTS: raise ValueError
    return _SENSOR_STRUCTS[fmt].size + _CRC_STRUCT.size


def command_frame_size(fmt: WireFormat = "float64") -> int:
    if fmt not in _COMMAND_STRUCTS: raise ValueError
    return _COMMAND_STRUCTS[fmt].size + _CRC_STRUCT.size


@dataclass(frozen=True, slots=True) 
class SensorPacket:
    seq:           int
    t_us:          int
    theta_rad:     float
    rate_rad_s:    float
    theta_ref_rad: float
    flags:         int = 0

    def __post_init__(self) -> None:
        if not (0 <= self.seq <= 0xFFFFFFFF and 0 <= self.t_us <= 0xFFFFFFFF and 0 <= self.flags <= 0xFFFF):
            raise ValueError("SensorPacket integer fields out of unsigned wire range.")
        if not all(math.isfinite(v) for v in (self.theta_rad, self.rate_rad_s, self.theta_ref_rad)):
            raise ValueError("SensorPacket float fields must be finite.")


@dataclass(frozen=True, slots=True)
class CommandPacket:
    seq:      int
    u_cmd_nm: float
    exec_us:  int = 0
    status:   int = 0

    def __post_init__(self) -> None:
        if not (0 <= self.seq <= 0xFFFFFFFF and 0 <= self.exec_us <= 0xFFFFFFFF and 0 <= self.status <= 0xFFFF):
            raise ValueError("CommandPacket integer fields out of unsigned wire range.")
        if not math.isfinite(self.u_cmd_nm):
            raise ValueError("CommandPacket u_cmd_nm must be finite.")


def pack_sensor_packet(pkt: SensorPacket, fmt: WireFormat = "float64") -> bytes:
    if fmt not in _SENSOR_STRUCTS: raise ValueError
    st = _SENSOR_STRUCTS[fmt]
    if fmt == "float64":
        payload = st.pack(SENSOR_SYNC, pkt.seq, pkt.t_us,
                          pkt.theta_rad, pkt.rate_rad_s, pkt.theta_ref_rad, pkt.flags)
    else:
        payload = st.pack(SENSOR_SYNC, pkt.seq, pkt.t_us,
                          encode_q8_24(pkt.theta_rad), encode_q8_24(pkt.rate_rad_s),
                          encode_q8_24(pkt.theta_ref_rad), pkt.flags)
    return payload + _CRC_STRUCT.pack(crc16_ccitt(payload))


def unpack_sensor_packet(frame: bytes, fmt: WireFormat = "float64") -> SensorPacket:
    expected = sensor_frame_size(fmt)
    if len(frame) != expected:
        raise ValueError(f"Expected {expected} bytes, got {len(frame)}.")
    payload = frame[:-2]
    (rx_crc,) = _CRC_STRUCT.unpack(frame[-2:])
    if crc16_ccitt(payload) != rx_crc:
        raise ValueError("SensorPacket CRC-16 mismatch.")

    sync, seq, t_us, v_th, v_rt, v_ref, flags = _SENSOR_STRUCTS[fmt].unpack(payload)
    if sync != SENSOR_SYNC:
        raise ValueError("Invalid SensorPacket sync header.")
    if fmt == "q8_24":
        v_th, v_rt, v_ref = decode_q8_24(v_th), decode_q8_24(v_rt), decode_q8_24(v_ref)
    return SensorPacket(seq=seq, t_us=t_us, theta_rad=v_th, rate_rad_s=v_rt,
                        theta_ref_rad=v_ref, flags=flags)


def pack_command_packet(pkt: CommandPacket, fmt: WireFormat = "float64") -> bytes:
    if fmt not in _COMMAND_STRUCTS: raise ValueError
    st = _COMMAND_STRUCTS[fmt]
    if fmt == "float64":
        payload = st.pack(COMMAND_SYNC, pkt.seq, pkt.u_cmd_nm, pkt.exec_us, pkt.status)
    else:
        payload = st.pack(COMMAND_SYNC, pkt.seq, encode_q8_24(pkt.u_cmd_nm), pkt.exec_us, pkt.status)
    return payload + _CRC_STRUCT.pack(crc16_ccitt(payload))


def unpack_command_packet(frame: bytes, fmt: WireFormat = "float64") -> CommandPacket:
    expected = command_frame_size(fmt)
    if len(frame) != expected:
        raise ValueError(f"Expected {expected} bytes, got {len(frame)}.")
    payload = frame[:-2]
    (rx_crc,) = _CRC_STRUCT.unpack(frame[-2:])
    if crc16_ccitt(payload) != rx_crc:
        raise ValueError("CommandPacket CRC-16 mismatch.")

    sync, seq, v_u, exec_us, status = _COMMAND_STRUCTS[fmt].unpack(payload)
    if sync != COMMAND_SYNC:
        raise ValueError("Invalid CommandPacket sync header.")
    if fmt == "q8_24":
        v_u = decode_q8_24(v_u)
    return CommandPacket(seq=seq, u_cmd_nm=v_u, exec_us=exec_us, status=status)


class HILTransport(Protocol):
    def exchange(self, pkt: SensorPacket) -> tuple[CommandPacket, float]: ...
    def reset(self) -> None: ...
    def close(self) -> None: ...


class LoopbackTransport:
    """In-process byte-framed loopback transport exercising pack/unpack + CRC-16."""
    def __init__(
        self,
        controller_fn: Callable[[float, float, float], float],
        fmt: WireFormat = "float64",
        simulated_rtt_s: float = 0.0,
        rtt_jitter_std_s: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        if fmt not in _SENSOR_STRUCTS:
            raise ValueError(f"Unsupported wire format: {fmt!r}")
        if not (math.isfinite(simulated_rtt_s) and simulated_rtt_s >= 0.0):
            raise ValueError("simulated_rtt_s must be finite and >= 0.")
        if not (math.isfinite(rtt_jitter_std_s) and rtt_jitter_std_s >= 0.0):
            raise ValueError("rtt_jitter_std_s must be finite and >= 0.")
        self.controller_fn    = controller_fn
        self.fmt: WireFormat  = fmt
        self.simulated_rtt_s  = float(simulated_rtt_s)
        self.rtt_jitter_std_s = float(rtt_jitter_std_s)
        self._rng             = np.random.default_rng(0) if rng is None else rng

    def reset(self) -> None:
        reset_fn = getattr(self.controller_fn, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def close(self) -> None:
        return None

    def exchange(self, pkt: SensorPacket) -> tuple[CommandPacket, float]:
        t_start = time.perf_counter_ns()
        tx_bytes = pack_sensor_packet(pkt, self.fmt)
        rx_pkt   = unpack_sensor_packet(tx_bytes, self.fmt)
        if hasattr(self.controller_fn, "theta_ref"):
            setattr(self.controller_fn, "theta_ref", rx_pkt.theta_ref_rad)
        elif hasattr(self.controller_fn, "theta_target"):
            setattr(self.controller_fn, "theta_target", rx_pkt.theta_ref_rad)
        t_c0   = time.perf_counter_ns()
        u_cmd  = float(self.controller_fn(rx_pkt.t_us * 1e-6, rx_pkt.theta_rad, rx_pkt.rate_rad_s))
        t_c1   = time.perf_counter_ns()
        exec_us = max(0, int((t_c1 - t_c0) // 1000))
        cmd_tx   = pack_command_packet(CommandPacket(seq=rx_pkt.seq, u_cmd_nm=u_cmd, exec_us=exec_us), self.fmt)
        cmd_rx   = unpack_command_packet(cmd_tx, self.fmt)
        t_end    = time.perf_counter_ns()

        measured_rtt = (t_end - t_start) * 1e-9
        extra_rtt    = self.simulated_rtt_s
        if self.rtt_jitter_std_s > 0.0:
            extra_rtt = max(0.0, extra_rtt + float(self._rng.normal(0.0, self.rtt_jitter_std_s)))
        return (cmd_rx, measured_rtt + extra_rtt)


class SerialTransport:
    def __init__(
        self,
        port: str,
        baudrate: int = 921600,
        fmt: WireFormat = "float64",
        timeout_s: float = 0.05,
    ) -> None:
        if fmt not in _SENSOR_STRUCTS:
            raise ValueError(f"Unsupported wire format: {fmt!r}")
        if not isinstance(baudrate, int) or isinstance(baudrate, bool) or baudrate <= 0:
            raise ValueError("baudrate must be a positive integer.")
        if not (math.isfinite(timeout_s) and timeout_s > 0.0):
            raise ValueError("timeout_s must be finite and > 0.")
        try:
            serial_mod: Any = importlib.import_module("serial")
        except ImportError as exc:
            raise ImportError("SerialTransport requires pyserial (pip install pyserial).") from exc
        self._ser: Any       = serial_mod.Serial(port=port, baudrate=baudrate, timeout=timeout_s)
        self.fmt: WireFormat = fmt
        self._rx_len   = command_frame_size(fmt)

    def reset(self) -> None:
        self._ser.reset_input_buffer()
        self._ser.reset_output_buffer()

    def close(self) -> None:
        if self._ser.is_open:
            self._ser.close()

    def exchange(self, pkt: SensorPacket) -> tuple[CommandPacket, float]:
        tx_bytes = pack_sensor_packet(pkt, self.fmt)
        t0 = time.perf_counter()
        self._ser.write(tx_bytes)
        rx_bytes = bytes(self._ser.read(self._rx_len))
        rtt_s    = time.perf_counter() - t0
        if len(rx_bytes) != self._rx_len:
            raise TimeoutError(f"HIL serial timeout: expected {self._rx_len} bytes, got {len(rx_bytes)}.")
        cmd = unpack_command_packet(rx_bytes, self.fmt)
        if cmd.seq != pkt.seq:
            raise ValueError(f"Sequence mismatch: sent {pkt.seq}, received {cmd.seq}.")
        return (cmd, rtt_s)