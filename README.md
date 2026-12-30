# FlexSat

**Flexible-Spacecraft Attitude Control with Input Shaping, Active Damping, and SIL/HIL Validation**

FlexSat is a verified, first-principles Python GNC framework for modeling, analyzing, and controlling spacecraft with flexible solar appendages. Every dynamics and control layer is cross-checked against analytical solutions, SciPy, or exact conservation laws across **99 automated tests**.

---

## Architecture

```text
src/flexsat/
├── vibration/     # Phase 1: 1-DOF, generalized modal analysis, N-mass chains, lumped Euler-Bernoulli beam
├── attitude/      # Phase 2-3: SO(3), Hamilton scalar-last quaternions, kinematics, Euler rigid body,
│                  #            reaction wheels (lag/sat/momentum), quaternion PD slew control
├── flexible/      # Phase 4: Hybrid rigid-elastic state-space, exact ZOH, pole-zero interlacing,
│                  #          FRD loop margins, gyro/wheel/delay closed-loop simulator
├── control/       # Phase 5: PD + Notch/LP, ZV/ZVD/EI input shaping, PPF & bandpass active damping,
│                  #          discrete LQG + modal Kalman observer, Monte Carlo robustness engine
└── hil/           # Phase 6: CRC-16 binary protocol (float64 & Q8.24), Loopback/Serial transports,
                   #          1 kHz / 200 Hz multi-rate runner, fault injection, delay sweep, C/Verilog export
```

Supporting documentation:
- [docs/notation.md](docs/notation.md) — Canonical symbols, SI units, quaternion/frame conventions, hybrid-coordinate signs, and HIL wire contract.
- [docs/bug_log.md](docs/bug_log.md) — Root-cause log of numerical & physics bugs with linked regression tests.
- [docs/report.md](docs/report.md) — Technical report summarizing benchmark physics, controller trade-offs, Monte Carlo robustness, and HIL validation.

---

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
```

*(For live USB-serial hardware HIL with `FlexSat-HIL`, install the optional serial extra: `pip install -e ".[dev,hil]`.)*

### Demo & Validation Scripts

```powershell
# Phase 1: 5-mass chain modal analysis & direct vs. modal verification
python scripts/modal_demo.py

# Phase 3: 3-axis 90-deg rigid-body slew with reaction wheels & momentum conservation
python scripts/slew_demo.py

# Phase 4: Flexible spacecraft Bode plot (pole-zero interlacing) & Mode-2 spillover demo
python scripts/flexible_demo.py

# Phase 5: 4-controller benchmark + 30-trial Monte Carlo (omega +/-20%, varied zeta, unmodeled Mode 3)
python scripts/controller_comparison.py

# Phase 6: 1 kHz / 200 Hz SIL/HIL validation, fault injection, Q8.24 parity & delay-margin sweep
python scripts/hil_validation.py --mode loopback --fmt float64
```

---

## Benchmark Summary (3-Mode Truth Plant, 2-Mode Design Model)

| Controller | $T_s$ (s) | Res. $\|\eta\|$ | RMS (") | GM (dB) | PM (deg) | DM (ms) | MC Stable (30 trials) | MC p95 RMS (") |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PD + Notch** | `10.12` | `8.01e-05` | `11.65` | `8.2` | `23.9` | `52.8` | `100.0%` | `14.50` |
| **EI + PD+Notch** | `10.43` | `7.23e-05` | `13.69` | `8.2` | `23.9` | `52.8` | `100.0%` | `16.25` |
| **Active Damping** | `18.41` | `2.62e-04` | `139.37` | `10.1` | `29.2` | `66.6` | `100.0%` | `141.78` |
| **LQG + Kalman** | `15.67` | `3.64e-04` | `36.41` | `4.4` | `17.6` | `15.1` | `100.0%` | `38.20` |

---

## Companion Hardware Repo (`FlexSat-HIL`)

`FlexSat` is designed to be imported directly by **`FlexSat-HIL`** (`pip install -e "../FlexSat[hil]"`) to benchmark real embedded targets against the identical 1 kHz plant, fault suite, and delay-margin sweep:

```powershell
# Teensy 4.1 (Cortex-M7 float64 FPU over USB HS CDC)
python scripts/hil_validation.py --mode serial --port COM5 --baud 921600 --fmt float64

# Sipeed Tang Primer 20K (Gowin GW2A-LV18 fixed-point Q8.24 RTL over UART)
python scripts/hil_validation.py --mode serial --port COM6 --baud 921600 --fmt q8_24
```

Use `flexsat.hil.export_pd_notch_manifest`, `render_c_header`, and `render_verilog_params` to export exact matching gains and biquad coefficients for both hardware targets.
