# FlexSat — Technical Engineering Report

**Project:** Flexible-Spacecraft Attitude Control with Input Shaping, Active Damping, and SIL/HIL Validation  
**Package:** `flexsat` (Python 3.13, NumPy, SciPy, python-control, Matplotlib, Pytest)  
**Test Suite:** 99 automated unit & physics verification tests (`tests/`)

---

## 1. Executive Summary

FlexSat models, verifies, and controls a flexible spacecraft with large cantilevered solar arrays from first principles. Every dynamics and control layer was verified against an analytical closed-form reference, SciPy cross-check, or conservation law before building the next layer on top of it (see [notation.md](notation.md) and [bug_log.md](bug_log.md)).

Key verified outcomes:
1. **Structural Modal Analysis (Phase 1):** Lumped cantilever beam modes converge cleanly to Euler–Bernoulli analytical roots; mass-normalized modal coordinates match direct $M\ddot{x} + C\dot{x} + Kx = f$ integration to $3.68 \times 10^{-11}\text{ m}$ ($\|\Phi^T M\Phi - I\|_\infty = 6.66 \times 10^{-16}$).
2. **3-Axis Rigid-Body Attitude Dynamics & Control (Phases 2–3):** Singularity-free scalar-last Hamilton quaternion kinematics + Euler's equations + reaction wheels with lag, torque saturation, and momentum limits achieve a 90° 3-axis slew to `0.164 arcsec` final error while conserving inertial angular momentum $H_{\mathcal{I}}$ to $4.66 \times 10^{-15}\text{ N}\cdot\text{m}\cdot\text{s}$ and unit quaternion norm to $5.66 \times 10^{-15}$.
3. **Single-Axis Flexible Benchmark Plant (Phase 4):** Two 4 m cantilevered solar wings mounted on a $15\text{ kg}\cdot\text{m}^2$ rigid hub create an **85% inertia drop** ($J = 105.89 \to J_r = 15.84\text{ kg}\cdot\text{m}^2$, $+16.5\text{ dB}$ high-frequency gain boost), strict collocated pole-zero interlacing, and live **3.2 Hz Mode-2 control spillover instability** under rigid-body PD with actuator lag and sensor delay.
4. **4-Controller Benchmark & Monte Carlo Robustness (Phase 5):** All four controllers (`PD + Notch`, `EI + PD+Notch`, `Active Damping`, `LQG + Kalman`) designed strictly on a **2-mode design model** and tested against a **3-mode truth plant** (unmodeled Mode 3, 30 ms wheel lag, 20 ms sensor delay, gyro noise + quantization) achieve **100% stability across 30 Monte Carlo trials** with $\pm 20\%$ modal frequency uncertainty and $\zeta \in [0.002, 0.02]$.
5. **Multi-Rate SIL/HIL Bridge & Export Layer (Phase 6):** A 1 kHz plant / 200 Hz controller runner communicating over a CRC-16-CCITT binary protocol (`float64` + `Q8.24` fixed-point) verifies gyro-dropout, wheel-authority, and mid-slew frequency-shift faults, validates empirical vs. analytical delay margins, and exports bit-exact C and Verilog parameter headers for the companion **FlexSat-HIL** hardware benchmark (Teensy 4.1 + Tang Primer 20K FPGA).

---

## 2. Benchmark Flexible Spacecraft Physics

Derived automatically from the Phase 1 lumped Euler–Bernoulli beam solver (`build_params_from_cantilever_wings`, 2 symmetric wings, $L = 4.0\text{ m}$, $m_w = 6.0\text{ kg}$, $EI = 250\text{ N}\cdot\text{m}^2$, $r_{\text{hub}} = 0.5\text{ m}$, $J_{\text{hub}} = 15.0\text{ kg}\cdot\text{m}^2$, $\zeta = 0.005$):

- **Total rigid inertia:** $J = 105.89\text{ kg}\cdot\text{m}^2$
- **Residual hub inertia ($J_r = J - \sum \delta_i^2$):** $15.84\text{ kg}\cdot\text{m}^2$ (**85% inertia drop / $+16.5\text{ dB}$** above Mode 1)
- **Collocated pole-zero interlacing:** Strictly satisfied ($\omega_{z1} < \omega_{p1} < \omega_{z2} < \omega_{p2} < \omega_{z3} < \omega_{p3}$)

| Mode | Cantilever Zero $\omega_{zi}$ | Free-Free Pole $\omega_{pi}$ | Role in Benchmark |
| :--- | :---: | :---: | :--- |
| Mode 1 | `2.841 rad/s` (`0.452 Hz`) | `6.362 rad/s` (`1.013 Hz`) | Primary flexible mode (phase-stabilized / shaped / damped) |
| Mode 2 | `17.878 rad/s` (`2.845 Hz`) | `20.127 rad/s` (`3.203 Hz`) | Spillover-critical mode (gain-stabilized via notch + roll-off) |
| Mode 3 | `50.233 rad/s` (`7.995 Hz`) | `51.533 rad/s` (`8.202 Hz`) | **Unmodeled in all 4 controllers** (truth-plant spillover test) |

---

## 3. Controller Comparison & Monte Carlo Robustness (Phase 5)

**Evaluation Setup (`scripts/controller_comparison.py`):**
- 10° slew on the 3-mode truth plant (`dt = 5 ms`, `30 s` horizon, tail window `18–30 s`, settling band `±0.1°`)
- Reaction wheel: $u_{\max} = 2.0\text{ N}\cdot\text{m}$, $h_{\max} = 20.0\text{ N}\cdot\text{m}\cdot\text{s}$, $\tau_w = 30\text{ ms}$
- Gyro + angle path: $\sigma_g = 10^{-4}\text{ rad/s}$, quantization $10^{-5}\text{ rad/s}$, loop delay $20\text{ ms}$
- Monte Carlo: 30 trials per controller with $\omega_i \sim \mathcal{U}(0.8, 1.2)\,\omega_{i,\text{nom}}$, $\zeta_i \sim \mathcal{U}(0.002, 0.02)$, unmodeled Mode 3

| Controller | $T_s$ (s) | Res. $\|\eta\|$ | RMS (") | Jitter (") | GM (dB) | PM (deg) | DM (ms) | Sat (%) | Max $h_w$ (N·m·s) | MC Stable | MC p95 RMS (") |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PD + Notch** | `10.12` | `8.01e-05` | `11.65` | `9.87` | `8.2` | `23.9` | `52.8` | `3.7` | `3.57` | **100.0%** | `14.50` |
| **EI + PD+Notch** | `10.43` | `7.23e-05` | `13.69` | `11.57` | `8.2` | `23.9` | `52.8` | `2.6` | `3.55` | **100.0%** | `16.25` |
| **Active Damping** | `18.41` | `2.62e-04` | `139.37` | `128.91` | `10.1` | `29.2` | `66.6` | `4.4` | `4.28` | **100.0%** | `141.78` |
| **LQG + Kalman** | `15.67` | `3.64e-04` | `36.41` | `24.93` | `4.4` | `17.6` | `15.1` | `3.4` | `3.58` | **100.0%** | `38.20` |

### Key Control Takeaways
1. **Asymmetric Mode-2 Notch Placement:** Centering the Mode-2 notch slightly below nominal (`0.92 * w_p2`, `zeta_den = 0.45`) attenuates downward $-20\%$ shifts while providing phase lead on upward $+20\%$ shifts, raising Monte Carlo stability from `86.7%` to `100.0%`.
2. **Extra-Insensitive (EI) Input Shaping:** Cuts peak transient Mode-1 deflection during the slew nearly in half (`-0.042` $\to$ `-0.026`), cuts torque saturation (`3.7%` $\to$ `2.6%`), and achieves the lowest residual modal amplitude (`7.23e-5`) with **zero loss of feedback stability margins** and only `+0.31 s` settling penalty.
3. **Active Damping (PPF + Bandpass Rate Damper):** Achieves the **highest stability margins** (`GM = 10.1 dB`, `PM = 29.2°`, `DM = 66.6 ms`) by replacing broadband derivative gain with frequency-selective Mode-1 damping.
4. **LQG + Modal Kalman Observer:** Demonstrates **Doyle's LQG margin loss** directly — overly aggressive modal `Q` weights caused a 1 Hz rail-to-rail limit cycle under 50 ms of unmodeled lag + delay; detuning the observer and modal weights recovered `100%` Monte Carlo stability with smaller margins (`GM = 4.4 dB`, `PM = 17.6°`, `DM = 15.1 ms`) than collocated classical designs.

---

## 4. Multi-Rate SIL/HIL Architecture & `FlexSat-HIL` Handoff (Phase 6)

`src/flexsat/hil/` provides the hardware-agnostic testbench contract shared with the companion **FlexSat-HIL** repository:

- **`protocol.py`:** Little-endian binary packet framing (`SensorPacket`, `CommandPacket`), CRC-16/CCITT-FALSE integrity checking, native `float64` framing (for Teensy 4.1 hardware FPU) and signed `int32` **Q8.24** fixed-point framing (for Tang Primer 20K FPGA RTL, $2^{-24} \approx 0.0123\text{ arcsec}$ resolution), plus `LoopbackTransport` and `SerialTransport`.
- **`runner.py`:** Multi-rate **1 kHz plant / 200 Hz controller** runner (`substeps = 5`), `FaultSchedule` fault injector (gyro dropout burst, 50% wheel torque degradation, mid-slew `-15%` modal frequency shift), and `sweep_hil_delay` empirical vs. analytical delay-margin verification.
- **`export.py`:** Deterministic export of controller gains, discrete biquad stages, and input-shaper impulses to JSON, C/C++ headers (`render_c_header` for Teensy 4.1), and Verilog `localparam` files (`render_verilog_params` in Q8.24 for Tang Primer 20K).

### Verified SIL/HIL Validation Results (`scripts/hil_validation.py`, 1 kHz / 200 Hz Loopback)

- **Delay-margin verification:** Analytical `52.7 ms` vs. Empirical `50.0 ms` (10 ms grid: stable at `50 ms`, unstable at `60 ms`, bracketing the linear prediction cleanly).
- **Q8.24 fixed-point wire parity:** $\max |\theta_{\text{float64}} - \theta_{\text{Q8.24}}| = 0.0399\text{ arcsec}$ across the full 10° slew.
- **Packet RTT (loopback `float64`):** median `84.7 µs`, p95 `88.9 µs` (`< 2%` of the `5000 µs` 200 Hz frame budget).

| Fault Scenario | Stable | $T_s$ (s) | Res. $\|\eta\|$ | RMS (") | Max $\|u_{\text{act}}\|$ (N·m) | Max $\|h_w\|$ (N·m·s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** | `True` | `10.12` | `8.02e-05` | `15.08` | `2.00` | `3.58` |
| **Gyro Dropout (`3.0–3.3 s`, freeze)** | `True` | `10.25` | `8.07e-05` | `15.52` | `2.00` | `3.58` |
| **Wheel 50% Torque (`0.0–4.0 s`)** | `True` | `11.18` | `7.52e-05` | `23.94` | `1.00` | `3.27` |
| **Mid-Slew Freq Shift (`-15%` at `4.0 s`)** | `True` | `10.10` | `2.63e-04` | `14.04` | `2.00` | `3.58` |

---

## 5. Verification & Bug Log Highlights

All non-trivial numerical and dynamical defects discovered during development were documented with root causes and regression tests in [bug_log.md](bug_log.md), including:
- `RK45` dense-output torque overshoot on lagged reaction-wheel saturation corners (`reaction_wheels.py`).
- `ss2tf` polynomial cancellation in `python-control` on 12-state discrete LQG loops near $z = 1$, solved via direct FRD evaluation in `compute_loop_margins` (`frequency.py`).
- Exact $(n_x + 2)$-state augmented discrete LQG compensator formulation when a post-control low-pass biquad feeds back into the Kalman predictor (`lqg.py`).
