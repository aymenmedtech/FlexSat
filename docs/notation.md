# Mathematical Notation & Conventions (`flexsat`)

This document defines the canonical symbols, units, reference frames, and sign conventions used across `flexsat`. All code, docstrings, tests, and plots must adhere to these definitions.

---

## 1. Units

- **Internal Standard:** Strict **SI units** everywhere in core physics, dynamics, and control routines:
  - Length / Displacement: meters ($\text{m}$)
  - Mass: kilograms ($\text{kg}$)
  - Time: seconds ($\text{s}$)
  - Angle: radians ($\text{rad}$)
  - Angular velocity: radians per second ($\text{rad/s}$)
  - Force: newtons ($\text{N}$)
  - Torque: newton-meters ($\text{N}\cdot\text{m}$)
  - Moment of inertia: kilogram-meters squared ($\text{kg}\cdot\text{m}^2$)
- **Display Boundary Rule:** Convert angles and angular rates to degrees ($\text{deg}$), arcminutes ($\text{arcmin}$), or arcseconds ($\text{arcsec}$) **only** at I/O, logging, or plotting boundaries.

---

## 2. Vibration & Modal Variables (Phase 1)

- **Physical Coordinates:** $x \in \mathbb{R}^N$, governed by the second-order linear system:
  $$M\ddot{x} + C\dot{x} + Kx = f$$
  where:
  - $M \in \mathbb{R}^{N \times N}$ is the symmetric positive-definite mass matrix ($\text{kg}$).
  - $C \in \mathbb{R}^{N \times N}$ is the viscous damping matrix ($\text{N}\cdot\text{s/m}$).
  - $K \in \mathbb{R}^{N \times N}$ is the symmetric positive-semidefinite stiffness matrix ($\text{N/m}$).
  - $f \in \mathbb{R}^N$ is the external generalized force vector ($\text{N}$).
- **Modal Coordinates:** $\eta \in \mathbb{R}^m$ (where $m \le N$ is the number of retained modes), defined via the modal transformation $x = \Phi\eta$.
  - _Convention Note:_ Always use $\eta$ (never $q$) for modal coordinates from day one to prevent symbol collisions with attitude quaternions $q$ introduced in Phase 2.
- **Mode-Shape Matrix:** $\Phi \in \mathbb{R}^{N \times m}$, whose columns are mass-normalized eigenvectors satisfying:
  $$\Phi^T M \Phi = I_m$$
  $$\Phi^T K \Phi = \Omega^2 = \operatorname{diag}(\omega_1^2, \dots, \omega_m^2)$$
  where $\omega_i$ ($\text{rad/s}$) is the $i$-th undamped natural frequency.
- **Modal Damping:** Assuming proportional/modal damping, $\Phi^T C \Phi = 2\zeta\Omega$, where $\zeta = \operatorname{diag}(\zeta_1, \dots, \zeta_m)$ contains the dimensionless modal damping ratios.

---

## 3. Reference Frames & Quaternions (Phase 2)

> **Status:** Locked prior to Phase 2 implementation.

- **Reference Frames:**
  - $\mathcal{I}$: Inertial reference frame (e.g., ECI / J2000).
  - $\mathcal{B}$: Spacecraft body-fixed reference frame.
- **Rotation Matrix Direction (LOCKED — Body-to-Inertial):**
  - $R \equiv R_{\mathcal{I}\mathcal{B}} \in SO(3)$ maps vectors from Body to Inertial:
    $$v_{\mathcal{I}} = R_{\mathcal{I}\mathcal{B}}\, v_{\mathcal{B}}, \qquad v_{\mathcal{B}} = R_{\mathcal{I}\mathcal{B}}^T\, v_{\mathcal{I}}$$
  - Columns of $R_{\mathcal{I}\mathcal{B}}$ are the body-frame basis axes expressed in $\mathcal{I}$.
- **Quaternion Convention (LOCKED — Hamilton, Scalar-Last):**
  - Storage order: $q = [x, y, z, w]^T = [\mathbf{v}^T, w]^T \in \mathbb{R}^4$, where $w = \cos(\theta/2)$ and $\mathbf{v} = \hat{u}\sin(\theta/2)$ for rotation angle $\theta$ about unit axis $\hat{u}$.
  - Identity quaternion: $q_I = [0, 0, 0, 1]^T$.
  - Product: right-handed **Hamilton** multiplication ($ij = k$, $jk = i$, $ki = j$), matching $R(q_1 \otimes q_2) = R(q_1)\, R(q_2)$.
  - Double cover: $q$ and $-q$ represent the same rotation.
- **Attitude Kinematics (with body-frame angular velocity $\omega_{\mathcal{B}} \in \mathbb{R}^3$):**
  $$\dot{R}_{\mathcal{I}\mathcal{B}} = R_{\mathcal{I}\mathcal{B}}\, [\omega_{\mathcal{B}}]_\times, \qquad \dot{q} = \frac{1}{2}\, q \otimes \begin{bmatrix} \omega_{\mathcal{B}} \\ 0 \end{bmatrix}$$
- **Euler Angle Convention (for visualization & gimbal-lock analysis only):**
  - Intrinsic `ZYX` (yaw $\psi$, pitch $\theta$, roll $\phi$): $R_{\mathcal{I}\mathcal{B}} = R_z(\psi)\, R_y(\theta)\, R_x(\phi)$, with gimbal lock at pitch $\theta = \pm \pi/2$.
- **SciPy Interoperability Rule:**
  - Matches `scipy.spatial.transform.Rotation` natively (scalar-last `[x, y, z, w]`, Hamilton product, $v_{\mathcal{I}} = R\, v_{\mathcal{B}}$) — no array reordering or transposes required.

---

## 4. Hybrid-Coordinate Sign Convention (Phase 4)

> **Status:** Canonical formulation locked for Phase 4 coupled rigid-flexible dynamics.

For a rigid hub coupled to flexible appendages (illustrated here for single-axis rotation $\theta$):

$$J\ddot{\theta} + \delta^T \ddot{\eta} = u$$

$$\ddot{\eta} + 2\zeta\Omega\dot{\eta} + \Omega^2\eta + \delta\ddot{\theta} = 0$$

where:

- $J$ is the total rigid-body moment of inertia ($\text{kg}\cdot\text{m}^2$).
- $\theta$ is the rigid-body attitude angle ($\text{rad}$).
- $u$ is the external control torque applied to the rigid hub ($\text{N}\cdot\text{m}$).
- $\delta \in \mathbb{R}^m$ is the rigid-elastic modal coupling vector ($\text{kg}^{1/2}\cdot\text{m}$ or $\text{N}\cdot\text{m}\cdot\text{s}^2$, depending on coordinate scaling).

### Energy Conservation & Symmetry Requirement

Both coupling terms—$+\delta^T \ddot{\eta}$ in the rigid-body equation and $+\delta \ddot{\theta}$ in the modal equation—**must share the exact same sign**. Writing the coupled equations in block matrix form gives:

$$\begin{bmatrix} J & \delta^T \\ \delta & I_m \end{bmatrix} \begin{bmatrix} \ddot{\theta} \\ \ddot{\eta} \end{bmatrix} + \begin{bmatrix} 0 & 0 \\ 0 & 2\zeta\Omega \end{bmatrix} \begin{bmatrix} \dot{\theta} \\ \dot{\eta} \end{bmatrix} + \begin{bmatrix} 0 & 0 \\ 0 & \Omega^2 \end{bmatrix} \begin{bmatrix} \theta \\ \eta \end{bmatrix} = \begin{bmatrix} u \\ 0 \end{bmatrix}$$

Matching signs guarantees that the coupled generalized mass matrix $\mathcal{M} = \begin{bmatrix} J & \delta^T \\ \delta & I_m \end{bmatrix}$ is symmetric ($\mathcal{M} = \mathcal{M}^T$), ensuring exact mechanical energy conservation when $u = 0$ and $\zeta = 0$.

---

## 5. SIL/HIL Binary Wire Protocol & Fixed-Point Format (Phase 6)

> **Status:** Locked wire contract shared with `FlexSat-HIL` (Teensy 4.1 `float64` & Tang Primer 20K FPGA `Q8.24`).

- **Byte Order:** Little-endian (`<`) across all packets.
- **Integrity Check:** **CRC-16/CCITT-FALSE** (polynomial `0x1021`, init `0xFFFF`, no final XOR; test vector `crc16_ccitt(b"123456789") == 0x29B1`) over every payload byte preceding the trailing `uint16` CRC.
- **Fixed-Point Format (`Q8.24`):** Signed 32-bit integer encoding $x_{\text{raw}} = \operatorname{round}(x \cdot 2^{24})$ covering $[-128, +128)$ in SI units (`rad`, `rad/s`, `N·m`) with resolution $2^{-24} \approx 5.96 \times 10^{-8}$ (`0.0123 arcsec` angle LSB, `0.06 µN·m` torque LSB).
- **Packet Layouts:**
  - `SensorPacket` (PC $\to$ Target, sync `0xAA 0x55`): `seq (u32)`, `t_us (u32)`, `theta_rad`, `rate_rad_s`, `theta_ref_rad`, `flags (u16)`, `crc16 (u16)` — **38 bytes** (`float64`) or **26 bytes** (`q8_24`).
  - `CommandPacket` (Target $\to$ PC, sync `0x55 0xAA`): `seq (u32)`, `u_cmd_nm`, `exec_us (u32)`, `status (u16)`, `crc16 (u16)` — **22 bytes** (`float64`) or **18 bytes** (`q8_24`).
- **Multi-Rate Coupling:** Fixed-step 1 kHz truth plant & wheel ($\Delta t_{\text{plant}} = 1\text{ ms}$) coupled to a 200 Hz discrete controller ($\Delta t_{\text{ctrl}} = 5\text{ ms}$, ZOH hold over 5 plant substeps).

