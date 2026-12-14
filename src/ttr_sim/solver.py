"""Axisymmetric (r, z) finite-volume heat diffusion solver with Crank-Nicolson time stepping.

Discretisation
--------------
* Cell-centred finite volumes on a structured, non-uniform (r, z) grid.  The grid is
  uniform (dr, dz from the depth preset) in the region of interest near the surface / void
  and geometrically stretched further away so the full 500 um rod and the surrounding
  silica are included at low cost.
* Face conductances use series resistances (harmonic averaging), which gives exact flux and
  temperature continuity across copper/silica/void interfaces without any division by k of
  the void material.  A k_void of 0 would simply give a zero conductance, so the k_void
  "floor" is purely a modelling choice here, not a numerical necessity.
* Laser heating enters as a surface flux on the z = 0 faces of copper cells
  (-k dT/dz = I0 (1-R) f(t) g(r)), integrated exactly over each annular face.
* All other boundaries are adiabatic (axis by symmetry, back face z = L, outer silica).
  Therefore the discrete scheme is exactly conservative and the energy balance is an
  end-to-end check of assembly + linear solve.
* CW (transmission) mode: Laser(mode="cw", power=...) keeps the source on for all t >= 0; the far-face
  temperature (z = L) is reconstructed and probe-weighted like the pump face (T_far, T_probe_far).
* The linear system is factorised once (SuperLU) and reused for every step.

The material map is produced from a function of cell-centre coordinates, and the assembly
works from generic link lists, so a 3-D Cartesian variant can reuse the same structure.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .materials import Material, COPPER, FUSED_SILICA, AIR, COPPER_ABSORPTION_DEPTH

MAT_COPPER, MAT_SILICA, MAT_VOID, MAT_OXIDE, MAT_PAD = 0, 1, 2, 3, 4
MAT_NAMES = {MAT_COPPER: "Copper", MAT_SILICA: "Fused silica", MAT_VOID: "Void", MAT_OXIDE: "Oxide layer", MAT_PAD: "Thermal pad"}


# ----------------------------------------------------------------------------- configuration
@dataclass
class Geometry:
    R_cu: float = 40e-6          # copper cylinder radius, m
    L: float = 500e-6            # copper cylinder length, m
    homogeneous_copper: bool = False   # validation mode: replace silica by copper (semi-infinite analogue)
    R_out: Optional[float] = None      # outer radius of the domain, m (None: automatic shell that grows with the window;
                                       # R_out <= R_cu: no shell at all, i.e. an adiabatic rod side)
    outer_bc: str = "adiabatic"        # boundary at r = R_out: "adiabatic" (default) | "isothermal" (held at T0, e.g. a
                                       # neighbouring via treated as a perfect heat sink, spec CW §2.1) | "convective"
                                       # (h = outer_h to the ambient T0; the edge of a plate in air)
    # Convection to the ambient T0 on the faces z = 0 and z = L (transmission geometry, bottom stack disabled), W/(m^2 K).
    # 0 (default) keeps the adiabatic faces; only matters on the ~0.1 s and longer scale (plate in air, saturation).
    face_h: float = 0.0
    outer_h: Optional[float] = None    # h at r = R_out for outer_bc "convective" (None: face_h)
    # Off-centre pump and probe (3-D only): the beam stays on the axis of the grid and the rod is displaced by this much
    # along x.  R_cu is then the rod radius + |rod_offset| (the copper region of the grid) and the voids are given
    # relative to the beam.  0 (default): centred beam.
    rod_offset: float = 0.0


@dataclass
class BottomStack:
    """Layers below the rod (z > L): oxide layer, then a thermal pad, then the mounting stage.

    The stack spans the whole bottom face (under the copper and the silica).  With `sink` = "isothermal"
    the far side of the pad is held at the ambient temperature (heat sink); "adiabatic" insulates it.
    `enabled=False` restores the old model (adiabatic face directly at z = L).
    """
    enabled: bool = True
    oxide_thickness: float = 5e-9       # m; native copper oxide formed in air is a few nm (2-10 nm)
    oxide_k: float = 4.5                # W/(m K), Cu2O
    oxide_rho_cp: float = 2.7e6         # J/(m^3 K), Cu2O (6000 kg/m^3 x 450 J/kg K)
    pad_thickness: float = 200e-6       # m
    pad_k: float = 62.5                 # W/(m K)
    pad_rho_cp: float = 2.0e6           # J/(m^3 K) (assumed)
    sink: str = "isothermal"            # "isothermal" | "adiabatic"

    RESOLVE_ABOVE = 0.2e-6              # oxide layers thinner than this are an interface resistance, not grid cells

    @property
    def oxide_resolved(self) -> bool:
        """True: the oxide is discretised as its own cells; False: it enters as the interface thermal
        resistance t/k between the rod and the pad (its heat capacity is negligible at this thickness)."""
        return self.enabled and self.oxide_thickness >= self.RESOLVE_ABOVE

    @property
    def oxide_resistance(self) -> float:
        """Area-specific thermal resistance of an unresolved oxide layer, m^2 K / W."""
        return (self.oxide_thickness / self.oxide_k) if (self.enabled and not self.oxide_resolved) else 0.0

    @property
    def oxide_cells_thickness(self) -> float:
        return self.oxide_thickness if self.oxide_resolved else 0.0

    @property
    def thickness(self) -> float:
        return (self.oxide_cells_thickness + self.pad_thickness) if self.enabled else 0.0


@dataclass
class VoidSpec:
    enabled: bool = True
    depth: float = 10e-6         # z of void top face, m
    thickness: float = 5e-6      # axial extent, m
    r_center: float = 0.0        # radial centre (0 = on-axis disk, >0 = ring void / off-axis void in 3-D), m
    theta: float = 0.0           # azimuth of the void centre, rad (3-D only; the 2-D ring void ignores it)
    r_half: float = 10e-6        # radial half-extent, m
    k: float = 1.0               # "floor" conductivity used for the void, W/(m K)
    rho_cp: float = AIR.rho_cp   # volumetric heat capacity of the void filling
    shape: str = "ellipse"       # "ellipse": elliptical (r, z) cross-section inscribed in the box below; "box": rectangle

    @property
    def z_center(self) -> float:
        return self.depth + 0.5 * self.thickness

    @property
    def r_inner(self) -> float:
        return max(0.0, self.r_center - self.r_half)

    @property
    def r_outer(self) -> float:
        return self.r_center + self.r_half

    @property
    def z_bottom(self) -> float:
        return self.depth + self.thickness


@dataclass
class Laser:
    tau_p: float                 # pulse width (square: duration, gaussian: FWHM), s
    profile: str = "square"      # "square" | "gaussian"
    energy: float = 1e-9         # incident pulse energy, J
    w: float = 10e-6             # beam radius, m: 1/e^2 radius (gaussian) or edge of the uniform disc (flat)
    beam: str = "gaussian"       # spatial profile: "gaussian" | "flat" (flat-top: uniform inside r <= w, zero outside)
    reflectivity: float = 0.6
    probe_w: float = 5e-6        # probe 1/e^2 radius for the thermoreflectance signal (<=0: centre cell), m
    c_tr: float = -1.5e-4        # thermoreflectance coefficient (dR/dT)/R at the 632.8 nm probe, 1/K (see materials.COPPER_C_TR_PROBE)
    # CW (transmission) mode.  mode == "cw": the pump is switched on at t = 0 and stays on (f(t) = 1 for t >= 0),
    # `power` is the incident power and I0 = power / beam_area; `energy` is ignored and `tau_p` is no longer a
    # pulse width: it only sets the surface-layer refinement of the grid (10 sqrt(alpha tau_p)), as for a pulse.
    mode: str = "pulse"          # "pulse": energy / tau_p pulse (default, unchanged) | "cw": continuous wave step
    power: float = 0.0           # incident CW power, W (mode == "cw")
    probe_w_far: Optional[float] = None   # probe 1/e^2 radius on the far face z = L, m (None: same as probe_w)
    # Non-axisymmetric flat spot (3-D solver only): ellipse with semi-axes w (along x, theta = 0) and w_b (along y),
    # centre displaced by x_offset along x.  None / 0 = the circular, centred spot of the 2-D solver.
    w_b: Optional[float] = None  # semi-axis along y of a flat elliptical spot, m (None: circular, w_b = w)
    x_offset: float = 0.0        # spot centre offset along x (alignment error), m

    @property
    def is_elliptical(self) -> bool:
        return self.w_b is not None and abs(self.w_b - self.w) > 1e-12 * self.w

    @property
    def is_offset(self) -> bool:
        return abs(self.x_offset) > 0.0

    @property
    def axisymmetric(self) -> bool:
        return not (self.is_elliptical or self.is_offset)

    @property
    def w_b_eff(self) -> float:
        return self.w if self.w_b is None else self.w_b

    @property
    def is_cw(self) -> bool:
        return self.mode == "cw"

    @property
    def probe_w_far_eff(self) -> float:
        return self.probe_w if self.probe_w_far is None else self.probe_w_far

    @property
    def beam_area(self) -> float:
        """Integral of the spatial profile g(r) (peak 1) over the whole plane, m^2 (ellipse: pi w w_b)."""
        if self.beam == "flat":
            return math.pi * self.w ** 2 if self.w_b is None else math.pi * self.w * self.w_b
        return 0.5 * math.pi * self.w ** 2

    @property
    def I0(self) -> float:
        """Peak incident intensity (W/m^2); defined so that the incident fluence integrates to `energy`
        (pulse) or so that the incident power integrates to `power` (CW)."""
        if self.is_cw:
            return self.power / self.beam_area
        return self.energy / (self.beam_area * self.tau_p)

    @property
    def t_center(self) -> float:
        """Centre of the Gaussian pulse (0 for square and CW)."""
        return 1.5 * self.tau_p if (self.profile == "gaussian" and not self.is_cw) else 0.0

    @property
    def sigma(self) -> float:
        return self.tau_p / (2.0 * math.sqrt(2.0 * math.log(2.0)))

    @property
    def gauss_norm(self) -> float:
        """Renormalisation of the Gaussian truncated at t = 0 so that its integral over [0, inf) is exactly
        tau_p (the tail before t = 0, Phi(-t_center/sigma) ~ 2e-4, is folded back into the pulse)."""
        from scipy.special import erf
        tail = 0.5 * (1.0 + erf(-self.t_center / (self.sigma * math.sqrt(2.0))))
        return 1.0 / (1.0 - tail)

    def f(self, t):
        """Temporal profile normalised so that the integral of f dt over t >= 0 equals tau_p (same fluence for
        both shapes).  The Gaussian is zero for t < 0 and renormalised for the truncated tail.
        CW: unit step, 1 for t >= 0."""
        t = np.asarray(t, dtype=float)
        if self.is_cw:
            return (t >= 0.0).astype(float)
        if self.profile == "square":
            return ((t >= 0.0) & (t < self.tau_p)).astype(float)
        s = self.sigma
        g = self.tau_p / (s * math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * ((t - self.t_center) / s) ** 2)
        return self.gauss_norm * np.where(t >= 0.0, g, 0.0)

    def f_mean(self, t0, t1):
        """Exact average of f over [t0, t1] (the Crank-Nicolson source uses the step-averaged flux,
        so a square pulse edge that falls inside a step deposits exactly the right energy)."""
        t0 = np.asarray(t0, dtype=float)
        t1 = np.asarray(t1, dtype=float)
        if self.is_cw:
            return np.clip(t1 - np.maximum(t0, 0.0), 0.0, None) / (t1 - t0)
        if self.profile == "square":
            overlap = np.clip(np.minimum(t1, self.tau_p) - np.maximum(t0, 0.0), 0.0, None)
            return overlap / (t1 - t0)
        from scipy.special import erf
        s = self.sigma
        F = lambda t: 0.5 * self.tau_p * self.gauss_norm * erf((np.maximum(t, 0.0) - self.t_center) / (s * math.sqrt(2.0)))  # noqa: E731
        return (F(t1) - F(t0)) / (t1 - t0)

    def fprime(self, t):
        """d f / dt (Gaussian only; used by the analytic convolution)."""
        t = np.asarray(t, dtype=float)
        s = self.sigma
        return -(t - self.t_center) / s ** 2 * self.f(t)

    @property
    def pulse_end(self) -> float:
        """Time after which essentially no more energy is deposited.  CW: 0 (the source never ends; the
        time step may start growing immediately, nothing in the source limits it)."""
        if self.is_cw:
            return 0.0
        return self.tau_p if self.profile == "square" else self.t_center + 3.0 * self.sigma

    @property
    def discontinuities(self) -> tuple:
        """Instants at which f(t) jumps (the time integrator damps the Crank-Nicolson ringing there)."""
        if self.is_cw:
            return (0.0,)
        return (0.0, self.tau_p) if self.profile == "square" else ()


@dataclass
class Numerics:
    dz: float                    # axial spacing in the fine regions (surface layer, void zone), m
    dr: Optional[float] = None   # radial spacing in the fine region, m (None -> automatic)
    fo: float = 0.5              # Fourier number D_cu*dt/dz^2 used to pick the initial dt
    t_end_factor: float = 5.0    # observation window multiplier (see t_end_mode)
    t_end_mode: str = "tau_p"    # "tau_p": factor*tau_p | "void": factor*d_void^2/D | "absolute": t_end_abs
    t_end_abs: float = 1e-6      # absolute observation window, s (t_end_mode == "absolute")
    dt_growth: float = 1.05      # per-step growth of dt after the pulse (1.0 = constant dt); applied in blocks
    dt_block: int = 8            # steps per constant-dt block (one LU factorisation per block)
    stretch: float = 1.15        # geometric growth ratio of the grid outside the fine regions
    T0: float = 293.15           # initial / ambient temperature, K
    n_snapshots: int = 12        # number of stored full-field snapshots
    void_cells: int = 8          # minimum cells across the void thickness, radial half-width and angular width
    far_layer: float = 0.0       # thickness of a uniform zone (spacing dz) against the far face z = L, m (0: off;
                                 # used when the far-face probe matters, i.e. CW transmission)
    spot_theta_cells: int = 12   # azimuthal sectors over the half circle for a non-axisymmetric spot without voids (3-D; 24 changes nothing)
    theta_max: float = math.pi / 12   # coarsest azimuthal spacing away from the void (3-D runs)
    # Thickness of the uniform axial surface layer (spacing dz) at the pump face, m.  None (default): derived from the
    # pulse, 10 sqrt(alpha tau_p) (>= 5 dz).  Set it to keep one grid for runs with different pulse widths (a CW step
    # and the direct pulses it is compared with) or for a thin fine layer graded to a coarser interior.
    surface_layer: Optional[float] = None
    # Spacing of the surface layer and of the far-face layer, m.  None (default): dz.  A finer value refines only the two
    # face layers (short pulses on both faces) without refining the void zones, whose spacing follows dz.
    dz_surface: Optional[float] = None
    max_cells: int = 600_000
    max_steps: int = 400_000


@dataclass
class SimConfig:
    geometry: Geometry
    void: VoidSpec
    laser: Laser
    numerics: Numerics
    copper: Material = COPPER
    silica: Material = FUSED_SILICA
    bottom: BottomStack = field(default_factory=BottomStack)
    # Additional voids (same k / rho_cp as `void`).  `void` stays the primary one (GUI, presets, tests);
    # several voids anywhere in the rod run in the full-circle 3-D solver.
    extra_voids: tuple = ()
    # Voxel (CT) material (ttr_sim.voxels.VoxelMaterial): replaces the analytic copper / silica / void description
    # inside the rod length.  `void` / `extra_voids` then only define the grid zones (see VoxelMaterial.zoning_voids).
    voxel: Optional[object] = None

    @property
    def voids(self) -> list:
        """All enabled voids (primary + extra); empty for the baseline."""
        if not self.void.enabled:
            return []
        return [self.void, *self.extra_voids]

    @property
    def zone_voids(self) -> list:
        """Voids that shape the grid: the enabled ones, or, with a voxel material, all of them regardless of
        `enabled` (the baseline must use the void run's grid)."""
        if self.voxel is not None:
            return [self.void, *self.extra_voids]
        return self.voids

    @property
    def z_total(self) -> float:
        """Axial extent of the computational domain: rod length plus the bottom stack."""
        return self.geometry.L + self.bottom.thickness

    # -- derived quantities used by both the solver and the GUI
    @property
    def dr(self) -> float:
        """Radial spacing of the spot zone (resolves the Gaussian beam and the rod radius)."""
        n, g = self.numerics, self.geometry
        if n.dr is not None:
            return n.dr
        return min(n.dz, self.laser.w / 5.0, g.R_cu / 10.0)

    @property
    def dz_void(self) -> float:
        """Axial spacing in the void zones: at least `void_cells` cells across the (thinnest) void thickness."""
        n = self.numerics
        th = [v.thickness for v in (self.void, *self.extra_voids) if v.thickness > 0]
        return min(n.dz, min(th) / n.void_cells) if th else n.dz

    @property
    def dr_void(self) -> float:
        """Radial spacing in the void zones: at least `void_cells` cells across the (smallest) radial half-width."""
        n = self.numerics
        rh = [v.r_half for v in (self.void, *self.extra_voids) if v.r_half > 0]
        return min(self.dr, min(rh) / n.void_cells) if rh else self.dr

    @property
    def void_depth_min(self) -> float:
        """Top depth of the shallowest void (the primary void's depth if there is none)."""
        return min((v.depth for v in self.voids), default=self.void.depth)

    @property
    def dt(self) -> float:
        """Initial (pulse-phase) time step."""
        return self.numerics.fo * self.numerics.dz ** 2 / self.copper.alpha

    @property
    def t_end(self) -> float:
        la, n = self.laser, self.numerics
        extra = la.t_center - 0.5 * la.tau_p if la.profile == "gaussian" else 0.0
        t_pulse_based = n.t_end_factor * la.tau_p + extra
        if n.t_end_mode == "void" and self.void.depth > 0:
            # uses the primary void depth even when the void is disabled, so the baseline run of a pair
            # covers exactly the same window as the void run
            tau_void = self.void.depth ** 2 / self.copper.alpha
            return max(n.t_end_factor * tau_void, 2.0 * la.tau_p + extra)
        if n.t_end_mode == "absolute":
            return max(float(n.t_end_abs), la.pulse_end * 1.05)
        return t_pulse_based

    def time_grid(self) -> np.ndarray:
        """Step boundaries t_0=0 < ... < t_N = t_end.

        Constant dt (= self.dt) while the laser is on; afterwards dt is multiplied by
        dt_growth**dt_block after every block of dt_block steps (Crank-Nicolson is unconditionally
        stable, and per-step growth g keeps dt ~ (g-1)*t, i.e. a fixed relative resolution in time).
        """
        n = self.numerics
        dt0, t_end, g, B = self.dt, self.t_end, max(1.0, float(n.dt_growth)), max(1, int(n.dt_block))
        pulse_end = self.laser.pulse_end
        times = [0.0]
        t, dt = 0.0, dt0
        while t < t_end:
            if t >= pulse_end and g > 1.0:
                for _ in range(B):
                    if t >= t_end:
                        break
                    step = min(dt, t_end - t)
                    t += step
                    times.append(t)
                dt *= g ** B
            else:
                step = min(dt, t_end - t)
                t += step
                times.append(t)
            if len(times) > n.max_steps:
                raise ValueError(
                    f"시간 스텝 수가 한도({n.max_steps:,})를 넘습니다. 관측 시간창을 줄이거나 Δt 성장률/격자 간격을 키우세요."
                )
        times = np.array(times)
        # avoid a vanishingly small final step: merge it into the previous one
        if len(times) > 2 and (times[-1] - times[-2]) < 1e-3 * (times[-2] - times[-3]):
            times = np.delete(times, -2)
        times[-1] = t_end
        return times

    def theta_schedule(self, times: np.ndarray, n_damp: int = 4) -> np.ndarray:
        """Implicitness theta per step: 0.5 (Crank-Nicolson) everywhere except the `n_damp` steps that follow a
        discontinuity of the source (square pulse switching on at t = 0 and off at t = tau_p), which use
        theta = 1 (backward Euler).  Crank-Nicolson is not L-stable: in cells that are fine compared with
        sqrt(D dt) it does not damp the high-frequency error excited by a jump in the flux, it only flips its
        sign every step (ringing).  A few strongly damping steps remove it (Rannacher start-up)."""
        th = np.full(len(times) - 1, 0.5)
        for t_disc in self.laser.discontinuities:
            i = max(0, int(np.searchsorted(times, t_disc, side="right")) - 1)      # step containing the jump
            th[i:i + n_damp] = 1.0
        return th

    @property
    def n_steps(self) -> int:
        return len(self.time_grid()) - 1

    @property
    def dt_max(self) -> float:
        return float(np.max(np.diff(self.time_grid())))

    def penetration_length(self, t: Optional[float] = None) -> float:
        """Thermal penetration length sqrt(D_cu * t)."""
        return math.sqrt(self.copper.alpha * (self.t_end if t is None else t))

    def diagnostics(self) -> dict:
        """Numerical/physical sanity indicators shown in the GUI."""
        g, la, n = self.geometry, self.laser, self.numerics
        L_diff = self.penetration_length()
        L_diff_si = math.sqrt(self.silica.alpha * self.t_end)
        flux_ratio = n.dz / COPPER_ABSORPTION_DEPTH
        warnings = []
        # The back-face warning applies only to the old model (adiabatic face at z = L).  With the bottom
        # stack the back side is modelled physically, so deep targets need no warning.
        if L_diff > 0.8 * g.L and not self.bottom.enabled and not la.is_cw:
            warnings.append(
                f"열 침투 깊이 sqrt(D*t_end) = {L_diff * 1e6:.0f} μm 가 로드 길이의 80%({0.8 * g.L * 1e6:.0f} μm)를 넘습니다. "
                "후면 단열 경계조건이 결과에 영향을 줍니다."
            )
        if flux_ratio < 7:
            warnings.append(
                f"Δz/δ_abs = {flux_ratio:.1f} < 7: 표면 flux 근사(Beer-Lambert 부피열원 → 표면 경계조건)의 유효 범위를 벗어납니다."
            )
        if any(v.z_bottom > g.L for v in self.voids):
            warnings.append("void 하단이 로드 후면(z=L)을 넘습니다. void가 잘립니다.")
        if any(v.r_outer > g.R_cu for v in self.voids):
            warnings.append("void 반경 범위가 구리 반경(40 μm)을 넘습니다. void가 구리 내부로 잘립니다.")
        if n.t_end_mode == "absolute" and n.t_end_abs < la.pulse_end * 1.05 * (1 - 1e-9):
            warnings.append(
                f"입력한 관측 시간창 {n.t_end_abs * 1e6:.3g} μs 가 펄스 지속 시간(≈{la.pulse_end / la.tau_p:.1f}·τp = {la.pulse_end * 1e6:.3g} μs, "
                f"{'Gaussian 중심 1.5·τp ± 3σ' if la.profile == 'gaussian' else '사각 펄스 폭'})보다 짧아 {self.t_end * 1e6:.3g} μs 로 늘렸습니다. "
                f"관측창은 펄스가 끝나기 전에 멈출 수 없습니다."
            )
        if self.void.enabled:
            t_peak_est = la.t_center + 2.0 * self.void_depth_min ** 2 / self.copper.alpha
            if t_peak_est > self.t_end:
                warnings.append(
                    f"void 신호 피크 예상 시각 ≈ {t_peak_est * 1e6:.3g} μs (2·d²/D) 가 관측 시간창 {self.t_end * 1e6:.3g} μs 를 넘습니다. "
                    f"신호 형태를 온전히 보려면 관측 시간창을 {2.0 * t_peak_est * 1e6:.3g} μs 이상으로 늘리세요 (x축 고정이 목적이면 그대로 두어도 됩니다)."
                )
        interface_reached = L_diff > (g.R_cu - la.w)
        try:
            tg = self.time_grid()
            n_steps, dt_max = len(tg) - 1, float(np.max(np.diff(tg)))
        except ValueError as e:
            warnings.append(str(e))
            n_steps, dt_max = n.max_steps, float("nan")
        return dict(
            dz=n.dz, dr=self.dr, dz_void=self.dz_void, dr_void=self.dr_void, void_cells=n.void_cells,
            dt=self.dt, dt_max=dt_max, dt_growth=n.dt_growth, fo=n.fo, tau_p=la.tau_p,
            t_end=self.t_end, t_end_mode=n.t_end_mode,
            n_steps=n_steps, L_diff=L_diff, L_diff_silica=L_diff_si, flux_ratio=flux_ratio,
            interface_reached=interface_reached, warnings=warnings, I0=la.I0,
            q_abs_peak=la.I0 * (1 - la.reflectivity),
            fluence_peak=la.I0 * la.tau_p,
        )


# ----------------------------------------------------------------------------- grid
@dataclass
class Grid:
    r_faces: np.ndarray
    z_faces: np.ndarray

    @property
    def r_c(self):
        return 0.5 * (self.r_faces[1:] + self.r_faces[:-1])

    @property
    def z_c(self):
        return 0.5 * (self.z_faces[1:] + self.z_faces[:-1])

    @property
    def nr(self):
        return len(self.r_faces) - 1

    @property
    def nz(self):
        return len(self.z_faces) - 1

    @property
    def n_cells(self):
        return self.nr * self.nz

    @property
    def dz_c(self):
        return np.diff(self.z_faces)

    @property
    def dr_c(self):
        return np.diff(self.r_faces)

    @property
    def face_area_z(self):
        """Area of a z-face for each radial cell (annulus)."""
        rf = self.r_faces
        return math.pi * (rf[1:] ** 2 - rf[:-1] ** 2)

    @property
    def volume(self):
        return self.face_area_z[None, :] * self.dz_c[:, None]


def _uniform_faces(a: float, b: float, d: float) -> np.ndarray:
    """Faces in (a, b] with spacing ~ d (b included, a excluded)."""
    if b - a <= 1e-15:
        return np.empty(0)
    n = max(1, int(round((b - a) / d)))
    return np.linspace(a, b, n + 1)[1:]


def _stretched_faces(a: float, b: float, d0: float, ratio: float) -> np.ndarray:
    """Geometrically growing spacings from a to b, first spacing ~ d0 (b included, a excluded)."""
    Ltot = b - a
    if Ltot <= 1e-15:
        return np.empty(0)
    if Ltot <= 1.5 * d0:
        return np.array([b])
    n = max(1, int(math.ceil(math.log(1.0 + Ltot * (ratio - 1.0) / d0) / math.log(ratio))))
    spac = d0 * ratio ** np.arange(n)
    spac *= Ltot / spac.sum()
    faces = a + np.cumsum(spac)
    faces[-1] = b
    return faces


def _transition_faces(a: float, b: float, d0: float, d1: float, ratio: float) -> np.ndarray:
    """Spacings growing geometrically from d0 to d1, then uniform d1, fitted to [a, b] (b included)."""
    Ltot = b - a
    if Ltot <= 1e-15:
        return np.empty(0)
    if d0 >= d1:
        return _uniform_faces(a, b, d1)
    spac, s = [], d0
    while sum(spac) < Ltot:
        spac.append(min(s, d1))
        s *= ratio
    spac = np.array(spac)
    spac *= Ltot / spac.sum()
    faces = a + np.cumsum(spac)
    faces[-1] = b
    return faces


def _segmented(start: float, breakpoints, end: float, d: float, d_start: Optional[float] = None,
               ratio: float = 1.15) -> np.ndarray:
    """Uniform faces from start to end with faces forced onto the (sorted) breakpoints.

    If `d_start` < d is given, the first segment uses spacing d_start and the second segment
    grows geometrically from d_start to d (surface refinement for a laser spot finer than d).
    """
    pts = [start] + sorted(p for p in breakpoints if start + 0.25 * d < p < end - 0.25 * d) + [end]
    faces = [np.array([start])]
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        if d_start is not None and d_start < d and i == 0:
            faces.append(_uniform_faces(a, b, d_start))
        elif d_start is not None and d_start < d and i == 1:
            faces.append(_transition_faces(a, b, d_start, d, ratio))
        else:
            faces.append(_uniform_faces(a, b, d))
    return np.concatenate(faces)


def _graded_faces(a: float, b: float, d_start: float, d_end: float, ratio: float) -> np.ndarray:
    """Faces from a to b whose spacing grows geometrically away from both ends (d_start at a, d_end at b)
    and meets in the middle: a coarse 'bridge' between two fine zones (b included, a excluded)."""
    Ltot = b - a
    if Ltot <= 1e-15:
        return np.empty(0)
    left, right, sl, sr = [], [], d_start, d_end
    while sum(left) + sum(right) < Ltot:
        if sl <= sr:
            left.append(sl)
            sl *= ratio
        else:
            right.append(sr)
            sr *= ratio
    spac = np.array(left + right[::-1])
    spac *= Ltot / spac.sum()
    faces = a + np.cumsum(spac)
    faces[-1] = b
    return faces


def _insert_zone(zones: list, new: tuple) -> list:
    """Insert (start, end, spacing, breakpoints) into a sorted, non-overlapping zone list; the new zone
    wins where it overlaps existing zones (their overlapping parts are cut away)."""
    a, b = new[0], new[1]
    out = []
    for (s, e, sp, bp) in zones:
        if e <= a or s >= b:
            out.append((s, e, sp, bp))
            continue
        if s < a:
            out.append((s, a, sp, [p for p in bp if p < a]))
        if e > b:
            out.append((b, e, sp, [p for p in bp if p > b]))
    out.append(new)
    return sorted(out, key=lambda z: z[0])


def _zoned_axis(zones: list, total_end: float, ratio: float) -> np.ndarray:
    """Faces on [0, total_end] from uniform zones (start, end, spacing, breakpoints).

    Gaps between zones are filled with geometrically graded cells that grow away from both
    neighbouring zones; where two zones touch with different spacings a short graded transition is
    carved out of the coarser one; beyond the last zone the spacing is stretched to total_end.
    """
    zones = [(max(0.0, s), min(total_end, e), sp, bp) for (s, e, sp, bp) in zones]
    zones = sorted([z for z in zones if z[1] - z[0] > 1e-15], key=lambda z: z[0])
    # carve transitions at touching boundaries with a spacing jump
    adj = []
    for i, (s, e, sp, bp) in enumerate(zones):
        s2, e2 = s, e
        if i > 0 and abs(zones[i - 1][1] - s) < 1e-15 and sp > 1.5 * zones[i - 1][2]:
            s2 = min(e - sp, s + (sp - zones[i - 1][2]) / (ratio - 1.0))          # coarser zone after a finer one
        if i + 1 < len(zones) and abs(zones[i + 1][0] - e) < 1e-15 and sp > 1.5 * zones[i + 1][2]:
            e2 = max(s2 + sp, e - (sp - zones[i + 1][2]) / (ratio - 1.0))        # coarser zone before a finer one
        # a zone narrower than its spacing must not be pushed outside itself (it would overlap its neighbours
        # and the faces would run backwards): the carved transition is confined to the zone
        s2, e2 = max(s, s2), min(e, e2)
        if e2 - s2 > 1e-15:
            adj.append((s2, e2, sp, [p for p in bp if s2 < p < e2]))
    zones = adj
    faces = [np.array([0.0])]
    pos, prev_sp = 0.0, zones[0][2]
    for (s, e, sp, bp) in zones:
        if e <= pos + 1e-15:                              # swallowed by what has already been laid down
            continue
        s = max(s, pos)
        if s > pos + 1e-15:
            faces.append(_graded_faces(pos, s, prev_sp, sp, ratio))
        faces.append(_segmented(s, bp, e, sp)[1:])
        pos, prev_sp = e, sp
    if pos < total_end - 1e-15:
        faces.append(_stretched_faces(pos, total_end, prev_sp, ratio))
    f = np.concatenate(faces)
    f[-1] = total_end
    if np.any(np.diff(f) <= 0):
        raise ValueError("격자 면이 단조증가가 아닙니다 (구역 정의 오류): " + repr(zones[:6]))
    return f


def build_grid(cfg: SimConfig) -> Grid:
    """(r, z) grid built from physics-derived zones, no user tuning:

    * axial surface layer  : >= 10 pulse penetration lengths at dz = sqrt(D tau_p)/10 (preset), with the
                             first ~2w refined to the radial spacing when the spot is finer than dz;
    * axial void zone      : void thickness resolved by >= void_cells cells (dz_void), faces on the void
                             top/bottom, margin around it;
    * radial spot zone     : 0..2w at dr = min(dz, w/5, R/10);
    * radial void zone     : void radial extent resolved by >= void_cells cells (dr_void), faces on its edges;
    * everything else      : geometrically graded bridges / stretched tails (ratio `stretch`).
    The temperature field smooths as sqrt(D t) away from the surface, so cells growing roughly in
    proportion to distance lose no accuracy while keeping the cell count small."""
    g, la, n = cfg.geometry, cfg.laser, cfg.numerics
    dz, dr = n.dz, cfg.dr
    dz_v, dr_v = cfg.dz_void, cfg.dr_void
    # the void zones are kept for the baseline too (same grid), so use the primary void even when disabled
    void_list = [cfg.void, *cfg.extra_voids]

    # ---- axial zones
    if n.surface_layer is None:
        z_s = min(g.L, max(10.0 * math.sqrt(cfg.copper.alpha * la.tau_p), 5.0 * dz))
    else:
        z_s = min(g.L, float(n.surface_layer))
    d_face = dz if n.dz_surface is None else float(n.dz_surface)
    if n.dz_surface is not None:
        zones_z = [(0.0, z_s, d_face, [])]
    elif dr < dz:
        z_layer = min(2.0 * la.w, z_s)
        zones_z = [(0.0, z_layer, dr, []), (z_layer, z_s, dz, [])]
    else:
        zones_z = [(0.0, z_s, dz, [])]
    vx = cfg.voxel
    if vx is not None:                                # voxel material: cap the cell size everywhere inside the rod
        zones_z = [(a, b, min(d, vx.dz_cap), bp) for (a, b, d, bp) in zones_z]
        if z_s < g.L:
            zones_z = _insert_zone(zones_z, (z_s, g.L, vx.dz_cap, []))
    for v in void_list:
        if v.thickness > 0 and v.depth < g.L:        # zone kept even for the baseline (same grid)
            m = min(v.thickness, 5.0 * dz_v)
            zones_z = _insert_zone(zones_z, (max(0.0, v.depth - m), min(g.L, v.z_bottom + m), dz_v, [v.depth, v.z_bottom]))
    if n.dz_surface is not None:                      # explicit face layer: it wins over a void zone touching the face
        zones_z = _insert_zone(zones_z, (0.0, z_s, d_face, []))
    if n.far_layer > 0:                               # far-face probe zone (CW transmission): uniform dz against z = L
        zones_z = _insert_zone(zones_z, (max(0.0, g.L - n.far_layer), g.L, d_face, []))
    b = cfg.bottom
    if b.enabled:
        # bottom stack: faces exactly at z = L and at the oxide/pad interface; thin oxide resolved by 4 cells,
        # pad resolved by >= 8 cells near the rod and stretched towards the heat sink
        z_ox = g.L + b.oxide_cells_thickness
        if b.oxide_resolved:
            zones_z = _insert_zone(zones_z, (g.L, z_ox, b.oxide_thickness / 4.0, []))
        d_pad = b.pad_thickness / 8.0
        zones_z = _insert_zone(zones_z, (z_ox, z_ox + 2.0 * d_pad, d_pad, []))
    z_faces = _zoned_axis(zones_z, cfg.z_total, n.stretch)

    # ---- radial zones inside the copper
    r_s = min(g.R_cu, 2.0 * la.w)
    zones_r = [(0.0, r_s, dr, [])]
    if vx is not None:                                # cap inside the rod, fine band across the real copper wall
        if r_s < g.R_cu:
            zones_r = _insert_zone(zones_r, (r_s, g.R_cu, vx.dr_cap, []))
        r_lo = max(r_s, float(vx.wall_radius().min()) - 3e-6)
        zones_r = _insert_zone(zones_r, (r_lo, g.R_cu, vx.dr_wall, []))
    for v in void_list:
        if v.r_half > 0:                              # zone kept even for the baseline (same grid)
            m = min(v.r_half, 5.0 * dr_v)
            bp = [p for p in (v.r_inner, v.r_outer) if 0.0 < p < g.R_cu]
            zones_r = _insert_zone(zones_r, (max(0.0, v.r_inner - m), min(g.R_cu, v.r_outer + m), dr_v, bp))
    r_faces = _zoned_axis(zones_r, g.R_cu, n.stretch)

    # ---- silica shell (or copper in the homogeneous validation mode)
    outer = cfg.copper if g.homogeneous_copper else cfg.silica
    L_out = math.sqrt(outer.alpha * cfg.t_end)
    r_max = g.R_cu + max(2.0 * g.R_cu, 4.0 * L_out) if g.R_out is None else g.R_out
    d_last = r_faces[-1] - r_faces[-2]
    if r_max > g.R_cu * (1.0 + 1e-12):
        r_faces = np.concatenate([r_faces, _stretched_faces(g.R_cu, r_max, d_last, n.stretch)])

    grid = Grid(r_faces=r_faces, z_faces=z_faces)
    if grid.n_cells > n.max_cells:
        raise ValueError(
            f"격자 셀 수 {grid.n_cells:,} 가 한도({n.max_cells:,})를 넘습니다. 프리셋/void 크기를 조정하세요."
        )
    return grid


def material_map(cfg: SimConfig, grid: Grid) -> np.ndarray:
    """Integer material id per cell, shape (nz, nr)."""
    rc, zc = grid.r_c[None, :], grid.z_c[:, None]
    mat = np.full((grid.nz, grid.nr), MAT_COPPER, dtype=np.int8)
    if not cfg.geometry.homogeneous_copper:
        mat[np.broadcast_to(rc >= cfg.geometry.R_cu, mat.shape)] = MAT_SILICA
    for v in cfg.voids:
        in_box = (zc >= v.depth) & (zc < v.z_bottom) & (rc >= v.r_inner) & (rc < v.r_outer)
        if v.shape == "ellipse":
            # Elliptical cross-section in the (r, z) plane: an oblate/prolate spheroid when on the axis,
            # a torus with elliptical section when r_center > 0.  Semi-axes: r_half and thickness/2.
            ell = ((rc - v.r_center) / v.r_half) ** 2 + ((zc - v.z_center) / (0.5 * v.thickness)) ** 2 < 1.0
            inside = in_box & ell
        else:
            inside = in_box
        inside = inside & (rc < cfg.geometry.R_cu)
        mat[np.broadcast_to(inside, mat.shape)] = MAT_VOID
    b = cfg.bottom
    if b.enabled:                                    # layers below the rod span the whole radius
        z_ox = cfg.geometry.L + b.oxide_cells_thickness
        mat[(grid.z_c > cfg.geometry.L) & (grid.z_c < z_ox), :] = MAT_OXIDE
        mat[grid.z_c >= z_ox, :] = MAT_PAD
    return mat


def _property_arrays(cfg: SimConfig, mat: np.ndarray):
    k = np.empty(mat.shape)
    rho_cp = np.empty(mat.shape)
    table = {
        MAT_COPPER: (cfg.copper.k, cfg.copper.rho_cp),
        MAT_SILICA: (cfg.silica.k, cfg.silica.rho_cp),
        MAT_VOID: (cfg.void.k, cfg.void.rho_cp),
        MAT_OXIDE: (cfg.bottom.oxide_k, cfg.bottom.oxide_rho_cp),
        MAT_PAD: (cfg.bottom.pad_k, cfg.bottom.pad_rho_cp),
    }
    for mid, (kk, rc) in table.items():
        sel = mat == mid
        k[sel] = kk
        rho_cp[sel] = rc
    return k, rho_cp


def interface_resistance(cfg: "SimConfig", grid: "Grid") -> np.ndarray:
    """Extra area-specific resistance (m^2 K/W) on each interior z-face, shape (nz - 1,): the unresolved
    oxide layer sits on the face at z = L between the rod and the thermal pad."""
    extra = np.zeros(grid.nz - 1)
    R = cfg.bottom.oxide_resistance
    if R > 0.0:
        j = int(np.argmin(np.abs(grid.z_faces[1:-1] - cfg.geometry.L)))
        extra[j] = R
    return extra


def assemble_laplacian(grid: Grid, k: np.ndarray, r_extra_z: Optional[np.ndarray] = None) -> sp.csr_matrix:
    """Conductance Laplacian L (W/K) such that heat flow out of cell p = (L T)_p.
    `r_extra_z` adds an area-specific interface resistance to the axial links (one value per interior z-face)."""
    nr, nz = grid.nr, grid.nz
    rf, zf, rc, zc = grid.r_faces, grid.z_faces, grid.r_c, grid.z_c
    dzc = grid.dz_c
    idx = np.arange(nr * nz).reshape(nz, nr)

    # radial links (i, i+1)
    A_r = 2.0 * math.pi * rf[1:-1][None, :] * dzc[:, None]
    R_r = (rf[1:-1] - rc[:-1])[None, :] / k[:, :-1] + (rc[1:] - rf[1:-1])[None, :] / k[:, 1:]
    G_r = A_r / R_r
    p_r, q_r = idx[:, :-1].ravel(), idx[:, 1:].ravel()

    # axial links (j, j+1)
    A_z = np.broadcast_to(grid.face_area_z[None, :], (nz - 1, nr))
    R_z = (zf[1:-1] - zc[:-1])[:, None] / k[:-1, :] + (zc[1:] - zf[1:-1])[:, None] / k[1:, :]
    if r_extra_z is not None:
        R_z = R_z + r_extra_z[:, None]
    G_z = A_z / R_z
    p_z, q_z = idx[:-1, :].ravel(), idx[1:, :].ravel()

    p = np.concatenate([p_r, p_z])
    q = np.concatenate([q_r, q_z])
    G = np.concatenate([G_r.ravel(), G_z.ravel()])
    N = nr * nz
    rows = np.concatenate([p, q, p, q])
    cols = np.concatenate([p, q, q, p])
    data = np.concatenate([G, G, -G, -G])
    return sp.coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()


def gaussian_annulus_weights(r_faces: np.ndarray, w: float, r_cut: float) -> np.ndarray:
    """Integral of exp(-2 r^2/w^2) 2 pi r dr over each annular face, clipped at r_cut (m^2)."""
    ra = np.minimum(r_faces[:-1], r_cut)
    rb = np.minimum(r_faces[1:], r_cut)
    return 0.5 * math.pi * w ** 2 * (np.exp(-2.0 * ra ** 2 / w ** 2) - np.exp(-2.0 * rb ** 2 / w ** 2))


def beam_annulus_weights(r_faces: np.ndarray, laser: "Laser", r_cut: float) -> np.ndarray:
    """Integral of the pump's spatial profile g(r) 2 pi r dr over each annular face, clipped at r_cut (m^2):
    Gaussian exp(-2 r^2/w^2), or the flat-top disc (1 for r <= w, the exact covered area of each annulus)."""
    if laser.beam == "flat":
        edge = min(r_cut, laser.w)
        ra = np.minimum(r_faces[:-1], edge)
        rb = np.minimum(r_faces[1:], edge)
        return math.pi * (rb ** 2 - ra ** 2)
    return gaussian_annulus_weights(r_faces, laser.w, r_cut)


def probe_weights(cfg: SimConfig, grid: Grid, w: Optional[float] = None) -> np.ndarray:
    """Normalised radial weights for the probe-averaged surface temperature (1/e^2 radius `w`, default the
    pump-face probe `laser.probe_w`; the far-face probe passes `laser.probe_w_far_eff`)."""
    w = cfg.laser.probe_w if w is None else w
    if w <= 0:
        wts = np.zeros(grid.nr)
        wts[0] = 1.0
        return wts
    wts = gaussian_annulus_weights(grid.r_faces, w, cfg.geometry.R_cu)
    return wts / wts.sum()


def sink_conductances(cfg: SimConfig, grid: Grid, k: np.ndarray) -> np.ndarray:
    """Conductance (W/K) from each cell to the ambient through an isothermal boundary, shape (N,): the far face
    of the last cell row when the bottom stack ends in a heat sink, the outer cylindrical face of the last
    radial column when `Geometry.outer_bc` is "isothermal"; zero otherwise."""
    nr, nz = grid.nr, grid.nz
    g = np.zeros(nr * nz)
    geo = cfg.geometry
    if cfg.bottom.enabled and cfg.bottom.sink == "isothermal":
        g[-nr:] = k[-1, :] * grid.face_area_z / (0.5 * grid.dz_c[-1])
    if geo.outer_bc == "isothermal":
        A_side = 2.0 * math.pi * grid.r_faces[-1] * grid.dz_c                    # (nz,) outer face area per row
        g2 = g.reshape(nz, nr)
        g2[:, -1] += k[:, -1] * A_side / (grid.r_faces[-1] - grid.r_c[-1])
    elif geo.outer_bc == "convective":
        h_out = geo.face_h if geo.outer_h is None else geo.outer_h
        if h_out > 0:                                 # convective edge: h A_side per row (ambient T0), no cell resistance
            A_side = 2.0 * math.pi * grid.r_faces[-1] * grid.dz_c
            g2 = g.reshape(nz, nr)
            g2[:, -1] += h_out * A_side
    elif geo.outer_bc != "adiabatic":
        raise ValueError(f"Geometry.outer_bc must be 'adiabatic', 'isothermal' or 'convective', got {geo.outer_bc!r}")
    if geo.face_h > 0:                                # convective faces z = 0 and z = L (air-backed plate)
        if cfg.bottom.enabled:
            raise ValueError("Geometry.face_h needs the bottom stack disabled (the far face must be the domain's last row)")
        g2 = g.reshape(nz, nr)
        g2[0, :] += geo.face_h * grid.face_area_z
        g2[-1, :] += geo.face_h * grid.face_area_z
    return g


def far_face_reconstructor(cfg: SimConfig, grid: Grid, k: np.ndarray, r_extra: np.ndarray, g_sink: np.ndarray) -> Callable:
    """Function T2 (nz, nr) -> temperature of the far face z = L of the rod, (nr,), reconstructed the same
    second-order way as the pump face: T_face = T_c - q_out * (z_face - z_c) / k with q_out the flux leaving the
    last rod cell row through that face (zero for the adiabatic face, the sink flux for an isothermal face, the
    axial link flux when a bottom stack follows).  This is what a probe on the far face sees.  Linear in T2, so
    it applies to complex amplitudes as well."""
    nr, nz = grid.nr, grid.nz
    j_L = min(max(int(np.searchsorted(grid.z_faces, cfg.geometry.L, side="left")) - 1, 0), nz - 1)   # row ending at z = L
    d_far = grid.z_faces[j_L + 1] - grid.z_c[j_L]
    if j_L == nz - 1:
        g_bottom = np.zeros(nr)                            # W/K through the domain's last face only (no side sink)
        if cfg.bottom.enabled and cfg.bottom.sink == "isothermal":
            g_bottom = k[-1, :] * grid.face_area_z / (0.5 * grid.dz_c[-1])
        if cfg.geometry.face_h > 0 and not cfg.bottom.enabled:
            g_bottom = g_bottom + cfg.geometry.face_h * grid.face_area_z     # convective far face (flux h T_c, first order)
        g_far = g_bottom / grid.face_area_z                # W/(m^2 K)

        def far_face(T2):
            return T2[j_L] - g_far * T2[j_L] * d_far / k[j_L, :]
    else:
        R_far = d_far / k[j_L, :] + (grid.z_c[j_L + 1] - grid.z_faces[j_L + 1]) / k[j_L + 1, :] + r_extra[j_L]

        def far_face(T2):
            return T2[j_L] - (T2[j_L] - T2[j_L + 1]) / R_far * d_far / k[j_L, :]
    return far_face


# ----------------------------------------------------------------------------- result
@dataclass
class SimResult:
    config: SimConfig
    grid: Grid
    material: np.ndarray            # (nz, nr)
    times: np.ndarray               # (nt,)
    T_surface: np.ndarray           # (nt, nr) temperature of the z=0 cell row
    T_probe: np.ndarray             # (nt,) probe-weighted surface temperature
    T_axis: np.ndarray              # (nt, nz) temperature along r~0
    snapshots: list                 # [(t, T(nz, nr))]
    E_in: np.ndarray                # (nt,) cumulative absorbed energy, J
    E_stored: np.ndarray            # (nt,) stored thermal energy, J
    pulse: np.ndarray               # (nt,) f(t)
    wall_time: float
    diagnostics: dict = field(default_factory=dict)
    is_3d: bool = False             # True: solved in (r, theta, z); snapshots/T_surface/material hold the (x, z) plane (nz, 2 nr)
    n_theta: int = 1
    E_out: Optional[np.ndarray] = None   # (nt,) cumulative heat lost to the heat sink below the pad, J
    T_far: Optional[np.ndarray] = None   # (nt, nr) temperature of the far face z = L of the rod (2-D solver)
    T_probe_far: Optional[np.ndarray] = None   # (nt,) probe-weighted far-face temperature (2-D solver)

    @property
    def E_lost(self) -> np.ndarray:
        return self.E_out if self.E_out is not None else np.zeros_like(self.E_in)

    @property
    def energy_error(self) -> float:
        """Relative energy-balance error at the end of the run: stored + lost to the sink - absorbed."""
        return float((self.E_stored[-1] + self.E_lost[-1] - self.E_in[-1]) / self.E_in[-1])

    @property
    def energy_error_max(self) -> float:
        E = np.where(self.E_in > 0, self.E_in, np.nan)
        return float(np.nanmax(np.abs(self.E_stored + self.E_lost - self.E_in) / E))

    @property
    def dT_probe(self) -> np.ndarray:
        return self.T_probe - self.config.numerics.T0

    @property
    def dT_probe_far(self) -> Optional[np.ndarray]:
        """Probe-weighted temperature rise of the far face z = L (None when the run did not record it)."""
        return None if self.T_probe_far is None else self.T_probe_far - self.config.numerics.T0

    @property
    def n_cells(self) -> int:
        return self.grid.n_cells

    @property
    def n_steps(self) -> int:
        return len(self.times) - 1


# ----------------------------------------------------------------------------- solver
def run_simulation(
    cfg: SimConfig,
    progress: Optional[Callable[[float], None]] = None,
    store_fields: bool = True,
) -> SimResult:
    t_start = time.perf_counter()
    grid = build_grid(cfg)
    mat = material_map(cfg, grid)
    k, rho_cp = _property_arrays(cfg, mat)
    nr, nz = grid.nr, grid.nz
    N = nr * nz

    C = (rho_cp * grid.volume).ravel()                       # J/K per cell
    r_extra = interface_resistance(cfg, grid)
    Lap = assemble_laplacian(grid, k, r_extra)
    # heat sink below the thermal pad: the far face of the last cell row is held at ambient (theta = 0)
    g_sink = sink_conductances(cfg, grid, k)
    if g_sink.any():
        Lap = (Lap + sp.diags(g_sink)).tocsr()
    Cdiag = sp.diags(C)
    times = cfg.time_grid()
    dts = np.diff(times)

    thetas = cfg.theta_schedule(times)
    lu, B, key_cur, n_factor = None, None, None, 0

    def factorise(dt, theta):
        A = (Cdiag * (1.0 / dt) + theta * Lap).tocsc()
        return spla.splu(A), (Cdiag * (1.0 / dt) - (1.0 - theta) * Lap).tocsr()

    # surface source (W per cell at f = 1): copper cells of the j = 0 row
    la = cfg.laser
    q_abs = la.I0 * (1.0 - la.reflectivity)
    Wsrc = beam_annulus_weights(grid.r_faces, la, cfg.geometry.R_cu)
    Wsrc[mat[0, :] != MAT_COPPER] = 0.0          # transparent silica surface receives nothing
    src = np.zeros(N)
    src[:nr] = q_abs * Wsrc

    n_steps = len(times) - 1
    pulse = la.f(times)
    T0 = cfg.numerics.T0
    # The problem is linear: integrate the temperature *rise* theta = T - T0 (avoids cancellation in
    # the energy balance) and add T0 on output.
    T = np.zeros(N)

    # Surface (face) temperature reconstruction: the cell centre sits at dz0/2 below the face, so
    # T_face = T_c + q_face * (dz0/2) / k for the heated copper cells (second-order, exact for a
    # linear profile).  This is the quantity a thermoreflectance probe sees.
    dz0 = grid.dz_c[0]
    q_face_unit = src[:nr] / grid.face_area_z          # W/m^2 at f = 1
    face_corr = q_face_unit * (0.5 * dz0) / k[0, :]    # K at f = 1

    far_face = far_face_reconstructor(cfg, grid, k, r_extra, g_sink)
    pw = probe_weights(cfg, grid)
    pw_far = probe_weights(cfg, grid, la.probe_w_far_eff)
    T_surface = np.empty((n_steps + 1, nr))
    T_probe = np.empty(n_steps + 1)
    T_far = np.empty((n_steps + 1, nr))
    T_probe_far = np.empty(n_steps + 1)
    T_axis = np.empty((n_steps + 1, nz))
    E_in = np.zeros(n_steps + 1)
    E_stored = np.zeros(n_steps + 1)
    E_out = np.zeros(n_steps + 1)
    if store_fields:
        snap_idx = set(np.unique(np.linspace(0, n_steps, cfg.numerics.n_snapshots).round().astype(int)))
    else:
        snap_idx = set()
    snapshots = []

    def record(n):
        T2 = T.reshape(nz, nr)
        Ts = T2[0] + face_corr * pulse[n] + T0
        T_surface[n] = Ts
        T_probe[n] = pw @ Ts
        Tf = far_face(T2) + T0
        T_far[n] = Tf
        T_probe_far[n] = pw_far @ Tf
        T_axis[n] = T2[:, 0] + T0
        E_stored[n] = float(C @ T)
        if n in snap_idx:
            snapshots.append((times[n], T2 + T0))

    record(0)
    report_every = max(1, n_steps // 100)
    src_total = src.sum()
    f_mean = la.f_mean(times[:-1], times[1:])       # exact step-averaged pulse profile
    for n in range(n_steps):
        dt, theta = dts[n], thetas[n]
        if key_cur is None or abs(dt - key_cur[0]) > 1e-12 * key_cur[0] or theta != key_cur[1]:
            lu, B = factorise(dt, theta)            # one LU per constant (dt, theta) block
            key_cur = (dt, theta)
            n_factor += 1
        f_half = f_mean[n]
        rhs = B @ T + src * f_half
        T_old = T
        T = lu.solve(rhs)
        E_in[n + 1] = E_in[n] + f_half * src_total * dt
        E_out[n + 1] = E_out[n] + dt * float(g_sink @ (theta * T + (1.0 - theta) * T_old))   # consistent with the theta scheme
        record(n + 1)
        if progress is not None and (n % report_every == 0 or n == n_steps - 1):
            progress((n + 1) / n_steps)

    diag = cfg.diagnostics()
    diag.update(
        n_cells=N, nr=nr, nz=nz, absorbed_energy=float(E_in[-1]), n_factorisations=n_factor,
        absorbed_fraction_in_rod=float(Wsrc.sum() / la.beam_area),
    )
    return SimResult(
        config=cfg, grid=grid, material=mat, times=times, T_surface=T_surface, T_probe=T_probe,
        T_axis=T_axis, snapshots=snapshots, E_in=E_in, E_stored=E_stored, pulse=pulse,
        wall_time=time.perf_counter() - t_start, diagnostics=diag, E_out=E_out,
        T_far=T_far, T_probe_far=T_probe_far,
    )


def baseline_config(cfg: SimConfig) -> SimConfig:
    """Same configuration without any void (reference for the void signal).  The primary void is kept
    (disabled) and the extra voids are kept too: `voids` is empty once the primary void is disabled, while the
    grid zones (built from void and extra_voids regardless of `enabled`) stay identical.  A baseline on a
    different grid would differ from the void run by a discretisation offset present from t = 0, which for
    many small voids is as large as the void signal itself."""
    if cfg.voxel is not None:                        # voxel material: the same via with its voids filled with copper
        return replace(cfg, voxel=cfg.voxel.filled_copy())
    return replace(cfg, void=replace(cfg.void, enabled=False))


def random_voids(n: int, r_half: float, thickness: float, geometry: Geometry, seed: int = 0, template: Optional[VoidSpec] = None) -> list:
    """`n` identical voids spread uniformly over the copper rod's volume: centre radius with uniform area
    density inside R_cu - r_half, azimuth uniform, centre depth uniform so that the void stays inside the
    rod.  Voids may overlap (their union is the air region).  Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    base = template or VoidSpec()
    voids = []
    r_max = max(0.0, geometry.R_cu - r_half)
    for _ in range(n):
        rc = r_max * math.sqrt(rng.random())
        th = 2.0 * math.pi * rng.random()
        zc = 0.5 * thickness + rng.random() * max(0.0, geometry.L - thickness)
        voids.append(replace(base, enabled=True, depth=zc - 0.5 * thickness, thickness=thickness, r_center=rc, theta=th,
                             r_half=r_half, shape="ellipse"))
    return voids


def refined_config(cfg: SimConfig, factor: float) -> SimConfig:
    """Spatially refined configuration: dz, dr divided by `factor`, void resolution multiplied by it
    (dt follows via the fixed Fo)."""
    n = cfg.numerics
    return replace(cfg, numerics=replace(n, dz=n.dz / factor, dr=cfg.dr / factor,
                                         void_cells=max(1, int(round(n.void_cells * factor)))))


def void_signal(base: SimResult, void: SimResult) -> dict:
    """Metrics of the thermoreflectance void signature (probe temperature difference)."""
    t = void.times
    if len(base.times) != len(t) or not np.allclose(base.times, t):
        Tb = np.interp(t, base.times, base.T_probe)
    else:
        Tb = base.T_probe
    dT = void.T_probe - Tb
    rise_b = Tb - base.config.numerics.T0
    i_peak = int(np.argmax(np.abs(dT)))
    # Relative contrast where the baseline rise is still resolvable (>= 1e-3 of its peak; deep voids
    # under short pulses respond when the surface has cooled to ~1e-4 of the peak, so the threshold
    # must be well below the classic 1%).
    valid = rise_b > 1e-3 * rise_b.max()
    contrast = np.zeros_like(dT)
    contrast[valid] = dT[valid] / rise_b[valid]
    i_c = int(np.argmax(np.abs(contrast)))
    contrast_at_peak = float(dT[i_peak] / rise_b[i_peak]) if rise_b[i_peak] > 0 else float("nan")
    return dict(
        dT=dT, contrast=contrast, Tb=Tb,
        peak_dT=float(dT[i_peak]), t_peak=float(t[i_peak]), contrast_at_peak=contrast_at_peak,
        peak_contrast=float(contrast[i_c]), t_peak_contrast=float(t[i_c]),
        peak_rise_base=float(rise_b.max()),
        peak_rise_void=float((void.T_probe - void.config.numerics.T0).max()),
    )
