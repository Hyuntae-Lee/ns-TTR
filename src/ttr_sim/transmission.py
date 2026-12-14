"""CW transmission mode (docs/cw-transmission-spec.md, step 2): configuration builder and step-response run.

Geometry / conventions
----------------------
* z = 0 is the PUMP face (heat source), z = L the opposite (far) face; both faces are adiabatic (air), the
  bottom stack of the reflection mode is disabled.
* r <= R_cu copper, R_cu < r <= R_out silica.  Outer boundary option `outer` (spec §2.1):
    "far"               : large adiabatic shell (automatic radius, 4 silica diffusion lengths of the window); valid
                          until the heat reaches it, which `StepResponse.warnings` reports.
    "neighbor_sink"     : isothermal (ambient) boundary at r = pitch - R_cu: the neighbouring vias as perfect heat
                          sinks, the LOWER bound of the DC / low-frequency signal.
    "neighbor_adiabatic": adiabatic boundary at r = pitch / 2 (the symmetry cell of the array), the UPPER bound.
    "convective"        : the plate's edge at r = R_out (required) losing heat to the ambient with `outer_h` (default
                          `face_h`); with `face_h` > 0 both faces lose heat too (plate in air, long-time saturation,
                          client cross-check plan §5).  Default off: nothing changes below ~0.1 s.
  The truth lies between the two neighbour options; their spread measures how much the late-time signal is
  governed by the array rather than by the via.
* Pump: CW, switched on at t = 0, incident power `power`, flat-top spot of equivalent circular radius
  a = sqrt(6 um * 5 um) ~ 5.5 um (12 x 10 um ellipse), absorbed fraction 1 - reflectivity.
* Probes: Gaussian weights, 1/e^2 radius 4 um on both faces.
* `pulse_config` / `run_pulse_response`: the same geometry driven by a single square pulse (`tau_p`, `energy`)
  instead of the CW step, for the pulsed transmission configurations of the client cross-check
  (docs/client-crosscheck-plan.md §2); the core records both faces for any laser mode.

Grid / time stepping (all through the existing `SimConfig` machinery, nothing CW-specific in the solver)
* `Laser.tau_p` is not a pulse width in CW mode; it only sets the surface-layer refinement 10 sqrt(alpha tau_p)
  of the grid.  The builder uses tau_p = a^2 / alpha_cu (radial equilibration time of the spot), i.e. a surface
  layer of 10 spot radii, which covers the spreading-resistance region next to the pump spot.
* `Numerics.far_layer` adds a uniform zone against the far face so the far probe sits on a resolved face.
* The time step grows geometrically from the start (the source has no end), `dt_growth` per step.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np

import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .materials import COPPER, FUSED_SILICA, Material
from .solver import (
    MAT_COPPER, BottomStack, Geometry, Laser, Numerics, SimConfig, SimResult, VoidSpec, _property_arrays,
    assemble_laplacian, beam_annulus_weights, build_grid, far_face_reconstructor, interface_resistance, material_map,
    probe_weights, run_simulation, sink_conductances,
)
from .solver3d import needs_3d, run_simulation_3d

PUMP_SPOT_RADIUS = math.sqrt(6e-6 * 5e-6)   # equivalent circular radius of the flat 12 x 10 um elliptical spot, m
PROBE_RADIUS = 4e-6                         # 1/e^2 radius of the 8 um probe spots, m
DEFAULT_WINDOW = 20e-3                      # observation window, s (~10 L^2/alpha for the 500 um copper via)
DEFAULT_POWER = 10e-3                       # incident pump power, W
DEFAULT_REFLECTIVITY = 0.6                  # Cu reflectivity at 532 nm after CMP (spec §6, unconfirmed)
OUTER_OPTIONS = ("far", "neighbor_sink", "neighbor_adiabatic", "convective")


def null_void() -> VoidSpec:
    """A disabled void with zero extent: the grid then gets no void refinement zones at all."""
    return VoidSpec(enabled=False, thickness=0.0, r_half=0.0)


def cw_config(
    power: float = DEFAULT_POWER,
    reflectivity: float = DEFAULT_REFLECTIVITY,
    L: float = 500e-6,
    R_cu: float = 40e-6,
    pump_radius: float = PUMP_SPOT_RADIUS,
    spot_axes: Optional[tuple] = None,
    spot_offset: float = 0.0,
    probe_w: float = PROBE_RADIUS,
    t_end: float = DEFAULT_WINDOW,
    void: Optional[VoidSpec] = None,
    extra_voids: tuple = (),
    outer: str = "far",
    pitch: Optional[float] = None,
    R_out: Optional[float] = None,
    f_min: Optional[float] = None,
    homogeneous_copper: bool = False,
    dz: float = 2.5e-6,
    far_layer: Optional[float] = None,
    dt_growth: float = 1.05,
    stretch: float = 1.10,
    copper: Material = COPPER,
    silica: Material = FUSED_SILICA,
    c_tr: float = -1.5e-4,
    beam: str = "flat",
    face_h: float = 0.0,
    outer_h: Optional[float] = None,
    **numerics,
) -> SimConfig:
    """SimConfig for the CW transmission measurement (pump at z = 0, probes on both faces, far face adiabatic).

    `void` (and `extra_voids`) follow the reflection-mode `VoidSpec` with depths measured from the pump face;
    None gives the void-free baseline.  `outer` selects the boundary at the outer radius (module docstring);
    the neighbour options need the via `pitch`.  `R_out` overrides the automatic outer radius of "far"
    (R_out = R_cu: no silica at all, an adiabatic rod side, used by the 1-D analytic checks).
    `f_min` (lowest lock-in frequency, Hz) widens the automatic "far" shell to at least 3 glass thermal
    penetration depths sqrt(alpha_g / (pi f_min)) so the frequency-domain solve does not see the boundary.
    `spot_axes` = (diameter along x, diameter along y) replaces the equivalent circular spot by the true flat
    ellipse and `spot_offset` displaces its centre along x (alignment error); either makes the step response
    run in the 3-D solver (spec step 7; the frequency-domain solve stays axisymmetric).
    `beam` is the spatial profile of the spot: "flat" (spec §6, default) or "gaussian" (`pump_radius` is then
    the 1/e^2 radius).  `face_h` [W/(m^2 K)] adds convection to the ambient on both faces (0: adiabatic, default)
    and `outer` = "convective" on the edge r = `R_out` with `outer_h` (default `face_h`).
    `**numerics` are forwarded to `Numerics`.
    """
    if beam not in ("flat", "gaussian"):
        raise ValueError(f"beam must be 'flat' or 'gaussian', got {beam!r}")
    if outer not in OUTER_OPTIONS:
        raise ValueError(f"outer must be one of {OUTER_OPTIONS}, got {outer!r}")
    outer_bc = "adiabatic"
    if outer == "neighbor_sink":
        if pitch is None or pitch <= 2.0 * R_cu:
            raise ValueError("neighbor_sink needs pitch > 2 R_cu")
        R_out, outer_bc = pitch - R_cu, "isothermal"
    elif outer == "neighbor_adiabatic":
        if pitch is None or pitch <= 2.0 * R_cu:
            raise ValueError("neighbor_adiabatic needs pitch > 2 R_cu")
        R_out = 0.5 * pitch
    elif outer == "convective":
        if R_out is None or R_out <= R_cu:
            raise ValueError("convective needs the plate radius R_out > R_cu")
        outer_bc = "convective"
    elif R_out is None and f_min is not None and f_min > 0:
        shell_mat = copper if homogeneous_copper else silica
        R_auto = R_cu + max(2.0 * R_cu, 4.0 * math.sqrt(shell_mat.alpha * t_end))     # build_grid's automatic shell
        R_out = max(R_auto, R_cu + 3.0 * penetration_depth(f_min, shell_mat))
    if power <= 0:
        raise ValueError("power must be positive")
    if t_end <= 0:
        raise ValueError("t_end must be positive")
    w_b = None
    if spot_axes is not None:
        pump_radius, w_b = 0.5 * float(spot_axes[0]), 0.5 * float(spot_axes[1])
    laser = Laser(
        tau_p=max(pump_radius, w_b or 0.0) ** 2 / copper.alpha,     # grid surface layer = 10 spot radii (module docstring)
        profile="square", mode="cw", power=power,
        w=pump_radius, w_b=w_b, x_offset=float(spot_offset), beam=beam, reflectivity=reflectivity,
        probe_w=probe_w, probe_w_far=probe_w, c_tr=c_tr,
    )
    num = Numerics(
        dz=dz, t_end_mode="absolute", t_end_abs=t_end,
        far_layer=(8.0 * dz if far_layer is None else far_layer),
        dt_growth=dt_growth, stretch=stretch, **numerics,
    )
    return SimConfig(
        geometry=Geometry(R_cu=R_cu, L=L, homogeneous_copper=homogeneous_copper, R_out=R_out, outer_bc=outer_bc,
                          face_h=float(face_h), outer_h=outer_h),
        void=(null_void() if void is None else void),
        extra_voids=tuple(extra_voids),
        laser=laser, numerics=num, copper=copper, silica=silica,
        bottom=BottomStack(enabled=False),
    )


def pulse_config(tau_p: float = 100e-6, energy: float = 10e-6, **kw) -> SimConfig:
    """SimConfig of the same transmission geometry (pump at z = 0, probes on both faces, far face adiabatic)
    heated by ONE square pulse of width `tau_p` [s] and incident energy `energy` [J] instead of the CW step.
    All other arguments are those of `cw_config` (`power` is not accepted).  The grid's surface layer follows
    the pulse width as in reflection mode (10 sqrt(alpha tau_p), capped at the rod length); the time step is
    constant during the pulse and grows afterwards.  Run it with `run_pulse_response`."""
    if "power" in kw:
        raise TypeError("pulse_config takes energy, not power")
    if tau_p <= 0 or energy <= 0:
        raise ValueError("tau_p and energy must be positive")
    cfg = cw_config(power=1.0, **kw)
    laser = replace(cfg.laser, mode="pulse", profile="square", tau_p=float(tau_p), energy=float(energy), power=0.0)
    return replace(cfg, laser=laser)


class _TwoFaceResponse:
    """Properties shared by the step and the pulse response (both faces, thermoreflectance signals)."""
    t: np.ndarray
    dT_pump: np.ndarray
    dT_far: np.ndarray
    result: SimResult

    @property
    def c_tr(self) -> float:
        return self.result.config.laser.c_tr

    @property
    def dRR_pump(self) -> np.ndarray:
        """Thermoreflectance signal dR/R of the pump-face probe."""
        return self.c_tr * self.dT_pump

    @property
    def dRR_far(self) -> np.ndarray:
        return self.c_tr * self.dT_far

    @property
    def dT_diff(self) -> np.ndarray:
        """Pump-face minus far-face rise (the two-face temperature difference of spec §3)."""
        return self.dT_pump - self.dT_far

    @property
    def diagnostics(self) -> dict:
        return self.result.diagnostics


@dataclass
class StepResponse(_TwoFaceResponse):
    """Step response of the CW transmission configuration (temperature rises in K, times in s)."""
    t: np.ndarray                 # (nt,)
    dT_pump: np.ndarray           # (nt,) probe-weighted rise of the pump face z = 0
    dT_far: np.ndarray            # (nt,) probe-weighted rise of the far face z = L
    P_abs: float                  # absorbed pump power, W
    P_in: float                   # incident pump power, W
    energy_error: float           # (stored - absorbed) / absorbed at the end of the window
    energy_error_max: float       # same, worst step
    E_in: np.ndarray              # (nt,) cumulative absorbed energy, J
    E_stored: np.ndarray          # (nt,) stored thermal energy, J
    E_out: np.ndarray             # (nt,) heat released to isothermal boundaries (neighbour sink), J
    result: SimResult
    warnings: list = field(default_factory=list)


@dataclass
class PulseResponse(_TwoFaceResponse):
    """Response of the transmission configuration to one square pulse (`pulse_config`): rises in K, times in s."""
    t: np.ndarray                 # (nt,)
    dT_pump: np.ndarray           # (nt,) probe-weighted rise of the pump face z = 0
    dT_far: np.ndarray            # (nt,) probe-weighted rise of the far face z = L
    E_abs: float                  # absorbed pulse energy, J
    E_inc: float                  # incident pulse energy, J
    tau_p: float                  # pulse width, s
    energy_error: float           # (stored - absorbed) / absorbed at the end of the window
    energy_error_max: float       # same, worst step
    E_in: np.ndarray              # (nt,) cumulative absorbed energy, J
    E_stored: np.ndarray          # (nt,) stored thermal energy, J
    E_out: np.ndarray             # (nt,) heat released to isothermal boundaries (neighbour sink), J
    result: SimResult
    warnings: list = field(default_factory=list)

    @property
    def P_abs(self) -> float:
        """Absorbed power during the pulse, W (the step-response equivalent while the pulse is on)."""
        return self.E_abs / self.tau_p


def penetration_depth(f: float, mat: Material = FUSED_SILICA) -> float:
    """Thermal penetration depth sqrt(alpha / (pi f)) of a harmonic at f [Hz], m."""
    return math.sqrt(mat.alpha / (math.pi * f))


def outer_radius(cfg: SimConfig) -> float:
    """Outer radius of the computational domain actually used (automatic shell or `Geometry.R_out`)."""
    return float(build_grid(cfg).r_faces[-1])


def rod_area(cfg: SimConfig) -> float:
    return math.pi * cfg.geometry.R_cu ** 2


def run_step_response(cfg: SimConfig, progress: Optional[Callable[[float], None]] = None,
                      store_fields: bool = True) -> StepResponse:
    """Run the CW step response and return both probe signals with the absorbed power and the energy balance."""
    if not cfg.laser.is_cw:
        raise ValueError("run_step_response needs a CW laser (Laser.mode == 'cw'); use cw_config()")
    if needs_3d(cfg):
        res = run_simulation_3d(cfg, progress=progress, store_fields=store_fields)
    else:
        res = run_simulation(cfg, progress=progress, store_fields=store_fields)
    la = cfg.laser
    P_abs = la.power * (1.0 - la.reflectivity) * res.diagnostics["absorbed_fraction_in_rod"]
    return StepResponse(
        t=res.times, dT_pump=res.dT_probe, dT_far=res.dT_probe_far, P_abs=P_abs, P_in=la.power,
        energy_error=res.energy_error, energy_error_max=res.energy_error_max,
        E_in=res.E_in, E_stored=res.E_stored, E_out=res.E_lost, result=res, warnings=_shell_warnings(cfg, res),
    )


def _shell_warnings(cfg: SimConfig, res: SimResult) -> list:
    """Solver warnings plus spec §2.1: the "far" (adiabatic, automatic) boundary is only valid while the heat
    has not reached it."""
    warnings = list(res.diagnostics.get("warnings", []))
    outer_mat = cfg.copper if cfg.geometry.homogeneous_copper else cfg.silica
    R_max = float(res.grid.r_faces[-1])
    shell = R_max - cfg.geometry.R_cu
    if shell > 0 and cfg.geometry.outer_bc == "adiabatic":
        L_out = math.sqrt(outer_mat.alpha * cfg.t_end)
        if L_out > 0.8 * shell:
            warnings.append(
                f"외곽 침투 깊이 sqrt(α_shell·t_end) = {L_out * 1e6:.0f} μm 가 껍질 두께의 80%({0.8 * shell * 1e6:.0f} μm)를 넘습니다. "
                "외곽 단열 경계('far')가 후반부 결과에 영향을 줍니다."
            )
    return warnings


def run_pulse_response(cfg: SimConfig, progress: Optional[Callable[[float], None]] = None,
                       store_fields: bool = True) -> PulseResponse:
    """Run the single-pulse transmission configuration (`pulse_config`) and return both probe signals with the
    absorbed energy and the energy balance."""
    la = cfg.laser
    if la.is_cw or la.profile != "square":
        raise ValueError("run_pulse_response needs a square pulse laser; use pulse_config()")
    if cfg.bottom.enabled:
        raise ValueError("run_pulse_response is the transmission geometry (BottomStack disabled); use pulse_config()")
    if needs_3d(cfg):
        res = run_simulation_3d(cfg, progress=progress, store_fields=store_fields)
    else:
        res = run_simulation(cfg, progress=progress, store_fields=store_fields)
    E_abs = la.energy * (1.0 - la.reflectivity) * res.diagnostics["absorbed_fraction_in_rod"]
    # the reflection-mode warning about the adiabatic back face does not apply: here z = L is the physical
    # (air-backed) far face of the transmission geometry, like in CW mode
    warnings = [w for w in _shell_warnings(cfg, res) if not w.startswith("열 침투 깊이")]
    return PulseResponse(
        t=res.times, dT_pump=res.dT_probe, dT_far=res.dT_probe_far, E_abs=E_abs, E_inc=la.energy, tau_p=la.tau_p,
        energy_error=res.energy_error, energy_error_max=res.energy_error_max,
        E_in=res.E_in, E_stored=res.E_stored, E_out=res.E_lost, result=res, warnings=warnings,
    )


def pulse_from_step(t, S, tau_p: float, t_out=None) -> tuple:
    """Square-pulse response from a step response by superposition (the model is linear):
    y(t) = S(t) - S(t - tau_p), a pulse of width tau_p and energy power * tau_p for a step of `power`.
    S is interpolated with a monotone cubic (PCHIP) between the step's time nodes and taken as 0 before t = 0.
    `t_out` defaults to the step nodes plus the same nodes shifted by tau_p plus the instant just before the
    switch-off (tau_p (1 - 1e-9)): the pump-face rise includes the surface flux correction while the source is on
    (`run_simulation` records T + corr f(t)), so the end of the pulse is its peak, and t = tau_p itself is the
    value right after the switch-off.  Returns (t_out, y)."""
    from scipy.interpolate import PchipInterpolator
    t = np.asarray(t, float)
    S = np.asarray(S, float)
    if t_out is None:
        t_out = np.union1d(np.union1d(t, (t + tau_p)[t + tau_p <= t[-1]]), [tau_p * (1.0 - 1e-9)])
    t_out = np.asarray(t_out, float)
    f = PchipInterpolator(t, S, extrapolate=False)
    s_now = np.nan_to_num(f(np.clip(t_out, t[0], t[-1])))
    shifted = t_out - tau_p
    s_late = np.where(shifted >= t[0], np.nan_to_num(f(np.clip(shifted, t[0], t[-1]))), 0.0)
    return t_out, s_now - s_late


# ----------------------------------------------------------------------------- 1-D reference (Carslaw & Jaeger)
def slab_step_response(z, t, q: float, L: float, mat: Material = COPPER, n_terms: int = 200) -> np.ndarray:
    """Temperature rise of a slab 0 <= z <= L, initially at 0, with constant flux q (W/m^2) entering at z = 0
    from t = 0 and the face z = L insulated (Carslaw & Jaeger, Conduction of Heat in Solids, §3.8):

        T = (q L / k) [ alpha t / L^2 + (3 (L - z)^2 - L^2) / (6 L^2)
                        - (2 / pi^2) sum_{n>=1} (-1)^n / n^2 exp(-n^2 pi^2 alpha t / L^2) cos(n pi (L - z) / L) ]

    Broadcasts over z and t.  Negative t gives 0."""
    z = np.asarray(z, dtype=float)
    t = np.asarray(t, dtype=float)
    tau = mat.alpha * np.clip(t, 0.0, None) / L ** 2
    x = (L - z) / L
    n = np.arange(1, n_terms + 1, dtype=float)
    shape = np.broadcast(tau, x).shape
    tau_b = np.broadcast_to(tau, shape)[..., None]
    x_b = np.broadcast_to(x, shape)[..., None]
    series = np.sum((-1.0) ** n / n ** 2 * np.exp(-(n * math.pi) ** 2 * tau_b) * np.cos(n * math.pi * x_b), axis=-1)
    theta = tau + (3.0 * x ** 2 - 1.0) / 6.0 - 2.0 / math.pi ** 2 * series
    return np.where(t > 0.0, q * L / mat.k * theta, 0.0)


def slab_far_face_step(t, q: float, L: float, mat: Material = COPPER, n_terms: int = 200) -> np.ndarray:
    """Far-face (z = L) rise of `slab_step_response`: its linear asymptote is (q / (rho c L)) (t - L^2 / (6 alpha)),
    i.e. the time intercept L^2 / (6 alpha) of spec §1 (the CW-step counterpart of Parker's half-rise time)."""
    return slab_step_response(L, t, q, L, mat, n_terms)


def slab_intercept(L: float, mat: Material = COPPER) -> float:
    """Time intercept L^2 / (6 alpha) of the far-face linear asymptote, s."""
    return L ** 2 / (6.0 * mat.alpha)


# ----------------------------------------------------------------------------- frequency-domain direct solve (spec §2.4)
@dataclass
class FrequencyResponse:
    """Complex temperature amplitudes per unit absorbed-power amplitude [K/W] at the two probes:
    (Lap + i omega C) T^ = src, same matrices as the time integrator; dT(t) = Re(H e^{i omega t}) for
    P_abs(t) = Re(e^{i omega t}), so arg H <= 0 is the lag."""
    freqs: np.ndarray             # Hz
    H_pump: np.ndarray            # complex, K/W
    H_far: np.ndarray             # complex, K/W
    P_abs: float                  # absorbed power of the configuration, W (for lock-in amplitudes)
    n_cells: int
    wall_time: float
    warnings: list = field(default_factory=list)

    @property
    def amplitude_far(self) -> np.ndarray:
        return np.abs(self.H_far)

    @property
    def phase_far_deg(self) -> np.ndarray:
        return np.degrees(np.angle(self.H_far))


def frequency_response(cfg: SimConfig, freqs, progress: Optional[Callable[[float], None]] = None) -> FrequencyResponse:
    """Direct harmonic solution on the CW grid: one complex sparse LU per frequency.  The pump face is
    reconstructed with the (complex) flux correction like the time solver, the far face with the same
    far-face reconstructor; both are probe-weighted.  Exact for the discretised system, so it cross-checks
    the time integrator (step response -> FFT) and gives lock-in amplitude / phase without any transient."""
    t_start = time.perf_counter()
    if any(v.r_center > 0.0 for v in cfg.voids):
        raise NotImplementedError("the frequency-domain solve is axisymmetric: off-axis voids need the step-response FFT route")
    if not cfg.laser.axisymmetric:
        cfg = replace(cfg, laser=replace(cfg.laser, w=math.sqrt(cfg.laser.w * cfg.laser.w_b_eff), w_b=None, x_offset=0.0))
    grid = build_grid(cfg)
    mat = material_map(cfg, grid)
    k, rho_cp = _property_arrays(cfg, mat)
    nr, nz = grid.nr, grid.nz
    N = nr * nz
    C = (rho_cp * grid.volume).ravel()
    r_extra = interface_resistance(cfg, grid)
    Lap = assemble_laplacian(grid, k, r_extra)
    g_sink = sink_conductances(cfg, grid, k)
    if g_sink.any():
        Lap = (Lap + sp.diags(g_sink)).tocsr()
    la = cfg.laser
    Wsrc = beam_annulus_weights(grid.r_faces, la, cfg.geometry.R_cu)
    Wsrc[mat[0, :] != MAT_COPPER] = 0.0
    src = np.zeros(N)
    src[:nr] = la.I0 * (1.0 - la.reflectivity) * Wsrc
    P_abs = float(src.sum())
    face_corr = (src[:nr] / grid.face_area_z) * (0.5 * grid.dz_c[0]) / k[0, :]      # K at unit f (complex f: same)
    far_face = far_face_reconstructor(cfg, grid, k, r_extra, g_sink)
    pw = probe_weights(cfg, grid)
    pw_far = probe_weights(cfg, grid, la.probe_w_far_eff)
    freqs = np.atleast_1d(np.asarray(freqs, float))
    H_pump = np.empty(len(freqs), complex)
    H_far = np.empty(len(freqs), complex)
    Cd = sp.diags(C.astype(complex))
    for i, f in enumerate(freqs):
        w = 2.0 * math.pi * f
        A = (Lap.astype(complex) + 1j * w * Cd).tocsc()
        T = spla.splu(A).solve(src.astype(complex))
        T2 = T.reshape(nz, nr)
        H_pump[i] = (pw @ (T2[0] + face_corr)) / P_abs
        H_far[i] = (pw_far @ far_face(T2)) / P_abs
        if progress is not None:
            progress((i + 1) / len(freqs))
    warnings = []
    shell = float(grid.r_faces[-1]) - cfg.geometry.R_cu
    if shell > 0 and cfg.geometry.outer_bc == "adiabatic" and len(freqs):
        mu = penetration_depth(float(freqs.min()), cfg.copper if cfg.geometry.homogeneous_copper else cfg.silica)
        if shell < 3.0 * mu:
            warnings.append(
                f"최저 주파수 {freqs.min():g} Hz 의 유리 침투 깊이 {mu * 1e6:.0f} μm 의 3배가 껍질 두께 {shell * 1e6:.0f} μm 를 넘습니다. "
                "저주파 락인 값이 외곽 경계의 영향을 받습니다 (cw_config(f_min=...) 로 껍질을 넓히세요)."
            )
    return FrequencyResponse(freqs=freqs, H_pump=H_pump, H_far=H_far, P_abs=P_abs, n_cells=N,
                             wall_time=time.perf_counter() - t_start, warnings=warnings)


# ----------------------------------------------------------------------------- lock-in dataset (decision 7)
@dataclass
class LockinDataset:
    """Far-face (and pump-face) frequency response assembled for the analysis: the step-response FFT where the
    window resolves the frequency (f >= f_switch), the direct frequency-domain solve below it.  `source` says
    which per frequency.  Either path alone is also valid input to `analysis.invert_tlm`."""
    freqs: np.ndarray
    H_far: np.ndarray
    H_pump: np.ndarray
    source: np.ndarray            # "step_fft" | "direct" per frequency
    f_switch: float
    P_abs: float


def lockin_dataset(resp: StepResponse, fr: Optional[FrequencyResponse], freqs=None, f_switch: Optional[float] = None,
                   prefer: str = "auto") -> LockinDataset:
    """Combine the two routes to the lock-in data.  `f_switch` defaults to 1 / t_end (below it the step
    transient of the window cannot resolve the harmonic).  `prefer` = "auto" (switch by frequency), "step_fft"
    (transient only, e.g. a 3-D run without a frequency solve) or "direct" (frequency solve only)."""
    from .analysis import frequency_response_from_step
    if freqs is None:
        freqs = fr.freqs if fr is not None else np.array([])
    freqs = np.atleast_1d(np.asarray(freqs, float))
    t_end = float(resp.t[-1])
    f_switch = 1.0 / t_end if f_switch is None else float(f_switch)
    Hs_far = frequency_response_from_step(resp.t, resp.dT_far, freqs, resp.P_abs)
    Hs_pump = frequency_response_from_step(resp.t, resp.dT_pump, freqs, resp.P_abs)
    if prefer == "step_fft" or fr is None:
        src = np.full(len(freqs), "step_fft")
        return LockinDataset(freqs, Hs_far, Hs_pump, src, f_switch, resp.P_abs)
    if not np.allclose(fr.freqs, freqs):
        raise ValueError("the frequency response was computed for other frequencies")
    use_direct = np.ones(len(freqs), bool) if prefer == "direct" else (freqs < f_switch)
    H_far = np.where(use_direct, fr.H_far, Hs_far)
    H_pump = np.where(use_direct, fr.H_pump, Hs_pump)
    src = np.where(use_direct, "direct", "step_fft")
    return LockinDataset(freqs, H_far, H_pump, src, f_switch, resp.P_abs)
