"""Voxel (CT) material for the 3-D solver.

A segmented CT volume of one via (labels 0 = glass, 1 = copper, 2 = void on a (z, y, x) voxel grid) replaces the
analytic copper-cylinder-with-spheroidal-voids description: every solver cell inside the rod length takes the
majority label of the voxels it contains (cells finer than a voxel take the label of the voxel under their
centre).  The real, non-circular and tapered copper cross-section therefore enters the model as it is, and so
do the voids with their actual shapes.

Orientation: the solver's z runs from the irradiated (pump) face into the sample.  `from_npz(..., pump_at_end
=True)` flips the CT stack so that its last slice becomes z = 0.

The grid is still built from zones (solver.build_grid / solver3d.theta_faces); for a voxel material those zones
come from the void components (equivalent spheroids, enlarged so that the zone spacing is never finer than a
voxel) plus a cap on the cell size inside the rod and a fine radial band across the copper wall.  The zoning
voids are never used as material.

`filled()` returns the same via with the voids replaced by copper: the baseline of the void signal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

GLASS, COPPER_LABEL, VOID_LABEL = 0, 1, 2


@dataclass
class VoidComponent:
    """One connected void (26-connectivity) described in solver coordinates (metres, radians)."""
    index: int
    volume: float                 # m^3
    depth: float                  # top face (minimum z) of the component, m
    z_bottom: float               # maximum z, m
    z_center: float               # centroid z, m
    r_center: float               # centroid distance from the rod axis, m
    theta: float                  # centroid azimuth, rad
    r_half: float                 # equivalent spheroid equatorial semi-axis (in-plane), m
    thickness: float              # equivalent spheroid polar axis length (2 c), m
    r_inner: float                # minimum / maximum centroid-plane radius of the voxels, m
    r_outer: float
    touches_pump_face: bool
    touches_far_face: bool
    touches_wall: bool
    n_voxels: int

    @property
    def equivalent_diameter(self) -> float:
        return (6.0 * self.volume / math.pi) ** (1.0 / 3.0)


@dataclass
class VoxelMaterial:
    labels: np.ndarray            # (nz, ny, nx) uint8, index 0 = pump face
    spacing: tuple                # (dz, dy, dx) in m
    centre: tuple                 # rod centre (cy, cx) in voxel units
    name: str = ""
    filled: bool = False          # voids counted as copper (baseline)
    min_component_volume: float = 30e-18     # m^3: smaller voids are not zoned (they stay in the material map)
    dz_cap: float = 4e-6          # largest axial cell inside the rod
    dr_cap: float = 3e-6          # largest radial cell inside the rod away from the wall
    dr_wall: float = 1e-6         # radial cell across the copper wall band
    zone_voxels: int = 2          # zone spacing >= this many voxels (keeps the grid from going finer than the data)
    _components: Optional[list] = field(default=None, repr=False)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_npz(cls, path, pump_at_end: bool = True, **kw) -> "VoxelMaterial":
        d = np.load(Path(path))
        lab = np.asarray(d["labels"], dtype=np.uint8)
        sp = tuple(float(x) for x in d["spacing_m"])
        if pump_at_end:
            lab = lab[::-1].copy()
        foot = (lab >= COPPER_LABEL).any(axis=0)
        ys, xs = np.nonzero(foot)
        centre = (float(ys.mean()), float(xs.mean()))
        name = str(d["sample"]) + "/" + str(d["via"]) if "via" in d.files else Path(path).stem
        return cls(labels=lab, spacing=sp, centre=centre, name=name, **kw)

    def filled_copy(self) -> "VoxelMaterial":
        return replace(self, filled=True, _components=self._components)

    # ------------------------------------------------------------------ geometry
    @property
    def length(self) -> float:
        return self.labels.shape[0] * self.spacing[0]

    def _xy(self):
        dz, dy, dx = self.spacing
        ny, nx = self.labels.shape[1:]
        y = (np.arange(ny) - self.centre[0]) * dy
        x = (np.arange(nx) - self.centre[1]) * dx
        Y, X = np.meshgrid(y, x, indexing="ij")
        return X, Y

    def wall_radius(self) -> np.ndarray:
        """Equivalent copper radius sqrt(A / pi) per slice (voids counted as copper), m."""
        dz, dy, dx = self.spacing
        area = (self.labels >= COPPER_LABEL).sum(axis=(1, 2)) * dy * dx
        return np.sqrt(area / math.pi)

    def footprint_radius(self) -> np.ndarray:
        """Maximum distance of a copper/void voxel from the axis per slice, m."""
        X, Y = self._xy()
        R = np.hypot(X, Y)
        out = np.zeros(self.labels.shape[0])
        for k in range(self.labels.shape[0]):
            m = self.labels[k] >= COPPER_LABEL
            out[k] = R[m].max() if m.any() else 0.0
        return out

    def pump_face_copper_fraction(self, radius: float) -> float:
        """Fraction of the first slice inside `radius` that is copper (the surface the laser hits)."""
        X, Y = self._xy()
        m = np.hypot(X, Y) <= radius
        return float((self.labels[0][m] == COPPER_LABEL).mean())

    # ------------------------------------------------------------------ voids
    def components(self) -> list:
        if self._components is not None:
            return self._components
        from scipy import ndimage
        dz, dy, dx = self.spacing
        X, Y = self._xy()
        void = self.labels == VOID_LABEL
        lab, n = ndimage.label(void, structure=np.ones((3, 3, 3), dtype=bool))
        wall = ndimage.binary_dilation(self.labels == GLASS, structure=np.ones((3, 3, 3), dtype=bool))
        comps = []
        objs = ndimage.find_objects(lab)
        for i, sl in enumerate(objs, start=1):
            if sl is None:
                continue
            m = lab[sl] == i
            kz, ky, kx = np.nonzero(m)
            z = (kz + sl[0].start + 0.5) * dz
            x = X[ky + sl[1].start, kx + sl[2].start]
            y = Y[ky + sl[1].start, kx + sl[2].start]
            n_vox = len(kz)
            vol = n_vox * dz * dy * dx
            zc, xc, yc = z.mean(), x.mean(), y.mean()
            # principal axes: in-plane second moments -> equivalent spheroid with the same volume and the same
            # in-plane / axial variance ratio (a sphere of radius a has variance a^2 / 5 along each axis)
            var_xy = 0.5 * (x.var() + y.var()) + (dx * dx + dy * dy) / 24.0
            var_z = z.var() + dz * dz / 12.0
            ratio = math.sqrt(max(var_z, 1e-30) / max(var_xy, 1e-30))          # c / a
            a = (3.0 * vol / (4.0 * math.pi * ratio)) ** (1.0 / 3.0)
            c = a * ratio
            rr = np.hypot(x, y)
            comps.append(VoidComponent(
                index=len(comps) + 1, volume=vol, depth=float(z.min() - 0.5 * dz), z_bottom=float(z.max() + 0.5 * dz), z_center=float(zc),
                r_center=float(math.hypot(xc, yc)), theta=float(math.atan2(yc, xc) % (2.0 * math.pi)),
                r_half=float(a), thickness=float(2.0 * c), r_inner=float(rr.min()), r_outer=float(rr.max()),
                touches_pump_face=bool(kz.min() + sl[0].start == 0), touches_far_face=bool(kz.max() + sl[0].start == self.labels.shape[0] - 1),
                touches_wall=bool(wall[sl][m].any()), n_voxels=int(n_vox)))
        comps.sort(key=lambda c: -c.volume)
        for k, c in enumerate(comps):
            c.index = k + 1
        self._components = comps
        return comps

    def zoning_voids(self, template, void_cells: int = 8):
        """VoidSpecs used only to build the grid zones (solver.build_grid, solver3d.theta_faces): the equivalent
        spheroid of every component above `min_component_volume`, enlarged so that thickness / r_half divided by
        `void_cells` is at least `zone_voxels` voxels.  Returns (primary, extras)."""
        dz, dy, dx = self.spacing
        vc = max(1, int(void_cells))
        out = []
        for c in self.components():
            if c.volume < self.min_component_volume:
                continue
            thick = max(c.thickness, vc * self.zone_voxels * dz)
            rh = max(c.r_half, vc * self.zone_voxels * max(dx, dy) / 2.0)
            out.append(replace(template, enabled=True, depth=max(0.0, c.z_center - 0.5 * thick), thickness=thick,
                               r_center=c.r_center, theta=c.theta, r_half=rh, shape="ellipse"))
        if not out:                                           # no void worth zoning: a dummy on the axis, mid-rod
            out.append(replace(template, enabled=True, depth=0.5 * self.length, thickness=vc * self.zone_voxels * dz,
                               r_center=0.0, theta=0.0, r_half=vc * self.zone_voxels * dx, shape="ellipse"))
        return out[0], tuple(out[1:])

    # ------------------------------------------------------------------ sampling onto the solver grid
    def material_3d(self, grid, th_faces: np.ndarray, L: float, mat_ids: tuple) -> np.ndarray:
        """Material id per (z, r, theta) cell for cells with z_c < L: majority label of the voxels whose centres
        fall in the cell, nearest voxel at the cell centre where no voxel centre falls inside.  `mat_ids` =
        (id_glass, id_copper, id_void); voids map to copper when `filled`."""
        dz, dy, dx = self.spacing
        nz_cells = int(np.searchsorted(grid.z_c, L))
        nr, nth = grid.nr, len(th_faces) - 1
        zf = grid.z_faces[: nz_cells + 1]
        X, Y = self._xy()
        R = np.hypot(X, Y).ravel()
        TH = (np.arctan2(Y, X).ravel()) % (2.0 * math.pi)
        ir = np.searchsorted(grid.r_faces, R, side="right") - 1          # -1 or nr.. for outside
        ith = np.clip(np.searchsorted(th_faces, TH, side="right") - 1, 0, nth - 1)
        ok_xy = (ir >= 0) & (ir < nr)
        zv = (np.arange(self.labels.shape[0]) + 0.5) * dz
        iz = np.searchsorted(zf, zv, side="right") - 1
        ok_z = (iz >= 0) & (iz < nz_cells)
        cell_xy = ir * nth + ith
        counts = np.zeros((3, nz_cells * nr * nth), dtype=np.int64)
        lab = self.labels
        for k in np.nonzero(ok_z)[0]:
            flat = iz[k] * nr * nth + cell_xy
            lk = lab[k].ravel()
            for m_id in (GLASS, COPPER_LABEL, VOID_LABEL):
                sel = ok_xy & (lk == m_id)
                if sel.any():
                    counts[m_id] += np.bincount(flat[sel], minlength=counts.shape[1])
        total = counts.sum(axis=0)
        majority = np.argmax(counts, axis=0)
        # nearest voxel for cells without any voxel centre (cells finer than the data, or the axis wedges)
        zc, rc = grid.z_c[:nz_cells], grid.r_c
        thc = 0.5 * (th_faces[1:] + th_faces[:-1])
        Xc = rc[None, :, None] * np.cos(thc)[None, None, :]
        Yc = rc[None, :, None] * np.sin(thc)[None, None, :]
        Zc = np.broadcast_to(zc[:, None, None], (nz_cells, nr, nth))
        kx = np.clip(np.rint(Xc / dx + self.centre[1]).astype(int), 0, lab.shape[2] - 1)
        ky = np.clip(np.rint(Yc / dy + self.centre[0]).astype(int), 0, lab.shape[1] - 1)
        kz = np.clip((Zc / dz).astype(int), 0, lab.shape[0] - 1)
        nearest = lab[kz, np.broadcast_to(ky, kz.shape), np.broadcast_to(kx, kz.shape)].ravel()
        outside = (np.abs(Xc) > (lab.shape[2] - 1 - self.centre[1]) * dx) | (np.abs(Yc) > (lab.shape[1] - 1 - self.centre[0]) * dy)
        nearest[np.broadcast_to(outside, (nz_cells, nr, nth)).ravel()] = GLASS
        label = np.where(total > 0, majority, nearest).reshape(nz_cells, nr, nth)
        if self.filled:
            label = np.where(label == VOID_LABEL, COPPER_LABEL, label)
        ids = np.array(mat_ids, dtype=np.int8)
        return ids[label]

    def summary(self) -> dict:
        comps = self.components()
        R = self.wall_radius()
        return dict(name=self.name, shape=list(self.labels.shape), spacing_um=[s * 1e6 for s in self.spacing], length_um=self.length * 1e6,
                    wall_radius_um=dict(min=float(R.min() * 1e6), max=float(R.max() * 1e6), mean=float(R.mean() * 1e6),
                                        pump_face=float(R[0] * 1e6), far_face=float(R[-1] * 1e6)),
                    pump_face_copper_fraction=self.pump_face_copper_fraction(30e-6),
                    n_components=len(comps), void_volume_um3=float(sum(c.volume for c in comps) * 1e18),
                    copper_volume_um3=float((self.labels == COPPER_LABEL).sum() * np.prod(self.spacing) * 1e18),
                    components=[dict(index=c.index, volume_um3=c.volume * 1e18, eq_diameter_um=c.equivalent_diameter * 1e6, depth_um=c.depth * 1e6,
                                     z_bottom_um=c.z_bottom * 1e6, z_center_um=c.z_center * 1e6, r_center_um=c.r_center * 1e6, theta_deg=math.degrees(c.theta),
                                     r_half_um=c.r_half * 1e6, thickness_um=c.thickness * 1e6, touches_pump_face=c.touches_pump_face,
                                     touches_far_face=c.touches_far_face, touches_wall=c.touches_wall, n_voxels=c.n_voxels) for c in comps])
