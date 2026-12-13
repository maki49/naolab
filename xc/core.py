"""Frozen, spherical UPF2 nonlinear core corrections on a periodic FFT grid."""
from pathlib import Path

import numpy as np
from pyabacus.io._upf import numbers, read_nc_upf

from abacus_io import read_upf_header


def has_core(path):
    flag = read_upf_header(path).get("core_correction", "").strip().lower()
    if flag not in ("f", "false", ".false.", "0", "t", "true", ".true.", "1"):
        raise ValueError(f"Unknown core_correction flag in {path}")
    return flag in ("t", "true", ".true.", "1")


def _radial(path, g2, rcut):
    root, _, r, rab = read_nc_upf(Path(path))
    rho = numbers(root.find("PP_NLCC"), len(r), "PP_NLCC")
    # Same odd radial mesh and Simpson weights as the local ionic potential.
    n = min(len(r), int(np.searchsorted(r, rcut, side="right"))+1)
    n -= (n+1) % 2
    if n < 3:
        raise ValueError("pseudo_rcut must include at least three radial points")
    r = r[:n]
    weights = (4*np.pi/3)*rab[:n]*r*r*rho[:n]
    weights[1:-1:2] *= 4
    weights[2:-1:2] *= 2
    result = np.empty_like(g2, dtype=float)
    for i in range(0, len(g2), 256):
        sl = slice(i, i+256)
        result[sl] = np.sinc(np.sqrt(g2[sl, None])*r/np.pi) @ weights
    return result


class CoreCharge:
    """One form factor per species on the local reciprocal slab, including G=0."""
    def __init__(self, fft, volume, paths, rcut):
        self.fft = fft
        self.volume = volume
        self.g = fft.g[fft.keep]
        shells, self.index = np.unique(fft.g2[fft.keep], return_inverse=True)
        self.forms = [_radial(path, shells, rcut)/volume if has_core(path) else None for path in paths]

    def atom(self, position, it):
        form = self.forms[it]
        if form is None:
            return 0.
        return form[self.index]*np.exp(-1j*(self.g @ position))

    def density(self, sites, species):
        fft = self.fft
        spectrum = np.zeros(fft.g2.shape, dtype=complex)
        spectrum[fft.keep] = sum(self.atom(r, it) for r, it in zip(sites, species))
        return fft.field(spectrum).real*np.prod(fft.mesh)

    def derivative(self, position, it, axis):
        """d rho_core/d tau at the q of this FourierGrid, in the cell-phase convention."""
        spectrum = np.zeros(self.fft.g2.shape, dtype=complex)
        spectrum[self.fft.keep] = -1j*self.g[:, axis]*self.atom(position, it)
        return self.fft.field(spectrum)*np.prod(self.fft.mesh)

    def force(self, sites, species, vxc):
        """Force at q=0 from rigid core translations against spin-averaged Vxc in Ry."""
        fft = self.fft
        v = fft.spectrum(vxc)[fft.keep].conj()/np.prod(fft.mesh)
        result = np.array([-self.volume*((v*self.atom(r, it)).imag @ self.g)
                           for r, it in zip(sites, species)])
        return result if fft.domain is None else fft.domain.sum(result)
