"""Validated views of a naolab SCF result for insulating response calculations."""
from pathlib import Path

import numpy as np


class SCFBands:
    """Keep the SCF axis convention. Only collinear spin has two sets of bands."""
    def __init__(self, state, *, allow_metallic=False):
        if not bool(state["converged"]):
            raise ValueError("Response calculations require a converged SCF")
        self.nspin = ns = int(state["nspin"])
        if ns not in (1, 2, 4):
            raise ValueError("Expected scalar, collinear or two-component spinor orbitals")
        self.functional = str(state["functional"])
        self.lr_defaults = {key: str(state[key]) for key in ("nocc", "nvirt", "lr_unrestricted") if key in state}
        self.exchange = {key: np.asarray(state[key]).item() for key in state
                         if key.startswith(("exx_", "lcao_")) and key != "exx_Ry"}
        self.auxiliary = list(map(Path, state.get("auxiliary_files", ())))
        self.k = np.asarray(state["kpoints"])
        self.weights = np.asarray(state["weights"])
        self.mesh = tuple(map(int, state["mesh"]))
        self.lattice = np.asarray(state["lattice"])
        self.sites = np.asarray(state["sites"])
        self.species = list(map(int, state["species"]))
        self.symbols = tuple(map(str, state["symbols"]))
        self.masses = np.asarray(state["masses"])
        self.charges = np.asarray(state["charges"])
        self.upf = list(map(Path, state["upf"]))
        self.orbital_files = list(map(Path, state["orbital_files"]))
        self.cutoff = float(state["ecutrho_Ry"])
        self.rcut = float(state["pseudo_rcut"])
        self.c = np.asarray(state["coefficients"])
        self.e = np.asarray(state["eigenvalues_Ry"])
        self.occ = np.asarray(state["occupations"])
        self.rho = np.asarray(state["spin_density" if ns == 2 else "density"])
        self.nlcc = bool(state["nlcc"])
        self.smearing = str(np.asarray(state["smearing_method"]).item()) if "smearing_method" in state else "fixed"
        self.width = float(np.asarray(state["smearing_sigma_Ry"]).item()) if "smearing_sigma_Ry" in state else 0.
        self.fermi = np.asarray(state["fermi_Ry"], dtype=float) if "fermi_Ry" in state else None
        self.nupdown = float(np.asarray(state["nupdown"]).item()) if "nupdown" in state else 0.
        self.initial_moments = np.asarray(state.get("initial_moments", np.zeros(len(self.sites))), float)
        self.symmetry_tol = float(state.get("symmetry_tol", 1.e-6))
        if self.initial_moments.shape != (len(self.sites),) or not np.isfinite(self.initial_moments).all():
            raise ValueError("Expected one initial collinear magnetic moment per site")
        leading = (2,) if ns == 2 else ()
        bands = leading + (len(self.k),)
        coefficients = bands + ((2,) if ns == 4 else ())
        if (self.e.ndim != len(bands)+1 or self.e.shape[:-1] != bands or self.e.shape != self.occ.shape
                or self.c.shape[:-2] != coefficients or self.c.shape[-1] != self.e.shape[-1]
                or self.rho.shape != leading+self.mesh or self.k.shape != (len(self.weights), 3)
                or np.any(self.weights <= 0) or abs(self.weights.sum()-1) > 1e-10
                or not all(np.isfinite(x).all() for x in (self.c, self.e, self.occ, self.rho, self.weights, self.k))):
            raise ValueError("Inconsistent SCF band, weight or density arrays")
        if ns == 4 and "magnetization_density" in state:
            self.magnetization_density = m = np.asarray(state["magnetization_density"])
            if m.shape != (3, *self.mesh) or not np.isfinite(m).all():
                raise ValueError("Expected three finite magnetization density components")
        filling = 2 if ns == 1 else 1
        self.metallic = allow_metallic and self.smearing != "fixed"
        self.counts = []
        if not self.metallic:
            for f, e in zip(self.channels(self.occ), self.channels(self.e)):
                n = int(np.count_nonzero(f[0] > .5))
                if (np.any(abs(f[:, :n]-filling) > 1e-8) or np.any(abs(f[:, n:]) > 1e-8)
                        or n >= e.shape[-1] or (n and e[:, n:].min() <= e[:, :n].max()+1e-8)):
                    raise ValueError("Response requires integer occupations, a gap and empty bands in each spin channel")
                self.counts.append(n)
            if abs(sum(self.counts)*filling-self.charges.sum()) > 1e-7:
                raise ValueError("SCF bands do not describe a neutral cell")
            self.no = self.counts if ns == 2 else self.counts[0]
        else:
            if self.smearing not in ("fd", "gauss", "mp", "mp2", "mv") or not (np.isfinite(self.width) and self.width > 0):
                raise ValueError("Metallic response requires a supported smearing_method and positive smearing_sigma_Ry")
            ne_channels = [float(self.weights @ f.sum(axis=1)) for f in self.channels(self.occ)]
            if abs(sum(ne_channels) - self.charges.sum()) > 1e-6:
                raise ValueError("SCF bands do not describe a neutral cell")
            self.counts = [int(np.count_nonzero(np.max(abs(f), axis=0) > 1e-12)) for f in self.channels(self.occ)]
            self.no = self.counts if ns == 2 else self.counts[0]

    def channels(self, array):
        return array if self.nspin == 2 else array[None]
