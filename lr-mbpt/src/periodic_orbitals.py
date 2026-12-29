"""LCAO orbitals for neutral excitations on an unreduced k mesh."""
from functools import cached_property
from pathlib import Path
import re

import numpy as np
from pyabacus.ModuleGint import GridIntegrator

from abacus_io import (cell_geometry, load_orbitals, read_charge_mesh, read_input, read_k_mesh,
                       read_nao_channels, read_stru, require_core_free_pseudo)
from abacus_io.scf import SCFBands
from ao import PeriodicGrid, TwoCenter, cross_overlap, overlap_matrices
from linalg.parallel import get_comm, root_call
from periodic.domain import GridDomain


class ScalarOrbitals:
    """Read an unreduced scalar SCF without sampling all wavefunctions on the grid."""
    def __init__(self, case, *, comm=None, collinear=False):
        self.comm = get_comm(comm)
        case = Path(case)
        inp = read_input(case/"INPUT")
        out = case/("OUT."+inp.get("suffix", "ABACUS"))
        self.input = fields = read_input(out/"INPUT.info")
        log = (out/"running_scf.log").read_text()
        if "#SCF IS CONVERGED#" not in log:
            raise ValueError(f"A converged SCF is required in {out}")
        self.functional = fields["dft_functional"].lower()
        if self.functional == "default":
            # With the default, ABACUS takes the functional from its pseudopotentials.
            names = {name.lower() for name in re.findall(r"Exchange-correlation functional\s*=\s*(\S+)", log)}
            if len(names) == 1:
                self.functional = names.pop()
        if self.functional == "pz":
            self.functional = "lda"
        self.nspin = int(fields["nspin"])
        if (fields["basis_type"] != "lcao" or self.nspin not in ((1, 2) if collinear else (1,))
                or int(fields.get("lspinorb", 0))):
            raise ValueError("Unsupported LCAO spin channels for this calculation")
        gamma = fields["gamma_only"] == "1"
        if not gamma and fields["symmetry"] != "-1":
            raise ValueError("Use symmetry -1 to retain the full k mesh")
        self.k, self.weights = read_k_mesh(out)
        if gamma and (len(self.k) != 1 or np.max(abs(self.k)) > 1e-8):
            raise ValueError("gamma_only requires a single Gamma point")
        self.c, self.e, self.occupations = read_nao_channels(out, gamma, self.nspin, self.weights)
        if fields.get("esolver_type") == "ksdft":
            fields.pop("nocc", None)
            fields.pop("nvirt", None)
        if not all(np.isfinite(x).all() for x in (self.c, self.e, self.occupations)):
            raise ValueError("Nonfinite SCF wavefunctions, energies or occupations")
        stru = read_stru(case/inp.get("stru_file", "STRU"))
        self.lattice, self.sites, self.species = cell_geometry(stru)
        elements = stru["species"]
        if self.nspin == 2:
            self.initial_moments = np.array([a.get("mag", el["mag_each"]) for el in elements for a in el["atom"]])
        self.symbols = tuple(elements[it]["symbol"] for it in self.species)
        self.orbital_files = [case/fields["orbital_dir"]/el["orb_file"] for el in elements]
        self.upf = [case/fields["pseudo_dir"]/el["pp_file"] for el in elements]
        self.auxiliary = [case/el["abfs_file"] for el in elements if "abfs_file" in el]
        self.basis = load_orbitals(self.orbital_files)
        self.channels = [self.basis.orbital_indices(it) for it in self.species]
        if self.c.shape[-2] != sum(map(len, self.channels)):
            raise ValueError("Orbital file and WFC AO dimensions differ")
        self.mesh = read_charge_mesh(log)
        self.cutoff = float(fields["ecutrho"])
        self.domain = GridDomain(self.mesh, self.comm if self.comm.size > 1 else None)

    def grid_integrator(self):
        return GridIntegrator(self.lattice, self.sites, self.species, self.basis, self.mesh,
                              grid_slice=self.domain.real_slice)

    def density_matrices(self, rows=slice(None)):
        """Unweighted P(k). Spinors use the full (spin, AO) product basis."""
        if getattr(self, "nspin", 1) == 2:
            return (self.c[:, :, rows]*self.occupations[:, :, None]) @ self.c.conj().swapaxes(-1, -2)
        occupied = np.flatnonzero(np.any(self.occupations != 0., axis=0))
        if not occupied.size:
            raise ValueError("SCF orbitals contain no occupied bands")
        n = occupied[-1]+1
        c = self.c.reshape(len(self.k), -1, self.c.shape[-1])[:, :, :n]
        return (c[:, rows]*self.occupations[:, None, :n]) @ c.conj().transpose(0, 2, 1)


class PeriodicOrbitals(ScalarOrbitals):
    """KS data and primitive grid shared by calculations at different q."""
    def __init__(self, case, *, comm=None, radial=None):
        if isinstance(case, SCFBands):
            self._from_memory(case, comm)
        else:
            super().__init__(case, comm=comm, collinear=True)
            self._check_occupations()
        self.dv = abs(np.linalg.det(self.lattice))/np.prod(self.mesh)
        self._check_metric(radial)
        if self.nspin == 2 and not hasattr(self, "spin_density"):
            for path in self.upf:
                require_core_free_pseudo(path)
            self.nlcc = False
            rho = np.stack([self.grid.density(dm, self.weights, real=True) for dm in self.density_matrices()])
            for n, r in zip(self.no, rho):
                if n:
                    r *= n/(self.dv*self.domain.sum(r.sum()))
            self.spin_density = rho.reshape(2, *self.grid.shape)
            self.density = rho.sum(axis=0)

    @classmethod
    def from_scf(cls, state, *, comm=None):
        """Use a converged run_scf result without reading STRU, WFC or charge files."""
        return cls(state if isinstance(state, SCFBands) else SCFBands(state), comm=comm)

    def _from_memory(self, bands, comm):
        self.comm = get_comm(comm)
        self.domain = GridDomain(bands.mesh, self.comm if self.comm.size > 1 else None)
        # In-memory SCFs have no INPUT.info. Use the default wavefunction
        # cutoff (ecutrho/4) and radial spacings for the velocity quadrature.
        self.input = {"esolver_type": "ks", "pseudo_rcut": bands.rcut,
                      "lcao_ecut": bands.cutoff/4, "lcao_dk": .01, "lcao_dr": .01}
        self.functional, self.nspin = bands.functional, bands.nspin
        self.mesh, self.cutoff = bands.mesh, bands.cutoff
        self.lattice, self.sites, self.species = bands.lattice, bands.sites, bands.species
        self.symbols, self.upf, self.orbital_files = bands.symbols, bands.upf, bands.orbital_files
        self.input.update(bands.exchange)
        self.input.update(bands.lr_defaults)
        self.auxiliary = bands.auxiliary
        self.basis = load_orbitals(self.orbital_files)
        self.channels = [self.basis.orbital_indices(it) for it in self.species]
        self.k, self.weights = bands.k, bands.weights
        self.c, self.e, self.occupations = bands.c, bands.e, bands.occ
        self.no = bands.no
        self.initial_moments, self.symmetry_tol = bands.initial_moments, bands.symmetry_tol
        local = self.domain.real_slice
        if self.nspin == 4:
            self.density = bands.rho[local].ravel()
            if hasattr(bands, "magnetization_density"):
                self.magnetization_density = bands.magnetization_density[(slice(None),)+local]
        else:
            self.spin_density = bands.channels(bands.rho)[(slice(None),)+local]
            self.density = self.spin_density.sum(axis=0).ravel()
        self.nlcc = bands.nlcc

    def _check_occupations(self):
        occ, e = (a.reshape(self.nspin, len(self.k), -1) for a in (self.occupations, self.e))
        counts = np.count_nonzero(occ[:, 0] > .5, axis=-1)
        for n, f, energy in zip(counts, occ, e):
            expected = (2/self.nspin)*(np.arange(f.shape[1]) < n)
            if (n >= f.shape[1] or not np.allclose(f, expected, atol=2.e-6, rtol=0.)
                    or n and energy[:, n:].min() <= energy[:, :n].max()):
                raise ValueError("Save occupied and empty bands of a gapped, integer-occupied ground state")
        if not counts.sum():
            raise ValueError("No occupied bands")
        self.no = int(counts[0]) if self.nspin == 1 else counts.tolist()

    def _check_metric(self, radial=None):
        # Keep self.basis on its original mesh for later Gint calls.
        if radial is None:
            self.s = overlap_matrices(load_orbitals(self.orbital_files), self.lattice, self.sites, self.species, self.k)
        else:
            self.s = root_call(self.comm, lambda: cross_overlap(radial.ao, self.lattice, self.sites,
                                                                self.sites, self.species, self.k), buffers=True)
        s = self.s[:, None] if self.nspin == 4 else self.s
        overlap = self.c.conj().swapaxes(-1, -2) @ s @ self.c
        if self.nspin == 4:
            overlap = overlap.sum(axis=1)
        err = np.max(abs(overlap - np.eye(self.e.shape[-1])))
        if not np.isfinite(err) or err > 3e-6:
            raise ValueError(f"Ground-state C†SC error {err:.3g}. Check the AO basis and k mesh")

    @cached_property
    def plane_wave_tables(self):
        """Use a separate, extended radial mesh without changing the grid orbitals."""
        return TwoCenter.for_position(load_orbitals(self.orbital_files), comm=self.comm,
                                      lcao_ecut=float(self.input["lcao_ecut"]),
                                      lcao_dk=float(self.input["lcao_dk"]),
                                      lcao_dr=float(self.input["lcao_dr"]))

    @cached_property
    def grid(self):
        slab = self.domain.real_slice[0]
        shape = (slab.stop-slab.start, *self.mesh[1:])
        return PeriodicGrid(self.grid_integrator(), shape, self.k, np.cumsum([0, *map(len, self.channels)]))

    @cached_property
    def density(self):
        rho = self.grid.density(self.density_matrices(), self.weights, real=True)
        return rho * (2*self.no/(self.dv*self.domain.sum(rho.sum())))

    @cached_property
    def exchange(self):
        from lr.periodic_exchange import PeriodicExchange
        return PeriodicExchange(self, self.functional)
