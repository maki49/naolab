"""Real Gamma TDA roots and selected-amplitude Z-vector forces."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from abacus_io import read_input
from abacus_io.scf import SCFBands
from linalg.parallel import map_tasks, root_call
from xc.hybrids import HYBRIDS
from lr.solvers import TDAEigenpairs, casida_roots


@dataclass
class ExcitationForces:
    """All components in Ry/Bohr, shape (amplitude, atom, xyz)."""
    terms: dict
    z_residuals: np.ndarray

    @property
    def forces(self):
        return sum(self.terms.values())


@dataclass
class GammaOrbitals:
    """Full scalar Gamma orbital space in the AO gauge of one SCF."""
    lattice: np.ndarray
    sites: np.ndarray
    species: list
    orbital_files: list
    upf: list
    charges: np.ndarray
    mesh: tuple
    c: np.ndarray
    e: np.ndarray
    occ: np.ndarray
    fields: dict
    auxiliary: tuple = ()
    out: Path | None = None

    @classmethod
    def from_bands(cls, g):
        fields = dict(nb2d=8, ecutrho=g.cutoff, pseudo_rcut=g.rcut, nocc=g.no,
                      nvirt=g.c.shape[-1]-g.no, dft_functional=g.functional, **g.exchange)
        return cls(g.lattice, g.sites, g.species, g.orbital_files, list(map(str, g.upf)), g.charges,
                   g.mesh, g.c[0].real, g.e[0], g.occ[0], fields, tuple(g.auxiliary))


def gamma_bands(state):
    """Check the complete, real, closed-shell orbital space needed by Z."""
    bands = state if isinstance(state, SCFBands) else SCFBands(state)
    if bands.nspin != 1 or bands.nlcc or bands.k.shape != (1, 3) or np.any(bands.k):
        raise ValueError("Analytic Gamma forces require nspin=1, Gamma only and no NLCC")
    if bands.c.shape[-1] != bands.c.shape[-2]:
        raise ValueError("Z response requires all KS orbitals (nbands=nao)")
    if np.max(abs(bands.c.imag)) > 1e-10:
        raise ValueError("Use a real Gamma orbital gauge for analytic forces")
    return GammaOrbitals.from_bands(bands)


class TDAForce:
    """Use the same eigensolver and selected-amplitude interface for real and complex orbitals."""

    def solve(self, nroots, *, tol=1e-12, initial_guess=None):
        """Return TDAEigenpairs with amplitudes in (root, [k,] occupied, active virtual) order."""
        values, x, errors = casida_roots(self.tda, self.gaps, nroots, tol, comm=self.comm,
                                         independent=not self.distributed, solver=self.solver, dtype=self.dtype,
                                         initial_guess=initial_guess)
        return TDAEigenpairs(self, values, x, errors)

    def excitation_forces(self, amplitudes):
        """Evaluate -dOmega/dR for one X or a batch of X, without solving TDA again."""
        x = np.asarray(amplitudes)
        if x.shape == self.gaps.shape:
            x = x[None]
        if (x.ndim != self.gaps.ndim+1 or x.shape[1:] != self.gaps.shape or not len(x)
                or x.dtype.kind not in ("fiu" if self.dtype is float else "fiuc") or not np.isfinite(x).all()):
            raise ValueError(f"Expected finite {self.dtype.__name__} amplitudes with trailing shape {self.gaps.shape}")
        results = ([self._evaluate(v) for v in x] if self.distributed else
                   map_tasks(self.comm, len(x), lambda i: self._evaluate(x[i])))
        terms = {key: np.stack([values[key] for _, values in results]) for key in results[0][1]}
        return ExcitationForces(terms, np.array([r for r, _ in results]))


class GammaForce(TDAForce):
    """One geometry. Share the TDA operator, full orbital Hessian and explicit derivatives."""
    def __init__(self, gaps, tda, evaluate, ground, comm, distributed, solver):
        self.dtype = float
        self.gaps = gaps
        self.tda = tda
        self._evaluate = evaluate
        self._ground = ground
        self.comm = comm
        self.distributed = distributed
        self.solver = solver

    @classmethod
    def from_scf(cls, state, **options):
        """Use run_scf arrays, a saved SCF npz, or a native calculation directory."""
        if isinstance(state, (str, Path)) and Path(state).is_dir():
            work = Path(state)
            inp = read_input(work/"INPUT")
            out = work/("OUT."+inp.get("suffix", "ABACUS"))
            kernel = read_input(out/"INPUT.info")["dft_functional"].lower()
            if kernel in ("pbe", *HYBRIDS):
                from lr.hybrid_tda import load_case
            elif kernel == "lda":
                from lr.lda_force import load_case
            else:
                raise ValueError("Unsupported functional for analytic Gamma forces")
            bands = load_case(work, work)
        elif isinstance(state, (str, Path)):
            with np.load(state, allow_pickle=False) as saved:
                return cls.from_scf(saved, **options)
        else:
            bands = gamma_bands(state)
        kernel = bands.fields["dft_functional"].lower()
        if kernel == "lda":
            from lr.lda_force import prepare
        elif kernel in ("pbe", *HYBRIDS):
            from lr.hse_force import prepare
        else:
            raise ValueError("Unsupported functional for analytic Gamma forces")
        return prepare(bands, **options)

    def legacy_result(self, nroots):
        """Preserve the ABACUS comparison API and its historical eV/Å conversion."""
        from lr.lda_force import BOHR_ANG, RY_EV, ForceResult
        roots = self.solve(nroots)
        result = self.excitation_forces(roots.amplitudes)
        ground = self._ground() if self.distributed else root_call(self.comm, self._ground)
        scale = RY_EV/BOHR_ANG
        return ForceResult(roots.energies_ry, {k: v*scale for k, v in result.terms.items()},
                           ground*scale, result.z_residuals)
