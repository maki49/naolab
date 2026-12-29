"""Real Gamma TDA roots and selected-amplitude Z-vector forces."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from abacus_io import (cell_geometry, read_charge_mesh, read_input, read_nao_channels,
                       read_stru, read_upf_header, require_core_free_pseudo)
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
    """Full scalar or collinear Gamma orbital space in the AO gauge of one SCF."""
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
    initial_moments: np.ndarray | None = None
    symmetry_tol: float = 1.e-6

    @classmethod
    def from_bands(cls, g):
        fields = dict(nb2d=8, ecutrho=g.cutoff, pseudo_rcut=g.rcut, dft_functional=g.functional,
                      **g.exchange, **g.lr_defaults)
        return cls(g.lattice, g.sites, g.species, g.orbital_files, list(map(str, g.upf)), g.charges,
                   g.mesh, g.c[..., 0, :, :].real, g.e[..., 0, :], g.occ[..., 0, :], fields, tuple(g.auxiliary),
                   initial_moments=g.initial_moments, symmetry_tol=g.symmetry_tol)


def load_case(repo, work):
    """Use the same native real-orbital reader for all analytic force models."""
    settings = read_input(work / "INPUT")
    suffix = settings.get("suffix", "ABACUS")
    out = work / f"OUT.{suffix}"
    inp = read_input(out / "INPUT.info")
    kernel = inp["dft_functional"].lower()
    ks = inp["esolver_type"].lower() == "ksdft"
    ns = int(inp["nspin"])
    if kernel not in ("lda", "pbe", *HYBRIDS) or inp["gamma_only"] != "1" or ns not in (1, 2):
        raise ValueError("Expected real collinear Gamma-point orbitals")
    restricted = ns == 1 and inp.get("lr_unrestricted", "0") == "0"
    if not ks and (inp["xc_kernel"].lower() != kernel or inp["bse_tda"] != "tda"
                   or (restricted and inp["lr_target_spin"] != "singlet")):
        raise ValueError("Expected a matched spin-conserving TDA kernel")
    structure = read_stru(work / settings.get("stru_file", "STRU"))
    lattice, positions, species = cell_geometry(structure)
    elements = structure["species"]
    auxiliary = tuple(work / el["abfs_file"] for el in elements if "abfs_file" in el)
    default = (repo / "tests/PP_ORB").resolve()
    pp_dir = work / settings.get("pseudo_dir", inp.get("pseudo_dir", default))
    upf = [str(pp_dir / el["pp_file"]) for el in elements]
    for path in upf:
        require_core_free_pseudo(path)
    charges = np.array([float(read_upf_header(path)["z_valence"]) for path in upf])[species]
    orbital_dir = work / settings.get("orbital_dir", inp.get("orbital_dir", default))
    orbitals = [str(orbital_dir / el["orb_file"]) for el in elements]
    log = (out / "running_scf.log").read_text()
    if "#SCF IS CONVERGED#" not in log:
        raise ValueError("A converged ground state is required")
    mesh = read_charge_mesh(log)
    c, e, occ = read_nao_channels(out, True, ns, [1.])
    c, e, occ = c[..., 0, :, :], e[..., 0, :], occ[..., 0, :]
    if ks:
        inp.pop("nocc", None)
        inp.pop("nvirt", None)
    moments = np.array([atom.get("mag", el["mag_each"]) for el in elements for atom in el["atom"]])
    return GammaOrbitals(lattice, positions, species, orbitals, upf, charges, mesh, c, e, occ, inp, auxiliary,
                         out, moments if ns == 2 else None)


def gamma_bands(state):
    """Check the complete, real, collinear orbital space needed by Z."""
    bands = state if isinstance(state, SCFBands) else SCFBands(state)
    if bands.nspin not in (1, 2) or bands.nlcc or bands.k.shape != (1, 3) or np.any(bands.k):
        raise ValueError("Analytic Gamma forces require nspin=1 or 2, Gamma only and no NLCC")
    if bands.c.shape[-1] != bands.c.shape[-2]:
        raise ValueError("Z response requires all KS orbitals (nbands=nao)")
    if np.max(abs(bands.c.imag)) > 1e-10:
        raise ValueError("Use a real Gamma orbital gauge for analytic forces")
    return GammaOrbitals.from_bands(bands)


class TDAForce:
    """Use the same eigensolver and selected-amplitude interface for real and complex orbitals."""

    def solve(self, nroots, *, tol=1e-12, initial_guess=None):
        """Return root-major amplitudes, packed by spin for unrestricted references."""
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

    symmetry = None

    def apply(self, x):
        """Complex-linear extension for little-group partner projections."""
        y = self.tda(x.real)
        return y + 1j*self.tda(x.imag) if np.any(x.imag) else y

    def irrep(self, label):
        from lr.magnetic import MagneticBlock
        return MagneticBlock(self, label)

    def solve(self, nroots, *, tol=1e-12, initial_guess=None):
        if self.symmetry is None:
            return super().solve(nroots, tol=tol, initial_guess=initial_guess)
        from lr.irrep import solve_irreps
        from lr.magnetic import real_roots
        values, x, errors, _ = solve_irreps(self, None, nroots, tol, self.solver,
                                            initial_guess=initial_guess)
        return TDAEigenpairs(self, values, real_roots(values, x, tol), errors)

    @classmethod
    def from_scf(cls, state, **options):
        """Use run_scf arrays, a saved SCF npz, or a native calculation directory."""
        if isinstance(state, (str, Path)) and Path(state).is_dir():
            work = Path(state)
            bands = load_case(work, work)
        elif isinstance(state, (str, Path)):
            with np.load(state, allow_pickle=False) as saved:
                return cls.from_scf(saved, **options)
        else:
            bands = gamma_bands(state)
        from lr.gamma_response import prepare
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
