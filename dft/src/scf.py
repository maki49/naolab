"""A compact scalar and collinear LCAO self-consistency loop in Ry and Bohr."""
from collections import deque
import warnings

import numpy as np
from pyabacus.ModuleGint import GridIntegrator, LocalIonicPotential, cuda_available
from scipy.linalg import solve_triangular

from abacus_io import load_orbitals
from ao import TwoCenter, core_matrices, density, fold_blocks, pack_density, vlocal
from bloch import FourierGrid
from electrostatics import ion_energy
from linalg import hermitian_eigenpairs
from lr.domain import GridDomain
from lr.parallel import configure_device, get_comm, map_tasks, root_call
from xc.fields import LocalXC
from xc.core import CoreCharge
from .inputs import System
from .occupations import check_gap, fill_bands


def _normalize(rho, ne, dv, domain):
    np.maximum(rho, 0., out=rho)
    charge = dv*domain.sum(rho.sum())
    if not np.isfinite(charge) or charge <= 0.:
        raise FloatingPointError("Invalid integrated SCF density")
    return rho*(ne/charge)


def _initial_density(g, fft):
    dv = abs(np.linalg.det(g.lattice))/np.prod(g.mesh)
    def gaussian(charges):
        sf = sum(z*np.exp(-1j*(fft.g @ site)) for z, site in zip(charges, g.sites))
        return fft.field(sf*np.exp(-.5*fft.g2)*fft.keep).real/dv
    return np.array([gaussian(z) for z in g.initial])


class _Pulay:
    """Mix a short history of densities using the global real-grid residual norm."""
    def __init__(self, domain, beta):
        self.domain = domain
        self.beta = beta
        self.history = deque(maxlen=6)

    def step(self, rho, drho):
        self.history.append((rho+self.beta*drho, drho.ravel()))
        if len(self.history) == 1:
            return self.history[-1][0]
        # Minimize ||sum c_i drho_i||^2 subject to sum c_i = 1. Scale the
        # Gram matrix before regularization so small residuals retain weight.
        residuals = np.stack([r for _, r in self.history])
        gram = self.domain.sum(residuals @ residuals.T)
        norms = np.sqrt(np.diag(gram))
        gram /= norms[:, None]*norms
        coeff = np.linalg.solve(gram+1e-10*np.eye(len(gram)), 1./norms)/norms
        return sum(w*step for w, (step, _) in zip(coeff/coeff.sum(), self.history))


class _Orbitals:
    """Distributed grid projections and k-parallel generalized diagonalization."""
    def __init__(self, g, domain, comm, device):
        self.g, self.domain, self.comm = g, domain, comm
        basis = load_orbitals(g.orbitals)
        self.grid = GridIntegrator(g.lattice, g.sites, g.species, basis, g.mesh,
                                   device=device, grid_slice=domain.real_slice)
        self.offsets = np.cumsum([0]+[len(basis.orbital_indices(it)) for it in g.species])
        self.nbands = g.nbands or self.grid.nao
        max_pop = max(g.populations)/(2//g.nspin)
        if not 0 < self.nbands <= self.grid.nao or self.nbands < max_pop:
            raise ValueError("Require occupied band count <= nbands <= AO count")
        if g.smearing != "fixed" and max_pop == self.nbands:
            raise ValueError("Increase nbands to include empty bands for smearing")
        self.nsolve = min(self.grid.nao, self.nbands + int(max_pop == self.nbands))
        self.gamma = len(g.k) == 1 and np.all(g.k == 0.)

        def core():
            tables = TwoCenter(basis, g.upf)
            return core_matrices(tables, g.lattice, g.sites, g.species, g.k, derivatives=False)

        self.h0, self.s = root_call(comm, core, buffers=True)
        if self.gamma:
            self.h0, self.s = self.h0.real, self.s.real
        self.transform = {}

    def project(self, field):
        if self.gamma:
            return self.domain.sum(vlocal(self.grid, field))[None]
        matrix = fold_blocks(self.grid.local_blocks(field), self.g.lattice, self.g.k, self.offsets)
        return self.domain.sum(matrix)

    def solve(self, potential):
        h = self.h0 + self.project(potential)
        # Keep one conduction band for the gap check even if only occupied
        # states were requested. The Cholesky factors stay on the k owner.
        n = self.nsolve

        def diagonalize(k):
            if k not in self.transform:
                lower = np.linalg.cholesky(self.s[k])
                self.transform[k] = solve_triangular(lower, np.eye(len(lower)), lower=True).conj().T
            x = self.transform[k]
            values, vectors, _ = hermitian_eigenpairs(x.conj().T @ h[k] @ x, n, method="eigh")
            return values, x @ vectors[:, :self.nbands]

        pairs = map_tasks(self.comm, len(h), diagonalize)
        return tuple(map(np.asarray, zip(*pairs)))

    def charge(self, coeff, occupation):
        ne = self.g.weights @ occupation.sum(axis=1)
        if ne == 0:
            slab = self.domain.real_slice[0]
            return np.zeros((slab.stop-slab.start, *self.g.mesh[1:]))
        n = np.flatnonzero(np.any(occupation != 0, axis=0))[-1]+1
        c = coeff[:, :, :n]
        dm = self.g.weights[:, None, None]*((c*occupation[:, None, :n]) @ c.conj().transpose(0, 2, 1))
        if self.gamma:
            rho = density(self.grid, dm[0], symmetric=True)
        else:
            packed = pack_density(self.grid, dm, self.offsets, kpoints=self.g.k)
            rho = density(self.grid, packed, symmetric=True, packed=True)
        return _normalize(rho, ne, self.grid.grid_weight, self.domain)


def run_scf(case, *, comm=None, device="cpu", libxc=None, verbose=False, project_vxc=False):
    """Run a neutral scalar or collinear LDA/PBE SCF from INPUT, STRU, KPT and basis files.

    FFTs and Gint use local slabs. With device='cuda' Gint runs on the GPU.
    All ranks receive the final arrays, including normalized density in e/Bohr^3,
    eigenvalues in Ry and coefficients indexed by k, AO and band. Collinear
    band arrays have an additional leading spin axis. Inspect the
    returned converged flag before using the last iterate.
    Set project_vxc=True to include the KS diagonal of the final XC potential
    in vxc_Ry, with the same shape and units as eigenvalues_Ry.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError("Choose device='cpu' or 'cuda' for Gint")
    comm = get_comm(comm)
    if device == "cuda":
        available = cuda_available()
        if comm.size > 1:
            available = all(comm.allgather(available))
        if not available:
            raise RuntimeError("CUDA Gint must be available on every MPI rank")
    configure_device(comm, device)
    g = System(case)
    domain = GridDomain(g.mesh, comm if comm.size > 1 else None)
    fft = FourierGrid(g.mesh, g.lattice, g.cutoff, np.zeros(3), domain=domain)
    orbitals = _Orbitals(g, domain, comm, device)
    dv = orbitals.grid.grid_weight
    ionic = LocalIonicPotential(g.lattice, g.sites, g.species, g.mesh, g.upf, g.cutoff,
                                pseudo_rcut=g.rcut, fft=domain)
    eion = root_call(comm, lambda: ion_energy(g.lattice, g.sites, g.charges))
    core = 0.
    if g.nlcc:
        forms = CoreCharge(fft, abs(np.linalg.det(g.lattice)), g.upf, g.rcut)
        core = forms.density(g.sites, g.species)
    rho = _normalize(_initial_density(g, fft), g.ne, dv, domain)
    mixer = _Pulay(domain, g.beta)
    energies, residuals = [], []
    for iteration in range(1, g.maxiter+1):
        total = rho.sum(axis=0)
        vh = fft.field(fft.kernel*fft.spectrum(total)).real
        xc = LocalXC(rho+core/g.nspin, fft, g.functional, libxc)
        common = ionic.field + vh
        eig, coeff = map(np.stack, zip(*(orbitals.solve(common+v) for v in xc.v)))
        occ, fermi, demet = fill_bands(g, eig)
        out = np.array([orbitals.charge(c, f[:, :orbitals.nbands]) for c, f in zip(coeff, occ)])
        delta = out-rho
        residual = (dv/g.ne)*domain.sum(np.abs(delta).sum())
        band = g.weights @ (occ*eig).sum(axis=(0, 2))
        # Remove the input Hartree and XC potential counted in the occupied
        # eigenvalues, then add the corresponding energy functionals.
        eh, exc, deband = dv*domain.sum(np.array([.5*np.sum(total*vh), np.sum((total+core)*xc.eps),
                                                -np.sum(out*(vh+xc.v))]))
        internal = band + deband + eh + exc + eion
        energy = internal + demet
        energies.append(energy)
        residuals.append(residual)
        if verbose and not comm.rank:
            print(f"SCF {iteration:4d}  E {energy:18.11f} Ry   |drho|/N {residual:.3e}", flush=True)
        if residual < g.tol or iteration == g.maxiter:
            break
        rho = _normalize(mixer.step(rho, delta), g.ne, dv, domain)

    converged = bool(residual < g.tol)
    if converged:
        check_gap(g, eig)
    if g.smearing != "fixed" and np.max(abs(occ[..., -1])) > 1e-5 and not comm.rank:
        warnings.warn("Highest band has appreciable occupation. Check nbands and the AO basis", RuntimeWarning)
    if comm.size > 1:
        out = np.concatenate(comm.allgather(out), axis=1)
    eig, occ = eig[..., :orbitals.nbands], occ[..., :orbitals.nbands]
    if project_vxc:
        vxc = np.stack([np.einsum("kin,kij,kjn->kn", c.conj(), orbitals.project(v), c,
                                 optimize=True).real for c, v in zip(coeff, xc.v)])
    if g.nspin == 1:
        eig, coeff, occ = eig[0], coeff[0], occ[0]
    result = dict(energy_Ry=energy, free_energy_Ry=energy, internal_energy_Ry=internal,
                smearing_Ry=demet, fermi_Ry=fermi, smearing_method=g.smearing, smearing_sigma_Ry=g.width,
                nlcc=g.nlcc, band_Ry=band, double_counting_Ry=deband,
                hartree_Ry=eh, xc_Ry=exc, ewald_Ry=eion, eigenvalues_Ry=eig,
                coefficients=coeff, occupations=occ, density=out.sum(axis=0), nelec=g.ne,
                nspin=g.nspin, nupdown=g.nupdown, species=np.array(g.species), symbols=np.array(g.symbols),
                masses=g.masses, charges=g.charges, pseudo_rcut=g.rcut, ecutrho_Ry=g.cutoff,
                upf=np.array([str(p.resolve()) for p in g.upf]),
                orbital_files=np.array([str(p.resolve()) for p in g.orbitals]),
                kpoints=g.k, weights=g.weights, functional=g.functional, mesh=np.array(g.mesh),
                lattice=g.lattice, sites=g.sites, converged=converged, iterations=iteration,
                residual=residual, residuals=np.asarray(residuals), energies_Ry=np.asarray(energies))
    if g.nspin == 2:
        result.update(spin_density=out, magnetization=dv*(out[0]-out[1]).sum(),
                      absolute_magnetization=dv*np.abs(out[0]-out[1]).sum())
    if g.smearing == "fd":
        result["entropy_kB"] = -demet/g.width
    if project_vxc:
        result["vxc_Ry"] = vxc[0] if g.nspin == 1 else vxc
    return result
