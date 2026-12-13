"""A compact closed-shell LCAO self-consistency loop in Ry and Bohr."""
from collections import deque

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
from xc import gga_potential, ground_state_xc
from .inputs import System


def _normalize(rho, ne, dv, domain):
    np.maximum(rho, 0., out=rho)
    charge = dv*domain.sum(rho.sum())
    if not np.isfinite(charge) or charge <= 0.:
        raise FloatingPointError("Invalid integrated SCF density")
    return rho*(ne/charge)


def _initial_density(g, fft):
    # One unit-width Gaussian per ion, including all lattice images.
    sf = sum(z*np.exp(-1j*(fft.g @ site)) for z, site in zip(g.charges, g.sites))
    dv = abs(np.linalg.det(g.lattice))/np.prod(g.mesh)
    return fft.field(sf*np.exp(-.5*fft.g2)*fft.keep).real/dv


def _potential(g, rho, fft, libxc):
    spectrum = fft.spectrum(rho)
    vh = fft.field(fft.kernel*spectrum).real
    sigma = None
    if g.functional == "pbe":
        ig = 1j*fft.g*fft.keep[..., None]
        grad = fft.field(ig*spectrum[..., None]).real
        sigma = np.sum(grad**2, axis=-1)
    eps, vr, vs = ground_state_xc(rho, sigma, g.functional, libxc)
    if sigma is None:
        vxc = vr
    else:
        def divergence(flux):
            return fft.field(np.sum(ig*fft.spectrum(flux), axis=-1)).real
        vxc = gga_potential(rho, grad, sigma, (vr, vs), divergence)
    return vh, 2*vxc, 2*eps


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
        if not g.ne//2 <= self.nbands <= self.grid.nao:
            raise ValueError("Require occupied band count <= nbands <= AO count")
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
        n = max(self.nbands, min(self.g.ne//2+1, self.grid.nao))

        def diagonalize(k):
            if k not in self.transform:
                lower = np.linalg.cholesky(self.s[k])
                self.transform[k] = solve_triangular(lower, np.eye(len(lower)), lower=True).conj().T
            x = self.transform[k]
            values, vectors, _ = hermitian_eigenpairs(x.conj().T @ h[k] @ x, n, method="eigh")
            return values, x @ vectors[:, :self.nbands]

        pairs = map_tasks(self.comm, len(h), diagonalize)
        return tuple(map(np.asarray, zip(*pairs)))

    def charge(self, coeff):
        occupied = coeff[:, :, :self.g.ne//2]
        dm = 2*self.g.weights[:, None, None]*(occupied @ occupied.conj().transpose(0, 2, 1))
        if self.gamma:
            rho = density(self.grid, dm[0], symmetric=True)
        else:
            packed = pack_density(self.grid, dm, self.offsets, kpoints=self.g.k)
            rho = density(self.grid, packed, symmetric=True, packed=True)
        return _normalize(rho, self.g.ne, self.grid.grid_weight, self.domain)


def run_scf(case, *, comm=None, device="cpu", libxc=None, verbose=False):
    """Run a neutral fixed-occupation LDA/PBE SCF from INPUT, STRU, KPT and basis files.

    FFTs and Gint use local slabs. With device='cuda' Gint runs on the GPU.
    All ranks receive the final arrays, including normalized density in e/Bohr^3,
    eigenvalues in Ry and coefficients indexed by k, AO and band. Inspect the
    returned converged flag before using the last iterate.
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
    nocc = g.ne//2
    rho = _normalize(_initial_density(g, fft), g.ne, dv, domain)
    mixer = _Pulay(domain, g.beta)
    energies, residuals = [], []
    for iteration in range(1, g.maxiter+1):
        vh, vxc, eps = _potential(g, rho, fft, libxc)
        eig, coeff = orbitals.solve(ionic.field + vh + vxc)
        out = orbitals.charge(coeff)
        delta = out-rho
        residual = (dv/g.ne)*domain.sum(np.abs(delta).sum())
        band = 2*g.weights @ eig[:, :nocc].sum(axis=1)
        # Remove the input Hartree and XC potential counted in the occupied
        # eigenvalues, then add the corresponding energy functionals.
        eh, exc, deband = dv*domain.sum(np.array([.5*np.sum(rho*vh), np.sum(rho*eps),
                                                -np.sum(out*(vh+vxc))]))
        energy = band + deband + eh + exc + eion
        energies.append(energy)
        residuals.append(residual)
        if verbose and not comm.rank:
            print(f"SCF {iteration:4d}  E {energy:18.11f} Ry   |drho|/N {residual:.3e}", flush=True)
        if residual < g.tol or iteration == g.maxiter:
            break
        rho = _normalize(mixer.step(rho, delta), g.ne, dv, domain)

    converged = bool(residual < g.tol)
    if converged and eig.shape[1] > nocc and eig[:, nocc].min() <= eig[:, nocc-1].max()+1e-9:
        raise ValueError("The converged bands have no insulating gap for fixed occupations")
    if comm.size > 1:
        out = np.concatenate(comm.allgather(out), axis=0)
    eig = eig[:, :orbitals.nbands]
    occupations = np.zeros_like(eig)
    occupations[:, :nocc] = 2.
    return dict(energy_Ry=energy, band_Ry=band, double_counting_Ry=deband,
                hartree_Ry=eh, xc_Ry=exc, ewald_Ry=eion, eigenvalues_Ry=eig,
                coefficients=coeff, occupations=occupations, density=out, nelec=g.ne,
                kpoints=g.k, weights=g.weights, functional=g.functional, mesh=np.array(g.mesh),
                lattice=g.lattice, sites=g.sites, converged=converged, iterations=iteration,
                residual=residual, residuals=np.asarray(residuals), energies_Ry=np.asarray(energies))
