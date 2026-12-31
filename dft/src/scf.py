"""LCAO self-consistency for scalar, collinear and spinor states in Ry and Bohr."""
from collections import deque
from functools import cached_property
import warnings

import numpy as np
from pyabacus.ModuleGint import GridIntegrator, LocalIonicPotential, cuda_available

from abacus_io import load_orbitals
from ao import TwoCenter, core_matrices, vlocal
from ao.grid import BlochGridBlocks
from linalg import hermitian_eigenpairs
from linalg.parallel import configure_device, get_comm, map_tasks, root_call
from periodic.bloch import FourierGrid
from periodic.domain import GridDomain
from periodic.ewald import ion_energy
from ri.options import check_mode
from symbasis.options import Integrals
from symbasis.orbitals import orbital_blocks, orthogonalizer
from xc.core import CoreCharge
from xc.fields import LocalXC, SpinorXC
from .adapted import prepare_integrals
from .density import Density, normalize, total_charge
from .exchange import Fock, expectation
from .forces import ground_forces
from .inputs import System, read_system
from .occupations import check_gap, fill_bands
from .symmetry import Symmetry


def _initial_density(g, fft):
    dv = abs(np.linalg.det(g.lattice))/np.prod(g.mesh)
    def gaussian(charges):
        sf = sum(z*np.exp(-1j*(fft.g @ site)) for z, site in zip(charges, g.sites))
        return fft.field(sf*np.exp(-.5*fft.g2)*fft.keep).real/dv
    return np.array([gaussian(z) for z in g.initial])


class _Pulay:
    """Mix a short history of densities using the global real-grid residual norm."""
    def __init__(self, domain, beta, weights):
        self.domain = domain
        self.beta = beta
        self.scale = np.sqrt(weights)[:, None, None]
        self.history = deque(maxlen=6)

    def step(self, rho, drho, fock, dfock):
        dk = dfock*self.scale if np.ndim(dfock) else dfock
        self.history.append((rho+self.beta*drho, drho.ravel(), fock+self.beta*dfock, dk))
        if len(self.history) == 1:
            return self.history[-1][0], self.history[-1][2]
        # Minimize ||sum c_i drho_i||^2 subject to sum c_i = 1. Scale the
        # Gram matrix before regularization so small residuals retain weight.
        residuals = np.stack([entry[1] for entry in self.history])
        gram = self.domain.sum(residuals @ residuals.T)
        if np.ndim(dfock):
            # K(k) is replicated, so include this residual only once.
            dk = np.stack([entry[3].ravel() for entry in self.history])
            gram += (dk @ dk.conj().T).real
        norms = np.sqrt(np.diag(gram))
        if np.any(norms == 0.):
            return self.history[-1][0], self.history[-1][2]
        gram /= norms[:, None]*norms
        coeff = np.linalg.solve(gram+1e-10*np.eye(len(gram)), 1./norms)/norms
        weights = coeff/coeff.sum()
        return tuple(sum(w*entry[i] for w, entry in zip(weights, self.history)) for i in (0, 2))


class _Orbitals:
    """Distributed grid projections and k-parallel generalized diagonalization."""
    def __init__(self, g, domain, comm, device, *, symmetry_basis=False, integrals=Integrals(),
                 symmetry_tol=1.e-6, radial=None):
        self.g, self.domain, self.comm = g, domain, comm
        self.radial = radial
        basis = load_orbitals(g.orbitals)
        self.sym = None
        if g.symmetry != -1:
            if not 0 < symmetry_tol < np.inf:
                raise ValueError("Expected a positive finite symmetry tolerance")
            self.sym = Symmetry(g, basis, domain, g.symmetry, tol=symmetry_tol)
            g.k, g.weights = g.k[self.sym.reps], self.sym.star_weights
        self.grid = GridIntegrator(g.lattice, g.sites, g.species, basis, g.mesh,
                                   device=device, grid_slice=domain.real_slice)
        self.offsets = np.cumsum([0]+[len(basis.orbital_indices(it)) for it in g.species])
        dim = self.grid.nao*(2 if g.spinor else 1)
        self.nbands = g.nbands or dim
        max_pop = max(g.populations)/g.degeneracy
        if not 0 < self.nbands <= dim or self.nbands < max_pop:
            raise ValueError("Require occupied band count <= nbands <= AO count")
        if g.smearing != "fixed" and max_pop == self.nbands:
            raise ValueError("Increase nbands to include empty bands for smearing")
        self.nsolve = min(dim, self.nbands + int(max_pop == self.nbands))
        self.gamma = not g.spinor and len(g.k) == 1 and np.all(g.k == 0.)

        def core():
            tables = radial.ao if radial is not None else TwoCenter(basis, g.upf, spinor=g.spinor)
            if g.cal_force:
                self.tables = tables
            return core_matrices(tables, g.lattice, g.sites, g.species, g.k, derivatives=False)

        self.h0, self.s = root_call(comm, core, buffers=True)
        if self.gamma:
            self.h0, self.s = self.h0.real, self.s.real
        self.blocks = None
        if symmetry_basis:
            # Compute each k basis once, then share the chosen copy gauges.
            self.blocks = map_tasks(comm, len(g.k),
                                    lambda k: orbital_blocks(self.sym.ops, g.k[k], self.s[k]))
        self.integrals = prepare_integrals(self, integrals)
        self.cached_grid = self.integrals is not None and self.integrals.grid is not None
        self.transform = {}

    @cached_property
    def grid_blocks(self):
        return BlochGridBlocks(self.grid, self.g.k, self.offsets)

    def project(self, field):
        if self.cached_grid:
            return self.integrals.project(field)
        if self.gamma:
            return self.domain.sum(vlocal(self.grid, field))[None]
        matrix = self.grid_blocks.fold(self.grid.cal_gint_vl(field))
        return self.domain.sum(matrix)

    def matrices(self, fields):
        """One KS problem per collinear spin, or one coupled spinor problem."""
        if self.g.spinor:
            v, x, y, z = map(self.project, fields)
            yield np.block([[v+z, x-1j*y], [x+1j*y, v-z]])
        else:
            yield from map(self.project, fields)

    def solve(self, matrix):
        h = self.h0 + matrix
        # Keep one conduction band for the gap check even if only occupied
        # states were requested. The Cholesky factors stay on the k owner.
        n = self.nsolve

        def diagonalize(k):
            if self.blocks is None:
                if k not in self.transform:
                    self.transform[k] = orthogonalizer(self.s[k])
                blocks = (self.transform[k][None],)
            else:
                blocks = self.blocks[k]

            energies, coefficients = [], []
            for z in blocks:
                # All partners share one reduced eigenproblem. The AO path
                # is a single block with one partner and a full Cholesky X.
                a = z[0]
                values, vectors, _ = hermitian_eigenpairs(a.conj().T @ h[k] @ a,
                                                           min(n, a.shape[1]), method="eigh")
                if len(blocks) == 1 and len(z) == 1:
                    return values, a @ vectors[:, :self.nbands]
                for partner in z:
                    energies.append(values)
                    coefficients.append(partner @ vectors)
            e = np.concatenate(energies)
            # A single irrep can supply every requested band, including the
            # extra gap-check band. Truncate only after merging the spectrum.
            order = np.argsort(e, kind="stable")
            return e[order[:n]], np.column_stack(coefficients)[:, order[:self.nbands]]

        pairs = map_tasks(self.comm, len(h), diagonalize)
        return tuple(map(np.asarray, zip(*pairs)))


def run_scf(case, *, comm=None, device="cpu", libxc=None, verbose=False, project_vxc=False, forces=None,
            exx_backend="libri", low_rank_exchange="off", symmetry=None, exx_symmetry_realspace=None,
            initial_density=None, return_potential=False, symmetry_basis=False,
            symmetry_grid="ao", symmetry_exchange="ao", symmetry_memory_mib=1024, symmetry_tol=1.e-6, radial=None):
    """Run a neutral LDA/PBE, HF, PBE0 or HSE SCF from a System or input directory.

    radial optionally borrows a RadialTables instance across geometries.

    FFTs and Gint use local slabs. With device='cuda' Gint runs on the GPU.
    All ranks receive the final arrays, including normalized density in e/Bohr^3,
    eigenvalues in Ry and coefficients indexed by k, AO and band. Collinear
    band arrays have an additional leading spin axis. Spinor coefficients
    have axes (k, spin, AO, band) and one occupation per band. Inspect the
    returned converged flag before using the last iterate.
    Set project_vxc=True to include the KS diagonal of the final XC potential
    in vxc_Ry, with the same shape and units as eigenvalues_Ry.
    initial_density optionally supplies valence fields on the full mesh, with
    a leading axis of length nspin (charge, x, y, z for spinors).
    return_potential adds local_potential_Ry in the same field convention,
    including local ionic, Hartree and XC contributions to the last KS solve.
    With exact exchange it also returns the hybrid-scaled AO exchange
    matrices (exchange_potential_Ry) and the AO metric (overlap) at each k.
    forces overrides INPUT cal_force. A converged calculation then returns
    forces_Ry_per_bohr in atom order, without subtracting the mean force.
    exx_backend selects LibRI or LibGDLA ("gdla") for native exchange.
    low_rank_exchange="force" uses CPU density factors only at convergence.
    "all" also applies exchange matrices on factors during SCF.
    symmetry overrides INPUT (-1 off, 0 time reversal, 1 space group).
    symmetry_tol sets the space-group search tolerance in Bohr.
    Set exx_symmetry_realspace=True with symmetry=1 to select native K(R) sectors.
    symmetry_basis uses the unitary little group inside each scalar representative.
    It selects symmetry=1 when no symmetry override is given.
    symmetry_grid ("table", "orbitals", "auto") and symmetry_exchange
    ("matrix", "ri", "ri-aux", "auto") imply symmetry_basis. Both default to "ao".
    For forces, cached grids use representative points. The ri and ri-aux
    modes retain local RI gradients to avoid a second fit at convergence.
    Auto modes use symmetry_memory_mib per rank for projected integrals.
    Only irreducible k points are solved. Returned arrays cover the input mesh.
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
    check_mode(low_rank_exchange)
    options = Integrals(symmetry_grid, symmetry_exchange, symmetry_memory_mib)
    symmetry_basis = symmetry_basis or options.enabled
    # Symmetry selects irreducible k points on a private working copy.
    g = case.with_positions(case.sites) if isinstance(case, System) else read_system(case)
    if radial is not None:
        radial.check(g)
    if low_rank_exchange == "all" and options.exchange not in ("ao", "ri"):
        raise ValueError("Low-rank SCF matrix actions require symmetry_exchange=ao or ri")
    if options.require_exchange and not g.alpha:
        raise ValueError("Projected exchange needs a hybrid functional")
    if symmetry is not None:
        g.symmetry = symmetry
    if symmetry_basis:
        if g.nspin != 1 or symmetry not in (None, 1):
            raise ValueError("symmetry_basis requires scalar nspin=1 and symmetry=1")
        g.symmetry = 1
    if exx_symmetry_realspace is not None:
        g.exx_symmetry_realspace = exx_symmetry_realspace
    if g.alpha and g.exx_symmetry_realspace and g.symmetry != 1:
        raise ValueError("exx_symmetry_realspace requires symmetry 1")
    if forces is not None:
        g.cal_force = forces
    domain = GridDomain(g.mesh, comm if comm.size > 1 else None)
    fft = FourierGrid(g.mesh, g.lattice, g.cutoff, np.zeros(3), domain=domain)
    orbitals = _Orbitals(g, domain, comm, device, symmetry_basis=symmetry_basis, integrals=options,
                         symmetry_tol=symmetry_tol, radial=radial)
    sym = orbitals.sym
    if sym and verbose and not comm.rank:
        print(f"Symmetry: {len(sym.ops)} operations, {len(g.k)}/{len(sym.k)} irreducible k points")
    cached = orbitals.integrals
    projected = cached is not None and cached.kernel is not None
    exchange = Fock(orbitals, exx_backend, device, low_rank_exchange) if g.alpha and not projected else None
    grid_mode = cached.grid.mode if orbitals.cached_grid else "ao"
    exchange_mode = (options.exchange if options.factorized else "matrix") if projected else "ao"
    if options.enabled and verbose and not comm.rank:
        print(f"Symmetry integrals: grid={grid_mode}, exchange={exchange_mode}")
    if exchange and exchange.stars and verbose and not comm.rank:
        print(f"Exchange: {len(exchange.stars.sectors)}/{exchange.stars.count} real-space blocks")
    fock = dfock = 0.
    dv = orbitals.grid.grid_weight
    ionic = LocalIonicPotential(g.lattice, g.sites, g.species, g.mesh, g.upf, g.cutoff,
                                pseudo_rcut=g.rcut, fft=domain)
    eion = root_call(comm, lambda: ion_energy(g.lattice, g.sites, g.charges))
    forms, core = None, 0.
    if g.nlcc:
        forms = CoreCharge(fft, abs(np.linalg.det(g.lattice)), g.upf, g.rcut)
        core = forms.density(g.sites, g.species)
    if initial_density is None:
        rho = _initial_density(g, fft)
    else:
        fields = np.asarray(initial_density)
        if (fields.shape != (g.nspin, *g.mesh) or fields.dtype.kind not in "fiu"
                or not np.isfinite(fields).all()):
            raise ValueError("Expected finite real initial_density[nspin,nx,ny,nz]")
        rho = fields[(slice(None), *domain.real_slice)].astype(float, copy=True)
    rho = normalize(sym.fields(rho) if sym else rho, g.ne, dv, domain, spinor=g.spinor)
    functional = getattr(g, "hybrid", g.functional)
    mixer = _Pulay(domain, g.beta, g.weights)
    energies, residuals = [], []
    for iteration in range(1, g.maxiter+1):
        total = total_charge(rho)
        vh = fft.field(fft.kernel*fft.spectrum(total)).real
        if g.spinor:
            xc = SpinorXC(rho, core, fft, functional, libxc, axis=g.spin_axis, alpha=g.alpha, omega=g.omega)
            potential = xc.v.copy()
            potential[0] += ionic.field + vh
        else:
            xc = LocalXC(rho+core/g.nspin, fft, functional, libxc, alpha=g.alpha, omega=g.omega)
            potential = xc.v + (ionic.field + vh)
        solutions = (orbitals.solve(v if not np.ndim(fock) else v+fock[s])
                     for s, v in enumerate(orbitals.matrices(potential)))
        eig, coeff = map(np.stack, zip(*solutions))
        occ, fermi, demet = fill_bands(g, eig)
        density = Density(orbitals, coeff, occ[..., :orbitals.nbands])
        out = density.fields
        delta = out-rho
        residual = (dv/g.ne)*domain.sum(np.abs(delta).sum())
        band = g.weights @ (occ*eig).sum(axis=(0, 2))
        # Remove the input Hartree and XC potential counted in the occupied
        # eigenvalues, then add the corresponding energy functionals.
        eh, exc, deband = dv*domain.sum(np.array([.5*np.sum(total*vh), np.sum((total+core)*xc.eps),
                                                -np.sum(total_charge(out)*vh)-np.sum(out*xc.v)]))
        exx = 0.
        if g.alpha:
            updated = (cached.exchange(density.reduced, low_rank=low_rank_exchange == "all") if projected
                       else exchange.matrix(density.kdm))
            exx = .5*expectation(updated, density.kdm, g.weights)
            if np.ndim(fock):
                deband -= expectation(fock, density.kdm, g.weights)
            dfock = updated-fock
            residual = max(residual, np.max(abs(dfock)))
        internal = band + deband + eh + exc + eion + exx
        energy = internal + demet
        energies.append(energy)
        residuals.append(residual)
        if verbose and not comm.rank:
            print(f"SCF {iteration:4d}  E {energy:18.11f} Ry   residual {residual:.3e}", flush=True)
        if residual < g.tol or iteration == g.maxiter:
            break
        del density  # Release AO and grid matrices before the next solve.
        mixed, fock = mixer.step(rho, delta, fock, dfock)
        rho = normalize(mixed, g.ne, dv, domain, spinor=g.spinor)

    converged = bool(residual < g.tol)
    if converged:
        check_gap(g, eig)
    if g.smearing != "fixed" and np.max(abs(occ[..., -1])) > 1e-5 and not comm.rank:
        warnings.warn("Highest band has appreciable occupation. Check nbands and the AO basis", RuntimeWarning)
    eig, occ = eig[..., :orbitals.nbands], occ[..., :orbitals.nbands]
    if converged and g.cal_force:
        force = ground_forces(orbitals, coeff, occ, eig, density, ionic, potential, xc.v, forms)
        if g.alpha and not (projected and cached.exchange_gradients):
            # Matrix mode has released the fitted factors and uses the AO derivative.
            derivatives = exchange if exchange is not None else Fock(orbitals, exx_backend, device, low_rank_exchange)
            force += derivatives.force(density.kdm)
        if sym:
            force = sym.forces(force)
    if comm.size > 1:
        out = np.concatenate(comm.allgather(out), axis=1)
    if project_vxc:
        vxc = np.stack([np.einsum("kin,kij,kjn->kn", c.conj(), v+fock[s] if np.ndim(fock) else v,
                                 c, optimize=True).real
                        for s, (c, v) in enumerate(zip(coeff, orbitals.matrices(xc.v)))])
    k, weights = g.k, g.weights
    if sym:
        k, weights = sym.k, sym.weights
        eig, occ = sym.bands(eig), sym.bands(occ)
        coeff = sym.bands(coeff, coefficients=True)
        if project_vxc:
            vxc = sym.bands(vxc)
    if g.nspin != 2:
        eig, coeff, occ = eig[0], coeff[0], occ[0]
    if g.spinor:
        coeff = coeff.reshape(len(k), 2, orbitals.grid.nao, orbitals.nbands)
    result = dict(energy_Ry=energy, free_energy_Ry=energy, internal_energy_Ry=internal,
                smearing_Ry=demet, fermi_Ry=fermi, smearing_method=g.smearing, smearing_sigma_Ry=g.width,
                nlcc=g.nlcc, band_Ry=band, double_counting_Ry=deband,
                hartree_Ry=eh, xc_Ry=exc, exx_Ry=exx, exx_alpha=g.alpha, ewald_Ry=eion, eigenvalues_Ry=eig,
                coefficients=coeff, occupations=occ, density=total_charge(out), nelec=g.ne,
                nspin=g.nspin, nupdown=g.nupdown, species=np.array(g.species), symbols=np.array(g.symbols),
                masses=g.masses, charges=g.charges, pseudo_rcut=g.rcut, ecutrho_Ry=g.cutoff,
                upf=np.array([str(p.resolve()) for p in g.upf]),
                orbital_files=np.array([str(p.resolve()) for p in g.orbitals]),
                kpoints=k, weights=weights, functional=g.functional, mesh=np.array(g.mesh),
                lattice=g.lattice, sites=g.sites, converged=converged, iterations=iteration,
                residual=residual, residuals=np.asarray(residuals), energies_Ry=np.asarray(energies))
    result.update(g.lr_defaults)
    if g.nspin == 2:
        result.update(initial_moments=g.initial[0]-g.initial[1], symmetry_tol=symmetry_tol)
    if sym:
        result.update(symmetry=g.symmetry, symmetry_operations=len(sym.ops),
                      irreducible_indices=sym.reps, irreducible_weights=sym.star_weights,
                      k_to_irreducible=sym.owner)
    if orbitals.blocks is not None:
        result.update(symmetry_basis=True, max_symmetry_block=max(
            a.shape[-1] for blocks in orbitals.blocks for a in blocks))
    if options.enabled:
        result.update(symmetry_grid=grid_mode, symmetry_exchange=exchange_mode)
        if cached is not None:
            result["invariant_density_size"] = cached.mapping.size
    if exchange and exchange.stars:
        result.update(exchange_blocks=exchange.stars.count,
                      irreducible_exchange_blocks=len(exchange.stars.sectors))
    if converged and g.cal_force:
        result["forces_Ry_per_bohr"] = force
    if hasattr(g, "ri"):
        result.update({key: g.ri[key] for key in ("lcao_ecut", "lcao_dr", "lcao_dk", "lcao_rmax")})
        result.update(exx_fock_alpha=g.hybrid.full,
                      exx_erfc_alpha=g.hybrid.erfc, exx_erfc_omega=g.omega,
                      exx_singularity_correction=g.ri["singularity_correction"],
                      exx_pca_threshold=g.ri["pca_threshold"], exx_cs_inv_thr=g.ri["cs_inv_thr"],
                      exx_ccp_rmesh_times=g.ri["rmesh_times"], exx_c_threshold=g.thresholds["c_threshold"],
                      exx_v_threshold=g.thresholds["v_threshold"],
                      exx_c_grad_threshold=g.grad_thresholds["c_threshold"],
                      exx_v_grad_threshold=g.grad_thresholds["v_threshold"],
                      auxiliary_files=np.array([str(p.resolve()) for p in g.ri["auxiliary_files"]], dtype=str))
    if g.nspin == 2:
        result.update(spin_density=out, magnetization=dv*(out[0]-out[1]).sum(),
                      absolute_magnetization=dv*np.abs(out[0]-out[1]).sum())
    if g.spinor:
        result.update(lspinorb=g.soc, noncolin=g.noncolin, magnetization_density=out[1:],
                      magnetization=dv*out[1:].sum(axis=(1, 2, 3)),
                      absolute_magnetization=dv*np.linalg.norm(out[1:], axis=0).sum())
    if g.smearing == "fd":
        result["entropy_kB"] = -demet/g.width
    if project_vxc:
        result["vxc_Ry"] = vxc if g.nspin == 2 else vxc[0]
    if return_potential:
        result["local_potential_Ry"] = (potential if comm.size == 1 else
                                        np.concatenate(comm.allgather(potential), axis=1))
        if g.alpha:
            f = sym.matrices(updated) if sym else updated
            result["exchange_potential_Ry"] = f if g.nspin == 2 else f[0]
            result["overlap"] = sym.matrices(orbitals.s[None])[0] if sym else orbitals.s
    return result
