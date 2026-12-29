"""Real-Gamma closed-shell HSE06 TDA Z-vector forces from ground-state orbitals and UPFs."""
import argparse
from pathlib import Path

import numpy as np

from abacus_io import load_orbitals, read_upf_header
from ao import density as ao_density
from ao.domain import grid_derivatives
from linalg.parallel import get_comm, map_tasks, root_call
from periodic.ewald import ion_force
from ri.options import add_low_rank_argument
from xc import gga_potential, gga_response, gga_third_response
from xc.libxc import scalar_gga
from xc.hybrids import Hybrid
from lr.force_symmetry import GammaDerivatives
from lr.gamma_exchange import transition_field
from lr.hybrid_tda import WaterTDA, load_case
from lr.gamma_force import GammaForce
from lr.solvers import SOLVERS, solve_z


class SemilocalForce:
    """GS orbital Hessian with raw sigma and the floor-aware third derivative of the TDA kernel."""

    def __init__(self, system, rho, libxc, *, pointwise_floor=False):
        self.system = system
        self.domain = system.domain
        hartree = self.domain.irfftn(.5*system.coulomb*self.domain.rfftn(rho))
        self.hf = getattr(system, "kernel", None) == "hf"
        if self.hf:
            self.gs_potential = hartree
            return
        sigma = np.einsum("...i,...i->...", system.grad0, system.grad0)
        model = system.model if hasattr(system, "model") else Hybrid("hse", 0., system.alpha, system.omega)
        coefficients, _ = scalar_gga(rho, sigma, model, libxc, order=1, ground=True)
        self.gs_potential = hartree + 2*gga_potential(rho, system.grad0, sigma, coefficients, system.divergence)
        raw = scalar_gga(rho, sigma, model, libxc, ground=True)[0][1:]
        # KernelXC::Purpose::GroundStateResponse retries using the LR floor only on nonfinite raw coefficients.
        self.used_hessian_floor = bool(self.domain.sum(int(not all(np.isfinite(a).all() for a in raw))))
        floor = (system.vs, system.rr, system.rs, system.ss)
        if pointwise_floor:
            # Stationary points of the density can have singular Libxc derivatives.
            # Retain the raw GS curvature everywhere else on the Bloch grid.
            finite = (sigma > 1.e-20) & np.logical_and.reduce([np.isfinite(a) for a in raw])
            self.gs_fxc = tuple(np.where(finite, a, b) for a, b in zip(raw, floor))
        else:
            self.gs_fxc = floor if self.used_hessian_floor else raw
        fields, self.jacobian = scalar_gga(rho, sigma, model, libxc, order=3)
        self.kxc = fields[5:]
        if self.domain.sum(int(not all(np.isfinite(a).all() for a in self.kxc))):
            raise FloatingPointError('Nonfinite GGA third derivative')

    def gs_response(self, rho):
        spectrum = self.domain.rfftn(rho)
        hartree = self.domain.irfftn(.5*self.system.coulomb*spectrum)
        if self.hf:
            return hartree
        grad = self.system.gradient(spectrum)
        return hartree + 2*gga_response(rho, grad, self.system.grad0, self.gs_fxc, self.system.divergence)

    def third(self, density):
        if self.hf:
            return np.zeros_like(density)
        grad = self.system.gradient(self.domain.rfftn(density))
        fxc = self.system.vs, self.system.rr, self.system.rs, self.system.ss
        return 4*gga_third_response(density, grad, self.system.grad0, fxc, self.kxc,
                                    self.jacobian, self.system.divergence)


def force_components(repo, work, libxc=None, *, nvirt=None, nroots=2, device='cpu', comm=None, distributed=False,
                     exchange_device=None, exchange_backend="libri", casida_solver="iterative", z_solver="iterative",
                     low_rank_exchange="off", symmetry_derivatives=False):
    """Return ground, excitation-energy and total forces in eV/Å; ground-state force is unshifted."""
    op = prepare(load_case(repo, work), libxc=libxc, nvirt=nvirt, device=device, comm=comm,
                 distributed=distributed, exchange_device=exchange_device, exchange_backend=exchange_backend,
                 casida_solver=casida_solver, z_solver=z_solver, low_rank_exchange=low_rank_exchange,
                 symmetry_derivatives=symmetry_derivatives)
    return op.legacy_result(nroots)


def prepare(g, *, libxc=None, nvirt=None, device="cpu", comm=None, distributed=False, radial=None,
            exchange_device=None, exchange_backend="libri", casida_solver="iterative", z_solver="iterative",
            low_rank_exchange="off", symmetry_derivatives=False):
    from pyabacus.ModuleGint import LocalIonicPotential

    if casida_solver not in SOLVERS or z_solver not in SOLVERS:
        raise ValueError(f"Choose Casida and Z-vector solvers from {SOLVERS}")
    system = WaterTDA.from_orbitals(g, libxc, nvirt=nvirt, device=device, comm=comm,
                      distributed=distributed, radial=radial,
                      exchange_device=exchange_device, exchange_backend=exchange_backend,
                      low_rank_exchange=low_rank_exchange)
    comm = system.comm
    if int(system.input.get('nbspline', -1)) > 0:
        raise ValueError('Gamma local ionic forces currently require exact structure factors (nbspline=-1)')
    grid = system.grid
    c, eps, occ = g.c, g.e, g.occ
    no, nactive = system.gaps.shape
    nmo = len(eps)
    nv = nmo-no
    if c.shape != (grid.nao, grid.nao):
        raise ValueError('The Z response requires all KS orbitals (nbands=nao)')
    upf, charges = g.upf, g.charges
    if any(read_upf_header(path).get("pseudo_type") != "NC" for path in upf):
        raise ValueError("Gamma forces require norm-conserving pseudopotentials")
    domain = system.domain
    basis = load_orbitals(system.orbital_files)
    overlap, ds, dt, dvnl, offsets = grid_derivatives(
        comm, distributed, grid, basis, upf, system.lattice, system.positions, system.species, radial=radial)
    cr, cc = domain.ao_axes(grid, c)
    np.testing.assert_allclose(domain.sum(cr.T @ overlap @ cc), np.eye(nmo), atol=2e-7, rtol=0.)
    dcore = dt+dvnl
    alpha = system.alpha
    gs_dm = (cr*occ)@cc.T
    rho_raw = ao_density(grid, gs_dm, symmetric=True)
    rho = rho_raw * (occ.sum()/(grid.grid_weight*domain.sum(rho_raw.sum())))
    local = SemilocalForce(system, rho, libxc, pointwise_floor=g.out is None)
    ionic = LocalIonicPotential(system.lattice, system.positions, system.species, domain.mesh, upf,
                                float(system.input['ecutrho']), pseudo_rcut=float(system.input['pseudo_rcut']), fft=domain)
    geometry = (system.lattice, system.positions, system.species, system.orbital_files)
    derivatives = GammaDerivatives(domain, grid, offsets, gs_dm, geometry=geometry if symmetry_derivatives else None)
    exx = system.exchange('memory', derivatives=True, symmetry_derivatives=len(derivatives.operations) > 1)
    vgs = ionic.field + local.gs_potential

    def exchange_force(left, right, operations):
        if exx is None:
            return np.zeros_like(system.positions)
        if operations:
            return exx.exchange_force(left, right, operations=operations)
        return exx.exchange_force(left, right)

    def mo_exchange(dm, x=None):
        if exx is None:
            return np.zeros((nmo, nmo))
        k = (exx.apply_exchange(dm) if x is None else
             transition_field(exx, dm, c[:, :no], x, c[:, no:]))
        return domain.sum(cr.T @ k @ cc)

    def mo(pot):
        return domain.project(grid, pot, c, c)

    def frozen_force(dm, rho_dm):
        force = -domain.sum(np.einsum('axij,ij->ax', dcore, dm))
        return force + ionic.force(rho_dm)

    gaps = (eps[None, no:] - eps[:no, None]).ravel()

    def tda(x):
        return system.apply(x, exx)

    if z_solver == "iterative":
        def hessian(x):
            dm = cr[:, :no] @ x.reshape(no, nv) @ cc[:, no:].T
            hx = mo_exchange(dm, x.reshape(no, nv))
            local_h = mo(local.gs_response(ao_density(grid, dm)))
            return gaps*x + (4*local_h + alpha*(hx+hx.T))[:no, no:].ravel()
    else:
        # Reuse each directed exchange for both matrices when both are requested.
        def response_column(index):
            i, a = divmod(index, nv)
            pair = np.outer(cr[:, i], cc[:, no+a])
            pair_density = ao_density(grid, pair)
            hx = mo_exchange(pair)
            h = (4*mo(local.gs_response(pair_density)) + alpha*(hx+hx.T))[:no, no:].ravel()
            v = None
            if casida_solver == "direct" and a < nactive:
                v = (mo(system.local_potential(pair_density)) + alpha*hx)[:no, no:no+nactive].ravel()
            return h, v

        columns = ([response_column(i) for i in range(no*nv)] if distributed
                   else map_tasks(comm, no*nv, response_column))
        hessian = np.column_stack([h for h, _ in columns])
        if casida_solver == "direct":
            tda = np.column_stack([v for _, v in columns if v is not None])
            tda[np.diag_indices_from(tda)] += system.gaps.ravel()
            np.testing.assert_allclose(tda, tda.T, atol=3e-10, rtol=0.)
        del columns
        hessian[np.diag_indices_from(hessian)] += gaps
        np.testing.assert_allclose(hessian, hessian.T, atol=3e-8, rtol=0.)

    def excited_state(vector):
        x = np.zeros((no, nv))
        x[:, :nactive] = vector.reshape(no, nactive)
        p = np.zeros((nmo, nmo))
        p[:no, no:] = x
        dm_x = cr@p@cc.T
        rx = ao_density(grid, dm_x)
        t = np.zeros_like(p)
        t[:no, :no] = -x@x.T
        t[no:, no:] = x.T@x
        b_trans = 2*system.local_potential(rx)
        b_third = local.third(rx)
        q = mo_exchange(dm_x, x)
        # delta(P:H[P]) / delta(U) includes variations of both orbital indices of directed P.
        g_trans = mo(b_trans) @ ((p+p.T)/2) + alpha*(q@p.T + q.T@p)

        def orbital_gradient(rel):
            dm = cr@rel@cc.T
            vh = local.gs_response(ao_density(grid, dm, symmetric=True))
            fock = alpha/2 * mo_exchange(dm)
            g = 2*(eps[:, None]*rel + (mo(vh+b_third)+fock)*occ + g_trans)
            return g, vh

        g, _ = orbital_gradient(t)
        if nactive < nv:
            kept = slice(no, no+nactive)
            omitted = slice(no+nactive, nmo)
            denom = eps[None, omitted]-eps[kept, None]
            if np.min(denom) < 1e-8:
                raise ValueError('TDA window intersects a degenerate virtual manifold')
            t[kept, omitted] = (g-g.T)[kept, omitted]/(2*denom)
            t[omitted, kept] = t[kept, omitted].T
            g, _ = orbital_gradient(t)
        rhs = (g-g.T)[:no, no:].ravel()
        z = solve_z(hessian, rhs, gaps, comm=domain.comm, solver=z_solver)
        t[:no, no:] = z.reshape(no, nv)/2
        t[no:, :no] = t[:no, no:].T
        g, vh = orbital_gradient(t)
        residual = np.max(abs(g-g.T))
        dm = cr@t@cc.T
        edm = cr@((g+g.T)/4)@cc.T
        (trans_ops, _, rel_ops, _), (transition, third, moving, response) = derivatives.forces(
            [(b_third, gs_dm), (vgs, dm), (vh, gs_dm)], transition=(b_trans, cr @ ((p+p.T)/2) @ cc.T, dm_x))
        terms = {
            'transition': transition,
            'third_derivative': third,
            'relaxed': frozen_force(dm, ao_density(grid, dm, symmetric=True)) + moving + response,
            'overlap': domain.sum(np.einsum('axij,ij->ax', ds, edm)),
            'exchange_transition': alpha*exchange_force(dm_x, dm_x, trans_ops),
            'exchange_relaxed': alpha/2*exchange_force(dm, gs_dm, rel_ops),
        }
        return residual, terms

    def ground_force():
        ewald = ion_force(system.lattice, system.positions, charges)
        (operations,), (moving,) = derivatives.forces([(vgs, gs_dm)])
        force = frozen_force(gs_dm, rho_raw) + moving + ewald
        return force + (domain.sum(np.einsum('axij,ij->ax', ds, (cr*(eps*occ))@cc.T)) + alpha/4*exchange_force(gs_dm, gs_dm, operations))

    return GammaForce(system.gaps, tda, excited_state, ground_force, comm, distributed, casida_solver)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('--libxc', type=Path)
    cli.add_argument('--nvirt', type=int)
    cli.add_argument('--nroots', type=int, default=2)
    cli.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    cli.add_argument("--exchange-device", choices=("cpu", "cuda"), help="exchange device (defaults to --device)")
    cli.add_argument("--exchange-backend", choices=("libri", "gdla"), default="libri")
    cli.add_argument("--distributed", action="store_true")
    cli.add_argument("--symmetry-derivatives", action="store_true",
                     help="Reduce explicit force contractions in the stabilizer of each selected root")
    cli.add_argument("--casida-solver", choices=SOLVERS, default="iterative")
    cli.add_argument("--z-solver", choices=SOLVERS, default="iterative")
    add_low_rank_argument(cli)
    args = cli.parse_args()
    comm = get_comm()
    result = force_components(args.repo, args.work, args.libxc, nvirt=args.nvirt, nroots=args.nroots,
                              device=args.device, comm=comm, distributed=args.distributed,
                              exchange_device=args.exchange_device, exchange_backend=args.exchange_backend,
                              symmetry_derivatives=args.symmetry_derivatives,
                              casida_solver=args.casida_solver, z_solver=args.z_solver,
                              low_rank_exchange=args.low_rank_exchange)
    if comm.rank == 0:
        for i, (omega, zerr) in enumerate(zip(result.energies, result.z_residuals)):
            print(f'State {i+1}    {omega:.10f} Ry    Z residual {zerr:.2e} Ry')
            print('Excitation-energy force (eV/Angstrom)\n', result.excitation_force[i])
            print('Total excited-state force (eV/Angstrom)\n', result.total_force[i])
