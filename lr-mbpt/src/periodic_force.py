"""Closed-shell q=0 TDA gradients on the full Bloch mesh restored by SCF."""
from pathlib import Path

import numpy as np
from pyabacus.ModuleGint import LocalIonicPotential

from abacus_io import load_orbitals
from abacus_io.scf import SCFBands
from ao import TwoCenter, fvl, two_center_force
from linalg.parallel import root_call
from lr.finite_q import FiniteQTDA
from lr.gamma_force import TDAForce
from lr.periodic_orbitals import PeriodicOrbitals
from lr.solvers import solve_z
from ri.low_rank import RIBlocks, exchange_force, exchange_matrix, factor_density, matrix_pairs
from xc import derivatives_lda


def adj(a):
    return a.conj().swapaxes(-2, -1)


def pack(z):
    # The static density response is real-linear in a complex orbital rotation.
    return np.concatenate((z.real.ravel(), z.imag.ravel()))


class PeriodicForce(TDAForce):
    dtype = complex
    distributed = True

    @classmethod
    def from_scf(cls, state, *, comm=None, radial=None, **kwargs):
        if isinstance(state, (str, Path)):
            with np.load(state, allow_pickle=False) as saved:
                return cls.from_scf(saved, comm=comm, radial=radial, **kwargs)
        bands = state if isinstance(state, SCFBands) else SCFBands(state)
        if bands.nspin != 1 or bands.nlcc or bands.functional not in ("lda", "hse"):
            raise ValueError("Periodic gradients require closed-shell LDA or HSE without NLCC")
        if bands.c.shape[-1] != bands.c.shape[-2]:
            raise ValueError("Z response requires all KS orbitals (nbands=nao)")
        return cls(PeriodicOrbitals(bands, comm=comm, radial=radial), radial=radial, **kwargs)

    def __init__(self, g, *, radial=None, nvirt=None, libxc=None, casida_solver="iterative", z_solver="iterative"):
        self.g, self.comm = g, g.comm
        self.solver, self.z_solver = casida_solver, z_solver
        self.radial = radial
        self.sector = sector = FiniteQTDA(g, np.zeros(3), nvirt=nvirt, libxc=libxc)
        self.space = sector.space
        if self.space.unrestricted or sector.occ.start:
            raise ValueError("Periodic gradients require a singlet with all occupied bands")
        self.gaps, self.alpha = sector.gaps, sector.alpha
        self.gaps_full = g.e[:, None, g.no:]-g.e[:, :g.no, None]
        self.u = sector.sqrtw[:, None, None]
        self.ones = np.ones(len(g.k))
        self.gs = g.density_matrices()*g.weights[:, None, None]
        self.ionic = LocalIonicPotential(g.lattice, g.sites, g.species, g.mesh, list(map(str, g.upf)),
                                         g.cutoff, pseudo_rcut=g.input["pseudo_rcut"], fft=g.domain)
        self.domain = domain = g.domain
        self.coulomb, self.ig = domain.gamma_kernels(g.lattice, g.cutoff, gradient=g.functional == "hse")
        rho = g.density.reshape(g.grid.shape)
        if g.functional == "lda":
            v, f, third = derivatives_lda(rho, libxc)
            def hartree(r):
                return domain.irfftn(self.coulomb*domain.rfftn(r))
            self.response = lambda r: hartree(r)+2*f*r
            self.third = lambda r: 4*third*r**2
            self.vgs = self.ionic.field + hartree(rho) + 2*v
        else:
            from lr.hse_force import SemilocalForce
            self.coulomb *= 2
            self.omega = float(g.input["exx_erfc_omega"])
            self.grad0 = sector.grad0
            self.vs, self.rr, self.rs, self.ss = sector.gga
            local = SemilocalForce(self, rho, libxc, pointwise_floor=True)
            self.response, self.third = local.gs_response, local.third
            self.vgs = self.ionic.field + local.gs_potential
            if self.alpha:
                self.products = self._fit(sector.exchange, radial)

    def gradient(self, spectrum):
        return self.domain.irfftn(self.ig*spectrum[..., None])

    def divergence(self, flux):
        return self.domain.irfftn(np.einsum("...i,...i->...", self.ig, self.domain.rfftn(flux)))

    def _fit(self, ex, radial):
        from ri.integrals import fit_periodic
        g = self.g
        cs, vs, dc, dv = fit_periodic(g.lattice, g.sites, g.species, g.orbital_files,
                                      ex.mesh, ex.options, g.comm, derivatives=True, radial=radial)
        thresholds = dict(c_threshold=ex.ct, v_threshold=ex.vt)
        gradients = dict(c_threshold=g.input["exx_c_grad_threshold"], v_threshold=g.input["exx_v_grad_threshold"])
        blocks = RIBlocks(ex.mesh, g.k, ex.counts, cs, vs, (dc, dv), thresholds, gradients, g.comm)
        return blocks.products(g.c)

    def _exchange(self, p, hermitian=False):
        factors = factor_density(p, hermitian=hermitian)
        k = exchange_matrix(self.products, factors, pairs=matrix_pairs(len(p), self.comm))
        return self.alpha*self.domain.sum(k)

    def _transition(self, x):
        # Match FiniteQTDA.transition_matrix: electron on the left, hole on the right.
        p = np.zeros_like(self.g.c, dtype=complex)
        p[:, self.sector.virt, self.sector.occ] = x.swapaxes(1, 2)
        return p

    def tda(self, vector):
        if not self.alpha:
            return self.sector.apply(vector)
        x = vector.reshape(self.gaps.shape)
        response = self.domain.sum(self.sector._scalar_local(x))
        k = self._exchange(self._transition(x))
        return (self.gaps*x + response + k[:, self.sector.virt, self.sector.occ].swapaxes(1, 2)).ravel()

    def _mo(self, field):
        g = self.g
        return adj(g.c) @ self.domain.sum(g.grid.project(field)) @ g.c

    def _ao(self, p):
        return self.g.c @ p @ adj(self.g.c)

    def _density(self, dm, weights):
        return self.g.grid.density(dm, weights).reshape(self.g.grid.shape)

    def _basis_force(self, field, dm):
        grid = self.g.grid
        data = grid.blocks.pack(dm, real=True)
        return self.domain.sum(fvl(grid.integrator, np.ascontiguousarray(field), data, packed=True))

    def _two_center(self, dm, edm):
        g = self.g
        tables = (self.radial.ao if self.radial is not None else
                  TwoCenter(load_orbitals(g.orbital_files), list(map(str, g.upf))))
        return two_center_force(tables, g.lattice, g.sites, g.species, g.k, dm, edm)

    def _unpack(self, v):
        re, im = np.split(v, 2)
        return (re+1j*im).reshape(self.gaps_full.shape)

    def _hessian(self, v):
        no = self.g.no
        z = self._unpack(v)
        a = np.zeros_like(self.g.c, dtype=complex)
        a[:, :no, no:] = z
        rho = self._density(self._ao(a), self.sector.sqrtw).real
        h = self.gaps_full*z + 4*self.u*self._mo(self.response(rho))[:, :no, no:]
        if self.alpha:
            k = self._exchange(a)
            h += (k+adj(k))[:, :no, no:]
        return pack(h)

    def _evaluate(self, x):
        g, no = self.g, self.g.no
        p = self._transition(x)
        trans = self._ao(p)
        rx = self._density(trans, self.sector.sqrtw)
        bt = 2*self.sector.potential(rx)
        third = self.third(rx.real) + self.third(rx.imag)
        b = self.u*self._mo(bt)
        if self.alpha:
            b += 2*self._exchange(p)
        transition = b @ adj(p) + adj(b) @ p
        # X carries sqrt(w). T and the metric multiplier already contain the
        # integration weight. Only the ground-state response needs another w.
        t = p @ adj(p) - adj(p) @ p

        def gradient():
            rho = self._density(self._ao(t), self.ones).real
            kh = self.response(rho)
            response = g.weights[:, None, None]*self._mo(kh+third)
            if self.alpha:
                response += .5*self._exchange(t, hermitian=True)
            grad = 2*(g.e[:, :, None]*t + response*g.occupations[:, None, :]) + transition
            return grad, kh, rho

        grad, _, _ = gradient()
        active = self.sector.virt
        if active.stop < g.e.shape[-1]:
            rest = slice(active.stop, None)
            gap = g.e[:, None, rest]-g.e[:, active, None]
            if gap.min() < 1.e-8:
                raise ValueError("The chosen TDA window cuts a degenerate virtual orbital manifold")
            t[:, active, rest] = (grad-adj(grad))[:, active, rest]/(2*gap)
            t[:, rest, active] = adj(t[:, active, rest])
            grad, _, _ = gradient()
        rhs = (grad-adj(grad))[:, :no, no:]/self.u
        v = solve_z(self._hessian, pack(rhs), np.tile(self.gaps_full.ravel(), 2),
                    comm=self.comm, solver=self.z_solver)
        t[:, :no, no:] = self.u*self._unpack(v)/2
        t[:, no:, :no] = adj(t[:, :no, no:])
        grad, kh, rho = gradient()
        dm, edm = self._ao(t), self._ao((grad+adj(grad))/4)
        terms = dict(two_center=root_call(self.comm, lambda: self._two_center(dm, edm)),
                     relaxed=self.ionic.force(rho)+self._basis_force(self.vgs, dm)+self._basis_force(kh, self.gs),
                     third_derivative=self._basis_force(third, self.gs),
                     transition=self._basis_force(bt.real, self.u*(trans+adj(trans))/2)
                     + self._basis_force(bt.imag, self.u*(trans-adj(trans))/(2j)))
        if self.alpha:
            # exchange_force returns a mesh mean. Here T and P already carry weights.
            gs = np.eye(g.e.shape[1])*g.occupations[:, None, :]
            factors = factor_density(p, hermitian=False)
            terms["exchange_transition"] = self.alpha*len(p)*self.domain.sum(exchange_force(self.products, factors))
            mixed = exchange_force(self.products, factor_density(t), factor_density(gs))
            terms["exchange_relaxed"] = .5*self.alpha*len(p)*self.domain.sum(mixed)
        return np.max(abs(grad-adj(grad))), terms
