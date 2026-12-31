"""Real Gamma TDA and static orbital response for restricted and unrestricted references."""
from types import SimpleNamespace

import numpy as np
from pyabacus.ModuleGint import LocalIonicPotential

from abacus_io import read_upf_header
from ao import density as ao_density
from ao.domain import grid_derivatives
from linalg.parallel import map_tasks
from periodic.ewald import ion_force
from xc import derivatives_lda, gga_potential, gga_response, gga_third_response
from xc.hybrids import HYBRIDS
from xc.libxc import scalar_gga
from xc.spin_response import SpinKernel, flux

from .force_symmetry import GammaDerivatives
from .gamma_exchange import transition_field
from .gamma_force import GammaForce
from .hybrid_tda import GammaGrid
from .solvers import SOLVERS, solve_z
from .transitions import TransitionSpace


class LocalResponse:
    """Hartree and local XC potentials in Ry. Use separate GS and LR curvatures."""

    def __init__(self, grid, rho, libxc):
        self.grid = grid
        self.kind = grid.kernel
        self.spin = len(rho) == 2
        self.coulomb, grid.ig = grid.domain.gamma_kernels(
            grid.lattice, float(grid.input["ecutrho"]), gradient=self.kind not in ("lda", "hf"))
        self.potential = np.broadcast_to(self.hartree(rho), rho.shape).copy()
        if self.kind == "hf":
            return
        if not self.spin and self.kind == "lda":
            v, self.f, self.k = derivatives_lda(rho[0], libxc)
            self.potential[0] += 2*v
            return
        self.grad = None if self.kind == "lda" else np.array([self.gradient(r) for r in rho])
        if self.spin:
            self._spin_kernel(rho, libxc)
        else:
            self._scalar_kernel(rho[0], libxc)

    def _scalar_kernel(self, r, libxc):
        self.grad = self.grad[0]
        sigma = np.einsum("...i,...i->...", self.grad, self.grad)
        args = r, sigma, self.grid.model, libxc
        raw, _ = scalar_gga(*args, ground=True)
        self.potential[0] += 2*gga_potential(r, self.grad, sigma, raw[:2], self.grid.divergence)
        response, self.jac = scalar_gga(*args, order=3)
        self.f, self.k = response[1:5], response[5:]
        if self.grid.domain.sum(int(not all(np.isfinite(a).all() for a in response))):
            raise FloatingPointError("Nonfinite GGA response derivatives")
        finite = np.logical_and.reduce([np.isfinite(v) for v in raw[1:]])
        if self.grid.out is not None:
            # Match the native real-Gamma whole-grid fallback for external files.
            finite = not self.grid.domain.sum(int(not finite.all()))
        else:
            finite &= sigma > 1.e-20
        self.gs = tuple(np.where(finite, a, b) for a, b in zip(raw[1:], self.f))

    def _spin_kernel(self, rho, libxc):
        args = rho, self.grad, self.grid.model, libxc
        self.f = SpinKernel.build(*args, third=True)
        self.gs = SpinKernel.build(*args, ground=True)
        self.potential += 2*self.gs.vrho
        if self.grad is None:
            return
        for v, field in zip(self.potential, flux(self.gs.vs, self.grad)):
            v -= 2*self.grid.divergence(field)
        self.gs.stabilize(self.f)

    def gradient(self, density):
        return self.grid.gradient(self.grid.domain.rfftn(density))

    def hartree(self, rho):
        domain = self.grid.domain
        return domain.irfftn(self.coulomb*domain.rfftn(rho.sum(axis=0)))

    def apply(self, rho, *, ground=False):
        h = self.hartree(rho)[None]
        if self.kind == "hf":
            return np.broadcast_to(h, rho.shape)
        if self.spin:
            return h + (self.gs if ground else self.f).apply(rho, self.gradient, self.grid.divergence)
        if self.kind == "lda":
            return h + 2*self.f*rho
        return h + 2*gga_response(rho[0], self.gradient(rho[0]), self.grad,
                                  self.gs if ground else self.f, self.grid.divergence)[None]

    def third(self, rho):
        if self.kind == "hf":
            return np.zeros_like(rho)
        if self.spin:
            return self.f.third(rho, self.gradient, self.grid.divergence)
        if self.kind == "lda":
            return 2*self.k*rho**2
        return 2*gga_third_response(rho[0], self.gradient(rho[0]), self.grad, self.f, self.k,
                                    self.jac, self.grid.divergence)[None]


def _window_response(space, energies, t, grad):
    """Eliminate rotations across occupied and virtual window edges before solving for Z."""
    for b in space.blocks:
        s = b.spin
        for left, right in ((slice(0, b.occ.start), b.occ), (b.virt, slice(b.virt.stop, space.nbands))):
            if left.start == left.stop or right.start == right.stop:
                continue
            delta = energies[s, None, right] - energies[s, left, None]
            if delta.min() < 1.e-8:
                raise ValueError("TDA window cuts a degenerate orbital manifold")
            t[s, left, right] = (grad[s]-grad[s].T)[left, right]/(2*delta)
            t[s, right, left] = t[s, left, right].T


def _insert(space, x):
    """Scatter a packed TDA vector or full orbital rotation into directed MO matrices."""
    p = np.zeros((len(space.counts), space.nbands, space.nbands))
    for b in space.blocks:
        p[b.spin, b.occ, b.virt] = b.view(x.ravel())[0]
    return p


def _extract(space, p):
    return np.concatenate([p[b.spin, b.occ, b.virt].ravel() for b in space.blocks])


def adj(a):
    return a.swapaxes(-1, -2)


class GammaResponse(GammaGrid):
    """Fixed geometry. All MO matrices have a leading channel axis, including singlets."""

    def __init__(self, g, *, nocc=None, nvirt=None, unrestricted=None, libxc=None, z_solver="iterative",
                 check_two_center=False, symmetry_derivatives=False, symmetry=False, **options):
        super().__init__(g, **options)
        self.g, self.z_solver = g, z_solver
        if self.kernel not in ("lda", "pbe", *HYBRIDS):
            raise ValueError(f"Unsupported Gamma force functional {self.kernel}")
        if int(self.input.get("nbspline", -1)) > 0:
            raise ValueError("Gamma forces require exact structure factors")
        if any(read_upf_header(path).get("pseudo_type") != "NC" for path in g.upf):
            raise ValueError("Gamma forces require norm-conserving pseudopotentials")
        if unrestricted is None:
            unrestricted = str(self.input.get("lr_unrestricted", "0")).lower() in ("1", "true", "t", ".true.")
        c, e, occ = g.c, g.e, g.occ
        if c.ndim == 2:
            ns = 2 if unrestricted else 1
            c, e = np.broadcast_to(c, (ns, *c.shape)), np.broadcast_to(e, (ns, *e.shape))
            occ = np.broadcast_to(occ/ns, e.shape)
        self.d = 2 if len(c) == 1 else 1
        self.c, self.e, self.occ = c, e, occ
        counts = np.count_nonzero(occ > .5, axis=1)
        nb = self.grid.nao
        if c.shape[1:] != (nb, nb) or not np.allclose(occ, self.d*(np.arange(nb) < counts[:, None]), atol=1e-8, rtol=0.):
            raise ValueError("Z response requires all KS orbitals and integer occupations")
        self.full = TransitionSpace.build(counts, nb, 1)
        self.space = TransitionSpace.build(counts, nb, 1, self.input.get("nocc") if nocc is None else nocc,
                                           self.input.get("nvirt") if nvirt is None else nvirt)
        self.gaps = self.space.gaps(e, [0])
        if not self.space.unrestricted:
            self.gaps = self.gaps[0]
        self.zgaps = self.full.gaps(e, [0]).ravel()
        self.cr, self.cc = map(np.stack, zip(*(self.domain.ao_axes(self.grid, a) for a in c)))
        s, self.ds, dt, dvnl, offsets = grid_derivatives(self.comm, self.distributed, self.grid, self.basis,
                                                         g.upf, g.lattice, g.sites, g.species, radial=self.radial)
        for overlap in self.domain.sum(adj(self.cr) @ s @ self.cc):
            np.testing.assert_allclose(overlap, np.eye(nb), atol=2e-7, rtol=0.)
        if symmetry:
            self.metric = self.domain.full_density(self.grid, s)
        if check_two_center:
            from lr.test.water_reference import check_ao_derivatives
            check_ao_derivatives(g.out, c.shape[1:], dt, dvnl, self.grid, self.distributed)
        self.dcore = dt+dvnl
        self.ionic = LocalIonicPotential(g.lattice, g.sites, g.species, g.mesh, g.upf, float(g.fields["ecutrho"]),
                                         pseudo_rcut=float(g.fields["pseudo_rcut"]), fft=self.domain)
        self.dm0 = (self.cr*occ[:, None]) @ adj(self.cc)
        rho = self.density(self.dm0, symmetric=True)
        for r, f in zip(rho, occ):
            if f.sum():
                r *= f.sum()/(self.grid.grid_weight*self.domain.sum(r.sum()))
        self.local = LocalResponse(self, rho, libxc)
        self.vgs = self.local.potential + self.ionic.field
        geometry = g.lattice, g.sites, g.species, g.orbital_files
        self.derivatives = [GammaDerivatives(self.domain, self.grid, offsets, dm,
                            geometry=geometry if symmetry_derivatives else None) for dm in self.dm0]
        self.exx = self.exchange("memory", derivatives=True,
                                 symmetry_derivatives=any(len(d.operations) > 1 for d in self.derivatives))
        self.hessian = self.static_action
        if z_solver == "direct":
            def column(i):
                unit = np.zeros(self.full.size)
                unit[i] = 1.
                return self.static_action(unit)

            cols = ([column(i) for i in range(self.full.size)] if self.distributed else
                    map_tasks(self.comm, self.full.size, column))
            self.hessian = np.column_stack(cols)

    def density(self, dm, symmetric=False):
        return np.stack([ao_density(self.grid, p, symmetric=symmetric) for p in dm])

    def ao(self, matrices):
        return self.cr @ matrices @ adj(self.cc)

    def mo(self, fields):
        return np.stack([self.domain.project(self.grid, f, c, c) for f, c in zip(fields, self.c)])

    def fock(self, dm, directed=None):
        if self.exx is None:
            return 0.
        def apply(s, p):
            if directed is None:
                return self.exx.apply_exchange(p)
            n = self.full.counts[s]
            return transition_field(self.exx, p, self.c[s, :, :n], directed[s, :n, n:], self.c[s, :, n:])
        k = np.stack([apply(s, p) for s, p in enumerate(dm)])
        return self.alpha*self.domain.sum(adj(self.cr) @ k @ self.cc)

    def tda(self, x):
        p = _insert(self.space, x)
        dm = self.ao(p)
        h = self.d*self.mo(self.local.apply(self.density(dm))) + self.fock(dm, p)
        return self.gaps.ravel()*x.ravel() + _extract(self.space, h)

    def static_action(self, x):
        """Apply the coupled orbital Hessian (A+B) on both full occupied-virtual spaces."""
        p = _insert(self.full, x)
        dm = self.ao(p)
        h = 2*self.d*self.mo(self.local.apply(self.density(dm), ground=True))
        if self.exx is not None:
            k = self.fock(dm, p)
            h += k+adj(k)
        return self.zgaps*x + _extract(self.full, h)

    def evaluate(self, x):
        p = _insert(self.space, x)
        dm_x = self.ao(p)
        rx = self.density(dm_x)
        field = self.d*self.local.apply(rx)
        third = self.d*self.local.third(rx)
        b = self.mo(field) + self.fock(dm_x, p)
        trans = b @ adj(p) + adj(b) @ p
        t = adj(p) @ p - p @ adj(p)

        def gradient():
            dm = self.ao(t)
            vh = self.local.apply(self.density(dm, symmetric=True), ground=True)
            dh = self.mo(vh+third) + self.fock(dm)/self.d
            return 2*(self.e[:, :, None]*t + dh*self.occ[:, None] + trans), vh

        grad, _ = gradient()
        if self.space != self.full:
            _window_response(self.space, self.e, t, grad)
            grad, _ = gradient()
        rhs = _extract(self.full, grad-adj(grad))
        z = solve_z(self.hessian, rhs, self.zgaps, comm=self.domain.comm, solver=self.z_solver)
        if not np.isfinite(z).all():
            raise FloatingPointError("Nonfinite Z vector")
        rotation = _insert(self.full, z)
        t += .5*(rotation+adj(rotation))
        grad, vh = gradient()
        dm, edm = self.ao(t), self.ao(.25*(grad+adj(grad)))
        terms = self.explicit(dm, edm, vh, third, dm_x, self.ao(.5*(p+adj(p))), 2*field)
        return np.max(abs(grad-adj(grad))), terms

    def exchange_force(self, left, right, ops):
        kw = dict(operations=ops) if ops else {}
        return self.alpha*self.exx.exchange_force(left, right, **kw)

    def core_force(self, dm):
        charge = self.density(dm, symmetric=True).sum(axis=0)
        return self.ionic.force(charge) - self.domain.sum(np.einsum("axij,sij->ax", self.dcore, dm))

    def overlap_force(self, edm):
        return self.domain.sum(np.einsum("axij,sij->ax", self.ds, edm))

    def explicit(self, dm, edm, vh, third, directed, sym_x, field):
        terms = dict(transition=0., third_derivative=0., relaxed=self.core_force(dm), overlap=self.overlap_force(edm))
        if self.exx is not None:
            terms.update(exchange_transition=0., exchange_relaxed=0.)
        for s, deriv in enumerate(self.derivatives):
            gs = deriv.ground
            groups, (transition, kxc, moving, response) = deriv.forces(
                [(third[s], gs), (self.vgs[s], dm[s]), (vh[s], gs)],
                transition=(field[s], sym_x[s], directed[s]))
            terms["transition"] += transition
            terms["third_derivative"] += kxc
            terms["relaxed"] += moving + response
            if self.exx is not None:
                terms["exchange_transition"] += self.exchange_force(directed[s], directed[s], groups[0])
                terms["exchange_relaxed"] += self.exchange_force(dm[s], gs, groups[2])/self.d
        return terms

    def ground_force(self):
        edm = (self.cr*(self.e*self.occ)[:, None]) @ adj(self.cc)
        force = self.core_force(self.dm0) + self.overlap_force(edm)
        force += ion_force(self.lattice, self.positions, self.g.charges)
        for v, deriv in zip(self.vgs, self.derivatives):
            gs = deriv.ground
            (ops,), (moving,) = deriv.forces([(v, gs)])
            force += moving
            if self.exx is not None:
                force += self.exchange_force(gs, gs, ops)/(2*self.d)
        return force


def prepare(g, *, casida_solver="iterative", z_solver="iterative", symmetry=False, **kwargs):
    if casida_solver not in SOLVERS or z_solver not in SOLVERS:
        raise ValueError(f"Choose Casida and Z-vector solvers from {SOLVERS}")
    r = GammaResponse(g, z_solver=z_solver, symmetry=symmetry, **kwargs)
    op = GammaForce(r.gaps, r.tda, r.evaluate, r.ground_force, r.comm, r.distributed, casida_solver)
    op.space = r.space
    if symmetry:
        from lr.magnetic import MagneticSymmetry
        op.g = SimpleNamespace(lattice=g.lattice, sites=g.sites, species=g.species, mesh=g.mesh,
                               basis=r.basis, comm=r.comm, k=np.zeros((1, 3)), weights=np.ones(1),
                               s=r.metric[None], c=r.c[:, None], e=r.e[:, None],
                               initial_moments=g.initial_moments, symmetry_tol=g.symmetry_tol)
        op.symmetry = MagneticSymmetry(op.g, r.space, np.zeros(3), np.array([0]))
    return op
