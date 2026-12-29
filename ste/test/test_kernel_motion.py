"""Compare finite-q kernel derivatives with real displaced H2 supercells."""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np
from pyabacus.ModuleGint import GridIntegrator

from abacus_io import load_orbitals
from ao import TwoCenter
from dft import run_scf
from lr.bse import Excitations, GWScreening
from lr.excitons import ExcitonBasis, ExcitonSector
from lr.finite_q import FiniteQTDA
from lr.kernel_motion import _direct, kernel_basis_response
from lr.kernel_hessian import kernel_basis_hessian
from lr.kernel_rotation import kernel_rotation_response
from lr.periodic_orbitals import PeriodicOrbitals
from periodic.images import image_displacements
from ri.integrals import ri_tables
from ste.test.interband_reference import check_interband


class Supercell:
    """Three cells at Gamma. One 1s AO and one s auxiliary per H."""

    def __init__(self, roots):
        self.basis = basis = ExcitonBasis(roots)
        self.g = g = basis.g
        self.lattice = np.diag([3, 1, 1]) @ g.lattice
        self.sites = np.concatenate([g.sites + i*g.lattice[0] for i in range(3)])
        self.tables = TwoCenter(load_orbitals(g.orbital_files))
        self.phase = np.exp(2j*np.pi*np.outer(np.arange(3), g.k[:, 0]))/np.sqrt(3)
        self.c = np.einsum("rk,kub->rukb", self.phase, g.c).reshape(6, 6)
        self.x = np.zeros((basis.size, 3, 3), complex)
        for sector, sl in zip(basis.roots, basis.slices):
            self.x[sl, np.arange(3), sector.partner] = sector.channels[0][-1][:, :, 0, 0]

    def overlap(self, a, b):
        t = self.tables
        orbital = t.orbitals[0]
        s = np.zeros((6, 6))
        for i, j in np.ndindex(s.shape):
            _, r = image_displacements(self.lattice, b[j]-a[i], 2*t.basis.rcut_max())
            s[i, j] = t.s.calculate_batch(orbital, orbital, r, cal_grad=False)[0].sum()
        return s

    def displaced(self, step):
        sites = self.sites.copy()
        if np.ndim(step):
            sites += step
        else:
            sites[0, 0] += step
        # Polar alignment from cross-geometry overlaps, no AO derivatives.
        s = self.overlap(sites, sites)
        y = self.overlap(sites, self.sites) @ self.c
        a = np.linalg.solve(s, y)
        e, u = np.linalg.eigh(y.conj().T @ a)
        return sites, a @ (u/np.sqrt(e)) @ u.conj().T

    def local(self, sites, c):
        g = self.g
        mesh = (3*g.mesh[0], *g.mesh[1:])
        grid = GridIntegrator(self.lattice, sites, g.species*3, g.basis, mesh)
        psi = grid.sample_bloch(np.zeros((1, 3)), c[None], None)[0]
        rho = np.einsum("nkl,pk,pl->np", self.x, psi[:, ::2].conj(), psi[:, 1::2], optimize=True)
        # Apply the same frozen LR kernels to all displaced densities,
        # resolving their Fourier components along the three cells.
        result = np.zeros((len(rho), len(rho)), complex)
        for root in self.basis.roots:
            phase = np.exp(-2j*np.pi*np.arange(3)*root.q[0])/np.sqrt(3)
            part = np.einsum("r,nrp->np", phase, rho.reshape(len(rho), 3, -1))
            slab = part.reshape(len(rho), *g.mesh)[(slice(None),)+g.domain.real_slice]
            field = [root.tda.potential(d).ravel() for d in slab]
            result += g.dv*slab.reshape(len(rho), -1).conj() @ np.array(field).T
        return g.domain.sum(result)

    def setup_ri(self, test, options, screened=False):
        g = self.g
        self.tables_ri = test.enterContext(ri_tables(self.lattice, g.species*3, g.orbital_files, options))
        if screened:
            self.cross = test.enterContext(ri_tables(self.lattice, g.species*6, g.orbital_files, options))

    def ri(self, sites, c, *, alpha=1., gw=None, factor=0):
        cs, vs, _, _ = self.tables_ri.compute(sites, derivatives=False)
        v = np.zeros((6, 6))
        b = np.zeros((6, 6, 6))
        for (i, j, _), block in vs.items():
            v[i, j] += block.item()
        for (i, j, _), block in cs.items():
            b[i, i, j] += block.item()
            b[i, j, i] += block.item()
        b = c.conj().T @ b @ c
        w = v
        if gw is not None:
            def unfold(a):
                return np.einsum("rk,kij,tk->ritj", self.phase, a, self.phase.conj()).reshape(6, 6)
            v0, w0 = unfold(gw.vq), unfold(gw.wq)
            # Cross metric between all moving and equilibrium auxiliaries,
            # including on-site terms which start at second order.
            _, vs, _, _ = self.cross.compute(np.vstack([sites, self.sites]), derivatives=False)
            cross = np.zeros_like(v)
            for (i, j, _), block in vs.items():
                if i < 6 <= j:
                    cross[i, j-6] += block.item()
            project = cross @ np.linalg.inv(v0)
            w = v + project @ (w0-v0) @ project.conj().T
        direct = np.einsum("pij,pq,qab->iajb", b[:, ::2, ::2].conj(), w, b[:, 1::2, 1::2])
        t = b[:, ::2, 1::2].reshape(6, 9)
        x = self.x.reshape(-1, 9)
        return 2*x.conj() @ (factor*t.conj().T @ v @ t - alpha*direct.reshape(9, 9)) @ x.T

    def check(self, evaluate, screening=None, step=2.e-4):
        ref = (evaluate(*self.displaced(step))-evaluate(*self.displaced(-step)))/(2*step)
        dk = kernel_basis_response(self.basis, screening=screening)
        actual = np.empty_like(ref)
        for iq, q in enumerate(self.basis.q):
            for i, Q in enumerate(self.basis.q):
                d = self.basis.q-Q-q
                j = np.argmin(np.linalg.norm(d-np.rint(d), axis=1))
                actual[self.basis.slices[j], self.basis.slices[i]] = dk[iq, 0, i]/3
        np.testing.assert_allclose(actual, ref, atol=3.e-7, rtol=0.)
        return dk

    def check_hessian(self, evaluate, first_order, screening=None, *, step=.002, atol=5.e-6):
        # A mixed derivative containing both coincident and distinct
        # coordinates, different cells and longitudinal/transverse motion.
        u, v = np.zeros((2, 6, 3))
        u[0, 0], u[3, 0], u[4, 1] = .6, .2, .4
        v[0, 0], v[2, 0], v[5, 1] = .55, -.8, -.43
        ref = sum(a*b*evaluate(*self.displaced(step*(a*u+b*v)))
                  for a, b in ((1, 1), (-1, -1), (1, -1), (-1, 1)))/(4*step**2)
        linear, dk = kernel_basis_hessian(self.basis, screening=screening, return_first=True)
        np.testing.assert_allclose(linear, first_order, atol=1.e-11, rtol=0.)
        np.testing.assert_allclose(dk, dk.transpose(1, 0, 3, 2, 4, 5, 6), atol=2.e-12)
        phase = np.exp(-2j*np.pi*np.outer(self.basis.q[:, 0], np.arange(3)))/3
        first, second = phase @ u.reshape(3, 6), phase @ v.reshape(3, 6)
        blocks = np.einsum("qi,pj,qpijkmn->qpkmn", first, second, dk)
        actual = np.zeros_like(ref)
        for q, p, i in np.ndindex(3, 3, 3):
            points = self.basis.q
            diff = points-points[i]-points[q]-points[p]
            j = np.argmin(np.linalg.norm(diff-np.rint(diff), axis=1))
            actual[self.basis.slices[j], self.basis.slices[i]] += blocks[q, p, i]
        np.testing.assert_allclose(actual, actual.conj().T, atol=2.e-12)
        np.testing.assert_allclose(actual, ref, atol=atol, rtol=0.)
        return dk


class KernelTest(unittest.TestCase):
    @staticmethod
    def compare_rotations(roots, doubled, *, screening=None, spinor=False):
        """A spin-independent rotation gives the same scalar response."""
        rng = np.random.default_rng(362)
        a = rng.normal(size=(len(roots), 6, 3))
        t = a[..., None, None]*np.array([[0., 1.], [-1., 0.]])
        # Match generators at opposite transfers by reverse adjunction.
        if len(t) == 3:
            t[2] = -t[1][:, roots[2].partner].swapaxes(-2, -1)
        partner = np.kron(t, np.eye(2)) if spinor else np.stack([t, t], axis=2)
        one, two = screening or (None, None)
        linear, hessian = kernel_rotation_response(roots, screening=one, rotations=t)
        other, curvature = kernel_rotation_response(doubled, screening=two, rotations=partner)
        for i in range(len(t)):
            np.testing.assert_allclose(linear(i, t[i, 0]), other(i, partner[i, 0]), atol=2e-12, rtol=0.)
        np.testing.assert_allclose(curvature, hessian, atol=2e-12, rtol=0.)

    def test_direct_projection(self):
        rng = np.random.default_rng(901)

        def random(*shape):
            return rng.normal(size=shape) + 1j*rng.normal(size=shape)

        h, dh = random(7, 3, 3), random(2, 7, 3, 3)
        e, de = random(7, 5, 5), random(2, 7, 5, 5)
        y, x = random(4, 3, 5), random(6, 3, 5)
        ref = np.einsum("mia,pij,dpab,njb->dmn", y.conj(), h.conj(), de, x)
        ref += np.einsum("mia,dpij,pab,njb->dmn", y.conj(), dh.conj(), e, x)
        np.testing.assert_allclose(_direct(h, dh, e, de, y, x), ref, atol=1.e-11, rtol=1.e-12)

    def test_lda(self):
        state = run_scf(Path(__file__).resolve().parents[2]/"lr-mbpt/examples/bse_h2")
        g = PeriodicOrbitals.from_scf(state)
        sc = Supercell([FiniteQTDA(g, q).solve(3) for q in g.k[::-1]])
        dk = sc.check(sc.local)
        sc.check_hessian(sc.local, dk, step=.0004, atol=1.e-7)
        check_interband(sc, sc.local)

    def test_collinear_singlet(self):
        state = run_scf(Path(__file__).resolve().parents[2]/"lr-mbpt/examples/bse_h2")
        g = PeriodicOrbitals.from_scf(state)
        scalar = FiniteQTDA(g, np.zeros(3), kernel="rpa").solve(2)

        def double(a):
            return np.stack([a, a])

        split = dict(state, nspin=2, coefficients=double(g.c), eigenvalues_Ry=double(g.e),
                     occupations=double(g.occupations)/2, spin_density=double(state["density"])/2)
        sector = FiniteQTDA.from_scf(split, np.zeros(3), kernel="rpa")
        collinear = replace(scalar, sector=sector, x=np.vstack([scalar.x, scalar.x])/np.sqrt(2))
        for response in (kernel_basis_response, kernel_basis_hessian):
            np.testing.assert_allclose(response([scalar]), response([collinear]), atol=1e-12)
        self.compare_rotations([scalar], [collinear])

    @unittest.skipUnless(find_spec("pylri") and find_spec("pyabacus.ModuleRI"), "needs RI exchange")
    def test_ddh(self):
        state = run_scf(Path(__file__).resolve().parents[2]/"dfpt/examples/h2-ddh")
        g = PeriodicOrbitals.from_scf(state)
        roots = [FiniteQTDA(g, q).solve(3) for q in g.k]
        sc = Supercell(roots)
        alpha = roots[0].sector.alpha
        sc.setup_ri(self, g.exchange.options)

        def evaluate(sites, c):
            return sc.local(sites, c) + sc.ri(sites, c, alpha=alpha)

        dk = sc.check(evaluate)
        dd = sc.check_hessian(evaluate, dk)
        check_interband(sc, evaluate)
        if find_spec("stateid") and find_spec("spglib"):
            reduced = kernel_basis_response(roots, symmetry=True)
            np.testing.assert_allclose(reduced, dk, atol=2.e-10, rtol=0)
            reduced2 = kernel_basis_hessian(roots, symmetry=True)
            np.testing.assert_allclose(reduced2, dd, atol=1.e-8, rtol=0.)
            # Deliberately retain different states at symmetry-related Q.
            broken = [replace(r, energies_ry=r.energies_ry[:1], x=r.x[:, :1]) for r in roots]
            broken[2] = replace(broken[2], energies_ry=roots[2].energies_ry[1:2], x=roots[2].x[:, 1:2])
            with self.assertRaisesRegex(ValueError, "not closed"):
                kernel_basis_response(broken, symmetry=True)

    @unittest.skipUnless(find_spec("pyabacus.ModuleRI"), "needs RI fitting")
    def test_bse(self):
        state = run_scf(Path(__file__).resolve().parents[2]/"lr-mbpt/examples/bse_h2")
        gw = GWScreening(state)
        gw.wq = gw.dense_wq
        g = gw.g
        c = np.einsum("kub,st->ksubt", g.c, np.eye(2)).reshape(3, 2, 2, 4)
        doubled = GWScreening(dict(state, nspin=4, coefficients=c, eigenvalues_Ry=g.e.repeat(2, axis=1),
                                    occupations=g.occ.repeat(2, axis=1)/2))
        doubled.wq = gw.wq
        # General complex columns also test off-diagonal matrix elements.
        rng = np.random.default_rng(147)
        for spin, factor in (("singlet", 2), ("triplet", 0)):
            states, spinors = [], []
            for q in g.k:
                x = np.linalg.qr(rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))[0]
                s = Excitations(q, "dense RI", np.ones(3), x, x*0, np.zeros(3), spin=spin)
                states.append(s)
                channel = np.diag([1., 1. if factor else -1.])/np.sqrt(2)
                z = np.einsum("kn,st->kstn", x, channel).reshape(12, 3)
                spinors.append(ExcitonSector.from_bse(doubled.g, replace(s, x=z, y=z*0, spin="spinor"), 3))
            sc = Supercell([ExcitonSector.from_bse(gw.g, s, 3) for s in states])
            sc.setup_ri(self, gw.ri_options, screened=True)

            def evaluate(sites, c):
                return sc.ri(sites, c, gw=gw, factor=factor)

            dk = sc.check(evaluate, gw)
            # At much smaller steps radial interpolation noise in the
            # cross metric is amplified by the second difference.
            dd = sc.check_hessian(evaluate, dk, gw, step=.005)
            check_interband(sc, evaluate, gw)
            self.compare_rotations(sc.basis.roots, spinors, screening=(gw, doubled), spinor=True)
            np.testing.assert_allclose(kernel_basis_hessian(spinors, screening=doubled), dd, atol=2e-12)
            np.testing.assert_allclose(kernel_basis_response(spinors, screening=doubled), dk, atol=2e-12)
