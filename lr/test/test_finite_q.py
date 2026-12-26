"""Independent phase, Coulomb and in-memory exciton symmetry checks."""
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ao.test.sampled import SampledGrid, sample_psi
from lr.domain import GridDomain, collective_roots
from lr.finite_q import FiniteQTDA, TDARoots
from lr.parallel import get_comm
from lr.periodic_exchange import PeriodicExchange, bvk_mesh
from lr.solvers import casida_roots


class MomentumTDA(unittest.TestCase):
    def test_partial_rows_across_cell_boundary(self):
        from ao.ri import split_blocks
        from bloch import k_partners

        rng = np.random.default_rng(273)
        ex = PeriodicExchange.__new__(PeriodicExchange)
        ex.mesh, ex.period = np.array([3, 2, 1]), np.array([1, 2, 1])
        ex.indices = rng.permutation(np.indices(ex.mesh).reshape(3, -1).T)
        ex.k = ex.indices/ex.mesh
        cells = np.indices(ex.mesh//ex.period).reshape(3, -1).T
        ex.counts = [2, 1, 3]
        ex.offsets = np.cumsum([0, *(ex.counts*len(cells))])
        def random(shape):
            return rng.normal(size=shape)+1j*rng.normal(size=shape)

        ex.c = random((6, 6, 5))
        x = random((6, 2, 3))
        partner = k_partners(ex.k, np.ones(6)/6, [1/3, 0., 0.])
        phase = np.exp(2j*np.pi*(ex.k @ cells.T))/np.sqrt(len(cells))
        c = (phase[:, :, None, None]*ex.c[:, None]).reshape(6, -1, 5)
        occ, virt = slice(0, 2), slice(2, 5)
        for ex.rows in (range(2, 4), range(1, 8), range(9, 9)):
            ex._primitive_layout(cells)
            u = slice(ex.offsets[ex.rows.start], ex.offsets[ex.rows.stop])
            ref = np.zeros((*ex.period, u.stop-u.start, ex.offsets[-1]), complex)
            for k, K in enumerate(partner):
                ref[tuple(ex.indices[k] % ex.period)] += c[k, u, occ].conj() @ x[k] @ c[K, :, virt].T
            expected = dict(split_blocks(np.fft.ifftn(ref, axes=(0, 1, 2)), ex.offsets, ex.rows))
            actual = ex._density(x, partner, occ, virt)
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                np.testing.assert_allclose(actual[key], expected[key], atol=2.e-14, rtol=0.)
            # The return transform is the adjoint up to the remaining k weight.
            blocks = {key: random((2, *v.shape)) for key, v in actual.items()}
            y = ex._project(blocks.items(), partner, occ, virt, 2)
            for a in range(2):
                target = sum(np.vdot(expected[key], block[a]) for key, block in blocks.items())
                np.testing.assert_allclose(np.vdot(x, y[a]), np.prod(ex.period)*target, atol=2.e-12)

    def test_primitive_grid_against_sampled_orbitals(self):
        from dft import run_scf
        from lr.periodic_orbitals import PeriodicOrbitals

        state = run_scf(Path(__file__).resolve().parents[2]/"dft/examples/si")
        g = PeriodicOrbitals.from_scf(state)
        rng = np.random.default_rng(191)
        sector = FiniteQTDA(g, [.5, 0., 0.], nocc=2, nvirt=3)
        x = rng.normal(size=sector.gaps.size)+1j*rng.normal(size=sector.gaps.size)
        y = sector.apply(x)
        self.assertFalse(hasattr(g, "psi"))
        # Build the same local action directly from band orbitals. The two
        # windows have unequal sizes so a transposed transition fails here.
        psi, occ, virt = sample_psi(g), sector.occ, sector.virt
        pair = x.reshape(sector.gaps.shape)
        rho = sum(sector.sqrtw[k]*np.einsum("pi,ia,pa->p", psi[k, :, occ].conj(), pair[k],
                                            psi[K, :, virt]) for k, K in enumerate(sector.partner))
        field = sector.potential(rho.reshape(sector.fft.phase.shape)).ravel()
        local = np.array([sector.sqrtw[k]*g.dv*(psi[k, :, occ].T @
                          (field[:, None]*psi[K, :, virt].conj())) for k, K in enumerate(sector.partner)])
        np.testing.assert_allclose(y, sector.gaps.ravel()*x+g.domain.sum(local).ravel(), atol=2e-11, rtol=0)

    def test_small_local_solve_without_sampled_orbitals(self):
        from dft import run_scf

        state = run_scf(Path(__file__).resolve().parents[1]/"examples/bse_h2")
        sector = FiniteQTDA.from_scf(state, [1/3, 0., 0.])
        with patch("lr.finite_q.casida_roots", wraps=casida_roots) as solve:
            iterative = sector.solve(1)
        self.assertEqual(solve.call_args.args[0], sector.apply)
        direct = sector.solve(2, solver="direct")
        np.testing.assert_allclose(iterative.energies_ry, direct.energies_ry[:1], atol=1e-10, rtol=0.)
        np.testing.assert_allclose(sector.apply(direct.x[:, 1]), direct.energies_ry[1]*direct.x[:, 1],
                                   atol=1e-10, rtol=0.)
        self.assertFalse(hasattr(sector.g, "psi"))

    @unittest.skipUnless(find_spec("pylri") and find_spec("pyabacus.ModuleRI"), "needs RI exchange")
    def test_partial_period_against_full_bvk(self):
        from pyabacus.ModuleRI import generate_ri_integrals
        from pylri import RIExchange
        from ao.ri import ri_options
        from bloch import k_partners
        from dft import run_scf
        from lr.periodic_orbitals import PeriodicOrbitals

        state = run_scf(Path(__file__).resolve().parents[2]/"dfpt/examples/h2-ddh")
        g = PeriodicOrbitals.from_scf(state)
        mesh = np.array([3, 2, 1])
        cells = np.indices(mesh).reshape(3, -1).T
        nk = len(cells)
        g.k = cells[[3, 2, 5, 0, 4, 1]]/mesh
        g.k -= np.rint(g.k)
        g.weights = np.full(nk, 1/nk)
        rng = np.random.default_rng(437)
        g.c = rng.normal(size=(nk, 2, 2)) + 1j*rng.normal(size=(nk, 2, 2))
        x = rng.normal(size=(nk, 1, 1)) + 1j*rng.normal(size=(nk, 1, 1))
        # Reference uses the original dense, real-Gamma algorithm on COMM_SELF.
        # The production route partitions AO rows across all participating ranks.
        lattice = mesh[:, None]*g.lattice
        sites = (g.sites + (cells @ g.lattice)[:, None]).reshape(-1, 3)
        phase = np.exp(2j*np.pi*(g.k @ cells.T))/np.sqrt(nk)
        c = (phase[:, :, None, None]*g.c[:, None]).reshape(nk, -1, 2)
        for kernel in ("pbe0", "hse"):
            if kernel == "hse":
                g.input.update(exx_erfc_omega=.11, exx_singularity_correction="limits")
            cs, vs, _, _ = generate_ri_integrals(lattice, sites, list(g.species)*nk, g.orbital_files,
                                                derivatives=False, **ri_options(g.input, kernel, g.auxiliary))
            full = RIExchange(lattice, sites, [1]*len(sites), cs, vs)
            ex = PeriodicExchange(g, kernel)
            for shift in ([0, 0, 0], [0, 1, 0], [1, 0, 0], [-1, 0, 0], [1, 1, 0], [0, 0, 0]):
                partner = k_partners(g.k, g.weights, shift/mesh)
                p = sum(c[k, :, :1].conj() @ x[k] @ c[K, :, 1:].T for k, K in enumerate(partner))
                h = full.apply_exchange(p.real) + 1j*full.apply_exchange(p.imag)
                ref = [c[k, :, :1].T @ h @ c[K, :, 1:].conj() for k, K in enumerate(partner)]
                local = ex.apply(x, partner, slice(0, 1), slice(1, 2))
                np.testing.assert_allclose(g.domain.sum(local), ref, atol=1e-11, rtol=1e-12)
                low = ex.low_rank(x, partner, slice(0, 1), slice(1, 2), 1 << 20)
                np.testing.assert_allclose(g.domain.sum(low), ref, atol=1e-11, rtol=1e-12)
                np.testing.assert_array_equal(ex.repeat, np.where(shift, mesh, 1))
                if shift == [1, 0, 0]:
                    positive = ex.exchange
                elif shift == [-1, 0, 0]:
                    self.assertIs(ex.exchange, positive)

    @unittest.skipUnless(find_spec("pylri") and find_spec("pyabacus.ModuleRI"), "needs RI exchange")
    def test_dielectric_hybrid(self):
        from dft import run_scf
        from lr.periodic_orbitals import PeriodicOrbitals

        state = run_scf(Path(__file__).resolve().parents[2]/"dfpt/examples/h2-ddh")
        g = PeriodicOrbitals.from_scf(state)
        q = np.array([1/3, 0., 0.])
        sector = FiniteQTDA(g, q)
        self.assertEqual(sector.alpha, .32)
        # The three eigenvalues of the +q sector of the native three-cell
        # singlet Hamiltonian from verify_finite_q --kernels pbe0.
        reference = [1.50995162, 1.54915131, 1.65940598]
        for direction in (q, -q):
            block = FiniteQTDA(g, direction)
            self.assertIs(block.exchange, sector.exchange)
            np.testing.assert_allclose(block.solve(3).energies_ry, reference, rtol=0, atol=2e-7)
        for invalid in (dict(exx_erfc_alpha=.2), dict(exx_fock_alpha=1.1)):
            with self.assertRaisesRegex(ValueError, "full-range"):
                FiniteQTDA.from_scf({**state, **invalid}, q)
        with self.assertRaisesRegex(ValueError, "matched hybrid"):
            FiniteQTDA(g, q, kernel="hf")

    def test_shifted_coulomb_and_orbital_gauge(self):
        # Analytic plane waves. Folding the electron back into the BZ gives
        # a different reciprocal harmonic for one of the three transitions.
        k = np.zeros((3, 3))
        k[:, 0] = [0, 1/3, -1/3]
        length = 4.
        mesh = (10, 8, 8)
        comm = get_comm()
        domain = GridDomain(mesh, comm if comm.size > 1 else None)
        x = np.arange(mesh[0])[domain.real_slice[0]]/mesh[0]
        x = np.broadcast_to(x[:, None, None], (len(x), *mesh[1:])).ravel()
        wave = k[:, 0, None] + [0., 1.]
        phases = np.exp(1j*np.array([[.24, -.7], [1.34, -.4], [.83, .18]]))
        chi = np.exp(2j*np.pi*x[None, :, None]*wave[:, None, :])/length**1.5
        g = SimpleNamespace(k=k, weights=np.full(3, 1/3), lattice=np.eye(3)*length, mesh=mesh,
                            domain=domain, comm=comm, dv=length**3/np.prod(mesh), cutoff=12., no=1,
                            input={"esolver_type": "ksdft"}, functional="lda", c=phases[:, None, :]*np.eye(2),
                            grid=SampledGrid(k, chi, length**3/np.prod(mesh)),
                            e=np.array([[-1., 1.5], [-.7, 1.2], [-.4, .8]]))
        for q, partner in ((1/3, [1, 2, 0]), (-1/3, [2, 0, 1]), (4/3, [1, 2, 0])):
            sector = FiniteQTDA(g, [q, 0, 0], kernel="rpa")
            np.testing.assert_array_equal(sector.partner, partner)
            harmonic = 1+k[partner, 0]-k[:, 0]
            phase = phases[:, 0].conj()*phases[partner, 1]
            g2 = (2*np.pi*harmonic/length)**2
            expected = (phase.conj()[:, None]*phase * np.isclose(harmonic[:, None], harmonic)
                        * 16*np.pi/(3*length**3*g2))
            expected += np.diag(g.e[partner, 1]-g.e[:, 0])
            matrix = np.column_stack([sector.apply(v) for v in np.eye(3)])
            np.testing.assert_allclose(matrix, expected, atol=1e-13)
            roots = sector.solve(3)
            np.testing.assert_allclose(roots.energies_ry, np.linalg.eigvalsh(expected), atol=1e-13)
        with self.assertRaisesRegex(ValueError, "partner"):
            FiniteQTDA(g, [.25, 0, 0], kernel="rpa")

    def test_exchange_requires_full_bvk_mesh(self):
        points = np.array([[.5, 0, .5], [0, 0, .5], [.5, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(bvk_mesh(points, np.full(4, .25)), [2, 1, 2])
        with self.assertRaisesRegex(ValueError, "Gamma-centered"):
            bvk_mesh(points+.25, np.full(4, .25))

    def test_iterative_complex_multiplets(self):
        rng = np.random.default_rng(11)
        n = 72
        u, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))
        values = np.r_[.25, .25, .4, .4, np.linspace(1., 3., n-4)]
        a = (u*values) @ u.conj().T
        energies, x, residual = collective_roots(get_comm(), lambda v: a @ v, n, 4, 1e-12, dtype=complex)
        np.testing.assert_allclose(energies, values[:4], atol=1e-12, rtol=0)
        np.testing.assert_allclose(x.conj().T @ x, np.eye(4), atol=1e-12)
        np.testing.assert_array_less(residual, 1e-10)

    @unittest.skipUnless(find_spec("stateid") and find_spec("spgrep"), "needs stateid[symmetry]")
    def test_stateid_doublet_with_complex_gauges(self):
        # A cubic s -> (p_x,p_y) doublet at q along z. Give every (band,k)
        # an unrelated phase and mix both roots by a complex unitary matrix.
        k = np.zeros((4, 3))
        k[:, 2] = [0., .25, .5, -.25]
        p = np.array([1, 2, 3, 0])
        phase = np.exp(1j*np.random.default_rng(18).uniform(-np.pi, np.pi, (4, 4)))
        g = SimpleNamespace(k=k, weights=np.full(4, .25), lattice=4*np.eye(3), sites=np.zeros((1, 3)),
                            channels=[[(0, 0, 0, 0), (0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, -1)]],
                            symbols=("H",), c=phase[:, None, :]*np.eye(4), s=np.tile(np.eye(4), (4, 1, 1)), no=1)
        sector = SimpleNamespace(g=g, q=k[1], partner=p, occ=slice(0, 1), virt=slice(1, 4), kernel="rpa")
        x = np.zeros((12, 2), complex)
        x[1:3] = (phase[0, 0]*phase[p[0], 2:].conj())[:, None] * np.array([[1, 1j], [1j, 1]])/np.sqrt(2)
        roots = TDARoots(sector, np.ones(2), x, np.zeros(2))
        data = roots.to_stateid()
        self.assertTrue(np.shares_memory(data.data.x, roots.x))
        self.assertTrue(np.shares_memory(data.overlaps, g.s))
        self.assertTrue(np.shares_memory(data.orbital_coefficients[0][2], g.c))
        report = roots.analyze()
        self.assertEqual(report["little_co_group"], "4mm")
        self.assertEqual(report["little_group_order"], 8)
        self.assertEqual(report["electron_k_indices"], p.tolist())
        translation = np.exp(-2j*np.pi*(k[p, 2]-k[:, 2]))
        np.testing.assert_allclose(translation, -1j, atol=1e-12)
        subspace, = report["subspaces"]
        self.assertEqual(subspace["roots"], [1, 2])
        self.assertLess(subspace["character_residual"], 1e-10)
        for op in subspace["operations"]:
            rotation = np.array(op["rotation_fractional"])
            np.testing.assert_allclose(op["character"], [np.trace(rotation[:2, :2]), 0], atol=1e-10)
        with self.assertRaises(ValueError):
            roots.analyze([[1]])


if __name__ == "__main__":
    unittest.main()
