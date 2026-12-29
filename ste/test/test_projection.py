"""One-body scattering and the real-space marginal of a two-particle state."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ao.test.sampled import SampledGrid
from lr.excitons import ExcitonBasis, ExcitonSector
from ste import carrier_densities, from_dfpt


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(301)
        def random(shape):
            return rng.normal(size=shape) + 1j*rng.normal(size=shape)

        # Two spin channels with different valence and conduction windows.
        self.k = np.arange(3)[:, None]*np.array([[1/3, 0., 0.]])
        coeff = np.linalg.qr(random((2, 3, 4, 3)))[0]
        g = SimpleNamespace(nspin=2, k=self.k, weights=np.ones(3)/3, c=coeff, e=np.tile(np.arange(3.), (2, 3, 1)),
                            grid=SampledGrid(self.k, np.tile(np.eye(4), (3, 1, 1))))
        self.roots = []
        for i, q in enumerate(self.k):
            blocks = [(s, None, slice(0, n), slice(n, 3), None) for s, n in enumerate((1, 2))]
            sector = SimpleNamespace(g=g, q=q, partner=(np.arange(3)+i) % 3, spin_blocks=blocks)
            x = np.linalg.qr(random((12, 2)))[0].T
            amps = {0: x[:, :6].reshape(2, 3, 1, 2), 1: x[:, 6:].reshape(2, 3, 2, 1)}
            self.roots.append(SimpleNamespace(sector=sector, energies_ry=np.ones(2), spin_amplitudes=amps))
        self.p = random((5, 2, 3, 3, 3))
        a = random((3, 2))
        self.a = a/np.linalg.norm(a)

    def test_batched_scattering(self):
        basis = ExcitonBasis(self.roots)
        blocks = list(basis.scattering(self.k[1], self.p))
        self.assertEqual(len(blocks), 3)
        for j, i, values in blocks:
            self.assertEqual(j, (i+1) % 3)
            ref = np.zeros_like(values)
            for spin, no in enumerate((1, 2)):
                X, Y = (self.roots[t].spin_amplitudes[spin] for t in (i, j))
                for nu, m, n, k in np.ndindex(5, 2, 2, 3):
                    p = self.p[nu, spin]
                    e = X[n, k] @ p[(k+i) % 3, no:, no:].T
                    h = p[k, :no, :no].T @ X[n, (k+1) % 3]
                    ref[nu, m, n] += np.vdot(Y[m, k], e-h)
            np.testing.assert_allclose(values, ref, atol=1e-13)

    def test_quadratic_scattering(self):
        g = self.roots[0].sector.g
        g.lattice, g.sites = np.eye(3), np.zeros((1, 3))
        common = dict(nspin=2, k=g.k, k_weights=g.weights, positions_bohr=g.sites,
                      lattice_bohr=g.lattice, masses_u=[1.], band_energy_Ry=g.e)
        data = [dict(common, q=r.sector.q, k_plus_q=r.sector.partner,
                     g_Ry=np.zeros_like(self.p[:3]), eigenvectors=np.eye(3),
                     valid_mode=np.ones(3, bool), omega2_au=np.ones(3)) for r in self.roots]
        # Both phonons carry +1/3, so the single-particle transfer is +2/3.
        v = np.zeros((3, 3, 3, 3, *self.p.shape[1:]), complex)
        v[1, 1, 0, 2] = v[1, 1, 2, 0] = self.p[0]
        v[2, 2] = np.roll(v[1, 1].conj().swapaxes(-1, -2), 2, axis=-3)
        order = np.array([2, 0, 1])
        partners = (order[:, None, None]+order[None, :, None]+np.arange(3)) % 3
        second = dict(common, q=g.k[order], k_plus_q_qp=partners, g2_Ry=v[order][:, order],
                      eigenvectors=np.tile(np.eye(3), (3, 1, 1)), valid_mode=np.ones((3, 3), bool),
                      omega2_au=np.ones((3, 3)))
        model = from_dfpt(self.roots, reversed(data), second_order=second, interband_mixing=False, sternheimer=False)
        for i in range(3):
            ref = np.zeros((2, 2), complex)
            for spin, no in enumerate((1, 2)):
                X, Y = (self.roots[t].spin_amplitudes[spin] for t in (i, (i+2) % 3))
                p = self.p[0, spin]
                for m, n, k in np.ndindex(2, 2, 3):
                    e = X[n, k] @ p[(k+i) % 3, no:, no:].T
                    h = p[k, :no, :no].T @ X[n, (k+2) % 3]
                    ref[m, n] += np.vdot(Y[m, k], e-h)
            np.testing.assert_allclose(model.quadratic_ry[1, 1, 0, 2, i], ref, atol=1e-13)

        for key, bad in (("eigenvectors", -second["eigenvectors"]), ("omega2_au", second["omega2_au"]*2),
                         ("k_plus_q_qp", (partners+1) % 3), ("nspin", 4)):
            with self.assertRaisesRegex(ValueError, key):
                from_dfpt(self.roots, data, second_order=dict(second, **{key: bad}), interband_mixing=False, sternheimer=False)
        with self.assertRaisesRegex(ValueError, "mesh"):
            from_dfpt(self.roots, data, second_order=dict(second, q=g.k[[0, 0, 1]]), interband_mixing=False, sternheimer=False)

    @patch("lr.kernel_rotation.kernel_rotation_response", return_value=(lambda q, t: 0., None))
    def test_intermediate_bands_outside_lr_window(self, zero_kernel):
        # The retained transition is 1 -> 2. It mixes only via bands 0 and
        # 4, both outside the LR window. Internal degeneracies are harmless.
        g = SimpleNamespace(nspin=1, k=self.k[:1], weights=np.ones(1), sites=np.zeros((1, 3)),
                            lattice=np.eye(3), e=np.array([[-1., -1., 1., 1., 2.]]))
        x = np.ones((1, 1, 1, 1))
        root = ExcitonSector(g, g.k[0], np.array([0]), np.ones(1), [(0, slice(1, 2), slice(2, 3), x)])
        d = np.zeros((3, 1, 5, 5))
        d[0, 0, 0, 2] = d[0, 0, 2, 0] = 1.
        d[0, 0, 1, 4] = d[0, 0, 4, 1] = 2.
        d[2] = np.nan
        common = dict(k=g.k, k_weights=g.weights, positions_bohr=g.sites, lattice_bohr=g.lattice,
                      masses_u=[1.], band_energy_Ry=g.e)
        data = dict(common, q=g.k[0], k_plus_q=root.partner, valid_mode=np.array([True, True, False]),
                    omega2_au=np.array([1., 1., 0.]), eigenvectors=np.eye(3), g_Ry=d, g_pulay_Ry=2*d)
        second = dict(common, q=g.k, k_plus_q_qp=np.zeros((1, 1, 1), int),
                      valid_mode=data["valid_mode"][None], omega2_au=data["omega2_au"][None],
                      eigenvectors=np.eye(3)[None], g2_Ry=np.zeros((1, 1, 3, 3, 1, 5, 5)))
        for level, vertex in enumerate(("fixed", "transport")):
            opts = dict(level=level, second_order=dict(second, vertex=vertex))
            model = from_dfpt([root], [data], **opts)
            np.testing.assert_array_equal(model.coupling_ry, 0.)
            self.assertAlmostEqual(model.quadratic_ry[0, 0, 0, 0, 0, 0, 0].real, (1/2+4/3)*4**level)
            bare = from_dfpt([root], [data], interband_mixing=False, **opts)
            np.testing.assert_array_equal(bare.coupling_ry, model.coupling_ry)
            np.testing.assert_array_equal(bare.quadratic_ry, 0.)
        g.e[0, 1] = 1.
        with self.assertRaisesRegex(ValueError, "gap"):
            from_dfpt([root], [data], second_order=second)
        bare = from_dfpt([root], [data], second_order=second, interband_mixing=False)
        np.testing.assert_array_equal(bare.quadratic_ry, 0.)

    def test_trace(self):
        cells = np.arange(3)[:, None]*np.array([[1, 0, 0]])
        electron, hole = carrier_densities(self.roots, self.a, cells)
        # Explicit wavefunction on the entire electron x hole grid.
        phase = np.exp(2j*np.pi*self.k @ cells.T)/np.sqrt(3)
        rho = np.zeros((12, 12))
        for spin, no in enumerate((1, 2)):
            g = self.roots[0].sector.g
            psi = g.grid.chi @ g.c[spin]
            phi = (phase[:, :, None, None]*psi[:, None]).reshape(3, 12, 3)
            wave = np.zeros_like(rho, complex)
            for Q, root in enumerate(self.roots):
                for n, k in np.ndindex(2, 3):
                    c = root.spin_amplitudes[spin][n, k]
                    wave += self.a[Q, n]*phi[k, :, :no].conj() @ c @ phi[(k+Q) % 3, :, no:].T
            rho += abs(wave)**2
        self.assertAlmostEqual(rho.sum(), 1.)
        np.testing.assert_allclose(electron.ravel(), rho.sum(axis=0), atol=1e-13)
        np.testing.assert_allclose(hole.ravel(), rho.sum(axis=1), atol=1e-13)

    def test_full_bse_unsupported(self):
        g = SimpleNamespace(nspin=1)
        states = SimpleNamespace(energies=np.ones(1), y=np.full((2, 1), .1))
        with self.assertRaisesRegex(ValueError, "tda=True"):
            ExcitonSector.from_bse(g, states, 1)

    def test_spinor_bse(self):
        """Entangled spinors, with one amplitude per band pair and no spin degeneracy."""
        rng = np.random.default_rng(17)

        def random(shape):
            return rng.normal(size=shape) + 1j*rng.normal(size=shape)

        coeff = np.linalg.qr(random((3, 8, 4)))[0].reshape(3, 2, 4, 4)
        g = SimpleNamespace(nspin=4, k=self.k, weights=np.ones(3)/3, c=coeff, no=2,
                            grid=SampledGrid(self.k, np.tile(np.eye(4), (3, 1, 1))),
                            e=np.tile([-2., -1., 1., 2.], (3, 1)), lattice=np.eye(3),
                            sites=np.zeros((1, 3)))
        roots = []
        cells = np.arange(3)[:, None]*np.array([[1, 0, 0]])
        phase = np.exp(2j*np.pi*self.k @ cells.T)/np.sqrt(3)
        psi = g.grid.chi[:, None] @ g.c
        phi = (phase[:, :, None, None, None]*psi[:, None]).reshape(3, 24, 4)
        wave = np.zeros((24, 24), complex)
        for i, q in enumerate(g.k):
            x = np.linalg.qr(random((12, 2)))[0]
            states = SimpleNamespace(q=q, spin="spinor", energies=np.ones(2), x=x, y=np.zeros_like(x))
            roots.append(ExcitonSector.from_bse(g, states, 2))
            for n, k in np.ndindex(2, 3):
                pair = x[:, n].reshape(3, 2, 2)[k]
                wave += self.a[i, n]*phi[k, :, :2].conj() @ pair @ phi[(k+i) % 3, :, 2:].T
        # Trace the full two-particle wavefunction independently over position and spin.
        self.assertAlmostEqual(np.linalg.norm(wave), 1.)
        for rho, axis in zip(carrier_densities(roots, self.a, cells), (0, 1)):
            ref = (abs(wave)**2).sum(axis=axis).reshape(3, 2, 4).sum(axis=1)
            np.testing.assert_allclose(rho, ref, atol=1e-13)

        # Use three Hermitian band-space perturbations, each with its own mode index.
        p = random((3, 3, 4, 4))
        p += p.conj().swapaxes(-1, -2)
        responses = [dict(nspin=4, q=r.q, k=g.k, k_plus_q=r.partner, k_weights=g.weights,
                          positions_bohr=g.sites, lattice_bohr=g.lattice, masses_u=[1.],
                          band_energy_Ry=g.e, g_Ry=p if i == 0 else np.zeros_like(p),
                          eigenvectors=np.eye(3), valid_mode=np.ones(3, bool), omega2_au=np.ones(3))
                     for i, r in enumerate(roots)]
        # Reuse the same operators on the diagonal of the two-phonon block.
        # Each spinor pair contributes once, with the same normalization.
        g2 = np.zeros((3, 3, 3, 3, *p.shape[1:]), complex)
        g2[0, 0, np.arange(3), np.arange(3)] = p
        partners = np.array([[r.partner[t.partner] for t in roots] for r in roots])
        second = dict(responses[0], q=g.k, k_plus_q_qp=partners, g2_Ry=g2,
                      eigenvectors=np.tile(np.eye(3), (3, 1, 1)), valid_mode=np.ones((3, 3), bool),
                      omega2_au=np.ones((3, 3)))
        # Isolate the one-body spinor formula from the interaction. Real
        # screened and bare kernel rotations are checked in test_kernel_motion.
        with self.assertRaisesRegex(ValueError, "GWScreening"):
            from_dfpt(roots, responses, second_order=second)
        with patch("lr.kernel_rotation.kernel_rotation_response", return_value=(lambda q, t: 0., None)):
            model = from_dfpt(roots, responses, second_order=second, sternheimer=False)
        basis = ExcitonBasis(roots)
        for nu, op in enumerate(p):
            projected = basis.one_body(g.k[0], op, ncells=3)
            v = op[:, 2:, :2].transpose(0, 2, 1).ravel()
            X = roots[0].channels[0][-1].reshape(2, -1)
            np.testing.assert_allclose(projected[1:3, 0], X.conj() @ v, atol=1e-13)
            np.testing.assert_allclose(projected, projected.conj().T, atol=1e-13)
            # Quasi-degenerate second-order sum over the opposite subspace,
            # without using the commutator or any spin multiplicity.
            corrected = op.copy()
            for s, other in ((slice(0, 2), slice(2, 4)), (slice(2, 4), slice(0, 2))):
                for k in range(3):
                    a = op[k, s, other]
                    den = 1/(g.e[k, s, None]-g.e[k, None, other])
                    t = (den*a) @ a.conj().T
                    corrected[k, s, s] += (t+t.conj().T)/2
            for i, r in enumerate(roots):
                x = r.channels[0][-1]
                for p1, actual in ((op, model.coupling_ry[0, nu, i]),
                                   (corrected, model.quadratic_ry[0, 0, nu, nu, i])):
                    ref = np.zeros((2, 2), complex)
                    for k, l in enumerate(r.partner):
                        change = np.kron(np.eye(2), p1[l, 2:, 2:]) - np.kron(p1[k, :2, :2].T, np.eye(2))
                        pairs = x[:, k].reshape(2, 4)
                        ref += pairs.conj() @ change @ pairs.T
                    np.testing.assert_allclose(actual, ref, atol=1e-13)
        with self.assertRaisesRegex(ValueError, "nspin"):
            from_dfpt(roots, [dict(responses[0], nspin=1)])
