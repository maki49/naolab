"""Compare downfolded quadratic couplings with an independent full-spectrum sum."""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

from dft import run_scf
from lr.bse import GWScreening
from lr.excitons import ExcitonBasis, ExcitonSector
from lr.finite_q import FiniteQTDA
from lr.periodic_orbitals import PeriodicOrbitals
from ste import from_dfpt, projected_response

ROOT = Path(__file__).resolve().parents[2]


class SternheimerTest(unittest.TestCase):
    def test_projected_operator(self):
        rng = np.random.default_rng(936)
        x = np.linalg.qr(rng.normal(size=(10, 10))+1j*rng.normal(size=(10, 10)))[0]
        # A retained pole at the shift and external poles on either side.
        e = np.array([1., 1., 1.5, .6, .8, 1.3, 1.4, 1.6, 1.7, 2.])
        h = (x*e) @ x.conj().T
        f = rng.normal(size=(2, 3, 10))+1j*rng.normal(size=(2, 3, 10))
        y = projected_response(h.__matmul__, e[:3], x[:, :3], f, diagonal_ry=h.diagonal())
        ref = ((f @ x[:, 3:].conj())/(e[:3, None]-e[None, 3:])) @ x[:, 3:].T
        np.testing.assert_allclose(y, ref, atol=1.e-10)
        np.testing.assert_allclose(y @ x[:, :3].conj(), 0., atol=1.e-12)
        np.testing.assert_array_equal(projected_response(None, e[:3], x, f), 0.)
        with self.assertRaisesRegex(RuntimeError, "Sternheimer failed"):
            projected_response(lambda v: v, [1.], np.eye(2)[:, :1], np.array([[0., 1.]]))

    def compare(self, roots, level, *, mixing=True, screening=None):
        basis = ExcitonBasis(roots)
        g, q = basis.g, basis.q
        ns = 2
        short = [replace(r, channels=[(*ch[:3], ch[-1][:ns]) for ch in r.channels],
                         energies_ry=r.energies_ry[:ns]) for r in basis.roots]
        nk, nb = g.e.shape
        rng = np.random.default_rng(48)
        partners = np.stack([r.partner for r in basis.roots])
        plus = np.argmin(np.linalg.norm((q[:, None, None]+q[None, :, None]-q+.5) % 1-.5, axis=-1), axis=-1)
        minus = np.argmax(plus == np.argmin(np.linalg.norm(q, axis=1)), axis=1)
        def random(shape):
            return rng.normal(size=shape)+1j*rng.normal(size=shape)
        # Independent rotations of a degenerate subspace and one excluded mode.
        e = np.tile(np.eye(6, dtype=complex), (len(q), 1, 1))
        for a in e:
            a[:5, :5] = np.linalg.qr(random((5, 5)))[0]
        w2 = np.tile([.1]*5+[0.], (len(q), 1))
        valid = w2 > 0
        raw = random((len(q), 6, nk, nb, nb))
        common = dict(k=g.k, k_weights=g.weights, positions_bohr=g.sites, lattice_bohr=g.lattice,
                      masses_u=[1., 1.], band_energy_Ry=g.e)
        data = []
        for i in range(len(q)):
            d = raw[i]+raw[minus[i]][:, partners[i]].conj().swapaxes(-1, -2)
            v = .1*np.tensordot(e[i].T, d, axes=1)
            v[~valid[i]] = np.nan
            data.append(dict(common, q=q[i], k_plus_q=partners[i], valid_mode=valid[i], omega2_au=w2[i],
                             eigenvectors=e[i], g_Ry=.8*v, g_pulay_Ry=v))
        archive = dict(common, q=q, k_plus_q_qp=partners[plus], eigenvectors=e, valid_mode=valid,
                       omega2_au=w2, vertex="corrected" if level else "fixed",
                       g2_Ry=np.zeros((len(q), len(q), 6, 6, nk, nb, nb)))
        opts = dict(second_order=archive, interband_mixing=mixing, level=level, screening=screening)
        full = from_dfpt(roots, data, **opts)
        cut = from_dfpt(short, reversed(data), **opts)
        a = full.coupling_ry
        uncorrected = full.quadratic_ry[..., :ns, :ns]
        np.testing.assert_allclose(cut.coupling_ry, a[..., :ns, :ns], atol=1.e-10)
        if level < 2:
            old = from_dfpt(short, data, sternheimer=False, **opts)
            np.testing.assert_allclose(cut.coupling_ry, old.coupling_ry, atol=1.e-10)
            np.testing.assert_allclose(old.quadratic_ry, uncorrected, atol=1.e-10)
        delta = np.zeros_like(uncorrected)
        E = full.energies_ry
        for p, r, i in np.ndindex((len(q),)*3):
            j = plus[r, i]
            l = plus[p, j]
            left = a[p, :, j, :ns, ns:]
            right = a[r, :, i, ns:, :ns]
            den = 1/(E[l, :ns, None]-E[j, None, ns:])[:, :, None] + 1/(E[i, None, :ns]-E[j, ns:, None])
            value = .25*np.einsum("vmk,ukn,mkn->vumn", left, right, den)
            delta[p, r, :, :, i] += value
            delta[r, p, :, :, i] += value.swapaxes(0, 1)
        self.assertGreater(np.max(abs(delta)), 1.e-4)
        np.testing.assert_allclose(cut.quadratic_ry-uncorrected, delta, atol=2.e-10, rtol=1.e-8)

    def test_tda(self):
        g = PeriodicOrbitals.from_scf(run_scf(ROOT/"lr-mbpt/examples/bse_h2"))
        roots = [FiniteQTDA(g, q).solve(3) for q in g.k[::-1]]
        for level, mixing in ((0, False), (1, True), (2, False)):
            with self.subTest(level=level, mixing=mixing):
                self.compare(roots, level, mixing=mixing)

    @unittest.skipUnless(find_spec("pylri") and find_spec("pyabacus.ModuleRI"), "needs RI exchange")
    def test_ddh(self):
        g = PeriodicOrbitals.from_scf(run_scf(ROOT/"dfpt/examples/h2-ddh"))
        self.compare([FiniteQTDA(g, q).solve(3) for q in g.k], 2)

    @unittest.skipUnless(find_spec("pyabacus.ModuleRI"), "needs RI fitting")
    def test_bse(self):
        gw = GWScreening(run_scf(ROOT/"lr-mbpt/examples/bse_h2"))
        gw.wq = gw.dense_wq
        qp = gw.e.copy()
        qp[:, 1] += .1
        states = gw.solve_many(qp, gw.g.k, tda=True, solver="numpy")
        roots = [ExcitonSector.from_bse(gw.g, s, 3) for s in states]
        self.compare(roots, 2, screening=gw)
