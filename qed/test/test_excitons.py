"""Check band, momentum and spin indices against explicit Slater determinants."""
from types import SimpleNamespace
import unittest

import numpy as np

from qed import exciton_m, finite_m


def orbital(k, band, spin):
    """Order two occupied and two empty spin-degenerate bands at each of three k."""
    return int(((k % 3)*4 + band)*2 + spin)


def hop(state, create, remove):
    """Apply c†_create c_remove to a bit string of occupied spin orbitals."""
    if not state & (1 << remove):
        return 0, 0
    swaps = (state & ((1 << remove)-1)).bit_count()
    state ^= 1 << remove
    if state & (1 << create):
        return 0, 0
    swaps += (state & ((1 << create)-1)).bit_count()
    return state | (1 << create), (-1)**swaps


def determinants(roots):
    """Expand the singlets with explicit spin sums and fermion signs."""
    gs = sum(1 << orbital(k, v, spin) for k, v, spin in np.ndindex(3, 2, 2))
    basis = [{gs: 1.}]
    for Q, r in enumerate(roots):
        for x in r.amplitudes:
            state = {}
            for k, v, c, spin in np.ndindex(3, 2, 2, 2):
                det, sign = hop(gs, orbital(k+Q, 2+c, spin), orbital(k, v, spin))
                state[det] = sign*x[k, v, c]/np.sqrt(2)
            basis.append(state)
    return basis


def reference(basis, q, p):
    """Apply the full one-body operator before subtracting its ground expectation."""
    V = np.zeros((len(basis), len(basis)), complex)
    for n, ket in enumerate(basis):
        psi = {}
        for state, amp in ket.items():
            for k, i, j, spin in np.ndindex(3, 4, 4, 2):
                det, sign = hop(state, orbital(k-q, i, spin), orbital(k, j, spin))
                if sign:
                    psi[det] = psi.get(det, 0) + sign*p[k, i, j]*amp
        for m, bra in enumerate(basis):
            V[m, n] = sum(a.conjugate()*psi.get(det, 0) for det, a in bra.items())
    return V - V[0, 0]*np.eye(len(basis))


class ExcitonTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(111)
        k = np.zeros((3, 3))
        k[:, 0] = [0, 1/3, -1/3]
        self.g = SimpleNamespace(k=k, weights=np.full(3, 1/3), e=np.zeros((3, 4)), no=2)
        self.roots = []
        for Q in range(3):
            s = SimpleNamespace(g=self.g, q=k[Q], occ=slice(0, 2), virt=slice(2, 4),
                                partner=(np.arange(3)+Q) % 3, sqrtw=np.sqrt(self.g.weights))
            X = np.linalg.qr(self.random((12, 2)))[0].T.reshape(2, 3, 2, 2)
            self.roots.append(SimpleNamespace(sector=s, amplitudes=X, energies_ry=np.ones(2)))

    def random(self, shape):
        return self.rng.normal(size=shape) + 1j*self.rng.normal(size=shape)

    def test_spin_resolved_projection(self):
        basis = determinants(self.roots)
        for i, q in enumerate(self.g.k):
            p = self.random((3, 4, 4))
            M = finite_m(self.roots, q, p, ncells=3)
            np.testing.assert_allclose(M, reference(basis, i, p), rtol=0, atol=1e-13)

    def test_polarization_and_cell_count(self):
        v = self.random((3, 3, 4, 4))
        pol = np.array([1., 1j, 0.])/np.sqrt(2)
        r = self.roots[0]
        M = exciton_m(r, pol, ncells=3, velocity=v)
        ref = reference(determinants([r]), 0, (v[:, 0]-1j*v[:, 1])/np.sqrt(2))
        np.testing.assert_allclose(M, ref, atol=1e-13)
        larger = exciton_m(r, pol, ncells=12, velocity=v)
        ref[0] *= 2
        ref[:, 0] *= 2
        np.testing.assert_allclose(larger, ref, atol=1e-13)

    def test_incompatible_inputs(self):
        p = self.random((3, 4, 4))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            finite_m(self.roots*2, np.zeros(3), p, ncells=3)
        with self.assertRaisesRegex(ValueError, "partner"):
            finite_m(self.roots, [.25, 0, 0], p, ncells=3)
        with self.assertRaisesRegex(ValueError, "finite_m"):
            exciton_m(self.roots[1], [1, 0, 0], ncells=3)
        self.g.nspin = 2
        with self.assertRaisesRegex(ValueError, "singlet"):
            finite_m(self.roots, np.zeros(3), p, ncells=3)
