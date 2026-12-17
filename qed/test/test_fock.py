"""Compare the photon blocks with independently projected oscillator operators."""
from types import SimpleNamespace
import unittest

import numpy as np

from qed import PlaneWaveMode, finite_m, plane_wave_h, polariton_h


def annihilation(size):
    return np.diag(np.sqrt(np.arange(1, size)), 1)


class FockTest(unittest.TestCase):
    def test_project_after_squaring(self):
        rng = np.random.default_rng(45)
        omega, a0, ne = .87, .085, 6
        energy = np.r_[0., rng.random(3)]
        M = rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
        for nexc in (0, 1, 3):
            size = nexc+1
            for nph in (0, 1, 2, 4, 7):
                H = polariton_h(2*energy[1:], M, omega, a0, ne, nexc=nexc, nph=nph)
                self.assertEqual(H.shape, (size*(nph+1),)*2)
                a = annihilation(nph+3)
                field = a0*(a+a.T)
                free = np.kron(np.eye(len(a)), np.diag(energy[:size]))
                photon = np.kron(omega*a.T@a + ne/2*field@field, np.eye(size))
                emit = a0*np.kron(a.T, M[:size, :size])
                ref = free + photon + emit + emit.conj().T
                np.testing.assert_allclose(H, ref[:len(H), :len(H)], atol=1e-13, rtol=0)

    def test_two_complex_modes(self):
        # Nonorthogonal polarizations probe both a†b and a†b† terms of A².
        zero = np.zeros(3)
        g = SimpleNamespace(k=zero[None], weights=np.ones(1), no=1, e=np.zeros((1, 2)))
        s = SimpleNamespace(g=g, q=zero, occ=slice(0, 1), virt=slice(1, 2),
                            sqrtw=np.ones(1), partner=np.array([0]))
        r = SimpleNamespace(sector=s, amplitudes=np.ones((1, 1, 1, 1)), energies_ry=np.array([1.4]))
        p = np.array([[[0., 1j], [-1j, .5]]])
        modes = [PlaneWaveMode(.7, .04, zero, np.array([1, 1j, 0])/np.sqrt(2), p),
                 PlaneWaveMode(.5, .03, zero, [1, 0, 0], 1j*p)]
        H, basis = plane_wave_h([r], modes, ncells=2, nph=2)
        self.assertEqual(len(basis), 12)

        a = annihilation(4)
        annihilators = [np.kron(a, np.eye(4)), np.kron(np.eye(4), a)]
        fields = np.zeros((3, 16, 16), complex)
        ref = np.kron(np.eye(16), np.diag([0., .7])).astype(complex)
        for mode, op in zip(modes, annihilators):
            ref += np.kron(mode.omega*op.T@op, np.eye(2))
            M = finite_m([r], zero, mode.vertex, ncells=2)
            emit = mode.a0*np.kron(op.T, M)
            ref += emit + emit.conj().T
            for d, e in enumerate(mode.pol):
                fields[d] += mode.a0*(e*op + e.conjugate()*op.T)
        ref += np.kron(4/2*sum(f @ f for f in fields), np.eye(2))
        take = [2*(4*n+m)+i for i, (n, m) in basis]
        np.testing.assert_allclose(H, ref[np.ix_(take, take)], atol=1e-13, rtol=0)

    def test_free_spectrum_and_limits(self):
        H = polariton_h([1., 2.], np.ones((3, 3)), .8, 0., 2, nexc=1, nph=2)
        np.testing.assert_allclose(H, np.diag([0, .5, .8, 1.3, 1.6, 2.1]))
        for nexc, nph in ((-1, 0), (2, 1), (0, -1)):
            with self.assertRaises(ValueError):
                polariton_h([1.], np.eye(2), .5, .01, 2, nexc=nexc, nph=nph)
        with self.assertRaises(ValueError):
            polariton_h([1.], np.eye(1), .5, .01, 2, nexc=1, nph=1)
