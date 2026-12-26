"""End-to-end H2 checks from the repository SCF inputs, without saved wavefunctions."""
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ao.test.sampled import sample_bloch
from periodic.domain import GridDomain
from periodic.mesh import k_partners
from dft import run_scf
from dft.test.verify_scf import prepare
from lr.finite_q import FiniteQTDA
from lr.periodic_orbitals import PeriodicOrbitals
from lr.velocity import ks_velocity
from qed import (PlaneWaveMode, dense_casida, density_m, density_vertex, exciton_m, finite_m,
                 optical_pairs, plane_wave_h, plane_wave_kinetic, polariton_h)


def h2(*, supercell=False, functional="lda"):
    """Fold the three primitive k points into Gamma of a three-cell H2 chain."""
    with TemporaryDirectory() as tmp:
        case = Path(tmp)/"h2"
        prepare(case, "h2")
        if supercell:
            (case/"KPT").write_text("K_POINTS\n0\nGamma\n1 1 1 0 0 0\n")
            inp = (case/"INPUT").read_text().replace("nx 36", "nx 108").replace("nbands 2", "nbands 6")
            (case/"INPUT").write_text(inp.replace("dft_functional lda", f"dft_functional {functional}"))
            head, atoms = (case/"STRU").read_text().rsplit("\n2\n", 1)
            head = head.replace("8 0 0\n", "24 0 0\n") + "\n6\n"
            positions = [line.split() for line in atoms.splitlines()]
            atoms = "".join(f"{float(x)+8*t:.12f} {' '.join(rest)}\n"
                            for t in range(3) for x, *rest in positions)
            (case/"STRU").write_text(head+atoms)
        return PeriodicOrbitals.from_scf(run_scf(case))


def resonant_peaks(g, ncells):
    """Track the two levels with appreciable bare one-photon overlap."""
    sector = FiniteQTDA(g, [0, 0, 0], kernel="lda")
    nexc = sector.gaps.size
    roots = sector.solve(nexc)
    M = exciton_m(roots, [1, 0, 0], ncells=ncells)
    bright = np.argmax(abs(M[0, 1:]))
    omega = roots.energies_ry[bright]/2
    a0 = .001/np.sqrt(6*omega)
    values = [a0*abs(M[0, bright+1])]
    for nph in (1, 2, 4):
        H = polariton_h(roots.energies_ry, M, omega, a0, 2*ncells*g.no, nexc=nexc, nph=nph)
        energy, y = np.linalg.eigh(H)
        values.extend((energy-energy[0])[abs(y[nexc+1]) > .1])
    return np.array(values)


def first_order(sector, d, w, lam):
    """Independently build the signed-frequency problem and the bare LR block."""
    gap = sector.gaps.ravel()/2
    nt, nm = len(gap), len(w)
    A = np.column_stack([sector.apply(x) for x in np.eye(nt)]).real/2
    la, W = d.real @ lam.T, np.diag(w)
    K = A - np.diag(gap) + la @ la.T
    L, M, N = np.diag(gap)+K, -la @ W, -la.T/2
    O = np.zeros_like(W)
    H = np.block([[L, K, M, M], [K, L, M, M], [N, N, W, O], [N, N, O, W]])
    J = np.diag(np.r_[np.ones(nt), -np.ones(nt), np.ones(nm), -np.ones(nm)])
    bare = np.sqrt(gap[:, None]*gap[None, :]) * (2*A - np.diag(gap))
    return np.sort(np.linalg.eigvals(J @ H)), bare


class HydrogenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.primitive = h2()
        cls.supercell = h2(supercell=True)

    def test_resonance_and_cutoff(self):
        primitive = resonant_peaks(self.primitive, 3)
        folded = resonant_peaks(self.supercell, 1)
        np.testing.assert_allclose(primitive, folded, atol=1e-9, rtol=0)
        np.testing.assert_allclose(primitive, [.000463337, .78921080, .79013747, .78921066,
                                              .79013733, .78921066, .79013733], atol=1e-8, rtol=0)

    def test_vertices_against_sampled_bands(self):
        g = self.primitive
        # Keep the unreduced photon wave vector in the intra-cell phase.
        q = np.array([2/3, 0., 0.])
        pol = np.array([1j, 1., 0.])/np.sqrt(2)
        minus = k_partners(g.k, g.weights, -q)
        x = np.arange(g.mesh[0])[g.domain.real_slice[0]]/g.mesh[0]
        phase = np.repeat(np.exp(-2j*np.pi*q[0]*x), np.prod(g.mesh[1:]))[:, None]
        chi, grad, dv = sample_bloch(g.grid.integrator, g.k, g.grid.npoints, gradients=True)
        psi = chi @ g.c
        derivative = grad @ g.c[:, None]
        bra = psi[minus].conj().swapaxes(1, 2)
        density = bra @ (phase*psi)
        current = sum(pol[d].conj()*(bra @ (phase*derivative[:, d])
                      - derivative[minus, d].conj().swapaxes(1, 2) @ (phase*psi)) for d in range(3))
        np.testing.assert_allclose(density_vertex(g, q), dv*g.domain.sum(density), atol=2e-12, rtol=0)
        np.testing.assert_allclose(plane_wave_kinetic(g, q, pol), dv*g.domain.sum(current)/(2j),
                                   atol=2e-12, rtol=0)

    def test_rayleigh_vertices(self):
        g = self.primitive
        q = np.array([2/3, 0., 0.])
        pol = np.array([1j, 1., 0.])/np.sqrt(2)
        minus = k_partners(g.k, g.weights, -q)
        # Keep the SCF bands fixed, refining only the independent grid quadrature.
        fine = copy(g)
        fine.__dict__.pop("grid", None)
        fine.mesh = tuple(2*n for n in g.mesh)
        fine.domain = GridDomain(fine.mesh, g.comm if g.comm.size > 1 else None)
        d = density_vertex(fine, q)
        j = plane_wave_kinetic(fine, q, pol)
        for lmax in (2, 8):
            rho = density_vertex(g, q, rayleigh_lmax=lmax)
            cur = plane_wave_kinetic(g, q, pol, rayleigh_lmax=lmax)
            reverse = density_vertex(g, -q, rayleigh_lmax=lmax)[minus]
            backward = plane_wave_kinetic(g, -q, pol.conj(), rayleigh_lmax=lmax)[minus]
            np.testing.assert_allclose(rho, reverse.conj().swapaxes(-1, -2), atol=2e-13, rtol=0)
            np.testing.assert_allclose(cur, backward.conj().swapaxes(-1, -2), atol=2e-13, rtol=0)
        np.testing.assert_allclose(rho, d, atol=2e-6, rtol=0)
        np.testing.assert_allclose(cur, j, atol=2e-6, rtol=0)

    def test_momentum_blocks(self):
        g = self.primitive
        roots = [FiniteQTDA(g, [x, 0, 0], kernel="lda").solve(3) for x in (0., 1/3, -1/3)]
        q = np.array([1/3, 0., 0.])
        pol = np.array([1., 1j, 0.])/np.sqrt(2)
        p = plane_wave_kinetic(g, q, pol)
        rev = plane_wave_kinetic(g, -q, pol.conj())
        M = finite_m(roots, q, p, ncells=3)
        np.testing.assert_allclose(finite_m(roots, -q, rev, ncells=3), M.conj().T, atol=1e-12)
        np.testing.assert_allclose(density_m(roots, -q, ncells=3),
                                   density_m(roots, q, ncells=3).conj().T, atol=1e-12)
        mode = PlaneWaveMode(.78, .01, q, pol)
        with self.assertRaisesRegex(ValueError, "vertex"):
            plane_wave_h(roots, [mode], ncells=3, nph=2)
        modes = [PlaneWaveMode(.78, .01, q, pol, p), PlaneWaveMode(.8, .02, -q, pol.conj(), rev)]
        H, basis = plane_wave_h(roots, modes, ncells=3, nph=2)
        self.assertEqual(len(basis), 60)
        energies = []
        for P in (q, -q, 0*q):
            part, states = plane_wave_h(roots, modes, ncells=3, nph=2, total_q=P)
            take = [basis.index(state) for state in states]
            np.testing.assert_allclose(part, H[np.ix_(take, take)], atol=1e-13)
            energies.extend(np.linalg.eigvalsh(part))
        np.testing.assert_allclose(np.sort(energies), np.linalg.eigvalsh(H), atol=1e-12)

    def test_uniform_plane_wave(self):
        g = self.primitive
        r = FiniteQTDA(g, [0, 0, 0], kernel="lda").solve(3)
        e = np.array([1., 0., 0.])
        M = exciton_m(r, e, ncells=3, velocity=ks_velocity(g))
        H = polariton_h(r.energies_ry, M, .78, .002, 6, nexc=3, nph=3)
        mode = PlaneWaveMode(.78, .002, np.zeros(3), e)
        full, _ = plane_wave_h([r], [mode], ncells=3, nph=3)
        np.testing.assert_allclose(full, H, atol=1e-13, rtol=0)

    def test_two_photon_recoil(self):
        # The two-photon block samples 2q, even when [2q] = -q on the k mesh.
        g = self.primitive
        q = np.array([1/3, 0., 0.])
        roots = [FiniteQTDA(g, Q, kernel="lda").solve(3) for Q in (q, -q, 0*q)]
        e = np.array([1., 0., 0.])
        mode = PlaneWaveMode(.78, .04, q, e, plane_wave_kinetic(g, q, e))
        for lmax in (None, 6):
            H, _ = plane_wave_h(roots, [mode], ncells=3, nph=2, rayleigh_lmax=lmax)
            rho = density_m(roots, 2*q, ncells=3, rayleigh_lmax=lmax)
            folded = density_m(roots, -q, ncells=3, rayleigh_lmax=lmax)
            self.assertGreater(np.max(abs(rho-folded)), .01)
            np.testing.assert_allclose(H[20:, :10], mode.a0**2/np.sqrt(2)*rho, atol=1e-14)

    def test_real_gamma_casida(self):
        w = np.array([.78, .68])
        lam = np.array([[.002, .001, 0.], [-.003, .001, 0.]])
        for kernel in ("rpa", "lda", "pbe"):
            g = h2(supercell=True, functional="pbe") if kernel == "pbe" else self.supercell
            sector = FiniteQTDA(g, [0, 0, 0], kernel=kernel)
            d, _ = optical_pairs(sector)
            om, E, P, C = dense_casida(sector, d, w, lam)
            nt = len(E)
            signed, bare = first_order(sector, d, w, lam)
            np.testing.assert_allclose(signed, np.r_[-om[::-1], om], atol=1e-10, rtol=0)
            # Static elimination cancels the dipole self-energy.
            V = C[:nt, nt:]
            np.testing.assert_allclose(C[:nt, :nt] - (V/w**2) @ V.conj().T, bare, atol=1e-10, rtol=0)
            # Rebuild the response in the complete bare-exciton basis.
            xi2, F = np.linalg.eigh(bare)
            xi = np.sqrt(xi2)
            gap = sector.gaps.ravel()/2
            dx = F.T @ (np.sqrt(gap[:, None])*d.real) / np.sqrt(xi[:, None])
            B = np.sqrt(2*xi[:, None])*(dx @ lam.T)
            CX = np.block([[np.diag(xi2)+B @ B.T, -B*w], [(-B*w).T, np.diag(w**2)]])
            np.testing.assert_allclose(np.linalg.eigvalsh(CX), om**2, atol=1e-10, rtol=0)
            Z = np.vstack([E, P])
            np.testing.assert_allclose(C @ Z, Z*om**2, atol=1e-10, rtol=0)
