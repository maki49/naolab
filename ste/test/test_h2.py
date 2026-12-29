"""SCF -> finite-Q TDA and DFPT -> STE. Only stable modes of the H2 fixture are used."""
from io import BytesIO
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ao.test.sampled import sample_psi
from periodic.mesh import k_partners
from dft import run_scf
from dfpt.ground import GroundState
from dfpt.run import calculate
from dfpt.second_order import FiniteDisplacements, calculate as two_phonon
from lr.excitons import ExcitonSector
from lr.finite_q import FiniteQTDA
from lr.periodic_orbitals import PeriodicOrbitals
from ste import carrier_densities, displacements_bohr, from_dfpt


class HydrogenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = Path(__file__).resolve().parents[2]/"lr-mbpt/examples/bse_h2"
        cls.state = run_scf(case, project_vxc=True)
        cls.g = PeriodicOrbitals.from_scf(cls.state)
        ground = cls.ground = GroundState.from_scf(cls.state)
        cls.data = [calculate(ground, q) for q in cls.g.k]
        cls.roots = [FiniteQTDA(cls.g, q).solve(3) for q in cls.g.k]

    def check_solution(self, roots, **options):
        model = from_dfpt(roots, reversed(self.data), skip_imaginary=True, **options)
        s = model.solve()
        self.assertLessEqual(s.residual_ry, 1e-10)
        gs, es = model.energy_surface(s.b, [0., 1.], nroots=2)
        np.testing.assert_allclose(gs, [0., s.distortion_ry], atol=1e-11)
        np.testing.assert_allclose(es[:, 0], [s.free_ry, s.energy_ry], atol=1e-10)
        cells = [[i, 0, 0] for i in range(3)]
        for density in carrier_densities(roots, s.a, cells):
            self.assertAlmostEqual(self.g.domain.sum(density.sum())*self.g.dv, 1., delta=5e-5)
        u = displacements_bohr(model, s.b, cells)
        # Check normalization and Ry/Ha conversion independently via the force constants.
        phase = np.exp(-2j*np.pi*(model.q @ np.array(cells).T))
        fourier = phase @ u.reshape(3, 6)/3
        elastic = sum(np.vdot(x, d["phi_used_Ry_per_bohr2"] @ x)
                      for x, d in zip(fourier, self.data))*3/2
        self.assertAlmostEqual(elastic, s.distortion_ry, delta=1e-9)
        return s

    def test_lda(self):
        s = self.check_solution(self.roots)
        self.assertAlmostEqual(s.energy_ry, 1.10070572, delta=2e-6)
        previous = self.check_solution(self.roots, interband_mixing=False)
        self.assertAlmostEqual(previous.energy_ry, 1.10053554, delta=2e-6)

    def test_moving_levels(self):
        from lr.kernel_motion import kernel_basis_response
        from scipy.constants import atomic_mass, electron_mass

        pulay = from_dfpt(self.roots, self.data, order=1, level=1, skip_imaginary=True)
        manual = [dict(d, g_Ry=d["g_pulay_Ry"]) for d in self.data]
        fixed = from_dfpt(self.roots, manual, skip_imaginary=True)
        np.testing.assert_array_equal(pulay.coupling_ry, fixed.coupling_ry)

        # Independent phonon phases at q and -q. The interaction must pick
        # up the same phase and zero-point amplitude as the one-body term.
        phase = np.exp(1j*np.random.default_rng(54).normal(size=pulay.phonon_ry.shape))
        data = [dict(d, eigenvectors=d["eigenvectors"]*p, g_pulay_Ry=d["g_pulay_Ry"]*p[:, None, None, None])
                for p, d in zip(phase, self.data)]
        model = from_dfpt(self.roots, reversed(data), order=1, level=2, interband_mixing=True,
                          skip_imaginary=True)
        if find_spec("stateid") and find_spec("spglib"):
            reduced = from_dfpt(self.roots, data, level=2, kernel_symmetry=True, skip_imaginary=True)
            np.testing.assert_allclose(reduced.coupling_ry, model.coupling_ry, atol=1.e-11, rtol=0)
        dk = kernel_basis_response(self.roots)
        one_body = from_dfpt(self.roots, self.data, level=1, interband_mixing=False, skip_imaginary=True)
        expected = one_body.coupling_ry.copy()
        mass = np.repeat(self.ground.masses, 3)*atomic_mass/electron_mass
        for i, nu in zip(*np.nonzero(pulay.phonon_ry)):
            u = pulay.eigenvectors[i, :, nu]/np.sqrt(mass*pulay.phonon_ry[i, nu])
            expected[i, nu] += np.einsum("a,aqmn->qmn", u, dk[i])
        self.assertGreater(np.max(abs(expected-one_body.coupling_ry)), 1.e-5)
        bare = from_dfpt(self.roots, self.data, level=2, interband_mixing=False, skip_imaginary=True)
        np.testing.assert_allclose(bare.coupling_ry, expected, atol=1.e-12)
        full = from_dfpt(self.roots, self.data, level=2, skip_imaginary=True)
        self.assertGreater(np.max(abs(full.coupling_ry-expected)), 1.e-5)
        # L1 and L2 use the same Pulay-corrected generator. At first order
        # their difference must contain only the kernel AO derivative.
        np.testing.assert_allclose(full.coupling_ry-pulay.coupling_ry,
                                   bare.coupling_ry-one_body.coupling_ry, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(model.coupling_ry, full.coupling_ry*phase[:, :, None, None, None], atol=1e-12)
        self.assertAlmostEqual(model.solve().energy_ry, self.check_solution(self.roots, level=2).energy_ry,
                               delta=1e-9)

    def test_coherent_carriers_against_sampled_bands(self):
        # A shifted, unordered k mesh. The two opposite Q sectors interfere
        # at half a reciprocal vector, even though that sector is absent.
        g = PeriodicOrbitals.from_scf(self.state)
        g.k = np.array([.125, -.375, -.125, .375])[:, None]*np.array([1., 0., 0.])
        g.weights = np.full(4, .25)
        rng = np.random.default_rng(375)
        g.c = rng.normal(size=(4, 2, 2))+1j*rng.normal(size=(4, 2, 2))
        cells = np.array([[-1, 0, 0], [0, 0, 0], [2, 0, 0]])
        a = np.array([[1j], [.5], [-.5j]])/np.sqrt(1.5)
        roots = []
        pairs = np.zeros((4, 4), complex)
        for i, qx in enumerate((.25, 0., -.25)):
            q = np.array([qx, 0., 0.])
            partner = k_partners(g.k, g.weights, q)
            x = rng.normal(size=4)+1j*rng.normal(size=4)
            x /= np.linalg.norm(x)
            channel = (0, slice(0, 1), slice(1, 2), x[None, :, None, None])
            roots.append(ExcitonSector(g, q, partner, np.ones(1), [channel]))
            pairs[np.arange(4), partner] = a[i, 0]*x
        electron, hole = carrier_densities(roots, a, cells)
        psi = sample_psi(g)
        for j, z in enumerate(np.exp(2j*np.pi*cells @ g.k.T)):
            e = (psi[:, :, 1].T*z) @ pairs.T
            h = (psi[:, :, 0].T*z).conj() @ pairs
            np.testing.assert_allclose(electron[j], (abs(e)**2).sum(axis=1)/len(roots), atol=1e-12, rtol=0)
            np.testing.assert_allclose(hole[j], (abs(h)**2).sum(axis=1)/len(roots), atol=1e-12, rtol=0)

    @unittest.skipUnless(find_spec("spglib"), "requires spglib for displaced symmetry")
    def test_pulay_projection(self):
        ground = self.ground
        roots = self.roots[:1]
        q = self.g.k[:1]
        response = calculate(ground, q[0], save_fields=True)
        opts = dict(step=.0005, scf_tol=1e-13, symmetry_directions=True, scf_symmetry=True)
        with TemporaryDirectory() as cache:
            full = two_phonon(ground, [response], vertex="transport", **opts)
            ref = from_dfpt(roots, [response], order=2, level=1, second_order=full, skip_imaginary=True)
            with self.assertRaisesRegex(ValueError, "requires STE level 1"):
                from_dfpt(roots, [response], second_order=full)
            without = dict(response)
            del without["g_pulay_Ry"], without["D_pulay_Ry_per_bohr"]
            with self.assertRaisesRegex(ValueError, "g_pulay_Ry"):
                from_dfpt(roots, [without], level=1, second_order=full, skip_imaginary=True)
            fixed = FiniteDisplacements(ground, q, cache_dir=cache, **opts)
            with self.assertRaisesRegex(ValueError, "requires STE level 0"):
                from_dfpt(roots, [response], level=1, second_order=fixed)
            fixed.populate_cache()
            fd = FiniteDisplacements(ground, q, vertex="corrected", cache_dir=cache, **opts)
            with patch.object(fd, "cartesian", side_effect=AssertionError("Full electronic Hessian")):
                direct = from_dfpt(roots, [without], level=1, second_order=fd, skip_imaginary=True)
                moving = from_dfpt(roots, [without], order=2, level=2, second_order=fd, skip_imaginary=True)
                disabled = from_dfpt(roots, [without], level=2, second_order=fd, interband_mixing=False,
                                     skip_imaginary=True)
            self.assertEqual(fd.scf_count, 0)
        linear = from_dfpt(roots, [response], level=1, skip_imaginary=True)
        np.testing.assert_allclose(direct.coupling_ry, linear.coupling_ry, atol=1e-11)
        np.testing.assert_allclose(direct.coupling_ry, ref.coupling_ry, atol=1e-11)
        archived = from_dfpt(roots, [response], level=2, second_order=full, skip_imaginary=True)
        if find_spec("stateid"):
            reduced = from_dfpt(roots, [response], level=2, second_order=full,
                                kernel_symmetry=True, skip_imaginary=True)
            np.testing.assert_allclose(reduced.quadratic_ry, archived.quadratic_ry, atol=1.e-10, rtol=0.)
            reduced = from_dfpt(roots, [response], level=1, second_order=full,
                                kernel_symmetry=True, skip_imaginary=True)
            np.testing.assert_allclose(reduced.quadratic_ry, ref.quadratic_ry, atol=1.e-10, rtol=0.)
        first = from_dfpt(roots, [response], level=2, skip_imaginary=True)
        np.testing.assert_allclose(moving.coupling_ry, first.coupling_ry, atol=1.e-11)
        np.testing.assert_allclose(archived.quadratic_ry, moving.quadratic_ry, atol=1.e-7, rtol=0.)
        from dfpt.phonons import zero_point_displacements
        from lr.kernel_hessian import kernel_basis_hessian
        z = zero_point_displacements(response["masses_u"], response["omega2_au"][None],
                                     response["eigenvectors"][None], response["valid_mode"][None])[0]
        correction = .5*np.einsum("ia,jb,ijmn->abmn", z, z, kernel_basis_hessian(roots)[0, 0, :, :, 0])
        self.assertGreater(np.max(abs(correction)), 1.e-6)
        bare = [from_dfpt(roots, [response], level=level, second_order=full, interband_mixing=False,
                          skip_imaginary=True)
                for level in (1, 2)]
        np.testing.assert_allclose(disabled.coupling_ry, bare[1].coupling_ry, atol=1.e-11)
        np.testing.assert_allclose(disabled.quadratic_ry, bare[1].quadratic_ry, atol=1.e-7, rtol=0.)
        np.testing.assert_allclose((bare[1].quadratic_ry-bare[0].quadratic_ry)[0, 0, :, :, 0],
                                   correction, atol=1.e-11)
        changed = (moving.quadratic_ry-direct.quadratic_ry)[0, 0, :, :, 0]
        self.assertGreater(np.max(abs(changed-correction)), 1.e-7)
        self.assertGreater(np.max(abs(ref.quadratic_ry)), 1e-6)
        np.testing.assert_allclose(direct.quadratic_ry, ref.quadratic_ry, atol=1e-7, rtol=0)

    def test_separate_transport(self):
        """Rediagonalized, displaced SCFs. No analytic rotation in the reference."""
        from scipy.linalg import polar
        from dfpt.pulay import cross_overlap
        from lr.excitons import ExcitonBasis
        from ste.src.interband import Interband

        fd = FiniteDisplacements(self.ground, self.g.k, step=.0005, scf_tol=1.e-13, vertex="transport")
        frame = fd.frame
        full = frame.transported
        separate = []

        def compare(state, sites, order):
            _, cross = cross_overlap(fd.sc, sites, range(len(sites)))
            overlap = state["coefficients"][:, order].conj().swapaxes(1, 2) @ cross @ frame.c
            op = np.zeros_like(overlap)
            # Displaced bands ordered by energy, equilibrium columns by (k,band).
            for s, rows in enumerate((slice(0, 3), slice(3, 6))):
                w = polar(overlap[0, rows, s::2])[0]
                energy = state["eigenvalues_Ry"][0, rows]
                op[0, s::2, s::2] = w.conj().T @ (energy[:, None]*w)
            separate.append(frame.blocks(op))
            return full(state, sites, order)

        # Move only atom 0 in cell 0, a coherent sum over all three q.
        with patch.object(frame, "transported", side_effect=compare):
            h, _ = fd.derivative(0, 0, 0)
        ref = (separate[1]+separate[2]-2*separate[0])/fd.step**2
        mixing = Interband(ExcitonBasis(self.roots))
        for i, d in enumerate(self.data):
            mixing.add(i, d["D_pulay_Ry_per_bohr"][0, 0][None]/3, [True])
        correction = np.zeros((3, 3, 1, 1, 3, 3, 3), complex)
        mixing.accumulate(correction)
        self.assertGreater(np.max(abs(correction)), 1.e-5)
        for t in range(3):
            # frame.blocks carries a factor N. The Taylor coefficient is half
            # the curvature. All pairs with q+p=t contribute to this block.
            block = correction[mixing.plus == t].sum(axis=0)[0, 0]
            expected = mixing.project(t, (ref[t]-h[t])/6)
            np.testing.assert_allclose(block, expected, atol=2.e-7, rtol=0)

    def test_project_before_fourier(self):
        # A real potential with a mixed derivative between adjacent cells.
        # Keep the two bands distinct so the electron and hole do not cancel.
        def potential(fd, u):
            x = u[:, 0, 0]
            y = np.roll(u[:, 1, 0], -1)
            local = fd.phase.conj() @ (x**2 + 2*x*y)
            return local[:, None, None, None]*np.tile(np.diag([-.4, .7]), (len(self.g.k), 1, 1))

        rng = np.random.default_rng(57)
        data = []
        for d in self.data:
            phase = np.exp(1j*rng.normal(size=len(d["omega2_au"])))
            data.append(dict(d, eigenvectors=d["eigenvectors"]*phase,
                             g_Ry=d["g_Ry"]*phase[:, None, None, None]))
        fd = FiniteDisplacements(self.ground, self.g.k[[1, 2, 0]])
        with patch.object(FiniteDisplacements, "potential_change", potential):
            with patch.object(fd, "cartesian", side_effect=AssertionError("Full electronic Hessian")):
                direct = from_dfpt(self.roots, reversed(data), order=2, level=0, second_order=fd,
                                   skip_imaginary=True)
                disabled = from_dfpt(self.roots, data, second_order=fd, interband_mixing=False,
                                     skip_imaginary=True)
            full = two_phonon(self.ground, [data[2], data[0], data[1]])
        with BytesIO() as buffer:
            np.savez(buffer, **full)
            buffer.seek(0)
            with np.load(buffer) as saved:
                ref = from_dfpt(self.roots, data, second_order=saved, skip_imaginary=True)
                # One band in each sector. Removing the two off-diagonal
                # elements of D1 independently suppresses the mixing term.
                diagonal = [dict(d, g_Ry=d["g_Ry"]*np.eye(2)) for d in data]
                bare = from_dfpt(self.roots, diagonal, second_order=saved, skip_imaginary=True)
        np.testing.assert_allclose(disabled.quadratic_ry, bare.quadratic_ry, atol=1e-13, rtol=0)
        self.assertGreater(np.max(abs(direct.quadratic_ry-disabled.quadratic_ry)), 1e-7)
        self.assertGreater(np.max(abs(ref.quadratic_ry)), 1e-5)
        np.testing.assert_allclose(direct.quadratic_ry, ref.quadratic_ry, atol=1e-13, rtol=0)
        with self.assertRaisesRegex(ValueError, "exchange fraction"):
            from_dfpt(self.roots, [dict(data[0], exx_alpha=.25)], second_order=fd)
        with patch.object(self.ground, "c", -self.ground.c), self.assertRaisesRegex(ValueError, "wavefunctions"):
            from_dfpt(self.roots, data, second_order=fd)
        self.assertEqual(fd.scf_count, 0)

    def test_bse(self):
        try:
            from pylri import mbpt
        except ImportError:
            self.skipTest("Optional pylri.mbpt extension unavailable")
        if self.g.comm.size != 1 or not hasattr(mbpt, "bse_kernels"):
            self.skipTest("Requires single-rank LibBSE")
        from lr.bse import GWScreening
        gw = GWScreening(self.state)
        qp = gw.g0w0()["qp"]
        roots = [ExcitonSector.from_bse(self.g, gw.solve(qp, q, tda=True), 3) for q in self.g.k]
        previous = self.check_solution(roots, interband_mixing=False, screening=gw)
        self.assertAlmostEqual(previous.energy_ry, 1.39545654, delta=5e-5)
        s = self.check_solution(roots, screening=gw)
        self.assertGreater(abs(s.energy_ry-previous.energy_ry), 1e-6)
        moving = self.check_solution(roots, level=2, screening=gw)
        self.assertGreater(abs(moving.energy_ry-s.energy_ry), 1e-5)
        for level in (0, 1, 2):
            with self.assertRaisesRegex(ValueError, "GWScreening"):
                from_dfpt(roots, self.data, level=level, skip_imaginary=True)

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "order 1 or 2"):
            from_dfpt(self.roots, self.data, order=3)
        with self.assertRaisesRegex(ValueError, "requires second_order"):
            from_dfpt(self.roots, self.data, order=2, level=1)
        with self.assertRaisesRegex(ValueError, "cannot use second_order"):
            from_dfpt(self.roots, self.data, order=1, second_order={})
        with self.assertRaisesRegex(ValueError, "level"):
            from_dfpt(self.roots, self.data, level=3)
        with self.assertRaisesRegex(ValueError, "without BSE screening"):
            from_dfpt(self.roots, self.data, screening=object(), skip_imaginary=True)
        with self.assertRaisesRegex(ValueError, "requires STE level 0"):
            from_dfpt(self.roots, self.data, level=2, second_order={})
        with self.assertRaisesRegex(ValueError, "g_pulay_Ry"):
            old = {k: v for k, v in self.data[0].items() if k != "g_pulay_Ry"}
            from_dfpt(self.roots, [old], level=2, skip_imaginary=True)
        with self.assertRaisesRegex(ValueError, "Imaginary"):
            from_dfpt(self.roots, self.data)
        with self.assertRaisesRegex(ValueError, "Missing"):
            from_dfpt(self.roots, self.data[:1], skip_imaginary=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            from_dfpt(self.roots, [self.data[0]]*2, skip_imaginary=True)
        with self.assertRaisesRegex(ValueError, "disagree"):
            from_dfpt(self.roots, [dict(self.data[0], k=self.g.k[::-1])])
