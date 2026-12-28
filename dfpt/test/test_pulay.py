"""Pulay Hessians by direct transport and by post-correcting fixed-endpoint caches."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dft import run_scf
from dfpt.ground import GroundState
from dfpt.pulay import pulay_modes, transport_hamiltonian
from dfpt.response import WaveVector
from dfpt.test.pulay_reference import GeometryCorrection
from dfpt.run import calculate_many
from dfpt.second_order import FiniteDisplacements


class PulayTransport(unittest.TestCase):
    def test_degenerate_displaced_gauge(self):
        rng = np.random.default_rng(42)

        def random(n):
            return rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))

        # A projected frame may have non-unit singular values. Polar alignment
        # must be invariant to phases, degeneracy rotations and permutations.
        m = random(4)/8
        energies = np.array([-2., .3, .3, 2.])
        h = transport_hamiltonian(m, energies)
        v = np.diag(np.exp(1j*rng.normal(size=4)))
        v[1:3, 1:3] = np.linalg.qr(random(2))[0]
        perm = [2, 3, 1, 0]
        actual = transport_hamiltonian((v @ m)[perm], energies[perm])
        np.testing.assert_allclose(actual, h, atol=1e-13)
        np.testing.assert_allclose(np.linalg.eigvalsh(h), energies, atol=1e-13)
        with self.assertRaisesRegex(ValueError, "all folded bands"):
            transport_hamiltonian(m[:2], energies[:2])
        with self.assertRaisesRegex(ValueError, "Singular"):
            transport_hamiltonian(np.zeros_like(m), energies)

    @unittest.skipUnless(find_spec("spglib"), "requires spglib for stars")
    def test_finite_q_fields_and_mixed_derivative(self):
        case = Path(__file__).resolve().parents[2]/"lr-mbpt/examples/bse_h2"
        g = GroundState.from_scf(run_scf(case))
        points = g.k[[1, 0, 2]]
        responses = list(calculate_many(g, points, symmetry=True, save_fields=True, tol=1e-10))
        for d in responses:
            np.testing.assert_allclose(pulay_modes(g, d), d["g_pulay_Ry"], atol=2e-10)
            # Includes the non-representative -q and a nonzero cross-cell phase.
            wave = WaveVector(g, d["q"])
            for atom, axis in [(0, 0), (1, 0), (1, 2)]:
                expected = wave.solve(atom, axis, tol=1e-10).field
                np.testing.assert_allclose(d["field_Ry_per_bohr"][atom, axis], expected, atol=2e-8)
        with TemporaryDirectory() as tmp:
            opts = dict(step=.001, scf_tol=1e-13, cache_dir=tmp, symmetry=True)
            pair = (1, 0, 3)
            fixed = FiniteDisplacements(g, points, **opts)
            original, _ = fixed.derivative(*pair)
            direct = FiniteDisplacements(g, points, vertex="transport", **opts)
            target, _ = direct.derivative(*pair)
            self.assertNotEqual(fixed.cache.path, direct.cache.path)
            self.assertGreater(np.max(abs(target-original)), 1e-3)
            # Reorder transfers both when restoring the sums and on reading
            # the transport reference for a subsequent displacement.
            order = [2, 0, 1]
            replay = FiniteDisplacements(g, points[order], vertex="transport", **opts)
            np.testing.assert_allclose(replay.derivative(*pair)[0], target[order], atol=1e-13)
            np.testing.assert_allclose(replay.cache.load_reference()[0], direct._undistorted[0][order])
            self.assertEqual(replay.scf_count, 0)
            fd = FiniteDisplacements(g, points[order], vertex="corrected", **opts)
            self.assertEqual(fd.cache.path, fixed.cache.path)
            with self.assertRaisesRegex(ValueError, "save-fields"):
                fd.derivative(*pair)
            with self.assertRaisesRegex(ValueError, "FFT mesh"):
                fd.check_response(0, dict(responses[2], fft_mesh=(1, 1, 1)))
            for i, j in enumerate(order):
                fd.check_response(i, responses[j])
            with patch("dfpt.second_order.run_scf", side_effect=AssertionError("repeat SCF")):
                result, _ = fd.derivative(*pair)
            self.assertGreater(fd.cached_samples, 0)
            check = GeometryCorrection(fd.sc, fd.partner, fd.phase)
            check.fields = fd.correction.fields
            expected, _ = check.derivative(*pair)
            np.testing.assert_allclose(result-original[order], expected, atol=5e-6, rtol=0)
            np.testing.assert_allclose(result, target[order], atol=6e-6, rtol=0)
            np.testing.assert_array_equal(fixed.derivative(*pair)[0], original)

    @unittest.skipUnless(find_spec("pylri") and find_spec("pyabacus.ModuleRI"), "needs RI exchange")
    def test_ddh_pulay_and_curvature(self):
        example = Path(__file__).resolve().parents[1]/"examples/h2-ddh"
        # Half a grid spacing avoids the PBE gradient switch at the midpoint.
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            assets = example.parents[2]/"tests/PP_ORB"
            text = (example/"INPUT").read_text().replace("../../../tests/PP_ORB", str(assets))
            (case/"INPUT").write_text(text.replace("1e-12", "1e-13"))
            (case/"KPT").write_bytes((example/"KPT").read_bytes())
            text = (example/"STRU").read_text()
            for x in ("3.239579014303", "4.760420985697"):
                text = text.replace(x, str(float(x)+8/(2*36)))
            (case/"STRU").write_text(text)
            g = GroundState.from_scf(run_scf(case))
        q = np.zeros((1, 3))
        response = WaveVector(g, q[0]).solve(0, 0, tol=1.e-11)
        opts = dict(step=.0005, scf_tol=1.e-13)
        direct = FiniteDisplacements(g, q, vertex="transport", **opts)
        levels = []

        def trace(*args, **kwargs):
            state = run_scf(*args, **kwargs)
            levels.append(state["eigenvalues_Ry"][0, 0])
            return state

        with patch("dfpt.second_order.run_scf", trace):
            second, first = direct.derivative(0, 0, 0)
        np.testing.assert_allclose(first[0], response.D_pulay, atol=5e-7, rtol=0)
        curvature = (levels[1]+levels[2]-2*levels[0])/direct.step**2
        mixing = 2*abs(response.D_pulay[0, 0, 1])**2/(g.e[0, 0]-g.e[0, 1])
        self.assertAlmostEqual(second[0, 0, 0, 0].real, curvature-mixing, delta=1.e-6)
        corrected = FiniteDisplacements(g, q, vertex="corrected", **opts)
        fields = np.zeros((2, 3, response.field.size), complex)
        fields[0, 0] = response.field
        corrected.correction.set_field(0, fields)
        h, d = corrected.derivative(0, 0, 0)
        check = GeometryCorrection(corrected.sc, corrected.partner, corrected.phase)
        check.fields = corrected.correction.fields
        # A clamped radial spline extended through R=0 can contain |R|^3.
        # Its contribution to a diagonal second difference is linear in step.
        exact, slope = corrected.correction.derivative(0, 0, 0)
        coarse, fd_slope = check.derivative(0, 0, 0, opts["step"])
        fine, _ = check.derivative(0, 0, 0, opts["step"]/2)
        self.assertLess(np.max(abs(fine-exact)), .65*np.max(abs(coarse-exact)))
        np.testing.assert_allclose(2*fine-coarse, exact, atol=1.5e-6, rtol=0)
        np.testing.assert_allclose(slope, fd_slope, atol=5e-7, rtol=0)
        np.testing.assert_allclose(d, first, atol=5e-7, rtol=0)
        # Compare at equal stencil order and also extrapolate the independent
        # transported SCF minus fixed SCF difference toward the analytic limit.
        np.testing.assert_allclose(h-exact+coarse, second, atol=4e-6, rtol=0)
        opts["step"] *= .5
        small = FiniteDisplacements(g, q, vertex="transport", **opts).derivative(0, 0, 0)[0]
        fixed = FiniteDisplacements(g, q, **opts).derivative(0, 0, 0)[0]
        error, half_error = second-h, small-fixed-exact
        self.assertLess(np.max(abs(half_error)), .75*np.max(abs(error)))
        # Two independent SCFs at half step also amplify their residuals by four.
        np.testing.assert_allclose(2*half_error, error, atol=5e-6, rtol=0)

    def test_sparse_ao_columns_on_finer_k_mesh(self):
        # A skew bond, p orbitals, nonzero mixed axes and two folded k groups.
        example = Path(__file__).resolve().parents[2]/"lr-mbpt/examples/bse_h2"
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            assets = example.parents[2]/"tests/PP_ORB"
            text = (example/"INPUT").read_text().replace("../../../tests/PP_ORB", str(assets))
            (case/"INPUT").write_text(text.replace("nbands 2", "nbands 10"))
            (case/"KPT").write_text("K_POINTS\n0\nGamma\n4 1 1 0 0 0\n")
            text = (example/"STRU").read_text().replace("1s.orb", "2s1p.orb")
            text = text.replace("303 4.0 4.0", "303 3.902 4.147").replace("697 4.0 4.0", "697 4.215 3.975")
            (case/"STRU").write_text(text)
            g = GroundState.from_scf(run_scf(case))
        fd = FiniteDisplacements(g, g.k[[2, 0]], vertex="corrected")
        check = GeometryCorrection(fd.sc, fd.partner, fd.phase)
        rng = np.random.default_rng(1)
        for i in range(2):
            fields = rng.standard_normal((2, 3, np.prod(g.mesh)))
            fd.correction.set_field(i, fields)
            check.set_field(i, fields)
        for pair in [(1, 0, 4), (0, 0, 1), (0, 2, 5)]:
            exact = fd.correction.derivative(*pair)[0]
            numerical = check.derivative(*pair, step=.0005)[0]
            self.assertGreater(np.max(abs(exact)), .01)
            np.testing.assert_allclose(exact, numerical, atol=3.e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
