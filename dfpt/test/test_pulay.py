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
from dfpt.run import calculate_many
from dfpt.second_order import FiniteDisplacements


class PulayTransport(unittest.TestCase):
    def test_degenerate_displaced_gauge(self):
        rng = np.random.default_rng(42)
        random = lambda n: rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))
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
        corrected = FiniteDisplacements(g, q, vertex="corrected", pulay_step=.0005, **opts)
        fields = np.zeros((2, 3, response.field.size), complex)
        fields[0, 0] = response.field
        corrected.correction.set_field(0, fields)
        h, d = corrected.derivative(0, 0, 0)
        np.testing.assert_allclose(d, first, atol=5e-7, rtol=0)
        np.testing.assert_allclose(h, second, atol=4e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
