"""Closed-shell PBE0 DFPT on the three-point H2 mesh."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dfpt.ground import GroundState
from dfpt.phonons import ForceResponse
from dfpt.response import WaveVector
from dfpt.second_order import FiniteDisplacements, calculate
from dft import run_scf


EXAMPLE = Path(__file__).resolve().parents[1]/"examples/h2-ddh"


@unittest.skipUnless(find_spec("pylri") and find_spec("pyabacus.ModuleRI"), "needs RI exchange")
class HybridResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = run_scf(EXAMPLE)
        cls.g = GroundState.from_scf(cls.state)

    def test_low_rank_exchange_on_displaced_and_induced_densities(self):
        g = GroundState.from_scf(self.state, low_rank_exchange="all")
        np.testing.assert_allclose(g.fock, self.g.fock, atol=1.e-12)
        rng = np.random.default_rng(419)
        trial = rng.normal(size=g.p.shape)+1j*rng.normal(size=g.p.shape)
        for q in ([0., 0., 0.], [1/3, 0., 0.]):
            ref = WaveVector(self.g, q)
            new = WaveVector(g, q)
            with patch.object(new.exchange, "fold", side_effect=AssertionError("folded GMRES probe")):
                np.testing.assert_allclose(new.exchange.induced(trial), ref.exchange.induced(trial), atol=1.e-11)
            for a, b in zip(new.exchange.explicit(0, 0), ref.exchange.explicit(0, 0)):
                np.testing.assert_allclose(a, b, atol=1.e-11)
            x = ref.solve(0, 0)
            expected = ForceResponse(ref).column(0, 0, x, .001)
            with patch("dfpt.exchange.Fock._operator", side_effect=AssertionError("native contraction")):
                y = new.solve(0, 0)
                np.testing.assert_allclose(y.D, x.D, atol=1.e-10)
                np.testing.assert_allclose(ForceResponse(new).column(0, 0, y, .001), expected, atol=1.e-9)
                force = ForceResponse(WaveVector(g, q, low_rank_exchange="force"))
                np.testing.assert_allclose(force.column(0, 0, x, .001), expected, atol=1.e-9)

    def test_low_rank_displaced_potential(self):
        q = [[0., 0., 0.]]
        g = GroundState.from_scf(self.state, low_rank_exchange="all")
        fd = FiniteDisplacements(g, q)
        u = np.zeros_like(fd.sites)
        u[0, 0, 0] = .003
        expected = FiniteDisplacements(self.g, q).potential_change(u)
        with patch("dft.src.exchange.Fock.blocks", side_effect=AssertionError("native exchange")):
            np.testing.assert_allclose(fd.potential_change(u), expected, atol=1.e-11, rtol=0.)

    def test_replay_and_exchange_action(self):
        g = self.g
        self.assertLess(g.ks_error, 1e-9)
        ex = .5*np.einsum("k,kab,kba", g.weights, g.p, g.fock)
        self.assertAlmostEqual(ex, self.state["exx_Ry"], places=10)
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            GroundState.from_scf(dict(self.state, exx_fock_alpha=.25))
        q = np.array([1/3, 0., 0.])
        plus, minus = WaveVector(g, q), WaveVector(g, -q)
        self.assertFalse(plus.real_gmres)
        x = plus.solve(1, 0, tol=1e-10)
        y = minus.solve(1, 0, tol=1e-10)
        for name in ("dp", "dw", "D"):
            np.testing.assert_allclose(getattr(x, name)[minus.partner],
                                       getattr(y, name).conj().swapaxes(-1, -2), atol=1e-10, rtol=0)
        # Arbitrary Krylov vectors lack the time-reversal symmetry of a solution.
        a = np.random.default_rng(31).normal(size=g.p.shape)
        induced = plus.exchange.induced
        np.testing.assert_allclose(induced(1j*a), 1j*induced(a), atol=1e-12)

    def test_gamma_with_unfolded_electronic_mesh(self):
        # Keep all three k points in the force and exchange contractions.
        g = self.g
        wave = WaveVector(g, [0., 0., 0.])
        x = wave.solve(0, 0, tol=1e-11)
        h = 2e-5  # stay below the PBE gradient switch at the bond midpoint
        column = ForceResponse(wave).column(0, 0, x, h)
        results = []
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            inp = (EXAMPLE/"INPUT").read_text().replace("../../../tests/PP_ORB", str(g.upf[0].parent))
            (case/"INPUT").write_text(inp)
            (case/"KPT").write_bytes((EXAMPLE/"KPT").read_bytes())
            for sign in (1, -1):
                s = (EXAMPLE/"STRU").read_text().replace("3.239579014303", str(g.sites[0, 0]+sign*h))
                (case/"STRU").write_text(s)
                state = run_scf(case, forces=True)
                shifted = GroundState.from_scf(state)
                results.append((shifted.p, shifted.w, shifted.rho, shifted.v, -state["forces_Ry_per_bohr"].ravel()))
        for name, actual, a, b, tol in zip(("dp", "dw", "density", "field", "phi"),
                (x.dp, x.dw, x.density, x.field, column), *results, (1e-6, 1e-6, 1e-6, 2e-5, 1e-6)):
            np.testing.assert_allclose(actual, (a-b)/(2*h), atol=tol, rtol=0, err_msg=name)

    def test_displaced_fock_on_finer_electronic_mesh(self):
        # Four electronic points fold to two, even for the zone-edge phonon.
        # Use an off-grid midpoint as in the native verification.
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            inp = (EXAMPLE/"INPUT").read_text().replace("../../../tests/PP_ORB", str(self.g.upf[0].parent))
            (case/"INPUT").write_text(inp)
            (case/"KPT").write_text("K_POINTS\n0\nGamma\n4 1 1 0 0 0\n")
            s = (EXAMPLE/"STRU").read_text()
            for x in ("3.239579014303", "4.760420985697"):
                s = s.replace(x, f"{float(x)+8/(2*36):.12f}")
            (case/"STRU").write_text(s)
            g = GroundState.from_scf(run_scf(case))
        q = g.k[[2, 0]]
        fd = FiniteDisplacements(g, q, step=.0005, scf_tol=1e-13)
        second, first = fd.derivative(0, 0, 0)
        for i, point in enumerate(q):
            wave = WaveVector(g, point)
            self.assertTrue(wave.real_gmres)
            exchange = wave.exchange
            with patch.object(exchange, "real_induced", wraps=exchange.real_induced) as apply:
                actual = wave.solve(0, 0, tol=1e-11)
            # One action per Krylov vector and one final check. Repeated residual
            # checks and assembly must reuse the previous exchange.
            self.assertEqual(apply.call_count, actual.iterations+1)
            low = WaveVector(g, point, low_rank_exchange="all").solve(0, 0, tol=1e-11)
            np.testing.assert_allclose(low.D, actual.D, atol=1.e-10, rtol=0.)
            reference = WaveVector(g, point, real_gmres=False).solve(0, 0, tol=1e-11)
            for name in ("dp", "dw", "density", "field", "D"):
                np.testing.assert_allclose(getattr(actual, name), getattr(reference, name), atol=1e-10, rtol=0)
            np.testing.assert_allclose(first[i], actual.D, atol=5e-7, rtol=0)
            reverse = second[i, fd.partner[i]].conj().swapaxes(-1, -2)
            np.testing.assert_allclose(second[i], reverse, atol=2e-8, rtol=0)
        self.assertGreater(np.max(abs(second)), 1.)
        # Moving the equivalent atom in cell 1 flips the zone-edge block.
        u = np.zeros_like(fd.sites)
        u[1, 0, 0] = fd.step
        expected = fd.step*first + .5*fd.step**2*second
        np.testing.assert_allclose(fd.potential_change(u), fd.phase[:, 1, None, None, None]*expected,
                                   rtol=0, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "exchange fraction"):
            calculate(g, [dict(q=point, exx_alpha=.25) for point in q])


if __name__ == "__main__":
    unittest.main()
