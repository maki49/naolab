"""Closed-shell PBE0 DFPT on the three-point H2 mesh."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dfpt.ground import GroundState
from dfpt.phonons import ForceResponse
from dfpt.response import WaveVector
from dft import run_scf


EXAMPLE = Path(__file__).resolve().parents[1]/"examples/h2-ddh"


@unittest.skipUnless(find_spec("pylri") and find_spec("pyabacus.ModuleRI"), "needs RI exchange")
class HybridResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = run_scf(EXAMPLE)
        cls.g = GroundState.from_scf(cls.state)

    def test_replay_and_exchange_action(self):
        g = self.g
        self.assertLess(g.ks_error, 1e-9)
        ex = .5*np.einsum("k,kab,kba", g.weights, g.p, g.fock)
        self.assertAlmostEqual(ex, self.state["exx_Ry"], places=10)
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            GroundState.from_scf(dict(self.state, exx_fock_alpha=.25))
        q = np.array([1/3, 0., 0.])
        plus, minus = WaveVector(g, q), WaveVector(g, -q)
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


if __name__ == "__main__":
    unittest.main()
