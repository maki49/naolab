"""Check directed and mixed Gamma contractions independently of a ground-state file."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ao.domain import GammaGridDomain
from lr.gamma_exchange import GammaExchange, transition_field


@unittest.skipUnless(find_spec("pylri"), "requires LibRI")
class GammaFactors(unittest.TestCase):
    def test_transition_and_relaxed_force(self):
        from pylri import RIExchange

        rng = np.random.default_rng(294)
        counts = [2, 1]
        system = SimpleNamespace(grid=None, domain=GammaGridDomain((4, 4, 4)), nao_per_atom=counts,
                                 c_threshold=.1, v_threshold=.1,
                                 input=dict(exx_c_grad_threshold=.1, exx_v_grad_threshold=.1))
        sites = [[0., 0., 0.], [1., 1., 0.]]
        cs, vs, dc, dv = {}, {}, {}, {}
        for i, j in np.ndindex(2, 2):
            key = i, j, (0, 0, 0)
            cs[key] = rng.normal(size=(1, counts[i], counts[j]))
            if i == j:
                cs[key] += cs[key].swapaxes(1, 2)
            vs[key] = np.array([[1. if i == j else .07]])
            if i != j:
                # Both V and dV exceed the threshold only after period folding.
                dc[key] = rng.normal(size=cs[key].shape)
                dv[key] = (j-i)*vs[key]
                image = i, j, (j-i, 0, 0)
                for blocks in (cs, vs, dc, dv):
                    blocks[image] = blocks[key].copy()
        dcs, dvs = (dc,)*3, (dv,)*3
        native = RIExchange(6*np.eye(3), sites, counts, cs, vs, c_threshold=.1, v_threshold=.1)
        native.set_derivatives(dcs, dvs, c_threshold=.1, v_threshold=.1)
        low = GammaExchange(system, cs, vs, dcs, dvs)
        relaxed = np.diag([-1., 2., 0.])
        for n in (1, 2):
            occ, virt = np.split(rng.normal(size=(3, 3)), [n], axis=1)
            x = rng.normal(size=(n, 3-n))
            p = occ @ x @ virt.T
            expected = native.apply_exchange(p)
            np.testing.assert_allclose(low.apply_exchange(p), expected, atol=2.e-12)
            with patch("lr.gamma_exchange.factor_density", side_effect=AssertionError):
                np.testing.assert_allclose(transition_field(low, p, occ, x, virt), expected, atol=2.e-12)
            for left in (p, relaxed):
                np.testing.assert_allclose(low.exchange_force(left, p), native.exchange_force(left, p),
                                           atol=2.e-11, rtol=0.)


if __name__ == "__main__":
    unittest.main()
