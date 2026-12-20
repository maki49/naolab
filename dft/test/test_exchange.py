"""Periodic HF and hybrid ground states. Requires pylri for the SCF checks."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ao.ri import density_blocks, product_mesh
from dft import run_scf
from dft.test.verify_scf import prepare


class ExchangeTest(unittest.TestCase):
    def test_shifted_k(self):
        points = np.array([[.25, 0, 0], [-.25, 0, 0]])
        n, shift = product_mesh(points, [.5, .5])
        p = np.array([[[1+2j]], [[1-2j]]])
        blocks = dict(density_blocks(p, points, n*(1+shift), [0, 1], range(1)))
        np.testing.assert_allclose([b.item() for b in blocks.values()], [1, 2, -1, -2])

    @unittest.skipUnless(find_spec("pylri"), "requires pylri")
    def test_hse(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"hse"
            prepare(case, "hse", forces=True)
            state = run_scf(case, project_vxc=True)
            self.assertTrue(state["converged"])
            self.assertAlmostEqual(state["energy_Ry"], -2.3878788687, delta=1e-6)
            self.assertAlmostEqual(state["exx_Ry"], -.308025459, delta=1e-7)
            self.assertEqual(state["vxc_Ry"].shape, state["eigenvalues_Ry"].shape)
            path = case/"STRU"
            initial = path.read_text()

            def energy(dx):
                path.write_text(initial.replace("4.96", str(4.96+dx)))
                return run_scf(case, forces=False)["energy_Ry"]

            step = 1e-4
            force = (energy(-step)-energy(step))/(2*step)
            self.assertAlmostEqual(state["forces_Ry_per_bohr"][1, 0], force, delta=1e-5)
