"""Spinor AO conventions, noncollinear XC and self-consistent SOC checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ao.spinor import angular_projector
from periodic.bloch import FourierGrid
from xc.fields import SpinorXC
from dft import run_scf
from dft.src.inputs import System
from dft.test.verify_scf import prepare


class SpinorTest(unittest.TestCase):
    def test_j_projectors(self):
        for l in range(4):
            plus = angular_projector(l, l+.5)
            self.assertAlmostEqual(np.trace(plus).real, 2*l+2)
            np.testing.assert_allclose(plus, plus.conj().T, atol=1e-14)
            np.testing.assert_allclose(plus @ plus, plus, atol=1e-14)
            if l:
                minus = angular_projector(l, l-.5)
                np.testing.assert_allclose(plus+minus, np.eye(4*l+2), atol=1e-14)
        with self.assertRaises(ValueError):
            angular_projector(1, 2.5)

    def test_magnetic_xc(self):
        fft = FourierGrid((8,)*3, np.eye(3)*5, 12., np.zeros(3))
        rng = np.random.default_rng(42)
        rho = rng.uniform(-.02, .02, (4, 8, 8, 8))
        rho[0] += .15
        delta = rng.normal(size=rho.shape)
        for name in ("lda", "pbe"):
            def energy(fields):
                return np.sum((fields[0]+.01)*SpinorXC(fields, .01, fft, name).eps)
            step = 1e-6
            de = (energy(rho+step*delta)-energy(rho-step*delta))/(2*step)
            v = SpinorXC(rho, .01, fft, name).v
            self.assertAlmostEqual(de, np.sum(delta*v), delta=2e-7)

    def test_rotated_open_shell(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"h3"
            prepare(case, "h3-y")
            state = run_scf(case, forces=True)
            self.assertTrue(state["converged"])
            np.testing.assert_allclose(state["magnetization"], [0, 1, 0], atol=2e-6)
            self.assertAlmostEqual(state["energy_Ry"], -3.19352311, delta=1e-7)
            path = case/"STRU"
            path.write_text(path.read_text().replace(" angle1 90 angle2 90", "").replace("mag 0 1 0", "mag 1"))
            z = run_scf(case, forces=True)
            self.assertTrue(z["converged"])
            np.testing.assert_allclose(state["magnetization_density"][1], z["magnetization_density"][2], atol=1e-10)
            np.testing.assert_allclose(state["forces_Ry_per_bohr"], z["forces_Ry_per_bohr"], atol=1e-10)
            self.assertAlmostEqual(state["energy_Ry"], z["energy_Ry"], places=10)
            path.write_text(path.read_text().replace("mag 1", "mag 0 -1 0"))
            np.testing.assert_allclose(System(case).initial[1:, -1], [0, -1, 0], atol=1e-14)

    def test_soc_gamma(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"si"
            prepare(case, "si-soc-gamma")
            state = run_scf(case, project_vxc=True)
            self.assertTrue(state["converged"])
            self.assertEqual(state["coefficients"].shape, (1, 2, 26, 16))
            np.testing.assert_array_equal(state["occupations"][0], [1]*8+[0]*8)
            self.assertLess(state["absolute_magnetization"], 1e-10)
            self.assertEqual(state["vxc_Ry"].shape, (1, 16))
            e = state["eigenvalues_Ry"][0]
            np.testing.assert_allclose(e[::2], e[1::2], atol=1e-10, rtol=0)
            # Gamma split-off doublet and valence quartet for the supplied DZP basis.
            self.assertAlmostEqual(e[4]-e[2], .00319214, delta=1e-7)
            np.testing.assert_allclose(e[4:8], e[4], atol=1e-9, rtol=0)
            path = case/"INPUT"
            path.write_text(path.read_text().replace("lspinorb 1", "lspinorb 0"))
            with self.assertRaisesRegex(ValueError, "relativistic"):
                System(case)

    def test_soc_z_axis(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"si"
            prepare(case, "si-soc", forces=True)
            path = case/"INPUT"
            path.write_text(path.read_text().replace("noncolin 1", "noncolin 0"))
            state = run_scf(case)
            self.assertTrue(state["converged"])
            np.testing.assert_allclose(state["magnetization_density"][:2], 0.)
            self.assertAlmostEqual(state["energy_Ry"], -12.90713068, delta=2e-6)
            f = state["forces_Ry_per_bohr"]
            np.testing.assert_allclose((f[0]-f[1])*.5*13.605698/.5291770,
                                       [2.23907704, 3.6346948, 6.8209003], atol=2e-7, rtol=0)
