"""Ground-state checks that do not require an ABACUS executable."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dft import run_scf
from dft.src.inputs import System, read_kpoints
from dft.test.verify_scf import ROOT, prepare
from electrostatics import ion_energy, ion_force
from xc import ground_state_xc


class EnergyTest(unittest.TestCase):
    def test_ewald_background_and_force(self):
        length = 7.
        energy = ion_energy(length*np.eye(3), np.zeros((1, 3)), [1.])
        self.assertAlmostEqual(energy*length, -2.83729747948062, places=11)
        cell = np.array([[7., 0., .1], [.4, 8., .2], [.3, -.1, 6.]])
        sites = np.array([[1., .2, 2.], [.1, 4., .6]])
        charges = [1., 4.]
        shift = np.zeros_like(sites)
        shift[0, 1] = h = 1e-5
        de = ion_energy(cell, sites+shift, charges) - ion_energy(cell, sites-shift, charges)
        self.assertAlmostEqual(-de/(2*h), ion_force(cell, sites, charges)[0, 1], places=9)

    def test_xc_energy_derivatives(self):
        rho = np.array([.05, .24])
        h = 1e-7
        for name, sigma in (("lda", None), ("pbe", np.array([.001, .008]))):
            def energy(r, s):
                return r*ground_state_xc(r, s, name)[0]
            _, vr, vs = ground_state_xc(rho, sigma, name)
            dr = (energy(rho+h, sigma) - energy(rho-h, sigma))/(2*h)
            np.testing.assert_allclose(dr, vr, atol=1e-9, rtol=0.)
            if sigma is not None:
                ds = (energy(rho, sigma+h) - energy(rho, sigma-h))/(2*h)
                np.testing.assert_allclose(ds, vs, atol=1e-9, rtol=0.)
            else:
                self.assertIsNone(vs)
        _, _, inactive = ground_state_xc(np.array([1e-7, .1]), np.array([1e-4, 1e-12]), "pbe")
        np.testing.assert_array_equal(inactive, 0.)


class GroundStateTest(unittest.TestCase):
    def test_shift_and_weights(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"KPT"
            for kind, shift in (("Gamma", ".5"), ("MP", "2")):
                path.write_text(f"K_POINTS\n0\n{kind}\n2 1 1 {shift} 0 0\n")
                k, w = read_kpoints(path)
                np.testing.assert_allclose(k[:, 0], [.25, .75])
                np.testing.assert_allclose(w, [.5, .5])
            path.write_text("K_POINTS\n2\nDirect\n0 0 0 1\n.5 0 0 3\n")
            np.testing.assert_allclose(read_kpoints(path)[1], [.25, .75])

    def test_closed_shell_and_iteration_limit(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"inputs"
            prepare(case, "h2")
            path = case/"INPUT"
            defaults = path.read_text()
            for option in ("nspin 4", "smearing_method bad", "nelec 1", "noncolin true"):
                path.write_text(defaults + option + "\n")
                with self.assertRaises(ValueError):
                    System(case)
            path.write_text(defaults + "scf_nmax 1\n")
            result = run_scf(case, forces=True)
            self.assertFalse(result["converged"])
            self.assertEqual(result["iterations"], 1)
            self.assertNotIn("forces_Ry_per_bohr", result)

    def test_free_energy_force(self):
        for name in ("si", "si-soc"):
            with self.subTest(name=name):
                self.check_free_energy_force(name)

    def check_free_energy_force(self, name):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/name
            prepare(case, name, forces=True)
            inp = case/"INPUT"
            inp.write_text(inp.read_text().replace("method fixed", "method fd\nsmearing_sigma 0.06"))
            state = run_scf(case)
            path = case/"STRU"
            original = path.read_text()

            def energy(dx):
                # Cartesian x displacement, in the primitive fcc cell.
                xyz = np.array([.263, .257, .246]) + dx*np.array([-1., 1., 1.])/10.2
                path.write_text(original.replace("0.263 0.257 0.246", " ".join(map(str, xyz))))
                result = run_scf(case, forces=False)
                self.assertTrue(result["converged"])
                self.assertNotIn("forces_Ry_per_bohr", result)
                return result["free_energy_Ry"]

            h = 1e-4
            self.assertAlmostEqual(state["forces_Ry_per_bohr"][1, 0],
                                   (energy(-h)-energy(h))/(2*h), delta=2e-7)

    def test_silicon_mp(self):
        state = run_scf(ROOT/"dft/examples/si")
        self.assertTrue(state["converged"])
        self.assertLess(state["residual"], 1e-9)
        self.assertAlmostEqual(state["energy_Ry"], -12.929219716, delta=5e-6)
        ne = state["weights"] @ state["occupations"].sum(axis=1)
        self.assertAlmostEqual(ne, 8.)
        self.assertAlmostEqual(state["density"].mean()*abs(np.linalg.det(state["lattice"])), ne)
