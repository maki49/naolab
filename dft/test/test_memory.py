"""Self-consistent spin orbitals, XC and in-memory LR/DFPT regressions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from abacus_io.scf import SCFBands
from bloch import FourierGrid
from dfpt.ground import GroundState
from dfpt.phonons import ForceResponse
from dfpt.response import WaveVector
from dft import run_scf
from dft.test.verify_scf import ROOT, prepare
from lr.finite_q import FiniteQTDA
from xc.fields import LocalXC


class SpinTest(unittest.TestCase):
    def test_xc_jacobian(self):
        fft = FourierGrid((8,)*3, np.eye(3)*5, 12., np.zeros(3))
        rng = np.random.default_rng(124)
        for name in ("lda", "pbe"):
            for n in (1, 2):
                rho = rng.uniform(.06, .18, (n, 8, 8, 8))
                dn = rng.normal(size=rho.shape)*.05
                xc = LocalXC(rho, fft, name, response=True)
                step = 1e-5
                a = LocalXC(rho+step*dn, fft, name)
                b = LocalXC(rho-step*dn, fft, name)
                np.testing.assert_allclose(xc.apply(dn, fft), (a.v-b.v)/(2*step), atol=1e-8)
                de = (np.sum(a.eps*(rho+step*dn))-np.sum(b.eps*(rho-step*dn)))/(2*step)
                self.assertAlmostEqual(de, np.sum(xc.v*dn), places=7)

    def test_closed_shell_limit(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"h2"
            prepare(case, "h2")
            scalar = run_scf(case)
            path = case/"INPUT"
            path.write_text(path.read_text().replace("nspin 1", "nspin 2"))
            spin = run_scf(case)
        # The input directory is gone. Only orbital and UPF files are needed now.
        self.assertAlmostEqual(scalar["energy_Ry"], spin["energy_Ry"], places=9)
        q = [1/3, 0., 0.]
        singlet = FiniteQTDA.from_scf(scalar, q)
        longitudinal = FiniteQTDA.from_scf(spin, q)
        x = np.array([.3, -.5j, -.7])
        np.testing.assert_allclose(longitudinal.apply(np.tile(x, 2)),
                                   np.tile(singlet.apply(x), 2), atol=1e-9)
        a = WaveVector(GroundState.from_scf(scalar), q).solve(0, 0)
        b = WaveVector(GroundState.from_scf(spin), q).solve(0, 0)
        np.testing.assert_allclose(b.D, np.stack([a.D, a.D]), atol=1e-8)
        np.testing.assert_allclose(b.dp.sum(axis=0), a.dp, atol=1e-8)

    def test_unequal_windows(self):
        state = run_scf(ROOT/"dft/examples/h3")
        self.assertTrue(state["converged"])
        self.assertAlmostEqual(state["magnetization"], 1.)
        self.assertAlmostEqual(state["energy_Ry"], -3.1935231282, delta=5e-6)
        np.testing.assert_allclose(state["occupations"].sum(axis=2) @ state["weights"], [2., 1.])
        q = [1/3, 0., 0.]
        lr = FiniteQTDA.from_scf(state, q)
        self.assertTrue(np.shares_memory(lr.g.c, state["coefficients"]))
        h = np.column_stack([lr.apply(x) for x in np.eye(lr.gaps.size)])
        np.testing.assert_allclose(h, h.conj().T, atol=1e-11)
        roots = lr.solve(nroots=3)
        np.testing.assert_allclose(roots.energies_ry, np.linalg.eigvalsh(h)[:3], atol=1e-9)
        self.assertEqual(roots.spin_amplitudes[0].shape, (3, 3, 2, 1))
        self.assertEqual(roots.spin_amplitudes[1].shape, (3, 3, 1, 2))
        g = GroundState.from_scf(state)
        self.assertTrue(np.shares_memory(g.c, state["coefficients"]))
        response = WaveVector(g, q).solve(0, 0)
        self.assertEqual(response.D.shape, (2, 3, 3, 3))
        self.assertLess(response.sternheimer_residual, 1e-8)
        self.assertLess(response.dm_residual, 1e-8)
        with self.assertRaisesRegex(ValueError, "converged"):
            SCFBands(dict(state, converged=False))
        invalid = state["occupations"].copy()
        invalid[0, 0, 1:] = .5
        with self.assertRaisesRegex(ValueError, "integer"):
            SCFBands(dict(state, occupations=invalid))

    def test_spin_response_vs_displaced_scf(self):
        step = 1e-4
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"h3"
            prepare(case, "h3")
            ground = GroundState.from_scf(run_scf(case))
            wave = WaveVector(ground, [0., 0., 0.])
            response = wave.solve(0, 0)
            force = ForceResponse(wave)
            column = force.column(0, 0, response, step)
            stru = (case/"STRU").read_text()

            def displaced(x):
                (case/"STRU").write_text(stru.replace("2.5 4.0 4.0", f"{2.5+x} 4.0 4.0"))
                g = GroundState.from_scf(run_scf(case))
                displaced_force = ForceResponse(WaveVector(g, [0., 0., 0.]))
                f = displaced_force.force(g.sites, displaced_force.p, displaced_force.w)
                return np.array([ch.p for ch in g.channels]), f.ravel()

            p1, f1 = displaced(step)
            p2, f2 = displaced(-step)
            np.testing.assert_allclose(response.dp, (p1-p2)/(2*step), atol=1e-7, rtol=0)
            np.testing.assert_allclose(column, (f2-f1)/(2*step), atol=1e-7, rtol=0)

    def test_number_constraints(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"polarized"
            prepare(case, "h-spin")
            state = run_scf(case)
            self.assertTrue(state["converged"])
            self.assertAlmostEqual(state["magnetization"], .6, places=10)
            self.assertAlmostEqual(state["energy_Ry"], -1.0193189255, delta=5e-6)
            np.testing.assert_allclose(state["fermi_Ry"], [-.40493267, -.43114997], atol=1e-6)
            inp = case/"INPUT"
            inp.write_text(inp.read_text().replace("nupdown 0.6", "nupdown 0")
                           .replace("functional pbe", "functional lda").replace("sigma 0.075", "sigma 0.025"))
            unconstrained = run_scf(case)
            self.assertTrue(unconstrained["converged"])
            self.assertEqual(np.ndim(unconstrained["fermi_Ry"]), 0)
            self.assertGreater(unconstrained["magnetization"], .9)
