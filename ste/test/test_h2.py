"""SCF -> finite-Q TDA and DFPT -> STE. Only stable modes of the H2 fixture are used."""
from pathlib import Path
import unittest

import numpy as np

from dfpt.ground import GroundState
from dfpt.run import calculate
from dft import run_scf
from lr.excitons import ExcitonSector
from lr.finite_q import FiniteQTDA, PeriodicOrbitals
from ste import carrier_densities, displacements_bohr, from_dfpt


class HydrogenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = Path(__file__).resolve().parents[2]/"lr/examples/bse_h2"
        cls.state = run_scf(case, project_vxc=True)
        cls.g = PeriodicOrbitals.from_scf(cls.state)
        ground = GroundState.from_scf(cls.state)
        cls.data = [calculate(ground, q) for q in cls.g.k]
        cls.roots = [FiniteQTDA(cls.g, q).solve(3) for q in cls.g.k]

    def check_solution(self, roots):
        model = from_dfpt(roots, reversed(self.data), skip_imaginary=True)
        s = model.solve()
        self.assertLessEqual(s.residual_ry, 1e-10)
        gs, es = model.energy_surface(s.b, [0., 1.], nroots=2)
        np.testing.assert_allclose(gs, [0., s.distortion_ry], atol=1e-11)
        np.testing.assert_allclose(es[:, 0], [s.free_ry, s.energy_ry], atol=1e-10)
        cells = [[i, 0, 0] for i in range(3)]
        for density in carrier_densities(roots, s.a, cells):
            self.assertAlmostEqual(density.sum()*self.g.dv, 1., delta=5e-5)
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
        self.assertAlmostEqual(s.energy_ry, 1.10053554, delta=2e-6)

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
        s = self.check_solution(roots)
        self.assertAlmostEqual(s.energy_ry, 1.39545654, delta=5e-5)

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "Imaginary"):
            from_dfpt(self.roots, self.data)
        with self.assertRaisesRegex(ValueError, "Missing"):
            from_dfpt(self.roots, self.data[:1], skip_imaginary=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            from_dfpt(self.roots, [self.data[0]]*2, skip_imaginary=True)
        with self.assertRaisesRegex(ValueError, "disagree"):
            from_dfpt(self.roots, [dict(self.data[0], k=self.g.k[::-1])])
