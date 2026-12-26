"""Check electron conservation, variational smearing and frozen core normalization."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from periodic.bloch import FourierGrid
from xc.core import CoreCharge
from dft.src.occupations import occupations, smearing_settings


class OccupationTest(unittest.TestCase):
    def test_variational_smearing(self):
        weights = np.array([.25, .75])
        energies = np.array([[.2, .35, .46], [.31, .32, .49]])
        for method in ("fd", "gauss", "mp", "mp2", "mv"):
            with self.subTest(method=method):
                def free(e):
                    f, _, correction = occupations(e, weights, 3, method, .05)
                    return np.sum(weights[:, None]*f*e) + correction

                f, mu, _ = occupations(energies, weights, 3, method, .05)
                self.assertAlmostEqual(weights @ f.sum(axis=1), 3., places=11)
                shift = np.zeros_like(energies)
                shift[1, 1] = h = 1e-5
                self.assertAlmostEqual((free(energies+shift)-free(energies-shift))/(2*h),
                                       weights[1]*f[1, 1], places=6)
                self.assertAlmostEqual(occupations(energies+12, weights, 3, method, .05)[1], mu+12)

    def test_half_fill_and_bounds(self):
        f, mu, correction = occupations(np.array([[1., 1.]]), [1.], 2, "fd", .1)
        np.testing.assert_allclose(f, 1.)
        self.assertEqual(mu, 1.)
        self.assertAlmostEqual(correction, -.4*np.log(2))
        with self.assertRaises(ValueError):
            occupations(np.array([[1.]]), [1.], 2, "fd", .1)
        with self.assertRaises(ValueError):
            smearing_settings({"smearing_method": "fd", "smearing_sigma": "0"})

    def test_core_charge(self):
        # rho_c = 1 on [0, 2] integrates exactly in Simpson quadrature.
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"core.upf"
            path.write_text("""<UPF version="2.0.1">
<PP_HEADER pseudo_type="NC" mesh_size="3" core_correction="T"/>
<PP_MESH><PP_R>0 1 2</PP_R><PP_RAB>1 1 1</PP_RAB></PP_MESH>
<PP_NLCC>1 1 1</PP_NLCC></UPF>""")
            fft = FourierGrid((12,)*3, 6*np.eye(3), 15., np.zeros(3))
            core = CoreCharge(fft, 216., [path], 10.)
            a = core.density([[.2, 1., .7]], [0])
            b = core.density([[.7, 1., .7]], [0])
            self.assertAlmostEqual(a.mean()*216, 4*np.pi*8/3)
            np.testing.assert_allclose(np.roll(a, 1, axis=0), b, atol=1e-13)
            site = np.array([.2, 1., .7])
            h = 1e-5
            shift = np.array([h, 0., 0.])
            fd = (core.density([site+shift], [0])-core.density([site-shift], [0]))/(2*h)
            np.testing.assert_allclose(core.derivative(site, 0, 0), fd, atol=1e-9)
            force = core.force([site], [0], b)
            self.assertAlmostEqual(force[0, 0], -216*np.mean(fd*b), places=8)
