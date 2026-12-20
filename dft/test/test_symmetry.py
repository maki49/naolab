"""SCF symmetry tests against independent full meshes. Also run under mpiexec."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from abacus_io import load_orbitals
from abacus_io.scf import SCFBands
from ao.harmonics import rotation
from dft import run_scf
from dft.src.inputs import System
from dft.src.symmetry import Symmetry
from dft.test.verify_scf import ROOT, prepare
from lr.domain import GridDomain


def occupied(state):
    c = state["coefficients"]
    if state["nspin"] == 4:
        c = c.reshape(len(c), -1, c.shape[-1])
    return (c*state["occupations"][..., None, :]) @ c.conj().swapaxes(-1, -2)


def compare(case, *, mode=1, atol=2.e-9):
    full, red = [run_scf(case, symmetry=m, forces=True, project_vxc=True) for m in (-1, mode)]
    assert full["converged"] and red["converged"]
    for key in ("kpoints", "weights", "occupations", "energy_Ry", "density", "eigenvalues_Ry",
                "forces_Ry_per_bohr", "vxc_Ry", "exx_Ry", "spin_density", "magnetization_density"):
        if key in full:
            np.testing.assert_allclose(red[key], full[key], atol=atol, rtol=0., err_msg=key)
    np.testing.assert_allclose(occupied(red), occupied(full), atol=atol, rtol=0.)
    return red


class RotationTest(unittest.TestCase):
    def test_improper(self):
        q, _ = np.linalg.qr(np.random.default_rng(12).normal(size=(3, 3)))
        for l in range(5):
            d = rotation(l, -q)
            np.testing.assert_allclose(d.T @ d, np.eye(2*l+1), atol=1.e-14)
            np.testing.assert_allclose(d, (-1)**l*rotation(l, q), atol=1.e-14)


@unittest.skipUnless(find_spec("spglib"), "requires spglib")
class MeshTest(unittest.TestCase):
    def test_si(self):
        state = compare(ROOT/"dft/examples/si")
        np.testing.assert_array_equal(state["irreducible_weights"], [.25, .75])
        np.testing.assert_array_equal(state["irreducible_indices"], [0, 1])
        self.assertEqual(len(state["k_to_irreducible"]), 8)
        SCFBands(state)

    def test_weighted_mesh(self):
        g = System(ROOT/"dft/examples/si")
        basis = load_orbitals(g.orbitals)
        domain = GridDomain(g.mesh)
        self.assertEqual(len(Symmetry(g, basis, domain, 0).reps), 4)
        g.weights = np.arange(1, 9)/36
        self.assertEqual(len(Symmetry(g, basis, domain, 1).reps), 8)
        g.k[1] = g.k[0]+1
        with self.assertRaisesRegex(ValueError, "duplicate"):
            Symmetry(g, basis, domain, 1)

    def test_spin(self):
        with TemporaryDirectory() as tmp:
            for name in ("h3", "h3-y", "si-soc"):
                case = Path(tmp)/name
                prepare(case, name)
                state = compare(case)
                self.assertEqual(len(state["irreducible_indices"]), 2)
                g = System(case)
                tr = Symmetry(g, load_orbitals(g.orbitals), GridDomain(g.mesh), 0)
                if name == "h3-y":
                    # Time reversal alone would erase the y magnetization.
                    self.assertEqual(len(tr.ops), 1)
                    self.assertAlmostEqual(state["magnetization"][1], 1., delta=3.e-6)
                elif name == "si-soc":
                    self.assertEqual(len(tr.reps), 4)
                    u = tr.ops[1].spin
                    np.testing.assert_allclose(u @ u.conj(), -np.eye(2), atol=1.e-14)

    def test_antiferromagnet(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"afm"
            prepare(case, "h3")
            path = case/"INPUT"
            path.write_text(path.read_text().replace("nupdown 1\n", "").replace("nbands 3", "nbands 2"))
            path = case/"STRU"
            path.write_text(path.read_text().split("Cartesian")[0]+"Cartesian\nH\n0\n2\n"
                            "2 4 4 1 1 1 mag 0.8\n6 4 4 1 1 1 mag -0.8\n")
            g = System(case)
            sym = Symmetry(g, load_orbitals(g.orbitals), GridDomain(g.mesh), 1)
            self.assertTrue(any(op.flip and np.allclose(op.t, [.5, 0, 0]) for op in sym.ops))
            up, down = compare(case)["spin_density"]
            self.assertGreater(abs(up-down).max(), .01)
            np.testing.assert_allclose(up, np.roll(down, g.mesh[0]//2, axis=0), atol=1.e-12)
            if find_spec("pylri"):
                path = case/"INPUT"
                path.write_text(path.read_text().replace("dft_functional lda", "dft_functional hse")
                                .replace("mixing_beta 0.5", "mixing_beta 0.7")
                                +"exx_c_threshold 0\nexx_v_threshold 0\n")
                compare(case)

    @unittest.skipUnless(find_spec("pylri"), "requires pylri")
    def test_exchange(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"hse"
            prepare(case, "hse")
            state = compare(case)
            np.testing.assert_allclose(state["irreducible_weights"], [1/3, 2/3])
            self.assertGreater(abs(state["forces_Ry_per_bohr"][0, 0]), .01)
