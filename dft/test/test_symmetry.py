"""SCF symmetry tests against independent full meshes. Also run under mpiexec."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from abacus_io import load_orbitals
from abacus_io.scf import SCFBands
from pyabacus.ModuleBase import real_rotation
from linalg.parallel import get_comm
from periodic.domain import GridDomain
from periodic.mesh import product_mesh
from ri.integrals import atom_rows, density_blocks
from dft import run_scf
from dft.src.density import pauli_components
from dft.src.exchange_stars import ExchangeStars
from dft.src.inputs import System
from dft.src.symmetry import Symmetry
from dft.test.verify_scf import ROOT, prepare


def occupied(state):
    c = state["coefficients"]
    if state["nspin"] == 4:
        c = c.reshape(len(c), -1, c.shape[-1])
    return (c*state["occupations"][..., None, :]) @ c.conj().swapaxes(-1, -2)


def compare(case, *, mode=1, atol=2.e-9, sectors=False):
    full, red = [run_scf(case, symmetry=m, exx_symmetry_realspace=sectors and m == 1,
                         forces=True, project_vxc=True) for m in (-1, mode)]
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
            d = real_rotation(l, -q)
            np.testing.assert_allclose(d.T @ d, np.eye(2*l+1), atol=1.e-14)
            np.testing.assert_allclose(d, (-1)**l*real_rotation(l, q), atol=1.e-14)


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
                state = compare(case, sectors=True)
                self.assertEqual(state["irreducible_exchange_blocks"], 4)
                self.assertEqual(state["exchange_blocks"], 12)

    def test_spinor_exchange_stars(self):
        # Use arbitrary covariant spinor matrices to retain all three Pauli
        # components, including imaginary blocks hidden by a scalar test.
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"soc"
            prepare(case, "si-soc")
            g = System(case)
            basis = load_orbitals(g.orbitals)
            comm = get_comm()
            offsets = np.cumsum([0]+[len(basis.orbital_indices(it)) for it in g.species])
            sym = Symmetry(g, basis, GridDomain(g.mesh), 1)
            repeat, shift = product_mesh(g.k, g.weights)
            period = repeat*(1+shift)
            stars = ExchangeStars(sym, period, comm, 4)
            self.assertEqual((len(stars.sectors), stars.count), (40, 256))
            rng = np.random.default_rng(331)
            shape = (1, len(sym.reps), 2*offsets[-1], 2*offsets[-1])
            x = rng.normal(size=shape)+1j*rng.normal(size=shape)
            matrices = sym.matrices(x+x.conj().swapaxes(-1, -2))[0]
            rows = atom_rows(len(g.sites), comm)
            exact = [dict(density_blocks(c, g.k, period, offsets, rows)) for c in pauli_components(matrices)]
            samples = [{key: channel[key] for key in stars.sectors if key in channel} for channel in exact]
            restored = stars.restore(samples)
            for channel, ref in zip(restored, exact):
                self.assertEqual(channel.keys(), ref.keys())
                if ref:
                    np.testing.assert_allclose([channel[k] for k in ref], list(ref.values()), atol=1.e-12)

    @unittest.skipUnless(find_spec("pylri"), "requires pylri")
    def test_real_space_exchange(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"si"
            prepare(case, "si")
            path = case/"INPUT"
            path.write_text(path.read_text().replace("dft_functional pbe", "dft_functional hse")
                            .replace("smearing_method fixed", "smearing_method fd\nsmearing_sigma 0.005"))
            (case/"KPT").write_text("K_POINTS\n0\nGamma\n2 2 2 0 0 0\n")
            state = compare(case, sectors=True)
            self.assertEqual(len(state["irreducible_indices"]), 3)
            self.assertEqual(state["irreducible_exchange_blocks"], 5)
            self.assertEqual(state["exchange_blocks"], 32)
            self.assertGreater(abs(state["exx_Ry"]), .1)
            with self.assertRaisesRegex(ValueError, "requires symmetry"):
                run_scf(case, symmetry=0, exx_symmetry_realspace=True)

    @unittest.skipUnless(find_spec("pylri"), "requires pylri")
    def test_exchange(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"hse"
            prepare(case, "hse")
            # Restore inversion at the FFT grid centre while stretching
            # the molecule so that the symmetry-allowed force stays finite.
            path = case/"STRU"
            path.write_text(path.read_text().replace("3.239579014303", "3.04"))
            state = compare(case, sectors=True)
            np.testing.assert_allclose(state["irreducible_weights"], [1/3, 2/3])
            self.assertEqual(state["irreducible_exchange_blocks"], 6)
            self.assertGreater(abs(state["forces_Ry_per_bohr"][0, 0]), .01)
