"""Periodic HF and hybrid ground states. Requires pylri for the SCF checks."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from periodic.mesh import product_mesh
from ri.integrals import density_blocks, fit_periodic
from dft import run_scf
from dft.test.verify_scf import prepare


class ExchangeTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("pyabacus.ModuleRI"), "requires RI fitting")
    def test_fold_spencer_rows(self):
        from pyabacus.ModuleRI import generate_ri_integrals
        from dft.src.inputs import System

        g = System(Path(__file__).resolve().parents[2]/"dfpt/examples/h2-ddh")
        repeat = np.array([2, 1, 1])
        cells = np.indices(repeat).reshape(3, -1).T
        sites = (g.sites + (cells @ g.lattice)[:, None]).reshape(-1, 3)
        # Compute only first atom 1, as on a rank which does not own atom 0.
        raw = generate_ri_integrals(repeat[:, None]*g.lattice, sites, list(g.species)*2,
                                    g.orbitals, **g.ri, derivatives=True, partition=(1, len(sites)))
        def parts(cv):
            return cv[0], cv[1], *cv[2], *cv[3]

        for period in (repeat, repeat*[2, 1, 1]):
            folded = fit_periodic(g.lattice, g.sites, g.species, g.orbitals, repeat, g.ri,
                                  None, derivatives=True, rows=range(1, 2), period=period)
            for blocks, result in zip(parts(raw), parts(folded)):
                ref = {}
                for (i, b, r), block in blocks.items():
                    cell, j = divmod(b, len(g.sites))
                    key = i, j, tuple((cells[cell]+repeat*r) % period)
                    ref[key] = ref.get(key, 0.) + block
                self.assertEqual(result.keys(), ref.keys())
                for key in ref:
                    np.testing.assert_allclose(result[key], ref[key], atol=1e-12)
        self.assertTrue(any(r[0] >= 2 for i, j, r in folded[1]))

    @unittest.skipUnless(find_spec("pylri"), "requires pylri")
    def test_low_rank_shifted_mesh(self):
        from unittest.mock import patch
        from ri.integrals import ri_tables
        from dft.test.verify_scf import ROOT

        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            source = ROOT/"dfpt/examples/h2-ddh"
            (case/"INPUT").write_text((source/"INPUT").read_text().replace(
                "../../../tests/PP_ORB", str(ROOT/"tests/PP_ORB")))
            (case/"STRU").write_bytes((source/"STRU").read_bytes())
            (case/"KPT").write_text("K_POINTS\n0\nGamma\n2 1 1 1 0 0\n")
            ref = run_scf(case, forces=True, return_potential=True)
            for mode in ("force", "all"):
                with patch("ri.integrals.ri_tables", wraps=ri_tables) as fits:
                    y = run_scf(case, forces=True, low_rank_exchange=mode, return_potential=True)
                self.assertTrue(y["converged"])
                self.assertEqual(fits.call_count, 1)
                for key in ("energy_Ry", "exchange_potential_Ry", "forces_Ry_per_bohr"):
                    np.testing.assert_allclose(y[key], ref[key], atol=3.e-11, rtol=0.)
            with self.assertRaisesRegex(ValueError, "low_rank_exchange"):
                run_scf(case, low_rank_exchange="unknown")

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
