"""End-to-end checks of optional symmetry-adapted SCF paths, also under MPI."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dft import run_scf
from dft.test.test_symmetry import occupied
from dft.test.verify_scf import ROOT


def si_input(case, *, hybrid=False, nbands=8):
    si = ROOT/"dft/examples/si"
    inp = (si/"INPUT").read_text().replace("../../../tests/PP_ORB", str(ROOT/"tests/PP_ORB"))
    kpt = (si/"KPT").read_text()
    if hybrid:
        inp = inp.replace("functional pbe", "functional pbe0")
        ddh = (ROOT/"dfpt/examples/h2-ddh/INPUT").read_text().splitlines(keepends=True)
        inp += "".join(line for line in ddh if line.startswith("exx_"))
        kpt = kpt.replace("MP", "Gamma")
    (case/"INPUT").write_text(inp.replace("nbands 8", f"nbands {nbands}"))
    (case/"KPT").write_text(kpt)
    (case/"STRU").write_bytes((si/"STRU").read_bytes())


@unittest.skipUnless(find_spec("stateid") and find_spec("spgrep"), "requires stateid[symmetry]")
class AdaptedSCF(unittest.TestCase):
    def compare(self, case, **options):
        common = dict(symmetry=1, forces=True, project_vxc=True, return_potential=True)
        ref = run_scf(case, **common)
        result = run_scf(case, **common, **options)
        self.assertTrue(ref["converged"] and result["converged"])
        for key in ("energy_Ry", "exx_Ry", "eigenvalues_Ry", "density", "forces_Ry_per_bohr",
                    "occupations", "local_potential_Ry", "exchange_potential_Ry", "vxc_Ry",
                    "kpoints", "weights", "irreducible_indices"):
            if key in ref:
                np.testing.assert_allclose(result[key], ref[key], atol=3.e-9, rtol=0., err_msg=key)
        np.testing.assert_allclose(occupied(result), occupied(ref), atol=3.e-9, rtol=0.)
        return result

    def test_shifted_mesh_partial_spectrum(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, nbands=4)
            result = self.compare(case, symmetry_basis=True)
            self.assertEqual(result["coefficients"].shape, (8, 8, 4))
            self.assertLess(result["max_symmetry_block"], 8)
            with self.assertRaisesRegex(ValueError, "symmetry=1"):
                run_scf(case, symmetry=0, symmetry_basis=True)

    @unittest.skipUnless(find_spec("pylri"), "requires periodic RI")
    def test_unitary_little_group_hybrid(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, hybrid=True)
            result = self.compare(case, symmetry_basis=True, exx_symmetry_realspace=True)
            self.assertEqual(result["max_symmetry_block"], 2)
            self.assertLess(result["irreducible_exchange_blocks"], result["exchange_blocks"])
