"""Exercise the ABACUS text layout with identical orbitals in memory and on disk."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dft import run_scf
from lr.finite_q import FiniteQTDA
from lr.gamma_force import GammaForce
from lr.test.test_gamma_models import molecule, ROOT, LIBXC, require_kxc


def write_case(path, g, state):
    out = path/"OUT.ABACUS"
    out.mkdir()
    (path/"STRU").write_text((ROOT/"dft/examples/h3/STRU").read_text())
    (path/"INPUT").write_text("INPUT_PARAMETERS\n")
    gamma = len(g.k) == 1
    (out/"INPUT.info").write_text(
        f"nspin 2\nbasis_type lcao\ndft_functional lda\nesolver_type ksdft\nsymmetry -1\n"
        f"orbital_dir {g.orbitals[0].parent}\npseudo_dir {g.upf[0].parent}\ngamma_only {int(gamma)}\n"
        f"ecutrho {g.cutoff}\npseudo_rcut {g.rcut}\nnb2d 8\n")
    (out/"running_scf.log").write_text(
        f"#SCF IS CONVERGED#\nFFT grid for charge/potential = {list(map(int, g.mesh))}\n")
    (out/"KPT.info").write_text("KPOINTS DIRECT_X DIRECT_Y DIRECT_Z WEIGHT\n" +
        "".join(f"{i+1} {a} {b} {c} {w}\n" for i, ((a, b, c), w) in enumerate(zip(g.k, g.weights))))
    for s in range(2):
        for k, weight in enumerate(g.weights):
            coeff = state["coefficients"][s, k].T
            data = f"{len(coeff)} (number of bands)\n{coeff.shape[1]} (number of orbitals)\n"
            for i, orbital in enumerate(coeff):
                data += (f"{i+1} (band)\n{state['eigenvalues_Ry'][s, k, i]} (Ry)\n"
                         f"{weight*state['occupations'][s, k, i]} (Occupations)\n")
                data += " ".join(str(z.real) if gamma else f"{z.real} {z.imag}" for z in orbital)+"\n"
            tag = "" if gamma else f"k{k+1}"
            (out/f"wfs{s+1}{tag}_nao.txt").write_text(data)


class NativeSpin(unittest.TestCase):
    def test_finite_q(self):
        from dft.src.inputs import read_kpoints
        g = molecule("dft/examples/h3", "lda")
        g.k, g.weights = read_kpoints(ROOT/"dft/examples/h3/KPT")
        state = run_scf(g, libxc=LIBXC)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            write_case(path, g, state)
            def solve(source):
                op = FiniteQTDA.from_scf(source, [1/3, 0, 0], libxc=LIBXC)
                return op.solve(3).energies_ry
            np.testing.assert_allclose(solve(path), solve(state), atol=1.e-9, rtol=0.)

    def test_gamma(self):
        require_kxc()
        g = molecule("dft/examples/h3", "lda")
        state = run_scf(g, libxc=LIBXC)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            write_case(path, g, state)
            a, b = [GammaForce.from_scf(source, libxc=LIBXC) for source in (path, state)]
            x = b.solve(1).amplitudes
            np.testing.assert_allclose(a.excitation_forces(x).forces, b.excitation_forces(x).forces, atol=1.e-10)
            tda = FiniteQTDA.from_scf(path, [0]*3, libxc=LIBXC)
            np.testing.assert_allclose(tda.apply(x[0]), a.tda(x[0]), atol=1.e-9)
