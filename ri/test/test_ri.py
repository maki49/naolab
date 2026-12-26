"""Check the RI table lifetime independently of atom-row ownership."""
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ri.integrals import atom_rows, fit_periodic, ri_tables
from ri.products import translated_halves


class HalfTransform(unittest.TestCase):
    def test_screened_images_and_spin_trace_inputs(self):
        rng = np.random.default_rng(128)
        k = rng.random((5, 3))
        ao = [slice(0, 3), slice(3, 5)]
        c = rng.normal(size=(5, 2, 5, 4))+1j*rng.normal(size=(5, 2, 5, 4))
        cs = {(0, j, (r, 1, -2)): rng.normal(size=(4, 3, 3-j))
              for j in range(2) for r in range(-1, 2-j)}
        cs[0, 1, (0, 1, -2)] *= 1.e-7
        ref = np.zeros((5, 2, 4, 3, 4), complex)
        for (_, j, r), block in cs.items():
            if abs(block).max() > 1.e-5:
                ref += np.einsum("k,Pij,ksjn->ksPin", np.exp(2j*np.pi*(k @ r)), block, c[:, :, ao[j]])
        for width in (256, 32 << 20):
            result = dict(translated_halves(k, ao, c, cs, 1.e-5, strip_bytes=width))
            self.assertEqual(set(result), {0})
            np.testing.assert_allclose(result[0], ref, atol=3.e-14, rtol=0.)


@unittest.skipUnless(find_spec("pyabacus.ModuleRI"), "requires RI fitting")
class RITables(unittest.TestCase):
    def setUp(self):
        self.files = [Path(__file__).resolve().parents[2]/"tests/PP_ORB/H_gga_6au_60Ry_1s.orb"]
        self.options = dict(kernel="hse", singularity_correction="limits", lcao_ecut=10,
                            lcao_dk=.03, kmesh_times=2, rmesh_times=1)
        self.cell = 14*np.eye(3)
        self.pos = np.array([[0., 0., 0.], [1.6, .2, 0.]])

    def test_private_without_mpi_comm(self):
        for comm in (None, SimpleNamespace(size=1, rank=0)):
            with ri_tables(self.cell, [0, 0], self.files, self.options, comm) as ri:
                self.assertEqual(getattr(ri, 'shared_table_bytes', 0), 0)
                self.assertTrue(ri.compute(self.pos, derivatives=False)[0])

    @unittest.skipUnless(find_spec("mpi4py"), "requires MPI")
    def test_shared_fold_and_close(self):
        from mpi4py import MPI
        from pyabacus.ModuleRI import RIIntegrator

        if not hasattr(RIIntegrator, "shared_table_bytes"):
            self.skipTest("requires pyabacus-int with shared tables")
        world = MPI.COMM_WORLD
        if world.size < 2:
            self.skipTest("run with two or more ranks")
        observed = []

        class Probe(RIIntegrator):
            def __enter__(self):
                observed.append((self, self.shared_table_bytes))
                return super().__enter__()

        for groups in (1, 2):
            # Reorder ranks, then let disjoint subgroups use different kernels.
            color = world.rank % groups
            comm = world.Split(color, -world.rank)
            self.addCleanup(comm.Free)
            node = comm.Split_type(MPI.COMM_TYPE_SHARED)
            self.addCleanup(node.Free)
            opts = dict(self.options, omega=.11 + .02*color)
            args = self.cell, self.pos, [0, 0], self.files, [2, 1, 1], opts
            rows = atom_rows(2, comm)
            with patch("pyabacus.ModuleRI.RIIntegrator", Probe):
                shared = fit_periodic(*args, comm, derivatives=True, return_auxiliary=True)
            ri, count = observed.pop()
            self.assertEqual(count > 0, node.size > 1)
            self.assertEqual(ri.shared_table_bytes, 0)
            private = fit_periodic(*args, None, rows=rows, derivatives=True, return_auxiliary=True)
            # Even an empty rank must obtain the labels and close its window.
            for result, reference in zip(shared[4], private[4]):
                np.testing.assert_array_equal(result, reference)
            for a, b in zip((*shared[:2], *shared[2], *shared[3]),
                            (*private[:2], *private[2], *private[3])):
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    np.testing.assert_allclose(a[key], b[key], atol=1.e-12, rtol=0.)
