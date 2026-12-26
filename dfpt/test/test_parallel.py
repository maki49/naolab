"""MPI ownership of interleaved q stars and ordered output."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dft import run_scf
from dft.test.verify_scf import prepare
from dfpt import run
from dfpt.ground import GroundState
from linalg.parallel import get_comm


@unittest.skipUnless(get_comm().size > 1 and find_spec("spglib"), "requires MPI workers and spglib")
class DistributedStars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.comm = get_comm()
        with TemporaryDirectory() as folder:
            root = Path(folder)/"h2"
            prepare(root, "h2")
            cls.g = GroundState.from_scf(run_scf(root, comm=cls.comm))
        cls.points = [[1/3, 0, 0], [0, 0, 0], [-1/3, 0, 0]]

    def test_star_ownership(self):
        from mpi4py import MPI
        with patch.object(run, "_solve", wraps=run._solve) as solve:
            result = list(run.calculate_many(self.g, self.points, symmetry=True))
        counts = self.comm.allgather(solve.call_count)
        self.assertEqual(counts, [1, 1]+[0]*(self.comm.size-2))
        reference = run.calculate_many(self.g, self.points, symmetry=True, comm=MPI.COMM_SELF)
        self.assertEqual(len(result), 3)
        for actual, expected in zip(result, reference):
            for key in ("q", "representative_q", "D_Ry_per_bohr", "phi_raw_Ry_per_bohr2", "g_Ry"):
                np.testing.assert_allclose(actual[key], expected[key], atol=1e-10)

    def test_worker_failure(self):
        def solve(*args):
            if self.comm.rank == 1:
                raise ValueError("injected")
        with patch.object(run, "_solve", solve):
            with self.assertRaisesRegex(RuntimeError, "rank 1: ValueError: injected"):
                list(run.calculate_many(self.g, self.points))

    def test_cli_writes_once_across_batches(self):
        import json
        with TemporaryDirectory() as folder:
            path = Path(folder)
            qfile = path/"q.json"
            qfile.write_text(json.dumps(self.points))
            args = ["dfpt.run", str(path), "--q-file", str(qfile), "--output", str(path/"out")]
            with patch("sys.argv", args), patch.object(run, "GroundState", return_value=self.g), \
                    patch.object(run, "save_result", wraps=run.save_result) as write:
                run.main()
            counts = self.comm.allgather(write.call_count)
            self.assertEqual(counts, [3]+[0]*(self.comm.size-1))
            if self.comm.rank == 0:
                for i, point in enumerate(self.points):
                    with np.load(path/f"out/q{i}.npz") as data:
                        np.testing.assert_allclose(data["q"], point)
