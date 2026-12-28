"""MPI ownership of interleaved q stars and ordered output."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dft import run_scf
from dft.test.verify_scf import prepare
from dfpt import displacement_cache, run
from dfpt.ground import GroundState
from dfpt.second_order import FiniteDisplacements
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
            result = list(run.calculate_many(self.g, self.points, symmetry=True, save_fields=True))
        counts = self.comm.allgather(solve.call_count)
        self.assertEqual(counts, [1, 1]+[0]*(self.comm.size-2))
        reference = run.calculate_many(self.g, self.points, symmetry=True, save_fields=True, comm=MPI.COMM_SELF)
        self.assertEqual(len(result), 3)
        for actual, expected in zip(result, reference):
            for key in ("q", "representative_q", "D_Ry_per_bohr", "phi_raw_Ry_per_bohr2", "g_Ry",
                        "g_pulay_Ry", "field_Ry_per_bohr"):
                np.testing.assert_allclose(actual[key], expected[key], atol=1e-10)

    def test_worker_failure(self):
        def solve(*args):
            if self.comm.rank == 1:
                raise ValueError("injected")
        with patch.object(run, "_solve", solve):
            with self.assertRaisesRegex(RuntimeError, "rank 1: ValueError: injected"):
                list(run.calculate_many(self.g, self.points))

    def test_collective_displacement_restart(self):
        # Each rank has its own temporary directory. Only rank zero should
        # access the cache, including the partially completed signed group.
        with TemporaryDirectory() as folder:
            opts = dict(cache_dir=folder, step=.003)
            fd = FiniteDisplacements(self.g, self.points, **opts)
            shape = (3, *self.g.e.shape, self.g.e.shape[-1])
            values = [np.full(shape, n, complex) for n in range(1, 5)]
            with patch.object(displacement_cache, "save_result", wraps=displacement_cache.save_result) as write:
                with patch.object(fd, "potential_change", side_effect=[values[0], RuntimeError("stop")]), \
                        self.assertRaisesRegex(RuntimeError, "stop"):
                    fd.derivative(0, 0, 1)
                resumed = FiniteDisplacements(self.g, self.points, **opts)
                with patch.object(resumed, "potential_change", side_effect=values[1:]):
                    second, _ = resumed.derivative(0, 0, 1)
            self.assertEqual(resumed.cached_samples, 1)
            np.testing.assert_allclose(second, -1./fd.step**2)
            counts = self.comm.allgather(write.call_count)
            self.assertEqual(counts, [4]+[0]*(self.comm.size-1))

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
