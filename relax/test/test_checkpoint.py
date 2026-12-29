"""Accepted-only recovery with the same ASE and electronic histories."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from ase.io.trajectory import Trajectory

from dft import read_system
from linalg.parallel import get_comm, root_call
from lr.test.test_gamma_force import LIBXC, require_kxc
from relax import DFTSurface, LRSurface, optimize, run_relax


H2 = Path(__file__).resolve().parents[1]/"examples/h2"


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.comm = get_comm()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(root_call(self.comm, lambda: tmp.name))
        self.path = base/"checkpoint.npz"
        self.files = dict(checkpoint=self.path, trajectory=base/"relax.traj")

    def test_optimizers(self):
        for optimizer in ("bfgs", "lbfgs", "fire"):
            with self.subTest(optimizer=optimizer):
                options = dict(optimizer=optimizer, maxstep=.01, fmax=1.e-9)
                first = run_relax(H2, steps=2, **options, **self.files)
                second = run_relax(H2, steps=2, resume=True, **options, **self.files)
                full = run_relax(H2, steps=4, **options)
                np.testing.assert_allclose(second.atoms.positions, full.atoms.positions, atol=1.e-12, rtol=0.)
                self.assertEqual(second.history[:3], first.history)
                self.assertEqual([h["step"] for h in second.history], list(range(5)))
                with Trajectory(self.files["trajectory"]) as frames:
                    self.assertEqual(len(frames), 5)
                    self.assertEqual(frames[-1].info["relax"]["step"], 4)
        if self.comm.size > 1:
            self.comm.barrier()

    def test_failed_trial(self):
        surface = DFTSurface(H2)
        self.addCleanup(surface.close)
        initial = optimize(surface, steps=0, **self.files)
        with patch.object(surface, "evaluate", side_effect=RuntimeError("SCF failure")):
            with self.assertRaisesRegex(RuntimeError, "SCF failure"):
                optimize(surface, steps=1, resume=True, **self.files)
        retry = run_relax(H2, steps=0, resume=True, **self.files)
        self.assertEqual(initial.history, retry.history)
        changed = read_system(H2)
        changed.movable[0, 0] = False
        with self.assertRaisesRegex((ValueError, RuntimeError), "Checkpoint inputs"):
            run_relax(changed, steps=1, resume=True, **self.files)

    def test_lr(self):
        require_kxc()
        opts = dict(target=0, degen_mode="average", libxc=LIBXC)
        first = run_relax(H2, steps=1, maxstep=.005, **self.files, **opts)
        surface = LRSurface(H2, **opts)
        self.addCleanup(surface.close)
        with patch.object(surface, "evaluate", wraps=surface.evaluate) as evaluate:
            second = optimize(surface, resume=True, steps=1, maxstep=.005, **self.files)
            self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(second.history[:2], first.history)
        self.assertGreater(second.history[2]["score"], .99)
        reference = run_relax(H2, steps=2, maxstep=.005, **opts)
        np.testing.assert_allclose(second.atoms.positions, reference.atoms.positions, atol=1.e-12)
        self.assertAlmostEqual(second.history[-1]["score"], reference.history[-1]["score"], places=10)

    def test_open_window(self):
        from lr.test.test_gamma_models import molecule
        require_kxc()
        g = molecule("dft/examples/h3", "pbe")
        opts = dict(target=0, nroots=2, nocc=(2, 1), nvirt=1, maxstep=.002, libxc=LIBXC)
        first = run_relax(g, steps=0, **self.files, **opts)
        second = run_relax(g, resume=True, steps=1, **self.files, **opts)
        self.assertEqual(first.history[0], second.history[0])
        self.assertGreater(second.history[1]["score"], .99)
        self.assertLess(second.history[1]["energy_eV"], first.history[0]["energy_eV"])
        with np.load(self.path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["windows"], [[0, 0, 2, 3], [1, 0, 1, 2]])
            self.assertEqual(saved["amplitudes"].shape, (3, 2))
