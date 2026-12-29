"""Ionic step scheduling. Electronic trials never advance the accepted state."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase.io.trajectory import Trajectory
from ase.parallel import DummyMPI

from linalg.parallel import root_call
from .calculator import NaolabCalculator
from .checkpoint import Checkpoint, OPTIMIZERS
from .surface import DFTSurface


@dataclass
class RelaxResult:
    atoms: object
    converged: bool
    steps: int
    history: list


def optimize(surface, *, optimizer="bfgs", fmax=.03, steps=100, maxstep=.1, trajectory=None, logfile=None,
             checkpoint=None, resume=False):
    """Drive an existing surface. On resume, steps is the additional step budget."""
    if not 0 < fmax < np.inf or not 0 < maxstep < np.inf or steps < 0:
        raise ValueError("Require positive fmax and maxstep and nonnegative steps")
    if resume and checkpoint is None:
        raise ValueError("Resuming requires a checkpoint")
    if trajectory is not None and checkpoint is not None and Path(trajectory).resolve() == Path(checkpoint).resolve():
        raise ValueError("Use separate trajectory and checkpoint files")
    comm = surface.comm
    saved = Checkpoint(checkpoint, surface, optimizer, maxstep) if checkpoint is not None else None
    history, state = saved.restore() if resume else ([], None)
    calculator = NaolabCalculator(surface)
    atoms = calculator.make_atoms()
    if resume:
        calculator.restore(atoms)

    # All ranks must request each electronic evaluation in the same order.
    # ASE runs locally on the identical results, with one trajectory writer.
    with ExitStack() as stack:
        opt = stack.enter_context(OPTIMIZERS[optimizer](atoms, maxstep=maxstep, comm=DummyMPI(),
                                                       logfile=None if comm.rank else logfile))
        if resume:
            opt.nsteps = history[-1]["step"]
            opt.restore(state)
            atoms.info["relax"] = history[-1]
        writer = None

        def open_trajectory():
            nonlocal writer
            writer = stack.enter_context(Trajectory(trajectory, "a" if resume else "w",
                                                     master=True, comm=DummyMPI()))
            if resume and len(writer) == 0:
                writer.write(atoms)

        def output():
            if saved is not None:
                saved.write(opt, history)
            if writer is not None:
                writer.write(atoms)

        if trajectory is not None:
            root_call(comm, open_trajectory)
        for converged in opt.irun(fmax=fmax, steps=steps):
            if history and history[-1]["step"] == opt.nsteps:
                continue
            point = calculator.commit(atoms)
            if (history and point.info.get("degen_mode") == "jt"
                    and history[-1]["dimension"] != point.info["dimension"]):
                # The branch has split or merged. Discard secant pairs across the change.
                opt.reset_history()
                point.info["optimizer_reset"] = True
            maximum = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
            row = dict(step=opt.nsteps, energy_eV=atoms.get_potential_energy(), fmax=maximum, **point.info)
            atoms.info["relax"] = row
            history.append(row)
            if saved is not None or trajectory is not None:
                root_call(comm, output)
        return RelaxResult(atoms, converged, opt.nsteps, history)


def run_relax(case, *, target=None, optimizer="bfgs", fmax=.03, steps=100, maxstep=.1, trajectory=None,
              logfile=None, checkpoint=None, resume=False, **scf):
    if target is None:
        surface = DFTSurface(case, **scf)
    else:
        from .excited import LRSurface
        surface = LRSurface(case, target=target, **scf)
    try:
        return optimize(surface, optimizer=optimizer, fmax=fmax, steps=steps, maxstep=maxstep,
                        trajectory=trajectory, logfile=logfile, checkpoint=checkpoint, resume=resume)
    finally:
        surface.close()
