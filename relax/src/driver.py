"""Ionic step scheduling. Electronic trials never advance the accepted state."""
from dataclasses import dataclass
import numpy as np
from ase.optimize import BFGS, FIRE, LBFGS

from .calculator import NaolabCalculator
from .surface import DFTSurface


OPTIMIZERS = {"bfgs": BFGS, "lbfgs": LBFGS, "fire": FIRE}


@dataclass
class RelaxResult:
    atoms: object
    converged: bool
    steps: int
    history: list


def optimize(surface, *, optimizer="bfgs", fmax=.03, steps=100, maxstep=.1, trajectory=None, logfile=None):
    """Drive an existing surface, using eV/Å and Å for fmax and maxstep."""
    if not 0 < fmax < np.inf or not 0 < maxstep < np.inf or steps < 0:
        raise ValueError("Require positive fmax and maxstep and nonnegative steps")
    calculator = NaolabCalculator(surface)
    atoms = calculator.make_atoms()
    history = []
    with OPTIMIZERS[optimizer](atoms, maxstep=maxstep, trajectory=trajectory, logfile=logfile) as opt:
        for converged in opt.irun(fmax=fmax, steps=steps):
            point = calculator.commit(atoms)
            if (history and point.info.get("degen_mode") == "jt"
                    and history[-1]["dimension"] != point.info["dimension"]):
                # The branch has split or merged. Discard secant pairs across the change.
                opt.initialize()
                point.info["optimizer_reset"] = True
            maximum = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
            history.append(dict(step=opt.nsteps, energy_eV=atoms.get_potential_energy(),
                                fmax=maximum, **point.info))
        return RelaxResult(atoms, converged, opt.nsteps, history)


def run_relax(case, *, target=None, optimizer="bfgs", fmax=.03, steps=100, maxstep=.1, trajectory=None,
              logfile=None, **scf):
    if target is None:
        surface = DFTSurface(case, **scf)
    else:
        from .excited import LRSurface
        surface = LRSurface(case, target=target, **scf)
    try:
        return optimize(surface, optimizer=optimizer, fmax=fmax, steps=steps, maxstep=maxstep,
                        trajectory=trajectory, logfile=logfile)
    finally:
        surface.close()
