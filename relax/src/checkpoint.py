"""One accepted electronic point and its ASE optimizer state, atomically saved together."""
import hashlib
import json
from pathlib import Path

import numpy as np
from ase.io.jsonio import decode, encode
from ase import optimize as ase_optimize

from abacus_io import save_result
from linalg.parallel import root_call
from .surface import Point


class _MemoryRestart:
    """Intercept ASE's dump before the trial SCF. Persist it only on commit."""
    data = None

    def dump(self, data):
        self.data = data

    def load(self):
        return self.data

    def reset_history(self):
        self.initialize()
        self.data = None

    def state(self):
        return dict(data=self.data)

    def restore(self, state):
        self.data = state["data"]
        if self.data is not None:
            self.read()


class BFGS(_MemoryRestart, ase_optimize.BFGS):
    pass


class LBFGS(_MemoryRestart, ase_optimize.LBFGS):
    pass


class FIRE(_MemoryRestart, ase_optimize.FIRE):
    # FIRE.dump saves velocity and timestep, but omits its adaptive counters.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dt0 = self.dt

    def state(self):
        return dict(data=self.data, a=self.a, n=self.Nsteps)

    def restore(self, state):
        super().restore(state)
        self.a, self.Nsteps = state["a"], state["n"]

    def reset_history(self):
        super().reset_history()
        self.a, self.Nsteps, self.dt = self.astart, 0, self.dt0


OPTIMIZERS = {"bfgs": BFGS, "lbfgs": LBFGS, "fire": FIRE}


def signature(surface, optimizer, maxstep):
    """Account for actual pseudopotentials, basis, mesh, constraints and LR settings."""
    def convert(value):
        if isinstance(value, Path):
            return str(value.resolve())
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        raise TypeError(f"Unsupported checkpoint setting {type(value)}")

    g = surface.system
    files = [*g.orbitals, *g.upf, *getattr(g, "ri", {}).get("auxiliary_files", [])]
    settings = dict(version=1, system=vars(g), method=surface.settings(), optimizer=optimizer,
                    maxstep=float(maxstep), files=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files])
    return json.dumps(settings, default=convert, sort_keys=True)


class Checkpoint:
    def __init__(self, path, surface, optimizer, maxstep):
        self.path = Path(path)
        self.surface = surface
        self.signature = root_call(surface.comm, lambda: signature(surface, optimizer, maxstep))

    def write(self, opt, history):
        """Called on rank zero after a successful electronic calculation and commit."""
        p = self.surface.accepted
        arrays = dict(signature=self.signature, sites=p.sites, energy=p.energy, forces=p.forces,
                      density=p.density, history=encode(history), optimizer=encode(opt.state()))
        r = p.reference
        if r is not None:
            arrays.update(coefficients=r.coefficients, amplitudes=r.x, group=r.group, mixing=r.mixing,
                          windows=np.asarray(r.windows, dtype=int))
        save_result(self.path, arrays)

    def restore(self):
        surface = self.surface

        def read():
            with np.load(self.path, allow_pickle=False) as saved:
                if str(saved["signature"]) != self.signature:
                    raise ValueError("Checkpoint inputs, LR settings, optimizer or maxstep changed")
                return dict(saved)

        data = root_call(surface.comm, read, buffers=True)
        history = decode(str(data["history"]), always_array=False)
        for row in history:
            if "group" in row:
                row["group"] = tuple(row["group"])
        info = {k: v for k, v in history[-1].items() if k not in ("step", "energy_eV", "fmax")}
        g = surface.system.with_positions(data["sites"])
        point = Point(g.sites, float(data["energy"]), data["forces"], data["density"], surface.symmetry(g), info)
        if "group" in info:
            from lr.state_track import Reference
            point.reference = Reference(g.sites, data["coefficients"], data["amplitudes"],
                                        tuple(map(int, data["group"])), data["mixing"],
                                        tuple(map(tuple, data["windows"])))
        surface.accepted = point
        return history, decode(str(data["optimizer"]), always_array=False)
