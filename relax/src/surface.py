"""One electronic calculation per candidate geometry. Units are Ry and Bohr."""
from dataclasses import dataclass, field
import warnings

import numpy as np

from dft import System, read_system, run_scf
from dft.src.radial import RadialTables
from linalg.parallel import get_comm
from .symmetry import IonicSymmetry


@dataclass
class Point:
    sites: np.ndarray
    energy: float
    forces: np.ndarray
    density: np.ndarray
    symmetry: IonicSymmetry | None
    info: dict = field(default_factory=dict)
    reference: object = None


def density_fields(state):
    if state["nspin"] == 2:
        return state["spin_density"]
    charge = state["density"][None]
    if state["nspin"] == 4:
        return np.concatenate((charge, state["magnetization_density"]))
    return charge


class DFTSurface:
    def __init__(self, case, *, comm=None, symmetry=None, symmetry_tol=1e-6, **scf):
        self.system = g = case if isinstance(case, System) else read_system(case)
        self.comm = get_comm(comm)
        self.mode = g.symmetry if symmetry is None else symmetry
        self.tol = symmetry_tol
        self.initial_density = scf.pop("initial_density", None)
        self.options = scf
        self.radial = RadialTables(g)
        self.accepted = None

    def settings(self):
        return dict(symmetry=self.mode, symmetry_tol=self.tol, scf=self.options)

    def close(self):
        self.radial.close()

    def symmetry(self, g):
        return IonicSymmetry(g, self.tol) if self.mode == 1 else None

    def initial_sites(self):
        if self.accepted is not None:
            return self.accepted.sites.copy()
        sites = self.system.sites.copy()
        sym = self.symmetry(self.system)
        if sym is not None:
            if np.any(abs(sym.correction[~self.system.movable]) > 1.e-12):
                raise ValueError("Symmetrizing the input would move a frozen coordinate")
            sites += sym.correction*self.system.movable
        return sites

    def evaluate(self, sites):
        """Evaluate a trial without changing the reference for subsequent trials."""
        g = self.system.with_positions(sites)
        sym = self.symmetry(g)
        initial = self.initial_density if self.accepted is None else self.accepted.density
        state = run_scf(g, forces=True, comm=self.comm, symmetry=self.mode, symmetry_tol=self.tol,
                        radial=self.radial, initial_density=initial, **self.options)
        if not state["converged"]:
            raise RuntimeError(f"Unconverged SCF at trial geometry, residual {state['residual']:.3g}")
        info = dict(iterations=state["iterations"], residual=state["residual"],
                    nk=len(state.get("irreducible_indices", g.k)),
                    operations=state.get("symmetry_operations", 1))
        point = Point(g.sites, state["free_energy_Ry"], state["forces_Ry_per_bohr"],
                      density_fields(state), sym, info)
        return self._finish(point, state)

    def _finish(self, point, state):
        return point

    def commit(self, point):
        """Advance only after the optimizer has finished an ionic step."""
        if self.accepted is not None and point.symmetry is not None:
            old, new = self.accepted.symmetry.signature, point.symmetry.signature
            before, after = self.accepted.info, point.info
            if not self.comm.rank:
                if old != new:
                    warnings.warn(f"Space group changed ({len(old)} to {len(new)} operations)",
                                  RuntimeWarning, stacklevel=2)
                elif any(before[k] != after[k] for k in ("operations", "nk")):
                    warnings.warn("Mesh-compatible symmetry changed. SCF representatives were recomputed",
                                  RuntimeWarning, stacklevel=2)
        self.accepted = point
