"""Fixed-cell ASE adapter. ASE uses eV and Angstrom throughout."""
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixCartesian
from ase.units import Bohr, Ry


class RelaxAtoms(Atoms):
    """Project the step and the optimizer force using the current ionic group."""
    def set_positions(self, newpositions, apply_constraint=True):
        if apply_constraint and isinstance(self.calc, NaolabCalculator):
            point = self.calc.surface.accepted
            if point is not None and point.symmetry is not None:
                origin = point.sites*Bohr
                newpositions = origin + point.symmetry.project(newpositions-origin)
        super().set_positions(newpositions, apply_constraint=apply_constraint)

    def get_forces(self, apply_constraint=True, md=False):
        forces = super().get_forces(apply_constraint=apply_constraint, md=md)
        if apply_constraint and isinstance(self.calc, NaolabCalculator):
            sym = self.calc.trial.symmetry
            if sym is not None:
                forces = sym.project(forces)
        return forces


class NaolabCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, surface):
        super().__init__()
        self.surface = surface
        self.trial = None

    def make_atoms(self):
        g = self.surface.system
        constraints = [FixCartesian(i, mask=~m) for i, m in enumerate(g.movable) if not m.all()]
        return RelaxAtoms(g.symbols, positions=self.surface.initial_sites()*Bohr, masses=g.masses,
                          pbc=True, cell=g.lattice*Bohr, calculator=self, constraint=constraints)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        g = self.surface.system
        if (atoms.get_chemical_symbols() != g.symbols or not atoms.pbc.all()
                or not np.allclose(atoms.cell, g.lattice*Bohr, atol=1e-12, rtol=0)):
            raise ValueError("Relaxation requires a fixed cell, periodicity and atom order")
        super().calculate(atoms, properties, system_changes)
        self.results = {}
        self.trial = None
        self._cache(self.surface.evaluate(atoms.positions/Bohr))

    def restore(self, atoms):
        self.atoms = atoms.copy()
        self._cache(self.surface.accepted)

    def _cache(self, point):
        if not np.isfinite(point.energy) or not np.isfinite(point.forces).all():
            raise RuntimeError("Nonfinite energy or force at trial geometry")
        self.trial = point
        self.results = dict(energy=point.energy*Ry, free_energy=point.energy*Ry,
                            forces=point.forces*(Ry/Bohr))

    def evaluate(self, atoms):
        """Return the cached electronic trial in Ry and Bohr without advancing the reference."""
        self.get_property("forces", atoms)
        return self.trial

    def commit(self, atoms):
        point = self.evaluate(atoms)
        self.surface.commit(point)
        return point
