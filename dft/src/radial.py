"""Radial integrals shared by geometries of one fixed-cell calculation."""
from contextlib import ExitStack, nullcontext
from functools import cached_property
from pathlib import Path

from abacus_io import load_orbitals
from ao import TwoCenter
from ri.integrals import ri_tables


class RadialTables:
    """Keep AO and RI radial tables, never position-dependent blocks.

    Use as a context manager on every participating rank. The AO table
    modifies its radial mesh, so Gint always receives a separate collection.
    """
    def __init__(self, system):
        self.orbitals = tuple(system.orbitals)
        self.upf = tuple(system.upf)
        self.spinor = system.spinor
        self.stack = ExitStack()
        self._ri = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.stack.close()
        self._ri.clear()
        self.__dict__.pop("ao", None)

    def check(self, system):
        if (self.orbitals, self.upf, self.spinor) != (tuple(system.orbitals), tuple(system.upf), system.spinor):
            raise ValueError("Radial tables do not match the orbital and pseudopotential inputs")

    @cached_property
    def ao(self):
        t = TwoCenter(load_orbitals(self.orbitals), self.upf, spinor=self.spinor)
        return self.stack.enter_context(t)

    def ri(self, lattice, species, files, options, comm):
        shared = comm if comm is not None and comm.size > 1 else None
        # In-memory SCF metadata resolves relative paths and symlinks for LR.
        # Both views of the same files must share a single set of tables.
        settings = dict(options)
        settings["auxiliary_files"] = tuple(Path(p).resolve() for p in options.get("auxiliary_files", ()))
        key = (lattice.tobytes(), tuple(species), tuple(Path(p).resolve() for p in files),
               tuple(sorted(settings.items())), id(shared))
        if key not in self._ri:
            self._ri[key] = self.stack.enter_context(ri_tables(lattice, species, files, options, comm))
        return nullcontext(self._ri[key])
