"""Gamma AO blocks on a serial or slab-distributed real-space grid."""
from math import isqrt

import numpy as np

from linalg.parallel import root_call
from periodic.domain import GridDomain
from .grid import density as ao_density, vlocal
from .two_center import two_center_derivatives


class GammaGridDomain(GridDomain):
    """Distribute Gamma-point AO matrices over a two-dimensional process grid."""

    def __init__(self, mesh, comm=None):
        super().__init__(mesh, comm)
        # Parallel_Blkcyclic::init_grid without swap_grid uses the closest factors, Pr <= Pc.
        pr = isqrt(self.size)
        while self.size % pr:
            pr -= 1
        self.process_grid = (pr, self.size // pr)

    def integrator(self, lattice, sites, species, basis, device='cpu', *, block_size=8):
        from pyabacus.ModuleGint import GridIntegrator, DistributedGridIntegrator
        args = (lattice, sites, species, basis, self.mesh)
        if self.comm is None:
            return GridIntegrator(*args, device=device)
        return DistributedGridIntegrator(*args, comm=self.comm, process_grid=self.process_grid,
                                         block_size=block_size, device=device, grid_slice=self.real_slice)

    def full_density(self, grid, local):
        """Assemble one Gamma AO density from disjoint block-cyclic rectangles."""
        if self.comm is None:
            return local
        full = np.zeros((grid.nao, grid.nao), dtype=local.dtype)
        full[np.ix_(grid.rows, grid.cols)] = local
        return self.sum(full)

    def density(self, grid, dm):
        if self.comm is not None:
            dm = dm[np.ix_(grid.rows, grid.cols)]
        return ao_density(grid, dm)

    def orbital_density(self, grid, left, amplitude, right):
        if self.comm is not None:
            left, right = left[grid.rows], right[grid.cols]
        return ao_density(grid, left @ amplitude @ right.T)

    def project(self, grid, potential, left, right):
        if self.comm is not None:
            left, right = left[grid.rows], right[grid.cols]
        return self.sum(left.T @ vlocal(grid, potential) @ right)

    def ao_axes(self, grid, coeff):
        """Coefficient rows used on either side of a local AO fragment."""
        if self.comm is None:
            return coeff, coeff
        return coeff[grid.rows], coeff[grid.cols]

    def global_layout(self, grid):
        if self.comm is None:
            return grid.block_layout
        local = [(*key, 0, 0, 0) for key in grid.block_shapes]

        if self.size == 1:
            return local
        keys = [b[:3] for b in local]
        batches = self.comm.gather(keys, root=0)
        if self.comm.rank == 0:
            return [(*key, 0, 0, 0) for key in sorted(set().union(*batches))]
        return None


def grid_derivatives(comm, distributed, grid, basis, projectors, lattice, sites, species, *, radial=None):
    """Compute local Gamma AO axes on each rank, or broadcast one replicated calculation."""
    args = basis, projectors, lattice, sites, species
    if distributed:
        return two_center_derivatives(*args, grid.block_shapes, grid.rows, grid.cols,
                                      tables=radial.ao if radial is not None else None)
    def replicated():
        tables = radial.ao if radial is not None else None
        return two_center_derivatives(*args, grid.block_layout, tables=tables)
    return root_call(comm, replicated, buffers=True)
