"""Apply exchange to reduced pair amplitudes without a four-index kernel."""
from itertools import product

import numpy as np

from .group import pair_orbits
from .pairs import pair_windows


def _contract(left, right, x):
    """sum_P left[P,i,j] X[j,b] right[P,a,b], for each partner separately."""
    # Choose the smaller of (i,b) and (j,a) for the intermediate.
    if left.shape[1]*right.shape[2] <= left.shape[2]*right.shape[1]:
        return ((left @ x) @ right.swapaxes(1, 2)).sum(axis=0)
    return (left @ (x @ right.swapaxes(1, 2))).sum(axis=0)


def add_factors(left, right, x, y, weight, reverse=None):
    """A strip of metric-weighted factors and the adjoint on a distinct reverse orbit."""
    for a in range(len(x)):
        y[a] += weight*_contract(left, right, x[a])
    if reverse is not None:
        u, v = reverse
        lh = left.conj().swapaxes(1, 2)
        rh = right.conj().swapaxes(1, 2)
        for a in range(len(u)):
            v[a] += weight*_contract(lh, rh, u[a])


class FactorizedExchange:
    """Shared half transforms and ordered pair orbits at fixed transfer Q.

    Keep all partners of a *vector* so that the group average can be taken
    on the output. No transported basis slabs or dense reduced matrix.
    """

    def __init__(self, products, operations, partner, holes, electrons, scale, comm):
        self.products, self.partner = products, partner
        self.holes, self.electrons = holes, electrons
        self.comm = comm
        rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
        self.pairs = [pair for i, pair in enumerate(pair_orbits(operations)) if i % size == rank]
        self.scale = scale
        self.nbytes = products.nbytes

    def _add_pair(self, k, l, dest, src, x, y, weight, reverse):
        K, L = self.partner[[k, l]]
        h, e = dest
        j, b = src
        for left, right in self.products.factors(k, l, K, L, h, j, e, b):
            add_factors(left, right, x, y, weight, reverse)

    def apply(self, mapping, z):
        d, nk = mapping.dimension, len(self.partner)
        z = np.asarray(z).reshape(mapping.size)
        branches = []
        for h, e, cols, part in pair_windows(mapping, self.holes, self.electrons):
            frame = self.products.coeff
            shape = (d, nk, frame[:, :, h].shape[-1], frame[:, :, e].shape[-1])
            x = part.partners(z[cols]).T.reshape(shape).swapaxes(0, 1)
            branches.append(((h, e), cols, part, x, np.zeros(x.shape, complex)))
        # For static response the two orientations form one direct sum.
        # Each output orientation couples to *both* input orientations.
        for k, l, count, reverse in self.pairs:
            for (dest, _, _, u, y), (src, _, _, x, v) in product(branches, repeat=2):
                self._add_pair(k, l, dest, src, x[l], y[k], self.scale*count/d,
                               (u[k], v[l]) if reverse else None)
        out = np.zeros(mapping.size, complex)
        for _, cols, part, _, y in branches:
            for a in range(d):
                out[cols] += part.project(y[:, a], partner=a)
        if self.comm is not None and self.comm.size > 1:
            from mpi4py import MPI
            self.comm.Allreduce(MPI.IN_PLACE, out)
        return out


def factorized_exchange(options, products, operations, partner, holes, electrons, scale, comm, reserved,
                        *, coupled=False):
    """One operator for all requested irreps at the same Q and in the same band gauge."""
    args = products, operations, partner, holes, electrons, scale, comm
    if options.exchange == "ri-aux":
        from .auxiliary import AuxiliaryExchange
        return AuxiliaryExchange(*args, max_bytes=options.limit-reserved, coupled=coupled)
    return FactorizedExchange(*args)
