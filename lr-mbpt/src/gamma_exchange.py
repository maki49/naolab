"""Density-factor RI for the real Gamma AO layout used by LR and Z vectors."""
import numpy as np

from linalg.parallel import root_call
from ri.low_rank import Factors, RIBlocks, exchange_force, exchange_matrix, factor_density
from symbasis.force_orbits import BondOrbits


def _gamma(blocks):
    # Native LibRI folds the BvK period before applying each block threshold.
    out = {}
    for (i, j, _), block in blocks.items():
        key = (i, j, (0, 0, 0))
        out[key] = out[key]+block if key in out else block
    return out


class GammaExchange:
    """Provide the same local AO rectangles and globally summed forces as RIExchange."""

    def __init__(self, system, cs, vs, dc, dv, native=None):
        self.native = native
        self.domain = system.domain
        self.grid = system.grid
        gradients = grad_thresholds = None
        if dc is not None:
            gradients = (tuple(map(_gamma, dc)), tuple(map(_gamma, dv)))
            grad_thresholds = dict(c_threshold=float(system.input["exx_c_grad_threshold"]),
                                   v_threshold=float(system.input["exx_v_grad_threshold"]))
        thresholds = dict(c_threshold=system.c_threshold, v_threshold=system.v_threshold)
        blocks = RIBlocks(np.ones(3, int), np.zeros((1, 3)), system.nao_per_atom, _gamma(cs), _gamma(vs),
                          gradients, thresholds, grad_thresholds, self.domain.comm)
        self.products = blocks.products()
        self.screened = any(thresholds.values()) or any((grad_thresholds or {}).values())

    def _factors(self, p):
        p = self.domain.full_density(self.grid, p)
        # A transition density is directed. Only diagonalize a Hermitian
        # density, retaining the signs of the relaxed-density eigenvalues.
        def decompose():
            return factor_density(p[None], hermitian=np.array_equal(p, p.T))[0]

        if self.domain.size == 1:
            return decompose()
        # A degenerate singular subspace may have a different basis on each
        # rank. Split the columns of one common decomposition.
        return root_call(self.domain.comm, decompose, buffers=True)

    def apply_exchange(self, p):
        if self.native is not None:
            return self.native.apply_exchange(p)
        return self.matrix(self._factors(p))

    def matrix(self, f):
        """Distribute the rank of D, then return the local AO rectangle."""
        if self.domain.size > 1:
            s = slice(self.domain.comm.rank, None, self.domain.size)
            f = Factors(f.left[:, s], f.sign[s], None if f.right is None else f.right[:, s])
        h = exchange_matrix(self.products, [f])[0].real
        if self.domain.comm is not None:
            return self.domain.sum(h)[np.ix_(self.grid.rows, self.grid.cols)]
        return h

    def exchange_force(self, left, right, *, operations=()):
        bonds = BondOrbits(operations, self.screened)
        a = [self._factors(left)]
        b = a if left is right else [self._factors(right)]
        partial = exchange_force(self.products, a, b, bonds=bonds.weights)
        return bonds.restore(self.domain.sum(partial))


def transition_field(exchange, density, occ, x, virt):
    """Apply K[occ X virt^T]. The solver already has factors on every rank."""
    if not isinstance(exchange, GammaExchange) or exchange.native is not None:
        return exchange.apply_exchange(density)
    left, right = (occ, virt @ x.T) if len(x) <= x.shape[1] else (occ @ x, virt)
    return exchange.matrix(Factors(left, np.ones(left.shape[1]), right))
