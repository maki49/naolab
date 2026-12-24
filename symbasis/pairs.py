"""Isometries from multiplicity coordinates to (k, hole, electron) rows."""
from operator import index

import numpy as np

from .basis import intertwiners


def pair_windows(mapping, holes, electrons):
    """(initial bands, final bands, reduced slice, map) for each orientation."""
    return getattr(mapping, "windows", ((holes, electrons, slice(0, mapping.size), mapping),))


def window_slabs(window):
    """Translate a window's local column slices to the entire reduced block."""
    _, _, cols, mapping = window
    for k, sl, w in mapping.slabs():
        yield k, slice(cols.start+sl.start, cols.start+sl.stop), w


class TransitionMap:
    """Store the independent columns only on representatives, transport on demand."""

    def __init__(self, sym, label, *, collect):
        self.sym = sym
        self.label = label = index(label)
        if not 0 <= label < len(sym.irreps) or not sym.multiplicities[label]:
            raise ValueError("Expected a nonempty irrep index for this Q and band window")
        self.irrep = sym.irreps[label]
        self.dimension = self.irrep.shape[-1]
        self.size = int(sym.multiplicities[label])
        self.parts = []
        start = 0
        for star in sym.stars:
            m = star.multiplicities[label]
            if not m:
                continue
            h, r = star.stabilizer, star.representative
            factors = sym.holes[h, r], sym.electrons[h, r]
            # Use exactly the same independent columns on all ranks.
            basis = collect(lambda: intertwiners(factors, self.irrep[h])) / np.sqrt(len(star.members))
            if basis.shape[1] != m:
                raise ValueError("Stabilizer projector rank disagrees with its character")
            self.parts.append((star, slice(start, start+m), basis))
            start += m

    @property
    def slab_bytes(self):
        """Storage for all transported copies during exchange projection."""
        rows = int(np.prod(self.sym.shape[1:]))
        copies = sum(len(star.members)*(sl.stop-sl.start) for star, sl, _ in self.parts)
        return 16*self.dimension*copies*rows

    def reduced_diagonal(self, values):
        """Diagonal on the independent columns for an invariant band-pair diagonal.

        Each connected projector component mixes only equal values (e.g. a
        degenerate band gap). Average over partners and include the star norm.
        """
        out = np.empty(self.size, dtype=np.result_type(values, float))
        for star, sl, basis in self.parts:
            delta = np.repeat(values[star.representative].ravel(), self.dimension)
            out[sl] = (abs(basis).power(2).T @ delta) * (len(star.members)/self.dimension)
        return out

    def slabs(self):
        """Yield k, active columns and all W[k,partner] blocks, one k at a time."""
        d = self.dimension
        _, no, nv = self.sym.shape
        for star, sl, basis in self.parts:
            r = star.representative
            base = basis.toarray().reshape(no*nv, d, -1).transpose(1, 0, 2).reshape(d, -1)
            for k, op in zip(star.members, star.moves):
                mixed = self.irrep[op].conj() @ base
                x = mixed.reshape(d, no*nv, -1).transpose(0, 2, 1).reshape(-1, no, nv)
                y = self.sym.holes[op, r] @ x @ self.sym.electrons[op, r].T
                yield k, sl, y.reshape(d, -1, no*nv).transpose(0, 2, 1)

    def _columns(self, z, columns):
        z = np.asarray(z).reshape(self.size)
        nk, no, nv = self.sym.shape
        out = np.zeros((nk, len(columns), no, nv), complex)
        for star, sl, basis in self.parts:
            r, g = star.representative, star.moves
            loc = (basis @ z[sl]).reshape(no*nv, self.dimension)
            # X_k = U_g(r) X_r D_g^H. Apply the two factors of U separately.
            pairs = self.irrep[g][:, columns].conj() @ loc.T
            out[star.members] = (self.sym.holes[g, r, None]
                                 @ pairs.reshape(len(g), len(columns), no, nv)
                                 @ self.sym.electrons[g, r, None].swapaxes(-1, -2))
        return out.swapaxes(0, 1).reshape(len(columns), -1).T

    def partners(self, z):
        """All orthogonal partners as columns, with a common coefficient vector."""
        return self._columns(z, np.arange(self.dimension))

    def expand(self, z, partner=0):
        return self._columns(z, [partner])[:, 0]

    def project(self, vector, partner=0):
        """Adjoint of expand, summing the entire star for each representative."""
        y = np.asarray(vector).reshape(self.sym.shape)
        z = np.empty(self.size, complex)
        for star, sl, basis in self.parts:
            r, g = star.representative, star.moves
            back = (self.sym.holes[g, r].conj().swapaxes(-1, -2)
                    @ y[star.members] @ self.sym.electrons[g, r].conj())
            loc = back.reshape(len(g), -1).T @ self.irrep[g, partner]
            z[sl] = (basis.T @ loc.ravel().conj()).conj()
        return z
