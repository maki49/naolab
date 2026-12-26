"""Invariant density pairs for scalar SCF in a fixed orthonormal AO frame."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag
from scipy.sparse import csr_matrix

from .group import stars


@dataclass
class _Star:
    owner: int
    members: np.ndarray
    moves: np.ndarray
    columns: slice
    weight: float
    duplicate: csr_matrix
    image: object


def _duplicate(blocks, n):
    """Copy P[b,c] to pair (hole=c, electron=b) for every partner."""
    rows, cols, factors = [], [], []
    offset = start = 0
    for z in blocks:
        d, _, m = z.shape
        for _ in range(d):
            indices = offset+np.arange(m)
            rows.extend((indices[None, :]*n + indices[:, None]).ravel())
            cols.extend(start+np.arange(m*m))
            factors.extend(np.full(m*m, 1/np.sqrt(d)))
            offset += m
        start += m*m
    return csr_matrix((factors, (rows, cols)), shape=(n*n, start))


class InvariantDensityMap:
    """The trivial Q=0 pair irrep, with one matrix unit per pair of copies.

    Use unitary stars for the complex-linear integral kernels. Time reversal
    may relate two such stars in the SCF solve. Impose it only at the AO
    boundary, conjugating the whole copy matrix in the transported frame.
    """

    dimension = 1

    def __init__(self, symmetry, overlap, blocks):
        self.sym, self.blocks = symmetry, blocks
        self.n = overlap.shape[-1]
        self.operations = tuple(op for op in symmetry.ops if not op.anti)
        self.irrep = np.ones((len(self.operations), 1, 1))
        self.dual = [tuple(s @ z for z in basis) for s, basis in zip(overlap, blocks)]
        self.reverse = [next((op for op in symmetry.ops if op.anti and op.targets[r] == r), None)
                        for r in symmetry.reps]
        self.parts = []
        self.size = 0
        for r, members, moves, _ in stars(self.operations):
            ir = symmetry.owner[r]
            weight = symmetry.weights[members].sum()
            copy = _duplicate(blocks[ir], self.n)
            copy *= np.sqrt(symmetry.weights[r]/weight)
            columns = slice(self.size, self.size+copy.shape[1])
            self.parts.append(_Star(ir, members, moves, columns, weight, copy, symmetry.images[r]))
            self.size = columns.stop

    def orbital_frame(self):
        """Transport *all* orthonormal columns independently of the occupied window."""
        frame = np.empty((len(self.sym.k), self.n, self.n), complex)
        for part in self.parts:
            a = np.column_stack([v for z in self.blocks[part.owner] for v in z])[None]
            r = part.members[0]
            if part.image is not None:
                a = part.image.transform(a, self.sym.k[r], matrix=False)
            for k, j in zip(part.members, part.moves):
                frame[k] = a[0] if k == r else self.operations[j].transform(
                    a, self.sym.k[k], matrix=False)[0]
        return frame

    def slabs(self):
        for part in self.parts:
            for k in part.members:
                yield k, part.columns, (part.duplicate,)

    def partners(self, p):
        x = np.empty((len(self.sym.k), self.n**2), complex)
        for part in self.parts:
            x[part.members] = part.duplicate @ p[part.columns]
        return x.reshape(-1, 1)

    def project(self, vector, partner=0):
        y = np.asarray(vector).reshape(len(self.sym.k), -1)
        p = np.empty(self.size, complex)
        for part in self.parts:
            p[part.columns] = part.duplicate.T @ y[part.members].sum(axis=0)
        return p

    def _time_even(self, ir, a):
        op = self.reverse[ir]
        if op is None:
            return a
        k = self.sym.k[self.sym.reps[ir]]
        return .5*(a+op.transform(a[None], k, matrix=True)[0])

    def pack_density(self, dm):
        """Unweighted AO P -> sqrt(star weight * dimension) times each copy block."""
        p = np.empty(self.size, complex)
        for part in self.parts:
            a = self._time_even(part.owner, dm[part.owner])
            out = p[part.columns]
            start = 0
            for dual in self.dual[part.owner]:
                block = (dual.conj().swapaxes(-1, -2) @ a @ dual).mean(axis=0)
                out[start:start+block.size] = np.sqrt(part.weight*len(dual))*block.ravel()
                start += block.size
            if part.image is not None and part.image.anti:
                out[:] = out.conj()
        return p

    def density_factors(self, p):
        """Factor the unweighted SA density into signed occupied columns per k.

        Only the small copy blocks need eigensolves. Replicate their factors
        over partners in exactly the order used by orbital_frame().
        """
        factors = [None]*len(self.sym.k)
        for part in self.parts:
            data = p[part.columns]
            rotations, signs = [], []
            start = 0
            for z in self.blocks[part.owner]:
                d, _, m = z.shape
                block = data[start:start+m*m].reshape(m, m)/np.sqrt(part.weight*d)
                f, u = np.linalg.eigh(.5*(block+block.conj().T))
                # Remove roundoff in the null space, retaining negative smearing weights.
                keep = abs(f) > np.finfo(float).eps*m*max(1., abs(f).max())
                rotations.extend([u[:, keep]*np.sqrt(abs(f[keep]))]*d)
                signs.extend([np.sign(f[keep])]*d)
                start += m*m
            pair = block_diag(*rotations), np.concatenate(signs)
            for k in part.members:
                factors[k] = pair
        return factors

    def unpack_potential(self, vector):
        """Weighted adjoint of pack_density on Hermitian, time-even matrices."""
        potentials = np.zeros((len(self.blocks), self.n, self.n), complex)
        for part in self.parts:
            ir = part.owner
            data = vector[part.columns]
            if part.image is not None and part.image.anti:
                data = data.conj()
            start = 0
            for dual in self.dual[ir]:
                m = dual.shape[-1]
                block = data[start:start+m*m].reshape(m, m)/np.sqrt(part.weight*len(dual))
                v = (dual @ block @ dual.conj().swapaxes(-1, -2)).sum(axis=0)
                potentials[ir] += v*(part.weight/self.sym.star_weights[ir])
                start += m*m
        for ir, v in enumerate(potentials):
            potentials[ir] = self._time_even(ir, .5*(v+v.conj().T))
        return potentials
