"""Project ionic steps in the magnetic space group at a fixed cell."""
import numpy as np

from dft.src.symmetry import _operations
from symbasis.group import _permutation, _tree


class IonicSymmetry:
    """Use the crystal group for ions even if the electronic meshes lower it."""
    def __init__(self, system, tol):
        lattice = system.lattice
        inv = np.linalg.inv(lattice)
        frac = system.sites @ inv
        tree = _tree(frac)
        self.operations = []
        self.signature = set()
        self.correction = np.zeros_like(frac)
        blocked = np.zeros((len(frac), 3, 3))
        for w, t, anti, flip in _operations(system, 1, frac, tol):
            moved = frac @ w.T + t
            perm = _permutation(tree, moved, tol*np.linalg.norm(inv))
            if perm is None:
                raise ValueError("Ambiguous symmetry mapping of atomic sites")
            key = (tuple(w.flat), tuple(perm), anti, flip)
            if key in self.signature:
                continue
            self.signature.add(key)
            q = lattice.T @ w @ inv.T
            self.operations.append((perm, q))
            error = moved-frac[perm]
            self.correction[perm] += (error-np.rint(error)) @ lattice
            # A frozen direction on any partner constrains the whole orbit.
            blocked[perm] += (q * (~system.movable)[:, None, :]) @ q.T
        self.correction /= len(self.operations)
        values, axes = np.linalg.eigh(blocked)
        self.free = (axes * (values < 1e-10)[:, None, :]) @ axes.swapaxes(1, 2)
        self.movable = system.movable

    def project(self, vectors):
        out = np.zeros_like(vectors)
        for perm, q in self.operations:
            out[perm] += vectors @ q.T
        out /= len(self.operations)
        return np.einsum("aij,aj->ai", self.free, out)*self.movable
