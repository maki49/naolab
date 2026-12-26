"""Directed transition exchange, with primitive-cell orbits on the BvK mesh."""
import numpy as np


class ExchangeStars:
    """Select LibRI outputs and route them to the owners of symmetry images.

    Label an orbit by primitive (i,j,R), including all relative translations.
    Convert to the explicit Q cell *after* applying the rotation. Even a
    rotation that does not preserve that diagonal cell can preserve the BvK
    mesh. Only the first endpoint of a representative is fixed in cell zero.
    """

    def __init__(self, symmetry, indices, mesh, repeat, comm):
        self.indices = tuple(indices)
        self.comm = comm
        self.period = mesh//repeat
        cells = np.indices(repeat).reshape(3, -1).T
        nat = len(symmetry.operations[0].perm)
        rows = np.array_split(np.arange(nat*len(cells)), comm.size)
        owner = np.repeat(np.arange(comm.size), [len(r) for r in rows])
        self.send = [set() for _ in rows]
        self.local = {}
        self.sectors = []
        self.count = int(nat*nat*np.prod(mesh)*len(cells))

        def native(i, j, r, cell=0):
            # R = t_j - t_i + repeat * R_super
            end = cells[cell]+r
            return (i+nat*cell, j+nat*np.ravel_multi_index(tuple(end % repeat), repeat),
                    tuple((end//repeat) % self.period))

        seen = set()
        for i, j, *r in np.ndindex(nat, nat, *mesh):
            if (i, j, tuple(r)) in seen:
                continue
            key = native(i, j, r)
            self.sectors.append(key)
            for a in self.indices:
                op = symmetry.operations[a]
                u, v = op.perm[i], op.perm[j]
                delta = (op.w @ r + op.shift[j] - op.shift[i]) % mesh
                image = u, v, tuple(delta)
                if image in seen:
                    continue
                seen.add(image)
                targets = []
                for cell, t in enumerate(cells):
                    dst = native(u, v, delta, cell)
                    rank = owner[dst[0]]
                    if owner[i] == comm.rank:
                        self.send[rank].add(key)
                    if rank == comm.rank:
                        phase = np.exp(2j*np.pi*symmetry.q @ (t-op.shift[i]))
                        targets.append((dst, phase))
                if targets:
                    self.local.setdefault(key, []).append((a, op.rotations[i], op.rotations[j], targets))
        if len(seen) != nat*nat*np.prod(mesh):
            raise ValueError("Incomplete directed exchange orbits")

    def restore(self, representatives, actions):
        """Mix complex partners only after combining the two real contractions."""
        if self.comm.size > 1:
            data = self.comm.alltoall([{k: representatives[k] for k in keys if k in representatives}
                                       for keys in self.send])
            representatives = {k: v for batch in data for k, v in batch.items()}
        for key, blocks in representatives.items():
            for a, left, right, targets in self.local[key]:
                # actions[a] maps the rotated inputs back to the requested columns.
                mixed = np.einsum("ab,aij->bij", actions[a], blocks)
                rotated = left.conj() @ mixed @ right.T
                for target, phase in targets:
                    yield target, phase*rotated
