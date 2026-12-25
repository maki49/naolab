"""Project the RI direct kernel using simultaneous orbits of ordered k pairs."""
from itertools import product

import numpy as np

from .group import pair_orbits
from .pairs import pair_windows, window_slabs


def _group_windows(maps, matrices, holes, electrons):
    """Share a kernel strip between irreps with the same four band windows."""
    groups = {}
    for m, matrix in zip(maps, matrices):
        views = [(w[:2], {k: (sl, x) for k, sl, x in window_slabs(w)})
                 for w in pair_windows(m, holes, electrons)]
        # Both orientations of a static response couple, including ov <- vo.
        for (dest, left), (src, right) in product(views, repeat=2):
            key = tuple((s.start, s.stop, s.step) for s in dest+src)
            groups.setdefault(key, (dest, src, []))[2].append((matrix, left, right))
    return groups.values()


def project_exchange(products, operations, partner, holes, electrons, maps, scale, comm):
    """One matrix per multiplicity space. The caller supplies units, sign and weights.

    Average over partners *before* applying an orbit multiplicity. Different
    irreps can reuse the same strip of B_hh^H V B_ee. Slabs have shape
    (partner, pair, local copy) and never include unrelated k stars.
    """
    matrices = [np.zeros((m.size, m.size), complex) for m in maps]
    groups = _group_windows(maps, matrices, holes, electrons)
    rank, ranks = (0, 1) if comm is None else (comm.rank, comm.size)
    for number, (k, l, size, reverse) in enumerate(pair_orbits(operations)):
        if number % ranks != rank:
            continue
        for dest, src, entries in groups:
            active = [(a, x[k], y[l]) for a, x, y in entries if k in x and l in y]
            if not active:
                continue
            for rows, kernel in products.direct(k, l, partner, *dest, source=src):
                for matrix, (i, left), (j, right) in active:
                    for wa, wb in zip(left, right):
                        v = wa[rows]
                        # Dense transition maps and sparse DFT copy maps share this contraction.
                        if v.shape[1] <= wb.shape[1]:
                            block = (wb.T @ (v.conj().T @ kernel).T).T
                        else:
                            block = v.conj().T @ (wb.T @ kernel.T).T
                        block *= scale*size/len(left)
                        matrix[i, j] += block
                        if reverse:
                            matrix[j, i] += block.conj().T
    for a in matrices:
        if ranks > 1:
            from mpi4py import MPI
            comm.Allreduce(MPI.IN_PLACE, a)
        # Avoid another full copy while removing small numerical skew.
        for start in range(0, len(a), 256):
            i = slice(start, start+256)
            for stop in range(0, start+1, 256):
                j = slice(stop, stop+256)
                avg = .5*(a[i, j]+a[j, i].conj().T)
                a[i, j] = avg
                if start != stop:
                    a[j, i] = avg.conj().T
    return matrices
