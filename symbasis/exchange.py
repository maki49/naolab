"""Project the RI direct kernel using simultaneous orbits of ordered k pairs."""
import numpy as np

from .group import pair_orbits


def project_exchange(products, operations, partner, holes, electrons, maps, scale, comm):
    """One matrix per multiplicity space. The caller supplies units, sign and weights.

    Average over partners *before* applying an orbit multiplicity. Different
    irreps can reuse the same strip of B_hh^H V B_ee. Slabs have shape
    (partner, pair, local copy) and never include unrelated k stars.
    """
    slabs = [{k: (sl, w) for k, sl, w in m.slabs()} for m in maps]
    matrices = [np.zeros((m.size, m.size), complex) for m in maps]
    for number, (k, l, size, reverse) in enumerate(pair_orbits(operations)):
        if number % comm.size != comm.rank:
            continue
        active = [(a, w[k], w[l]) for a, w in zip(matrices, slabs) if k in w and l in w]
        if not active:
            continue
        for rows, kernel in products.direct(k, l, partner, holes, electrons):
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
        if comm.size > 1:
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
