"""Project two derivatives of the frozen RI interactions onto TDA roots."""
from functools import lru_cache

import numpy as np

from ri.curvature import curvatures, splits
from ri.low_rank import matrix_pairs


def _direct(terms, y, x):
    """Project sum h^H e in occupied strips without a full pair-space Hessian."""
    _, ni, na = y.shape
    _, nj, nb = x.shape
    width = max(1, (32 << 20)//(16*nj*na*nb))
    out = np.zeros((len(y), len(x)), complex)
    right = x.reshape(len(x), -1).T
    for h, e in terms:
        n = len(h)
        for start in range(0, ni, width):
            rows = slice(start, start+width)
            mat = h[:, rows].reshape(n, -1).conj().T @ e.reshape(n, -1)
            mat = mat.reshape(-1, nj, na, nb).transpose(0, 2, 1, 3)
            left = y[:, rows].reshape(len(y), -1).conj()
            out += left @ mat.reshape(-1, nj*nb) @ right
    return out


def _pair_terms(basis, derivative, screened, exchange):
    """Factor H^H W E as (W H)^H E and similarly for bare BSE exchange."""
    base = derivative.base
    _, occ, virt, amp = basis.roots[0].channels[0]
    _, _, nv, nc = amp.shape

    def cache(width):
        return lru_cache(maxsize=(32 << 20)//(16*base.naux*width))

    occupied = cache(nv*nv)(derivative.vertex_function(occ, occ))
    empty = cache(nc*nc)(derivative.vertex_function(virt, virt))

    @cache(nv*nv)
    def weighted(k, l, legs):
        return derivative.weighted(lambda part: occupied(k, l, part), base.transfer(k, l), legs,
                                   screened=screened)

    def direct(k, l, K, L, legs):
        for a, b in splits(legs):
            yield weighted(k, l, derivative.reverse(a)), empty(K, L, b)

    if not exchange:
        return direct, None
    pair = derivative.vertex_function(occ, virt)

    @cache(len(amp))
    def transition(i, legs):
        root = basis.roots[i]
        x = root.channels[0][-1]
        return sum(pair(k, K, legs).reshape(base.naux, -1) @ x[:, k].reshape(len(x), -1).T
                   for k, K in enumerate(root.partner))

    def bare(j, i, legs):
        t = base.transfer(0, basis.roots[j].partner[0])
        out = 0.
        for a, b in splits(legs):
            h = derivative.weighted(lambda part: transition(j, part), t, derivative.reverse(a), screened=False)
            out += h.conj().T @ transition(i, b)
        return out

    return direct, bare


def _coordinates(x, y, nq, natom, t, plus, minus):
    """One ordering per pair. Fixed RI integrals cover every axis at once."""
    rows = range(3*natom) if x is None else range(x, 3*natom, 3)
    cols = range(3*natom) if y is None else range(y, 3*natom, 3)
    for q in range(nq):
        p = plus[t, minus[q]]
        for i in rows:
            for j in cols:
                if x != y or (q, i) <= (p, j):
                    yield (q, i), (p, j)


def ri_hessian(basis, frame, plus, minus, result, ri, symmetry, *, rotations=None):
    products, alpha, factor = ri
    comm, roots = products.comm, basis.roots
    n, nk = len(roots), len(basis.g.k)
    partner = np.stack([r.partner for r in roots])
    reduced = symmetry.pairs(comm) if symmetry else None
    for (x, y), derivative in curvatures(products, frame, partner, minus, rotations=rotations):
        direct, bare = _pair_terms(basis, derivative, bool(products.screened), factor)
        for j, target in enumerate(roots):
            left = target.channels[0][-1]
            for i, source in enumerate(roots):
                right = source.channels[0][-1]
                t = plus[j, minus[i]]
                work = reduced[j, i] if symmetry else list(matrix_pairs(nk, comm))
                do_bare = factor and (j*n+i) % comm.size == comm.rank
                if not work and not do_bare:
                    continue
                for legs in _coordinates(x, y, n, len(basis.g.sites), t, plus, minus):
                    (q, a), (p, b) = legs
                    block = np.zeros((len(left), len(right)), complex)
                    for k, l, weight in work:
                        terms = direct(k, l, target.partner[k], source.partner[l], legs)
                        block -= alpha*weight*_direct(terms, left[:, k], right[:, l])
                    if do_bare:
                        block += factor*bare(j, i, legs)
                    block *= 2./nk  # Hartree to Ry, uniform k-pair weight
                    result[q, p, a, b, i] += block
                    if symmetry:
                        result[minus[q], minus[p], a, b, j] += block.conj().T
                    if legs[0] != legs[1]:
                        result[p, q, b, a, i] += block
                        if symmetry:
                            result[minus[p], minus[q], b, a, j] += block.conj().T
        del direct, bare, derivative
