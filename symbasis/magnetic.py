"""Collinear little groups on a possibly nonprimitive magnetic cell."""
from types import SimpleNamespace

import numpy as np

from linalg.parallel import root_call
from .group import collinear_candidates, image_q, little_group, mesh_operations


def _translation_irreps(ops, q):
    """Small irreps when a fractional translation can exchange sublattices.

    The spatial rotation alone no longer labels a coset. Split the left
    regular action by a generic Hermitian right multiplication, retaining
    one copy of each irrep by character orthogonality.
    """
    n = len(ops)
    keys = {(tuple(op.w.flat), tuple(op.perm), op.flip): i for i, op in enumerate(ops)}
    if len(keys) != n:
        raise ValueError("Duplicate magnetic Seitz representatives")
    product = np.empty((n, n), int)
    phase = np.empty((n, n), complex)
    for i, a in enumerate(ops):
        for j, b in enumerate(ops):
            key = (tuple((a.w @ b.w).flat), tuple(a.perm[b.perm]), a.flip ^ b.flip)
            if key not in keys:
                raise ValueError("Magnetic little group is not closed")
            k = product[i, j] = keys[key]
            shift = a.w @ b.t + a.t - ops[k].t
            if not np.allclose(shift, np.rint(shift), atol=1.e-7, rtol=0.):
                raise ValueError("Inconsistent sublattice translations")
            phase[i, j] = np.exp(-2j*np.pi*(np.rint(shift) @ q))
    rng = np.random.default_rng(175)
    coeff = rng.normal(size=n) + 1j*rng.normal(size=n)
    right = np.empty_like(phase)
    right[product, np.arange(n)[:, None]] = phase*coeff
    w, vectors = np.linalg.eigh((right+right.conj().T)/2)
    irreps, chars = [], []
    for basis in np.split(vectors, np.flatnonzero(np.diff(w) > 1.e-8)+1, axis=1):
        # L_i |j> = phase[i,j] |product[i,j]>.
        d = basis[product].conj().swapaxes(-1, -2) @ (phase[..., None]*basis)
        chi = np.trace(d, axis1=1, axis2=2)
        if abs(np.vdot(chi, chi)-n) > 1.e-6:
            raise ValueError("Unresolved magnetic regular representation")
        if all(abs(np.vdot(c, chi)) < 1.e-6 for c in chars):
            irreps.append(d)
            chars.append(chi)
    if sum(d.shape[-1]**2 for d in irreps) != n:
        raise ValueError("Incomplete set of magnetic irreps")
    return tuple(irreps)


def collinear_little_group(g, q, counts):
    """Return linear operations and one representative of the antilinear coset."""
    tol = getattr(g, "symmetry_tol", 1.e-6)
    cell = g.lattice, g.sites @ np.linalg.inv(g.lattice), np.asarray(g.species)+1
    moments = getattr(g, "initial_moments", None)
    if moments is None:
        moments = np.zeros(len(g.sites))
    candidates = collinear_candidates(cell, moments, np.ptp(counts), tol)
    unitary, anti = [], []
    for op in mesh_operations(g, g.basis, candidates, tol):
        delta = (-1 if op.anti else 1)*image_q(op, q) - q
        if np.max(abs(delta-np.rint(delta))) < 1.e-8:
            (anti if op.anti else unitary).append(op)
    if len({tuple(op.w.flat) for op in unitary}) == len(unitary):
        ref, unitary = little_group(unitary, q)
    else:
        matrices = root_call(g.comm, lambda: _translation_irreps(unitary, q))
        ref = SimpleNamespace(matrices=matrices)
    return ref, tuple(unitary), next((op for op in anti if op.flip), anti[0] if anti else None)
