"""Jahn–Teller branch selection in a two- or three-dimensional TDA subspace."""
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np


def force_matrix(op, amplitudes, ground):
    """Recover the Hermitian force matrices by polarizing the quadratic Z response.

    Each probe is normalized. Only diagonal entries receive the common ground
    force. Complex orbital gauges also need the relative phase i probes.
    """
    d = len(amplitudes)
    if d not in (2, 3):
        raise ValueError("JT search requires a doublet or triplet of roots")
    x = amplitudes.reshape(d, -1)
    if np.max(abs(x.conj() @ x.T - np.eye(d))) > 1.e-6:
        raise ValueError("JT amplitudes must be orthonormal")
    pairs = list(combinations(range(d), 2))
    phases = (1, 1j) if np.iscomplexobj(x) else (1,)
    probes = list(amplitudes)
    for phase in phases:
        probes.extend((amplitudes[i]+phase*amplitudes[j])/np.sqrt(2.) for i, j in pairs)
    result = op.excitation_forces(np.stack(probes))
    forces = result.forces
    matrix = np.zeros((*ground.shape, d, d), dtype=np.result_type(ground, x))
    for i in range(d):
        matrix[..., i, i] = ground + forces[i]
    for idx, (i, j) in enumerate(pairs):
        mean = (forces[i]+forces[j])/2
        entry = forces[d+idx]-mean
        if len(phases) == 2:
            entry = entry - 1j*(forces[d+len(pairs)+idx]-mean)
        matrix[..., i, j] = entry
        matrix[..., j, i] = entry.conj()
    return matrix, result.z_residuals


@dataclass
class Branch:
    mixing: np.ndarray
    force: np.ndarray
    displacement: np.ndarray
    symmetric: np.ndarray
    slope: float
    iterations: int
    agreeing: int
    starts: int


def find_direction(matrix, movable):
    """Maximize the accessible force norm over normalized mixtures, as in ABACUS grad_jt."""
    d = matrix.shape[-1]
    if d not in (2, 3) or matrix.shape != (*movable.shape, d, d) or not np.isfinite(matrix).all():
        raise ValueError("Expected finite 2x2 or 3x3 force matrices per coordinate")
    if not np.allclose(matrix, matrix.conj().swapaxes(-2, -1), atol=1.e-12, rtol=0):
        raise ValueError("JT force matrices must be Hermitian")
    accessible = matrix[movable]
    phases = (1., -1., 1j, -1j) if np.iscomplexobj(matrix) else (1., -1.)
    starts = list(np.eye(d, dtype=matrix.dtype))
    starts.extend(np.array((1., *p))/np.sqrt(d) for p in product(phases, repeat=d-1))
    trials = []
    for v in starts:
        previous = -1.
        for iteration in range(1, 201):
            force = (v.conj() @ accessible @ v).real
            slope = np.linalg.norm(force)
            if slope < 1.e-14 or slope-previous < 1.e-12*max(1., slope) or iteration == 200:
                break
            previous = slope
            along = np.einsum("a,aij->ij", force/slope, accessible)
            v = np.linalg.eigh(along)[1][:, -1]
        trials.append((slope, v, iteration))
    best = max(t[0] for t in trials)
    slope, v, iterations = next(t for t in trials if t[0] >= best*(1.-1.e-9))
    # Fix the unobservable phase before saving the reference for the next step.
    pivot = v[abs(v).argmax()]
    v = v*(pivot.conjugate()/abs(pivot))
    force = (v.conj() @ matrix @ v).real
    move = force*movable/slope if slope > 1.e-14 else np.zeros_like(force)
    mean = matrix.trace(axis1=-2, axis2=-1).real/d
    return Branch(v, force, move, mean, float(slope), iterations,
                  sum(1 for value, _, _ in trials if value >= best*(1.-1.e-6)), len(starts))
