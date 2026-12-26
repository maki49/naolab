"""Dense velocity-gauge Hamiltonian in a matter times photon-number basis."""
from dataclasses import dataclass
from itertools import combinations_with_replacement
from operator import index

import numpy as np

from periodic.mesh import same_q
from .excitons import _basis, density_m
from .vertices import _vector, _velocity


@dataclass(frozen=True)
class PlaneWaveMode:
    """Annihilation field a0*pol*exp(iq.r), energy in Ha, q in reciprocal fractions."""
    omega: float
    a0: float
    q: np.ndarray
    pol: np.ndarray
    vertex: np.ndarray | None = None  # emission p[k,bra,ket], already polarized, without a0


def _blocks(momentum, q, nph, total_q):
    """Enumerate Fock states by increasing total occupation, optionally at fixed P."""
    if index(nph) < 0:
        raise ValueError("nph must be nonnegative")
    if total_q is not None:
        total_q = _vector(total_q, "total momentum", real=True)
    blocks, basis = {}, []
    for count in range(nph+1):
        for occupied in combinations_with_replacement(range(len(q)), count):
            photons = np.bincount(occupied, minlength=len(q))
            states = np.arange(len(momentum))
            if total_q is not None:
                states = np.flatnonzero(same_q(momentum + photons @ q, total_q))
            if len(states):
                key = tuple(map(int, photons))
                blocks[key] = (slice(len(basis), len(basis)+len(states)), states)
                basis.extend((int(n), key) for n in states)
    if not basis:
        raise ValueError("No retained states at this total momentum")
    return blocks, basis


def _assemble(energy, omega, blocks, size, emission, number, pair):
    """Add free energies, a†, a†a and a†a† terms and their Hermitian partners."""
    if not np.isfinite(energy).all() or not np.isfinite(omega).all() or np.any(omega <= 0):
        raise ValueError("Expected finite energies and positive photon frequencies")
    H = np.zeros((size, size), complex)
    unit = np.eye(len(omega), dtype=int)

    def connect(target, source, coefficient, matrix):
        """Add a transition only if its final photon and matter states are retained."""
        dest = blocks.get(tuple(target))
        if dest is None:
            return
        row, final = dest
        col, initial = source
        value = coefficient*matrix[np.ix_(final, initial)]
        H[row, col] += value
        H[col, row] += value.conj().T

    for photons, source in blocks.items():
        col, initial = source
        n = np.asarray(photons)
        H[col, col] = np.diag(energy[initial] + n @ omega)
        for a, M in enumerate(emission):
            connect(n+unit[a], source, np.sqrt(n[a]+1), M)
        # Normal order A² before projecting. The vacuum term survives at the cutoff.
        for (a, b), matrix in number.items():
            if a == b:
                H[col, col] += (n[a]+0.5)*matrix[np.ix_(initial, initial)]
            elif n[b]:
                connect(n+unit[a]-unit[b], source, np.sqrt((n[a]+1)*n[b]), matrix)
        for (a, b), matrix in pair.items():
            # For distinct modes the two orderings cancel the prefactor 1/2.
            factor = (np.sqrt((n[a]+1)*(n[a]+2))/2 if a == b
                      else np.sqrt((n[a]+1)*(n[b]+1)))
            connect(n+unit[a]+unit[b], source, factor, matrix)
    return H


def polariton_h(energies_ry, M, omega, a0, ne, *, nexc, nph):
    """Single uniform real mode in Ha, with row index gamma*(nexc+1)+n.

    energies_ry excludes the ground state. M includes its row and column.
    nexc counts retained exciton roots. nph includes every occupation 0 through nph.
    """
    nexc = index(nexc)
    energies_ry, M = np.asarray(energies_ry), np.asarray(M)
    if energies_ry.ndim != 1 or np.iscomplexobj(energies_ry) or not 0 <= nexc <= len(energies_ry):
        raise ValueError("Invalid energies or exciton count")
    size = nexc + 1
    if M.ndim != 2 or M.shape[0] != M.shape[1] or len(M) < size or not np.isfinite(M[:size, :size]).all():
        raise ValueError("M must include the ground state and all retained roots")
    params = np.asarray([omega, a0, ne])
    if params.shape != (3,) or np.iscomplexobj(params) or not np.isfinite(params).all() or ne < 0:
        raise ValueError("Expected real omega, a0 and nonnegative electron count")
    energy = np.r_[0., energies_ry[:nexc]/2]
    blocks, basis = _blocks(np.zeros((size, 3)), np.zeros((1, 3)), nph, None)
    quadratic = {(0, 0): ne*a0**2*np.eye(size)}
    return _assemble(energy, np.array([omega]), blocks, len(basis),
                     [a0*M[:size, :size]], quadratic, quadratic)


def _emission(excitons, modes, q, pol, ncells):
    """Contract each polarized one-body vertex with the same exciton basis."""
    g = excitons.g
    velocity = None
    emission = []
    for mode, momentum, e in zip(modes, q, pol):
        p = mode.vertex
        if p is None:
            if np.max(abs(momentum)) > 1e-12:
                raise ValueError("Supply a finite-q emission vertex, e.g. plane_wave_kinetic")
            if velocity is None:
                velocity = _velocity(g, None)
            p = np.einsum("d,kdij->kij", e.conj(), velocity)
        emission.append(mode.a0*excitons.one_body(-momentum, p, ncells=ncells))
    return emission


def _diamagnetic(roots, q, field, ncells, rayleigh_lmax):
    """Project the local A² term against the density at q_a-q_b and q_a+q_b."""
    cache = {}

    def rho(momentum):
        # Different reciprocal harmonics have different intra-cell form factors.
        key = tuple(momentum)
        if key not in cache:
            cache[key] = density_m(roots, momentum, ncells=ncells, rayleigh_lmax=rayleigh_lmax)
        return cache[key]

    number, pair = {}, {}
    for a, b in combinations_with_replacement(range(len(q)), 2):
        normal = field[a].conj() @ field[b]
        anomalous = (field[a] @ field[b]).conj()
        if normal != 0:
            number[a, b] = normal*rho(q[a]-q[b])
        if anomalous != 0:
            pair[a, b] = anomalous*rho(q[a]+q[b])
    return number, pair


def plane_wave_h(roots, modes, *, ncells, nph, total_q=None, rayleigh_lmax=None):
    """Return H in Ha and (matter index, photon occupations) in matrix order.

    Keep all supplied TDA roots and at most nph photons in total. For finite q
    supply each mode's emission vertex explicitly. A² uses local minimal coupling.
    """
    excitons = _basis(roots)
    if not modes:
        raise ValueError("Supply at least one photon mode")
    omega = np.asarray([m.omega for m in modes])
    a0 = np.asarray([m.a0 for m in modes])
    if (omega.ndim != 1 or a0.ndim != 1 or np.iscomplexobj(omega)
            or np.iscomplexobj(a0) or not np.isfinite(a0).all()):
        raise ValueError("Expected real mode energies and amplitudes")
    q = np.stack([_vector(m.q, "momentum", real=True) for m in modes])
    pol = np.stack([_vector(m.pol, "polarization") for m in modes])
    if not np.allclose(np.linalg.norm(pol, axis=1), 1, rtol=0, atol=1e-10):
        raise ValueError("Normalize polarizations and include the scale in a0")
    energy = np.r_[0., np.concatenate([r.energies_ry for r in roots])/2]
    momentum = np.zeros((len(energy), 3))
    for Q, rows in zip(excitons.q, excitons.slices):
        momentum[1:][rows] = Q
    blocks, basis = _blocks(momentum, q, nph, total_q)
    emission = _emission(excitons, modes, q, pol, ncells)
    number, pair = _diamagnetic(roots, q, a0[:, None]*pol, ncells, rayleigh_lmax)
    H = _assemble(energy, omega, blocks, len(basis), emission, number, pair)
    return H, basis
