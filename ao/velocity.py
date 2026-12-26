"""AO velocities in Hartree Bohr. Input k points are reduced, derivatives Cartesian."""
from itertools import groupby

import numpy as np

from periodic.images import image_displacements
from .spinor import spin_diagonal
from .two_center import _ao_blocks, _atom_slices, bloch_block


def _adjoint(a):
    return a.conj().swapaxes(-1, -2)


def semilocal_velocity(tables, lattice, sites, species, kpoints, *, position_tables=None, rank=0, size=1):
    """Local part of p + i[Vnl,r] at each k, shape (nk,3,nao,nao).

    The SCF overlap derivative is taken with respect to the ket centre. Both
    B=<AO|beta> and X=<AO|r|beta> in the commutator use the position tables.
    """
    channels = [tables.orbitals[it] for it in species]
    slices = _atom_slices(np.cumsum([0, *map(len, channels)]))
    nk, nao = len(kpoints), slices[-1].stop
    v = np.zeros((nk, 3, nao, nao), complex)
    stab = tables.s  # Collective first access, including ranks without pairs.
    for u, w, args in _ao_blocks(tables.basis, lattice, sites, species, kpoints, channels, slices,
                                 rank=rank, size=size):
        _, ds = bloch_block(stab, *args)
        v[:, :, u, w] = 1j*ds

    pos = position_tables or tables
    if tables.spinor or pos.spinor:
        raise ValueError("The velocity commutator requires scalar projectors")
    pairs = pos.position.pairs(lattice, sites, species, projectors=True, rank=rank, size=size)
    for j, group in groupby(pairs, key=lambda pair: pair[1]):
        coupling = np.asarray(pos.info[species[j]].coupling)
        b = np.zeros((nk, nao, len(coupling)), complex)
        x = np.zeros((nk, 3, nao, len(coupling)), complex)
        for i, _, shifts, overlap, moment in group:
            phase = np.exp(2j*np.pi*(kpoints @ shifts.T))
            # Translate each projector image to a common origin BEFORE the Bloch sum.
            centre = sites[j] + shifts @ lattice
            moment -= centre[:, :, None, None]*overlap[:, None]
            b[:, slices[i]] = np.einsum("kr,rij->kij", phase, overlap)
            x[:, :, slices[i]] = np.einsum("kr,raij->kaij", phase, moment)
        term = (b @ coupling)[:, None] @ _adjoint(x)
        v += .5j*(term - _adjoint(term))  # D is in Ry.
    return v


def full_velocity(h, s, dh, ds, r, *, hermitian=True):
    """Projected i[H,r] in a nonorthogonal basis, including k derivatives.

    h (Ry), s have shape (...,nao,nao). Their Cartesian k derivatives and
    the cell-zero position sum r have shape (...,3,nao,nao). Set hermitian=False
    to retain the raw one-sided nearest-image convention of ABACUS.
    """
    sh = np.linalg.solve(s, h)[..., None, :, :]
    v = .5*(dh + _adjoint(sh) @ (1j*r - ds) - 1j*r @ sh)
    # At an even BvK boundary, (i,j,R) and (j,i,-R) can be mapped to the
    # same nearest image. Average the two orientations in the velocity.
    return .5*(v + _adjoint(v)) if hermitian else v


def _phases(lattice, kpoints, shifts, derivatives):
    phase = np.exp(2j*np.pi*(kpoints @ shifts.T))
    grad = 1j*phase[:, None, :]*(shifts @ lattice).T if derivatives else None
    return phase, grad


def _fold(values, phase, derivative):
    return (np.einsum("kr,rij->kij", phase, values),
            np.einsum("kar,rij->kaij", derivative, values) if derivative is not None else None)


def fold_with_derivatives(blocks, lattice, kpoints, offsets):
    """Fold sparse (i,j,R) blocks into M(k) and dM/dk in the cell-phase convention."""
    return fold_blocks(blocks, lattice, kpoints, offsets, derivatives=True)


def fold_blocks(blocks, lattice, kpoints, offsets, *, derivatives=False):
    """Fold oriented (i,j,R) blocks, optionally returning the Cartesian k derivatives."""
    slices = _atom_slices(offsets)
    nk, nao = len(kpoints), offsets[-1]
    matrix = np.zeros((nk, nao, nao), complex)
    derivative = np.zeros((nk, 3, nao, nao), complex) if derivatives else None
    phases = {}
    for (i, j, shift), block in blocks.items():
        if shift not in phases:
            phases[shift] = _phases(lattice, kpoints, np.array([shift]), derivatives)
        phase, grad = phases[shift]
        matrix[:, slices[i], slices[j]] += phase[:, :, None]*block
        if derivatives:
            derivative[:, :, slices[i], slices[j]] += grad[..., None]*block
    return (matrix, derivative) if derivatives else matrix


def core_matrices(tables, lattice, sites, species, kpoints, *, derivatives=True, rank=0, size=1):
    """Local contributions to T+Vnl, S and optionally their Cartesian k derivatives, spin-major for spinors."""
    channels = [tables.orbitals[it] for it in species]
    slices = _atom_slices(np.cumsum([0, *map(len, channels)]))
    nk, nao = len(kpoints), slices[-1].stop
    s = np.zeros((nk, nao, nao), complex)
    dim = 2*nao if tables.spinor else nao
    h = np.zeros((nk, dim, dim), complex)
    if derivatives:
        ds = np.zeros((nk, 3, nao, nao), complex)
        dh = np.zeros((nk, 3, dim, dim), complex)
    # Prepare the same tables on all ranks before partitioning the centres.
    stab, ttab = tables.s, tables.t
    btab = tables.b if any(map(len, tables.projector_channels)) else None
    for j in range(rank, len(species), size):
        jt = species[j]
        ket = tables.projector_channels[jt]
        b = np.zeros((nk, nao, len(ket)), complex)
        if derivatives:
            db = np.zeros((nk, 3, nao, len(ket)), complex)
        for i, it in enumerate(species):
            u, w = slices[i], slices[j]
            delta = sites[j] - sites[i]
            reach = tables.basis.rcut_max(it)
            shifts, dr = image_displacements(lattice, delta, reach + tables.basis.rcut_max(jt))
            phase = _phases(lattice, kpoints, shifts, derivatives)
            overlap, _ = stab.calculate_batch(channels[i], channels[j], dr)
            s[:, u, w], grad_s = _fold(overlap, *phase)
            kinetic, _ = ttab.calculate_batch(channels[i], channels[j], dr)
            t, dt = _fold(kinetic, *phase)
            h[:, u, w] += t
            if tables.spinor:
                h[:, nao:, nao:][:, u, w] += t
            if derivatives:
                ds[:, :, u, w] = grad_s
                dh[:, :, u, w] += dt
                if tables.spinor:
                    dh[:, :, nao:, nao:][:, :, u, w] += dt
            if len(ket):
                shifts, dr = image_displacements(lattice, delta, reach + tables.beta.rcut_max(jt))
                values, _ = btab.calculate_batch(channels[i], ket, dr)
                b[:, u], grad_b = _fold(values, *_phases(lattice, kpoints, shifts, derivatives))
                if derivatives:
                    db[:, :, u] = grad_b
        if len(ket):
            if tables.spinor:
                b = spin_diagonal(b)
                if derivatives:
                    db = spin_diagonal(db)
            bd = b @ np.asarray(tables.info[jt].coupling)
            # Keep nonlocal contributions to all AO pairs, including disjoint AOs.
            h += bd @ _adjoint(b)
            if derivatives:
                term = bd[:, None] @ _adjoint(db)
                dh += term + _adjoint(term)
    if tables.spinor:
        s = spin_diagonal(s)
        if derivatives:
            ds = spin_diagonal(ds)
    return (h, s, dh, ds) if derivatives else (h, s)


def position_matrices(tables, lattice, sites, species, kpoints, *, rank=0, size=1):
    """Local Bloch sum of <mu,0|r|nu,R>. Keep the cell-origin term even at finite k."""
    slices = _atom_slices(np.cumsum([0]+[len(tables.orbitals[it]) for it in species]))
    r = np.zeros((len(kpoints), 3, slices[-1].stop, slices[-1].stop), complex)
    for i, j, shifts, _, moment in tables.position.pairs(lattice, sites, species, rank=rank, size=size):
        phase = np.exp(2j*np.pi*(kpoints @ shifts.T))
        r[:, :, slices[i], slices[j]] = np.einsum("kr,raij->kaij", phase, moment)
    return r
