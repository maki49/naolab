"""Project a one-body emission operator into the ground plus one-exciton space."""
from operator import index

import numpy as np

from bloch import k_partners
from .vertices import _singlet, _vector, _velocity, density_vertex


def _same_q(a, b):
    """Compare crystal momenta modulo reciprocal lattice vectors."""
    delta = a - b
    return np.max(abs(delta - np.rint(delta)), axis=-1) < 3e-8


def _sectors(roots):
    """Assign one slice per momentum in the common matter basis, reserving row 0."""
    if not roots:
        raise ValueError("Supply at least one set of TDA roots")
    first = roots[0].sector
    _singlet(first.g)
    groups = []
    start = 1
    for r in roots:
        s = r.sector
        if s.g is not first.g or (s.occ, s.virt) != (first.occ, first.virt):
            raise ValueError("All sectors must share orbitals and the band window")
        if any(_same_q(s.q, t.q) for t, _, _ in groups):
            raise ValueError("Duplicate exciton momentum")
        stop = start + len(r.energies_ry)
        groups.append((s, r.amplitudes, slice(start, stop)))
        start = stop
    return groups


def _scattering(X, Y, electron, hole, plus):
    """Move the electron at k+Q or fill the hole at k from k+q."""
    return (np.einsum("mkvb,kbc,nkvc->mn", Y.conj(), electron, X, optimize=True)
            - np.einsum("mkic,kvi,nkvc->mn", Y[:, plus].conj(), hole, X, optimize=True))


def finite_m(roots, q, p, *, ncells):
    """Project normal-ordered p[k,i,j] = <i,k-q|o|j,k> onto singlet TDA roots.

    The ground state comes first, then roots in input order. M multiplies photon
    creation, so row momentum = column momentum - q. No field amplitude is included.
    """
    groups = _sectors(roots)
    g = groups[0][0].g
    q = _vector(q, "momentum", real=True)
    plus = k_partners(g.k, g.weights, q)
    nk, nb = g.e.shape
    p = np.asarray(p)
    if p.shape != (nk, nb, nb) or not np.isfinite(p).all():
        raise ValueError("Expected p[k, bra, ket] for all KS bands")
    if index(ncells) <= 0:
        raise ValueError("ncells must be positive")
    size = groups[-1][2].stop
    M = np.zeros((size, size), complex)
    for s, X, col in groups:
        v, c = s.occ, s.virt
        w = np.sqrt(2*ncells)*s.sqrtw
        if _same_q(s.q, q):
            M[0, col] = np.einsum("k,kvc,nkvc->n", w, p[plus, v, c], X)
        if _same_q(s.q, -q):
            M[col, 0] = np.einsum("k,mkvc,kcv->m", w, X.conj(), p[:, c, v])
        for t, Y, row in groups:
            if _same_q(t.q, s.q - q):
                M[row, col] = _scattering(X, Y, p[s.partner, c, c], p[plus, v, v], plus)
    return M


def exciton_m(roots, pol, *, ncells, velocity=None):
    """Latini M for one Q=0 root set and the polarization of the annihilation field."""
    if np.max(abs(roots.sector.q)) > 1e-12:
        raise ValueError("Use finite_m for finite exciton momentum")
    v = _velocity(roots.sector.g, velocity)
    p = np.einsum("d,kdij->kij", _vector(pol, "polarization").conj(), v)
    return finite_m([roots], np.zeros(3), p, ncells=ncells)


def density_m(roots, q, *, ncells):
    """Fourier density for A², including the occupied sea of all physical cells."""
    q = _vector(q, "momentum", real=True)
    groups = _sectors(roots)
    g = roots[0].sector.g
    if index(ncells) <= 0:
        raise ValueError("ncells must be positive")
    if np.max(abs(q)) < 1e-12:
        return 2*ncells*g.no*np.eye(groups[-1][2].stop)
    p = density_vertex(g, q)
    rho = finite_m(roots, q, p, ncells=ncells)
    if _same_q(q, 0):
        trace = np.trace(p[:, :g.no, :g.no], axis1=1, axis2=2)
        rho.flat[::len(rho)+1] += 2*ncells*(g.weights @ trace)
    return rho
