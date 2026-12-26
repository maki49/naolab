"""Project a one-body emission operator into the ground plus one-exciton space."""
from operator import index

import numpy as np

from periodic.mesh import same_q
from lr.excitons import ExcitonBasis, ExcitonSector
from .vertices import _singlet, _vector, _velocity, density_vertex


def _basis(roots):
    if roots:
        first = roots[0]
        _singlet(first.g if isinstance(first, ExcitonSector) else first.sector.g)
    return ExcitonBasis(roots)


def finite_m(roots, q, p, *, ncells):
    """Project an emission vertex <i,k-q|o|j,k> with the ground state first."""
    return _basis(roots).one_body(-_vector(q, "momentum", real=True), p, ncells=ncells)


def exciton_m(roots, pol, *, ncells, velocity=None):
    """Latini M for one Q=0 root set and the polarization of the annihilation field."""
    basis = _basis([roots])
    if np.max(abs(basis.q)) > 1e-12:
        raise ValueError("Use finite_m for finite exciton momentum")
    v = _velocity(basis.g, velocity)
    p = np.einsum("d,kdij->kij", _vector(pol, "polarization").conj(), v)
    return basis.one_body(np.zeros(3), p, ncells=ncells)


def density_m(roots, q, *, ncells, rayleigh_lmax=None):
    """Fourier density for A², including the occupied sea of all physical cells."""
    q = _vector(q, "momentum", real=True)
    basis = _basis(roots)
    g = basis.g
    if index(ncells) <= 0:
        raise ValueError("ncells must be positive")
    if np.max(abs(q)) < 1e-12:
        return 2*ncells*g.no*np.eye(1+basis.size)
    p = density_vertex(g, q, rayleigh_lmax=rayleigh_lmax)
    rho = basis.one_body(-q, p, ncells=ncells)
    if same_q(q, 0):
        trace = np.trace(p[:, :g.no, :g.no], axis1=1, axis2=2)
        rho.flat[::len(rho)+1] += 2*ncells*(g.weights @ trace)
    return rho
