"""Geometry-only finite differences of transported and fixed matrix elements."""
from functools import cached_property

import numpy as np
from scipy.linalg import block_diag

from ao.two_center import nonlocal_matrices
from dfpt.pulay import LocalFields, _adj, _integrals, cross_overlap


class GeometryCorrection(LocalFields):
    def _field(self, u):
        field = np.tile(self.sc.g.v.reshape(self.sc.g.mesh), self.sc.repeat).ravel()
        for atom, axis in np.argwhere(u.reshape(-1, 3) != 0):
            field += u.reshape(-1, 3)[atom, axis]*self._direction(atom, axis)
        return field

    @cached_property
    def _reference(self):
        sc, t = self.sc, self.sc.g.tables
        _, (s, kinetic) = _integrals(sc, sc.sites, sc.sites, [t.s, t.t], range(len(sc.sites)))
        return s, kinetic, self._grid(sc.sites)

    @cached_property
    def _fock(self):
        g = self.sc.g
        f = _adj(g.c) @ g.fock @ g.c
        return np.stack([block_diag(*f[k]) for k in self.indices])

    def _matrix(self, u):
        sc, g = self.sc, self.sc.g
        sites = sc.sites+u.reshape(-1, 3)
        field = self._field(u)
        s0, kinetic, grid0 = self._reference
        moved = np.flatnonzero(np.any(u.reshape(-1, 3), axis=1))
        if len(moved):
            # Only rows and columns on moving atoms change in S and T.
            cols, changes = _integrals(sc, sites, sites, [g.tables.s, g.tables.t], moved)
            s, h = s0.copy(), kinetic.copy()
            for matrix, change in zip((s, h), changes):
                matrix[:, :, cols] = change
                matrix[:, cols, :] = _adj(change)
            cross = s.copy()
            cross[:, :, cols] = cross_overlap(sc, sites, moved)[1]
            grid = self._grid(sites)
        else:
            s = cross = s0
            h, grid = kinetic.copy(), grid0
        y = cross @ self.c
        a = np.linalg.solve(s, y)
        eig, vec = np.linalg.eigh(_adj(y) @ a)
        if np.any(eig < 1.e-14):
            raise ValueError("Singular projected metric in Pulay correction; check basis and step")
        scale = (vec/np.sqrt(eig[:, None, :])) @ _adj(vec)
        b = a @ scale
        h += grid.project(field)
        h += nonlocal_matrices(g.tables, sc.lattice, sites, sc.species, sc.super_k)
        fixed = kinetic+grid0.project(field)
        fixed += nonlocal_matrices(g.tables, sc.lattice, sc.sites, sc.species, sc.super_k,
                                   projector_sites=sites)
        correction = _adj(b) @ h @ b - _adj(self.c) @ fixed @ self.c
        if g.alpha:
            correction += scale @ self._fock @ scale - self._fock
        return self.blocks(correction)

    @cached_property
    def _zero(self):
        return self._matrix(np.zeros((self.n, *self.sc.g.sites.shape)))

    def change(self, u):
        return self._matrix(u)-self._zero

    def derivative(self, cell, i, j, step=.001):
        u = np.zeros((self.n, *self.sc.g.sites.shape))
        u.reshape(self.n, -1)[cell, i] = step
        if cell == 0 and i == j:
            plus, minus = self.change(u), self.change(-u)
            return (plus+minus)/step**2, (plus-minus)/(2*step)
        v = np.zeros_like(u)
        v.reshape(self.n, -1)[0, j] = step
        return sum(a*b*self.change(a*u+b*v) for a in (1, -1) for b in (1, -1))/(4*step**2), None
