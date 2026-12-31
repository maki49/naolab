"""Mesh-preserving space-group operations for LCAO self-consistency."""
import numpy as np

from symbasis.charge import ChargeOrbits
from symbasis.grid import grid_action
from symbasis.group import collinear_candidates, mesh_operations, project_forces, stars


def _operations(g, mode, fractional, tol):
    """Yield (W, t, conjugate, swap_collinear_channels)."""
    if mode == 0:
        w, t = np.eye(3, dtype=int), np.zeros(3)
        yield w, t, False, False
        if not g.spinor or np.max(abs(g.initial[1:])) < tol:
            yield w, t, True, False
        return
    import spglib

    cell = (g.lattice, fractional, np.asarray(g.species)+1)
    if g.nspin == 2:
        yield from collinear_candidates(cell, g.initial[0]-g.initial[1], g.nupdown, tol)
        return
    if g.spinor:
        group = spglib.get_magnetic_symmetry((*cell, g.initial[1:].T), is_axial=True,
                                            with_time_reversal=True, symprec=tol, mag_symprec=tol)
    else:
        group = spglib.get_symmetry(cell, symprec=tol)
    if group is None:
        raise ValueError("spglib could not determine the space group")
    for i, (w, t) in enumerate(zip(group["rotations"], group["translations"])):
        if g.spinor:
            yield w, t, bool(group["time_reversals"][i]), False
        else:
            for anti in (False, True):
                yield w, t, anti, False


def _compatible(g, basis, mode, tol):
    frac = g.sites @ np.linalg.inv(g.lattice)
    return mesh_operations(g, basis, _operations(g, mode, frac, tol), tol)


class _GridMap:
    """One-to-one routing of local input grid points to target x slabs."""
    def __init__(self, domain, op):
        mesh = np.asarray(domain.mesh)
        sx = domain.real_slice[0]
        start, stop = np.array([sx.start, sx.stop])*np.prod(mesh[1:])
        xyz = np.array(np.unravel_index(np.arange(start, stop), mesh))
        linear, shift = grid_action(mesh, op)
        dest = (linear @ xyz + shift[:, None]) % mesh[:, None]
        index = np.ravel_multi_index(dest, mesh)
        self.comm = domain.comm
        if self.comm is not None:
            owner = np.searchsorted([s.stop for s in domain.x], dest[0], side="right")
            self.order = np.argsort(owner, kind="stable")
            self.send = np.bincount(owner, minlength=domain.size).tolist()
            self.recv = self.comm.alltoall(self.send)
            index = self.route(index)-start
        self.index = index

    def route(self, values):
        if self.comm is None:
            return values
        from mpi4py import MPI

        buf = np.empty_like(values)
        dtype = MPI.INT64_T if values.dtype == np.int64 else MPI.DOUBLE
        self.comm.Alltoallv([values[self.order], self.send, dtype], [buf, self.recv, dtype])
        return buf


class _MatrixRows:
    """Average U[L,:] P U† over all operations mapping a representative to each k."""
    def __init__(self, sym, rows):
        self.real = sym.real_mesh
        self.rows = rows
        self.actions = []
        self.counts = np.zeros(len(sym.k), int)
        for op in sym.ops:
            # For scalar and collinear TRIM meshes _operations supplies both
            # g and gT with identical targets. Their average acts on Re(P).
            if self.real and op.anti:
                continue
            identity = np.array_equal(op.w, np.eye(3)) and not np.any(op.t)
            u = None if identity else op.orbital_map
            left = u if u is None or rows == slice(None) else u[rows]
            for i, j in enumerate(op.targets[sym.reps]):
                self.counts[j] += 1
                if u is None:
                    self.actions.append((i, j, op, None, None, None))
                elif self.real:
                    # Include the target Bloch signs in real sparse rotations once.
                    signs = 1-2*((op.row_shift @ np.rint(2*sym.k[j]).astype(int)) % 2)
                    full = u if np.all(signs == 1) else u.multiply(signs[:, None]).tocsr()
                    local = left
                    if full is not u:
                        local = full if rows == slice(None) else full[rows]
                    self.actions.append((i, j, op, local, full, None))
                else:
                    phase = np.exp(-2j*np.pi*(op.row_shift @ sym.k[j]))
                    self.actions.append((i, j, op, left, u, phase))

    def __call__(self, data):
        if self.real:
            data = np.ascontiguousarray(data.real)
        else:
            data = np.asarray(data, complex)
        n = data.shape[-1]
        width = len(range(n)[self.rows])
        result = np.zeros((len(data), len(self.counts), width, n), float if self.real else complex)
        for i, j, op, left, full, phase in self.actions:
            for out, source in zip(result[:, j], op.channels(data[:, i])):
                if full is None:
                    value = source[self.rows]
                else:
                    value = (full @ (left @ source).T).T
                if op.anti:
                    value = value.conj()
                if phase is not None:
                    value *= phase[self.rows, None]
                    value *= phase.conj()
                out += value
        result /= self.counts[None, :, None, None]
        return result


class Symmetry:
    """Representatives for solves, original ordering for returned states and EXX."""
    def __init__(self, g, basis, domain, mode, tol=1.e-6):
        if mode not in (0, 1):
            raise ValueError("Choose symmetry -1 (off), 0 (time reversal) or 1 (space group)")
        self.k, self.weights = g.k, g.weights
        self.domain = domain
        self.ops = list(_compatible(g, basis, mode, tol))
        if not self.ops:
            raise ValueError("No identity permutation. Check for duplicate k points modulo G")
        # Representatives retain the diagonalizer's gauge.
        self.owner = np.full(len(self.k), -1)
        self.images = [None]*len(self.k)
        reps = []
        for i, members, moves, _ in stars(self.ops):
            self.owner[members] = len(reps)
            for target, j in zip(members, moves):
                if target != i:
                    self.images[target] = self.ops[j]
            reps.append(i)
        self.reps = np.array(reps)
        self.star_weights = np.bincount(self.owner, self.weights)
        self.real_mesh = not g.spinor and np.allclose(2*g.k, np.rint(2*g.k), atol=1.e-12, rtol=0.)
        self._rows = {}
        self.maps = {}
        # Combine spin actions that have identical grid routing, including
        # opposite time-reversal flags in a non-magnetic crystal.
        self.spatial = {}
        for op in self.ops:
            key = op.w.tobytes(), op.t.tobytes()
            if key not in self.spatial:
                self.spatial[key] = op, np.zeros((g.nspin, g.nspin))
            _, action = self.spatial[key]
            action += op.field_map(g.nspin)
        # A trivial channel action makes the group average a uniform mean
        # over distinct points, even when their stabilizers are nontrivial.
        self.scalar_fields = not g.spinor and not any(op.flip for op in self.ops)
        self.charge_orbits = None

    def fields(self, rho):
        """Project representative-weighted charge onto invariant real-grid fields."""
        if self.scalar_fields:
            if len(self.spatial) == 1:
                return rho.copy()
            if self.charge_orbits is None:
                self.charge_orbits = ChargeOrbits(self.domain, [op for op, _ in self.spatial.values()])
            return self.charge_orbits.project(rho)
        flat = np.ascontiguousarray(rho).reshape(len(rho), -1)
        out = np.zeros_like(flat)
        # All ranks make the same caching decision, including uneven slabs.
        cache = np.prod(self.domain.mesh)*len(self.spatial)*16 <= self.domain.size*(128 << 20)
        for key, (op, action) in self.spatial.items():
            values = action @ flat
            if np.array_equal(op.w, np.eye(3)) and not np.any(op.t):
                out += values
                continue
            route = self.maps.get(key)
            if route is None:
                route = _GridMap(self.domain, op)
                if cache:
                    self.maps[key] = route
            for source, dest, row in zip(values, out, action):
                if np.any(row):
                    dest[route.index] += route.route(source)
        return (out/len(self.ops)).reshape(rho.shape)

    def forces(self, forces):
        return project_forces(self.ops, forces)

    def bands(self, data, *, coefficients=False):
        """Use one operation per image to retain orthonormal eigenvectors."""
        out = data[:, self.owner].astype(complex if coefficients else data.dtype, copy=False)
        for j, op in enumerate(self.images):
            if op is not None:
                source = data[:, self.owner[j]]
                out[:, j] = (op.transform(source, self.k[j], matrix=False) if coefficients
                             else op.channels(source))
        return out

    def matrices(self, data, *, rows=None):
        """Average over all images, optionally restoring a scalar or collinear AO slab."""
        data = np.asarray(data)
        if rows is not None and self.ops[0].spinor:
            raise ValueError("Spinor matrices require both spin blocks")
        if rows is not None and rows.indices(data.shape[-1]) == (0, data.shape[-1], 1):
            rows = None
        if self.real_mesh or rows is not None:
            rows = slice(None) if rows is None else rows
            key = rows.indices(data.shape[-1])
            if key not in self._rows:
                self._rows[key] = _MatrixRows(self, rows)
            return self._rows[key](data)
        out = np.zeros((len(data), len(self.k), *data.shape[2:]), complex)
        # Factor the group average into a little-group projection at the
        # representative and one coset representative per remaining image.
        for i, j in enumerate(self.reps):
            little = [op for op in self.ops if op.targets[j] == j]
            for op in little:
                out[:, j] += op.transform(data[:, i], self.k[j], matrix=True)
            out[:, j] /= len(little)
        for j, op in enumerate(self.images):
            if op is not None:
                source = self.reps[self.owner[j]]
                out[:, j] = op.transform(out[:, source], self.k[j], matrix=True)
        return out
