"""Density maps and their potential adjoints on symmetry-related FFT points."""
import numpy as np

from .pairs import pair_windows, window_slabs


def _priority(indices):
    """Permute global indices with the bijective SplitMix64 finalizer.

    Every slab independently chooses the same member of an orbit. A
    coordinate-ordered minimum would favour the first x slabs.
    """
    keys = indices.astype(np.uint64)
    keys ^= keys >> 30
    keys *= np.uint64(0xbf58476d1ce4e5b9)
    keys ^= keys >> 27
    keys *= np.uint64(0x94d049bb133111eb)
    return keys ^ (keys >> 31)


class GridOrbits:
    """Local grid -> one global point of each orbit, with the Seitz lift.

    Orbital samples stay on their owning x slabs. Only scalar fields
    and representation components cross ranks.
    """

    def __init__(self, domain, operations, q):
        self.domain = domain
        self.nops = len(operations)
        mesh = np.asarray(domain.mesh)
        slab = domain.real_slice[0]
        points = np.arange(slab.start*mesh[1]*mesh[2], slab.stop*mesh[1]*mesh[2])
        xyz = np.array(np.unravel_index(points, mesh))
        if not self.nops:
            raise ValueError("Expected at least one grid operation")
        best = np.empty_like(points)
        priority = np.empty(len(points), np.uint64) if domain.size > 1 else best
        self.move = np.empty_like(points)
        self.phase = np.empty(len(points), complex)
        for i, op in enumerate(operations):
            shift = mesh*op.t
            if op.anti or np.any((mesh[:, None]*op.w) % mesh) or not np.allclose(
                    shift, np.rint(shift), atol=1.e-7, rtol=0.):
                raise ValueError("Expected unitary operations preserving the FFT grid")
            raw = ((mesh[:, None]*op.w)//mesh) @ xyz + np.rint(shift).astype(int)[:, None]
            dest = np.ravel_multi_index(tuple(raw % mesh[:, None]), mesh)
            key = _priority(dest) if domain.size > 1 else dest
            choose = key < priority if i else np.ones(len(points), bool)
            if domain.size > 1:
                priority[choose] = key[choose]
            best[choose] = dest[choose]
            self.move[choose] = i
            # g x = x_rep + R. Return from x_rep to x with exp(+iQR) D[:,alpha].
            cells = raw[:, choose] // mesh[:, None]
            self.phase[choose] = np.exp(2j*np.pi*(q @ cells))
        self.points = np.flatnonzero(best == points)
        local = points[self.points]
        reps = [local] if domain.size == 1 else domain.comm.allgather(local)
        self.ends = np.cumsum(list(map(len, reps)))
        self.max_local = max(map(len, reps))
        first = sum(map(len, reps[:domain.comm.rank])) if domain.size > 1 else 0
        self.local = slice(first, first+len(local))
        reps = np.concatenate(reps)
        self.count = len(reps)
        self.owner = np.searchsorted(reps, best)
        if np.any(self.owner == len(reps)) or not np.array_equal(reps[self.owner], best):
            raise ValueError("Incomplete grid orbits")

    def storage(self, nk, norbitals, mapping):
        """Largest rank's complex orbital samples and projected table, in bytes."""
        return (16*self.max_local*nk*norbitals,
                16*self.max_local*mapping.dimension*mapping.size)

    def by_move(self, fields):
        """Send scalar fields to representatives, keeping each return rotation.

        (representative, move) identifies a unique point since each move
        is a permutation. Unused moves at special positions contribute zero.
        """
        index = self.owner*self.nops + self.move
        if self.domain.size > 1:
            from mpi4py import MPI
            comm = self.domain.comm
            ranks = np.searchsorted(self.ends, self.owner, side="right")
            order = np.argsort(ranks, kind="stable")
            send = np.bincount(ranks, minlength=self.domain.size)
            recv = np.empty_like(send)
            comm.Alltoall(send, recv)
            def exchange(a, dtype, width):
                result = np.empty((sum(recv), width), a.dtype)
                comm.Alltoallv([a[order], send*width, dtype], [result, recv*width, dtype])
                return result
            index = exchange(index, MPI.INT64_T, 1).ravel()-self.local.start*self.nops
            fields = exchange(fields, MPI.DOUBLE, fields.shape[1])
        out = np.zeros((len(self.points)*self.nops, fields.shape[1]))
        out[index] = fields
        return out.reshape(len(self.points), self.nops, fields.shape[1])

    def weights(self, irrep):
        return self.phase[:, None]*irrep[self.move, :, 0]

    def expand(self, values, weights):
        if self.domain.size > 1:
            buf = np.zeros((len(values), self.count), complex)
            buf[:, self.local] = values
            values = self.domain.sum(buf)
        return np.einsum("ia,ai->i", weights, values[:, self.owner])

    def adjoint(self, field, weights):
        buf = np.zeros((self.count, weights.shape[1]), complex)
        np.add.at(buf, self.owner, weights.conj()*np.asarray(field).ravel()[:, None])
        return self.domain.sum(buf)[self.local]


class DensityMap:
    """Use a projected transition table or compute the same product from sampled orbitals."""

    @classmethod
    def prepare(cls, orbits, integrator, k, coeff, weights, partner, holes, electrons,
                mapping, options, reserved):
        samples, table = orbits.storage(len(k), coeff.shape[-1], mapping)
        mode = options.grid_mode(samples, table, reserved)
        if mode == "ao":
            return None
        psi = integrator.sample_bloch(k, coeff, orbits.points)
        return cls(orbits, integrator.grid_weight, psi, weights, partner, holes, electrons, mapping, mode)

    def __init__(self, orbits, dv, psi, weights, partner, holes, electrons, mapping, mode):
        self.orbits = orbits
        self.weights = orbits.weights(mapping.irrep)
        self.dv, self.sqrtw = dv, np.sqrt(weights)
        self.mode = mode
        self.partner = partner
        windows = pair_windows(mapping, holes, electrons)
        if mode == "orbitals":
            self.windows, self.psi = windows, psi
            return
        self.table = np.zeros((mapping.dimension, len(orbits.points), mapping.size), complex)
        for window in windows:
            h, e, _, _ = window
            width = max(1, (16 << 20)//(16*psi[:, :, h].shape[-1]*psi[:, :, e].shape[-1]))
            for k, sl, w in window_slabs(window):
                for start in range(0, len(orbits.points), width):
                    p = slice(start, start+width)
                    left, right = psi[k, p, h], psi[partner[k], p, e]
                    pairs = (left.conj()[:, :, None]*right[:, None, :]).reshape(len(left), -1)
                    pairs *= self.sqrtw[k]
                    for a, wa in enumerate(w):
                        self.table[a, p, sl] += (wa.T @ pairs.T).T

    def _samples(self):
        for h, e, cols, mapping in self.windows:
            yield cols, mapping, self.psi[:, :, h], self.psi[:, :, e]

    def density(self, z):
        if self.mode == "table":
            values = self.table @ z
        else:
            d = self.weights.shape[1]
            values = np.zeros((d, len(self.orbits.points)), complex)
            for cols, mapping, left, right in self._samples():
                x = mapping.partners(z[cols]).T.reshape(d, len(left), left.shape[-1], right.shape[-1])
                for k, K in enumerate(self.partner):
                    for a in range(d):
                        values[a] += self.sqrtw[k]*np.einsum('pi,pi->p', left[k].conj(), right[K] @ x[a, k].T)
        return self.orbits.expand(values, self.weights)

    def project(self, field):
        """Full potential -> reduced coefficients. Includes volume and MPI sum once."""
        back = self.orbits.adjoint(field, self.weights)
        if self.mode == "table":
            # Conjugate the small vector instead of copying the entire table.
            table = self.table.reshape(-1, self.table.shape[-1])
            out = (table.T @ back.T.ravel().conj()).conj()
        else:
            out = np.empty(self.windows[-1][2].stop, complex)
            for cols, mapping, left, right in self._samples():
                y = np.empty((len(left), left.shape[-1], right.shape[-1]), complex)
                out[cols] = 0.
                for a in range(mapping.dimension):
                    for k, K in enumerate(self.partner):
                        y[k] = self.sqrtw[k]*((left[k]*back[:, a, None]).T @ right[K].conj())
                    out[cols] += mapping.project(y, partner=a)
        return self.dv*self.orbits.domain.sum(out)
