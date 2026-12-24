"""Density maps and their potential adjoints on symmetry-related FFT points."""
import numpy as np

from ao.periodic_grid import sample_orbitals


class GridOrbits:
    """Local grid -> minimum global point of each orbit, with the Seitz lift.

    Point samples stay on their owning x slabs. Only the d complex values
    per representative (not the orbital samples or table) cross ranks.
    """

    def __init__(self, domain, operations, q):
        self.domain = domain
        mesh = np.asarray(domain.mesh)
        slab = domain.real_slice[0]
        points = np.arange(slab.start*mesh[1]*mesh[2], slab.stop*mesh[1]*mesh[2])
        xyz = np.array(np.unravel_index(points, mesh))
        best = np.full_like(points, np.prod(mesh))
        self.move = np.empty_like(points)
        self.phase = np.empty(len(points), complex)
        for i, op in enumerate(operations):
            shift = mesh*op.t
            if op.anti or np.any((mesh[:, None]*op.w) % mesh) or not np.allclose(
                    shift, np.rint(shift), atol=1.e-7, rtol=0.):
                raise ValueError("Expected unitary operations preserving the FFT grid")
            raw = ((mesh[:, None]*op.w)//mesh) @ xyz + np.rint(shift).astype(int)[:, None]
            dest = np.ravel_multi_index(tuple(raw % mesh[:, None]), mesh)
            choose = dest < best
            best[choose] = dest[choose]
            self.move[choose] = i
            # g x = x_rep + R. Return from x_rep to x with exp(+iQR) D[:,alpha].
            cells = raw[:, choose] // mesh[:, None]
            self.phase[choose] = np.exp(2j*np.pi*(q @ cells))
        self.points = np.flatnonzero(best == points)
        local = points[self.points]
        reps = [local] if domain.size == 1 else domain.comm.allgather(local)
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
        psi = sample_orbitals(integrator, k, coeff, orbits.points)
        return cls(orbits, integrator.grid_weight, psi, weights, partner, holes, electrons, mapping, mode)

    def __init__(self, orbits, dv, psi, weights, partner, holes, electrons, mapping, mode):
        self.orbits = orbits
        self.weights = orbits.weights(mapping.irrep)
        self.dv, self.sqrtw = dv, np.sqrt(weights)
        self.mode = mode
        self.partner, self.holes, self.electrons = partner, holes, electrons
        self.shape = (len(psi), psi[:, :, holes].shape[-1], psi[:, :, electrons].shape[-1])
        if mode == "orbitals":
            self.mapping, self.psi = mapping, psi
            return
        self.table = np.zeros((mapping.dimension, len(orbits.points), mapping.size), complex)
        width = max(1, (16 << 20)//(16*int(np.prod(self.shape[1:]))))
        for k, sl, w in mapping.slabs():
            for start in range(0, len(orbits.points), width):
                p = slice(start, start+width)
                left, right = psi[k, p, holes], psi[partner[k], p, electrons]
                pairs = (left.conj()[:, :, None]*right[:, None, :]).reshape(len(left), -1)
                pairs *= self.sqrtw[k]
                for a, wa in enumerate(w):
                    self.table[a, p, sl] += (wa.T @ pairs.T).T

    def _samples(self):
        for k, target in enumerate(self.partner):
            yield k, self.psi[k, :, self.holes], self.psi[target, :, self.electrons]

    def density(self, z):
        if self.mode == "table":
            values = self.table @ z
        else:
            d = self.mapping.dimension
            x = self.mapping.partners(z).T.reshape(d, *self.shape)
            values = np.zeros((d, len(self.orbits.points)), complex)
            for k, left, right in self._samples():
                for a in range(d):
                    values[a] += self.sqrtw[k]*np.einsum('pi,pi->p', left.conj(), right @ x[a, k].T)
        return self.orbits.expand(values, self.weights)

    def project(self, field):
        """Full potential -> reduced coefficients. Includes volume and MPI sum once."""
        back = self.orbits.adjoint(field, self.weights)
        if self.mode == "table":
            # Conjugate the small vector instead of copying the entire table.
            table = self.table.reshape(-1, self.table.shape[-1])
            out = (table.T @ back.T.ravel().conj()).conj()
        else:
            d = self.mapping.dimension
            y = np.empty((d, *self.shape), complex)
            for k, left, right in self._samples():
                for a in range(d):
                    y[a, k] = self.sqrtw[k]*((left*back[:, a, None]).T @ right.conj())
            out = sum(self.mapping.project(y[a], partner=a) for a in range(d))
        return self.dv*self.orbits.domain.sum(out)
