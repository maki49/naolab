"""Periodic two-centre RI in an orthonormal orbital frame, in Hartree."""
import numpy as np

from .ri import bvk_mesh, fit_periodic


def _slices(counts):
    starts = np.cumsum([0, *counts])
    return tuple(slice(a, b) for a, b in zip(starts, starts[1:]))


class PairProducts:
    """Store the translated half of each vertex, never all (k,l) products.

    Each rank fits complete rows of first atoms. Combine the half transforms
    before multiplying vertices, so auxiliary indices on different ranks
    contribute to the same matrix element.
    """

    @classmethod
    def fit(cls, lattice, sites, species, files, k, weights, counts, coeff, options,
            thresholds, comm, max_bytes):
        mesh = bvk_mesh(k, weights)
        cs, vs = fit_periodic(lattice, sites, species, files, mesh, options, comm)[:2]
        aux = {i: c.shape[0] for (i, j, r), c in cs.items() if i == j and not any(r)}
        if comm.size > 1:
            aux = {i: n for part in comm.allgather(aux) for i, n in part.items()}
        aux = [aux[i] for i in range(len(counts))]
        size = 16*len(k)*(sum(aux)**2 + int(np.dot(aux, counts))*coeff.shape[-1])
        if size > max_bytes:
            return None
        return cls(mesh, k, counts, aux, coeff, cs, vs, thresholds, comm)

    def __init__(self, mesh, k, counts, aux, coeff, cs, vs, thresholds, comm):
        self.mesh = mesh
        self.indices = np.rint(k*mesh).astype(int)
        self.ao = _slices(counts)
        self.coeff = coeff
        self.naux = sum(aux)
        slices = _slices(aux)
        vq = np.zeros((*mesh, self.naux, self.naux))
        for (i, j, r), v in vs.items():
            if np.max(abs(v)) > thresholds['v_threshold']:
                vq[tuple(r % mesh)][slices[i], slices[j]] += v
        self.half = [np.zeros((len(k), p, n, coeff.shape[-1]), complex) for p, n in zip(aux, counts)]
        for (i, j, r), c in cs.items():
            if np.max(abs(c)) <= thresholds['c_threshold']:
                continue
            phase = np.exp(2j*np.pi*(k @ r))
            right = coeff[:, self.ao[j]]*phase[:, None, None]
            self.half[i] += (c.reshape(-1, c.shape[-1]) @ right).reshape(self.half[i].shape)
        if comm.size > 1:
            from mpi4py import MPI
            for part in [vq, *self.half]:
                comm.Allreduce(MPI.IN_PLACE, part)
        self.vq = np.fft.ifftn(vq, axes=(0, 1, 2), norm="forward")
        self.nbytes = self.vq.nbytes + sum(x.nbytes for x in self.half)

    def vertex(self, k, l, bands):
        """B[P,mn] for psi_m(k)^* psi_n(l), including the reversed RI centre."""
        result = []
        for u, half in zip(self.ao, self.half):
            left = self.coeff[k, u, bands].conj().T
            right = self.coeff[l, u, bands]
            backward = half[k, :, :, bands].conj().swapaxes(1, 2)
            result.append(left @ half[l, :, :, bands] + backward @ right)
        return np.concatenate(result).reshape(self.naux, -1)

    def direct(self, k, l, partner, holes, electrons):
        """Yield row strips of the unsigned (ia,jb) kernel, without k weights."""
        K, L = partner[[k, l]]
        q = tuple((self.indices[l]-self.indices[k]) % self.mesh)
        b = self.vertex(k, l, holes)
        left = b.conj().T @ self.vq[q]
        right = b if (k, l) == (K, L) and holes == electrons else self.vertex(K, L, electrons)
        no = self.coeff[k, :, holes].shape[1]
        nv = self.coeff[K, :, electrons].shape[1]
        # Bound the temporary ij,ab product even for a full DFT orbital frame.
        width = max(1, (32 << 20)//(16*no*nv*nv))
        for start in range(0, no, width):
            stop = min(no, start+width)
            x = left[start*no:stop*no] @ right
            x = x.reshape(stop-start, no, nv, nv).transpose(0, 2, 1, 3)
            yield slice(start*nv, stop*nv), x.reshape(-1, no*nv)
