"""Periodic two-centre RI in a fixed orbital frame, in Hartree."""
import numpy as np

from periodic.mesh import bvk_mesh
from .integrals import fit_periodic


def _slices(counts):
    starts = np.cumsum([0, *counts])
    return tuple(slice(a, b) for a, b in zip(starts, starts[1:]))


def _half_dtype(k, coeff):
    if not np.iscomplexobj(coeff) and np.array_equal(2*k, np.rint(2*k)):
        return np.float64
    return np.complex128


def translated_halves(k, ao, coeff, cs, threshold=None, *, strip_bytes=32 << 20, identity=False):
    """Yield the RI ket half (k,spin,aux_i,ao_i,band) for each local centre.

    Screen real blocks before the Bloch sum. For a fixed (i,j), the ket
    coefficients are common to all images. Fold C first, then transform
    the ket once per k, in strips of the combined (aux_i,ao_i) row.
    """
    rows = {}
    for (i, j, r), c in cs.items():
        if threshold is None or np.max(abs(c)) > threshold:
            rows.setdefault(i, {}).setdefault(j, []).append((r, c))
    nk, spin, _, nb = coeff.shape
    dtype = _half_dtype(k, coeff)
    for i, pairs in rows.items():
        p, ni, _ = next(iter(pairs.values()))[0][1].shape
        half = np.zeros((nk, spin, p*ni, nb), dtype)
        for j, images in pairs.items():
            ket = coeff[:, :, ao[j]]
            nj = ket.shape[2]
            shifts, values = zip(*images)
            angles = k @ np.asarray(shifts).T
            phase = np.cos(2*np.pi*angles) if dtype == np.float64 else np.exp(2j*np.pi*angles)
            if identity:
                # In AO coordinates only the columns of atom j can be nonzero.
                # Each folded block lands directly in its final column slice.
                target = half[:, :, :, ao[j]]
                for w, c in zip(phase.T, values):
                    target += w[:, None, None, None]*c.reshape(-1, nj)
                continue
            if len(values) == 1:
                # Move the scalar phase onto the smaller orbital coefficients.
                half += values[0].reshape(-1, nj) @ (phase[:, :, None, None]*ket)
                continue
            panels = [c.reshape(p*ni, nj) for c in values]
            width = max(1, strip_bytes//(16*((len(images)+nk)*nj + nk*spin*nb)))
            for start in range(0, p*ni, width):
                part = slice(start, start+width)
                stacked = np.stack([panel[part].ravel() for panel in panels])
                folded = (phase @ stacked).reshape(nk, 1, -1, nj)
                half[:, :, part] += folded @ ket
        yield i, half.reshape(nk, spin, p, ni, nb)


class CoulombGrid:
    """Store each pair V(q), V(-q) once, with a common dense read interface."""

    def __init__(self, mesh, blocks):
        self.mesh, self.blocks = mesh, blocks
        self.nbytes = sum(v.nbytes for v in blocks.values())

    @classmethod
    def from_real(cls, values):
        mesh = np.array(values.shape[:3])
        # The first mesh axis decides lexicographic order. Transform it with
        # the real FFT and conjugate to recover the positive Bloch phase.
        half = np.fft.rfftn(values, axes=(2, 1, 0))
        blocks = {}
        for q in np.ndindex(*mesh):
            opposite = tuple(-np.asarray(q) % mesh)
            if q <= opposite:
                blocks[q] = half[q].real.copy() if q == opposite else half[q].conj()
        return cls(mesh, blocks)

    def __getitem__(self, q):
        conjugate = q not in self.blocks
        v = self.blocks[tuple(-np.asarray(q) % self.mesh) if conjugate else q]
        dense = v if isinstance(v, np.ndarray) else v.toarray()
        return dense.conj() if conjugate else dense


def _relative_gradients(components, threshold):
    """Group local Gamma derivatives by directed atom pair, then folded image."""
    bonds, size = {}, 0
    for axis, blocks in enumerate(components):
        for (i, j, r), value in blocks.items():
            if i != j and np.max(abs(value)) > threshold:
                bonds.setdefault((i, j), {}).setdefault(r, []).append((axis, value))
                size += value.nbytes
    return bonds, size


class PairProducts:
    """Store the translated half of each vertex, never all (k,l) products.

    Each rank fits complete rows of first atoms. Combine the half transforms
    before multiplying vertices, so auxiliary indices on different ranks
    contribute to the same matrix element.
    """

    @classmethod
    def fit(cls, lattice, sites, species, files, k, weights, counts, coeff, options,
            thresholds, comm, max_bytes, *, grad_thresholds=None, radial=None):
        mesh = bvk_mesh(k, weights)
        cs, vs, dc, dv, labels = fit_periodic(lattice, sites, species, files, mesh, options, comm,
                                              derivatives=grad_thresholds is not None,
                                              return_auxiliary=True, radial=radial)
        gradients = (dc, dv) if grad_thresholds is not None else None
        return cls.from_blocks(mesh, k, counts, coeff, cs, vs, max_bytes, thresholds=thresholds,
                               comm=comm, auxiliary=labels, gradients=gradients, grad_thresholds=grad_thresholds)

    @classmethod
    def from_blocks(cls, mesh, k, counts, coeff, cs, vs, max_bytes, *, thresholds=None, comm=None,
                    auxiliary=None, gradients=None, grad_thresholds=None):
        """Reuse folded RI blocks. Omit thresholds only for already screened tensors."""
        reserved = 0
        if gradients is not None:
            ct = grad_thresholds["c_threshold"] if grad_thresholds else 0.
            vt = grad_thresholds["v_threshold"] if grad_thresholds else 0.
            dc, c_bytes = _relative_gradients(gradients[0], ct)
            dv, v_bytes = _relative_gradients(gradients[1], vt)
            gradients, reserved = (dc, dv), c_bytes+v_bytes
            # Every rank must make the same cache decision, including empty rows.
            if comm is not None and comm.size > 1:
                reserved = max(comm.allgather(reserved))
        if auxiliary is not None:
            # Screened DFPT blocks need not include every on-site coefficient.
            aux = list(map(len, auxiliary))
        else:
            sizes = {i: c.shape[0] for (i, _, _), c in cs.items()}
            if comm is not None and comm.size > 1:
                sizes = {i: n for part in comm.allgather(sizes) for i, n in part.items()}
            aux = [sizes[i] for i in range(len(counts))]
        size = reserved + 8*int(np.prod(mesh))*sum(aux)**2
        nb = sum(counts) if coeff is None else coeff.shape[-1]
        size += np.dtype(_half_dtype(k, coeff)).itemsize*len(k)*int(np.dot(aux, counts))*nb
        if size > max_bytes:
            return None
        result = cls(mesh, k, counts, aux, coeff, cs, vs, thresholds, comm)
        result.gradients, result.gradient_bytes = gradients, reserved
        result.auxiliary = auxiliary
        return result

    def __init__(self, mesh, k, counts, aux, coeff, cs, vs, thresholds, comm):
        self.mesh, self.k = mesh, k
        self.gradients, self.gradient_bytes = None, 0
        self.indices = np.rint(k*mesh).astype(int)
        self.ao = _slices(counts)
        self.identity = coeff is None
        if self.identity:
            n = sum(counts)
            coeff = np.broadcast_to(np.eye(n), (len(k), n, n))
        self.coeff = coeff
        self.naux = sum(aux)
        self.aux = slices = _slices(aux)
        vq = np.zeros((*mesh, self.naux, self.naux))
        for (i, j, r), v in vs.items():
            if thresholds is None or np.max(abs(v)) > thresholds['v_threshold']:
                vq[tuple(r % mesh)][slices[i], slices[j]] += v
        self.half = [None]*len(aux)
        threshold = None if thresholds is None else thresholds["c_threshold"]
        for i, half in translated_halves(k, self.ao, coeff[:, None], cs, threshold, identity=self.identity):
            self.half[i] = half[:, 0]
        for i, (p, n) in enumerate(zip(aux, counts)):
            if self.half[i] is None:
                self.half[i] = np.zeros((len(k), p, n, coeff.shape[-1]), _half_dtype(k, coeff))
        if comm is not None and comm.size > 1:
            from mpi4py import MPI
            for part in [vq, *self.half]:
                comm.Allreduce(MPI.IN_PLACE, part)
        self.vq = CoulombGrid.from_real(vq)

    @property
    def nbytes(self):
        # A symmetry cache can replace the dense FFT grid with a per-transfer
        # representation supporting the same vq[q] access for all consumers.
        return self.gradient_bytes + self.vq.nbytes + sum(x.nbytes for x in self.half)

    def transfer(self, k, l):
        return tuple((self.indices[l]-self.indices[k]) % self.mesh)

    def vertex(self, k, l, bands, other=None, *, rows=None, rotations=None):
        """B[P,mn] for psi_m(k)^* psi_n(l), optionally on a strip of auxiliary rows.

        Apply rotations (including rectangular occupied factors) on the
        atom-local halves before combining centres or splitting channels.
        """
        if other is None:
            other = bands
        a, b = (None, None) if rotations is None else rotations
        start, stop = (0, self.naux) if rows is None else (rows.start, rows.stop)
        widths = (self.coeff[k, :, bands].shape[1] if a is None else a.shape[1],
                  self.coeff[l, :, other].shape[1] if b is None else b.shape[1])
        dtype = np.result_type(self.half[0], *(v for v in (a, b) if v is not None))
        result = np.empty((stop-start, *widths), dtype)
        for u, aux, half in zip(self.ao, self.aux, self.half):
            lo, hi = max(start, aux.start), min(stop, aux.stop)
            if lo >= hi:
                continue
            part = slice(lo-aux.start, hi-aux.start)
            left, right = self.coeff[k, u, bands], self.coeff[l, u, other]
            x, y = half[k, part, :, bands], half[l, part, :, other]
            if self.identity and a is None and b is not None and bands == other == slice(None):
                # B(k,l) L_l for a Fock matrix has a free AO row. The first
                # term has support on atom i; the other uses L_l only on i.
                block = result[lo-start:hi-start]
                block[:] = x.conj().swapaxes(1, 2) @ b[u]
                block[:, u] += (y.reshape(-1, len(b)) @ b).reshape(*y.shape[:2], widths[1])
                continue
            if a is not None:
                left = a[u] if self.identity and bands == slice(None) else left @ a
                x = (x.reshape(-1, len(a)) @ a).reshape(*x.shape[:2], widths[0])
            if b is not None:
                right = b[u] if self.identity and other == slice(None) else right @ b
                y = (y.reshape(-1, len(b)) @ b).reshape(*y.shape[:2], widths[1])
            result[lo-start:hi-start] = left.conj().T @ y + x.conj().swapaxes(1, 2) @ right
        return result.reshape(stop-start, -1)

    def factors(self, k, l, K, L, h, j, e, b, *, strip_bytes=32 << 20):
        """Yield (B_ij^H V, B_ab) with the shared auxiliary axis first.

        Stage the smaller vertex when possible. For large windows tile both
        indices of V, including all off-diagonal tiles of the Coulomb metric.
        """
        ni, nj, na, nb = (self.coeff[0, :, s].shape[1] for s in (h, j, e, b))
        metric = self.vq[self.transfer(k, l)]
        swap = ni*nj > na*nb
        if swap:
            k, l, K, L, h, j, e, b = K, L, k, l, e, b, h, j
            metric = metric.T
        width = max(1, strip_bytes//(16*(ni*nj + na*nb + min(ni*nb, nj*na))))
        step = max(1, strip_bytes//(16*min(ni*nj, na*nb)))

        def smaller(rows=None):
            v = self.vertex(k, l, h, j, rows=rows)
            return v if swap else v.conj()

        cached = smaller() if step >= self.naux else None
        for start in range(0, self.naux, width):
            rows = slice(start, min(start+width, self.naux))
            if cached is not None:
                first = metric[:, rows].T @ cached
            else:
                first = np.zeros((rows.stop-start, min(ni*nj, na*nb)), complex)
                for i in range(0, self.naux, step):
                    cols = slice(i, min(i+step, self.naux))
                    first += metric[cols, rows].T @ smaller(cols)
            second = self.vertex(K, L, e, b, rows=rows)
            left, right = (second.conj(), first) if swap else (first, second)
            yield left.reshape(-1, ni, nj), right.reshape(-1, na, nb)

    def direct(self, k, l, partner, holes, electrons, *, source=None):
        """Yield (ia,jb) strips, with optional different (j,b) windows for DFPT."""
        K, L = partner[[k, l]]
        q = self.transfer(k, l)
        initial, final = source if source is not None else (holes, electrons)
        b = self.vertex(k, l, holes, initial)
        left = b.conj().T @ self.vq[q]
        same = (k, l) == (K, L) and holes == electrons and initial == final
        right = b if same else self.vertex(K, L, electrons, final)
        no = self.coeff[k, :, holes].shape[1]
        nv = self.coeff[K, :, electrons].shape[1]
        ni = self.coeff[l, :, initial].shape[1]
        na = self.coeff[L, :, final].shape[1]
        # Bound the temporary ij,ab product even for a full DFT orbital frame.
        width = max(1, (32 << 20)//(16*ni*nv*na))
        for start in range(0, no, width):
            stop = min(no, start+width)
            x = left[start*ni:stop*ni] @ right
            x = x.reshape(stop-start, ni, nv, na).transpose(0, 2, 1, 3)
            yield slice(start*nv, stop*nv), x.reshape(-1, ni*na)
