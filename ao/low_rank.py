"""RI exchange on density factors. Matrices are in Ry, forces in Ry/Bohr.

Use unweighted densities and the Hartree convention of PairProducts. A force
is -d mean_k Re tr(A_k^H K[B]_k) for unit exchange fraction. Callers supply
spin, hybrid and energy (1/2) factors. Return rank-local contributions.
"""
from dataclasses import dataclass
from math import isqrt

import numpy as np

from .products import PairProducts


@dataclass(frozen=True)
class Factors:
    """D = L diag(sign) R^H at one k, in the fixed frame of PairProducts.

    R defaults to L for a signed Hermitian density. L=None means the
    columns are already in the half transform, used for one-off forces.
    """
    left: np.ndarray | None
    sign: np.ndarray
    right: np.ndarray | None = None

    def window(self, strip, adjoint=False):
        u = self.right if adjoint and self.right is not None else self.left
        return (strip, None) if u is None else (slice(None), u[:, strip])


def factor_density(dm, *, hermitian=True):
    """Retain the numerical range, including negative DFPT/relaxation weights."""
    out = []
    for p in dm:
        # A time-reversal invariant matrix on a self-inverse k can carry
        # roundoff-size imaginary parts from the Bloch transform.
        tol = np.finfo(float).eps*max(p.shape)
        if np.iscomplexobj(p) and np.max(abs(p.imag)) <= tol*np.max(abs(p.real)):
            p = p.real
        if hermitian:
            f, u = np.linalg.eigh((p+p.conj().T)*.5)
        else:
            u, f, vh = np.linalg.svd(p, full_matrices=False)
        keep = abs(f) > tol*np.max(abs(f), initial=0.)
        scale = np.sqrt(abs(f[keep]))
        right = None if hermitian else vh[keep].conj().T*scale
        out.append(Factors(u[:, keep]*scale, np.sign(f[keep]), right))
    return out


def _strips(n, width):
    for start in range(0, n, width):
        yield slice(start, min(n, start+width))


def _pairs(nk, same):
    for k in range(nk):
        for l in range(k if same else 0, nk):
            yield k, l, 1, same and k != l


def _bond_force(out, i, j, adjoint, gradients):
    """Displacement in the tables is centre j minus centre i."""
    for axis, block in gradients:
        value = np.vdot(adjoint, block).real
        out[i, axis] -= value
        out[j, axis] += value


def _vertex_gradient(products, dc, weighted, left, right, phases, out, scale):
    """Contract the adjoint of a vertex with both directed C derivatives."""
    pk, pl = phases
    ao, aux = products.ao, products.aux
    weighted = weighted.reshape(products.naux, left.shape[1], right.shape[1])
    for i, j, count, images in dc:
        g = weighted[aux[i]]
        # All translated copies of an atom pair share the two AO products.
        one = (left[ao[i]] @ g) @ right[ao[j]].conj().T
        two = ((left[ao[j]] @ g) @ right[ao[i]].conj().T).swapaxes(1, 2)
        for r, derivatives in images.items():
            adjoint = pl[r].conj()*one + pk[r]*two
            _bond_force(out, i, j, (scale*count)*adjoint.real, derivatives)


def _force_strip(products, k, l, a, b, sa, sb, metric, phases, gradients, out):
    """Differentiate Re B_R^H V B_L with independent left and right factors."""
    def vertex(adjoint):
        ia, u = a.window(sa, adjoint)
        ib, v = b.window(sb, adjoint)
        x = products.vertex(k, l, ia, ib, rotations=(u, v))
        left, right = products.coeff[k, :, ia], products.coeff[l, :, ib]
        if products.identity:
            return x, u, v
        return x, left if u is None else left @ u, right if v is None else right @ v

    dc, dv = gradients
    same = a.right is None and b.right is None
    x, left, right = vertex(False)
    y, bra, ket = (x, left, right) if same else vertex(True)
    signs = (a.sign[sa, None]*b.sign[None, sb]).ravel()
    source = x*signs
    if dc:
        _vertex_gradient(products, dc, metric @ source, bra, ket, phases, out, 2 if same else 1)
        if not same:
            _vertex_gradient(products, dc, metric.conj().T @ (y*signs), left, right, phases, out, 1)
    pk, pl = phases
    for i, j, count, images in dv:
        product = y[products.aux[i]].conj() @ source[products.aux[j]].T
        for r, derivatives in images.items():
            adjoint = (pl[r]*pk[r].conj())*product
            _bond_force(out, i, j, count*adjoint.real, derivatives)


def exchange_force(products, left, right=None, *, pairs=None, bonds=None, strip_bytes=32 << 20):
    """Local force for a real bilinear form. The gradients own the MPI partition.

    A caller supplying representative pairs or directed atom-pair
    multiplicities bonds[i,j] must project the final atomic
    vectors. Reversal alone is valid for identical input densities.
    """
    if products.gradients is None:
        raise ValueError("Exchange forces require RI derivatives")
    out = np.zeros((len(products.ao), 3))
    def selected(blocks):
        if bonds is None:
            return [(i, j, 1, images) for (i, j), images in blocks.items()]
        return [(i, j, bonds[i, j], images) for (i, j), images in blocks.items() if (i, j) in bonds]

    gradients = tuple(map(selected, products.gradients))
    if not any(gradients):
        return out
    nk = len(products.k)
    if right is None:
        right = left
    if pairs is None:
        pairs = _pairs(nk, left is right)
    directed = any(d.right is not None for ds in (left, right) for d in ds)
    width = max(1, isqrt(strip_bytes//((5 if directed else 3)*16*products.naux)))
    cells = np.indices(products.mesh).reshape(3, -1)
    for k, l, count, reverse in pairs:
        # Keep only the two rows needed by this pair, even on shifted meshes.
        phase = np.exp(2j*np.pi*(products.k[[k, l]] @ cells)).reshape(2, *products.mesh)
        metric = products.vq[products.transfer(k, l)] if gradients[0] else None
        pair = np.zeros_like(out)
        a, b = left[k], right[l]
        for sa in _strips(len(a.sign), width):
            for sb in _strips(len(b.sign), width):
                _force_strip(products, k, l, a, b, sa, sb, metric, phase, gradients, pair)
        out += count*(2 if reverse else 1)*pair
    return (2./nk**2)*out


@dataclass
class RIBlocks:
    """One geometry's folded, first-atom-partitioned RI integrals."""
    mesh: np.ndarray
    k: np.ndarray
    counts: np.ndarray
    cs: dict
    vs: dict
    gradients: tuple | None = None
    thresholds: dict | None = None
    grad_thresholds: dict | None = None
    comm: object = None
    auxiliary: tuple | None = None

    def products(self, frame=None):
        """Use the AO frame for repeated applications, or a compact frame for a single density."""
        return PairProducts.from_blocks(self.mesh, self.k, self.counts, frame, self.cs, self.vs,
                                        np.inf, thresholds=self.thresholds, comm=self.comm,
                                        gradients=self.gradients, grad_thresholds=self.grad_thresholds,
                                        auxiliary=self.auxiliary)

    def force(self, dm, *, bonds=None):
        """Single Hermitian density. Build only occupied half transforms."""
        factors = factor_density(dm)
        width = max(len(f.sign) for f in factors)
        if not width:
            return np.zeros((len(self.counts), 3))
        frame = np.zeros((*dm.shape[:2], width), dtype=np.result_type(*(f.left for f in factors)))
        for p, f in zip(frame, factors):
            p[:, :len(f.sign)] = f.left
        return exchange_force(self.products(frame), [Factors(None, f.sign) for f in factors], bonds=bonds)


def _contract(x, y, signs):
    """Sum X[P,a,r] sign[r] Y[P,i,r]* without an auxiliary-by-AO-pair tensor."""
    a = x.reshape(len(x), -1, len(signs))
    b = y.reshape(len(y), -1, len(signs))
    return np.einsum("par,pir->ai", a*signs, b.conj(), optimize=True)


def matrix_pairs(nk, comm=None, targets=None):
    """Distribute directed pairs. Output representatives can be specified separately."""
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    for i, k in enumerate(range(nk) if targets is None else targets):
        for l in range((rank-i*nk) % size, nk, size):
            yield k, l, 1


def exchange_matrix(products, factors, *, partner=None, holes=slice(None), electrons=slice(None),
                    tangent=None, pairs=None, strip_bytes=32 << 20):
    """Signed K[D] in Ry. Return the local sum over source momenta.

    Normally partner maps both electron indices to k+Q and l+Q. With
    a tangent, D_l is Hermitian at l and only the output row moves to
    k+q. Pass real and imaginary displacement tables separately.
    """
    nk = len(products.k)
    nr = products.coeff[:, :, electrons].shape[-1]
    nc = products.coeff[:, :, holes].shape[-1]
    result = np.zeros((nk, nr, nc), complex)
    width = max(1, strip_bytes//(3*16*products.naux*max(nr, nc)))
    for k, l, count in matrix_pairs(nk) if pairs is None else pairs:
        f = factors[l]
        if not len(f.sign):
            continue
        q = products.transfer(k, l)
        metric = products.vq[q]
        K, L = (k, l) if partner is None else partner[[k, l]]
        if tangent is not None:
            if f.right is not None or holes != electrons:
                raise ValueError("A fixed-density RI derivative requires Hermitian input")
            L = l
            shifted = products.transfer(K, l)
        for s in _strips(len(f.sign), width):
            u = f.left[:, s]
            x = products.vertex(K, L, electrons, rotations=(None, u))
            if tangent is not None:
                dx = tangent.vertex(K, l, electrons, rotations=(None, u))
                # The derivative connects auxiliary momenta l-K and l-k.
                # Only at Gamma do the two vertex derivatives form an adjoint pair.
                y = x if k == K else products.vertex(k, l, holes, rotations=(None, u))
                term = _contract(metric @ dx, y, f.sign[s])
                if k == K:
                    term += term.conj().T
                else:
                    dy = tangent.vertex(k, l, holes, rotations=(None, u))
                    term += _contract(products.vq[shifted] @ x, dy, f.sign[s])
                result[k] += count*(term + _contract(tangent.vq[shifted] @ x, y, f.sign[s]))
                continue
            if f.right is None and partner is None and holes == electrons:
                y = x
            else:
                v = u if f.right is None else f.right[:, s]
                y = products.vertex(k, l, holes, rotations=(None, v))
            # The Coulomb multiplication scales with the smaller output window.
            if nr <= nc:
                x = metric @ x
            else:
                y = metric.conj().T @ y
            result[k] += count*_contract(x, y, f.sign[s])
    return (-2./nk)*result


MODES = ("off", "force", "all")


def check_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Choose low_rank_exchange from {MODES}")
    return mode


def add_low_rank_argument(parser, *, forces=True):
    choices = MODES if forces else ("off", "all")
    description = "Use CPU RI contractions on density factors for exchange matrices"
    if forces:
        description += " and forces (force for forces only)"
    parser.add_argument("--low-rank-exchange", choices=choices, default="off", help=description)
