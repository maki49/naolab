"""First derivative of the frozen TDA interaction with an open output transition."""
import numpy as np

from ao import transported_projection
from .kernel_hessian import _density_derivatives


def _local_column(basis, frame, j, i, row, shifts, rotations, windows):
    """Both ends of the local kernel. Return local (direction,k,hole,electron) arrays."""
    g = basis.g
    source, target = basis.roots[i], basis.roots[j]
    s = target.tda
    q = shifts[i]
    shift = basis.roots[q].partner
    rho = _density_derivatives(basis, frame, target, [(i, row)], shifts, rotations)[0]
    vector = np.concatenate([x[row].ravel() for _, _, _, x in source.channels])
    fields = source.tda.transition_potential(vector)
    outputs = []
    for spin, h, e in windows:
        c = g.c[spin] if g.nspin == 2 else g.c
        shape = (len(rho), len(g.k), c[:, :, h].shape[-1], c[:, :, e].shape[-1])
        out = np.zeros(shape, complex)
        # Move the bra backwards, then take its adjoint. The field itself
        # still carries Q_i. The shifted hole therefore samples k+q.
        if frame is not None:
            left, right = transported_projection(g.grid, fields[spin].ravel(), source.partner, frame.w)
        if rotations is not None:
            t = rotations[q][:, spin] if g.nspin == 2 else rotations[q]
            v = g.grid.project(fields[spin], source.q)
            band = c[source.partner].conj().swapaxes(1, 2) @ v @ c
        for k, K in enumerate(target.partner):
            p = shift[k]
            if frame is not None:
                for a, u in enumerate(frame.ao):
                    y = (c[K, u, e].conj().T @ left[k, :, u] @ c[k, :, h]
                         + c[K, :, e].conj().T @ right[p, :, :, u] @ c[k, u, h])
                    out[3*a:3*a+3, k] = y.swapaxes(-1, -2)
            if rotations is not None:
                y = band[p, e, :] @ t[:, k, :, h] - t[:, source.partner[k], e, :] @ band[k, :, h]
                out[:, k] += y.swapaxes(-1, -2)
        out *= s.sqrtw[None, :, None, None]
        outputs.append(out)
    # Move the ket, then apply the equilibrium kernel at Q_j.
    for a, d in enumerate(rho):
        potentials = s.potential(d if g.nspin == 2 else d.reshape(s.fft.phase.shape))
        for (spin, h, e), out in zip(windows, outputs):
            if g.nspin == 2:
                out[a] += s._project(potentials[spin], h, e, spin)
            else:
                out[a] += s._project(potentials, h, e)
    return outputs


def _ri_columns(basis, frame, j, i, q, minus, ri, rotations, out):
    """Differentiate each pair factor once, leaving the final pair uncontracted."""
    from ri.curvature import curvatures
    from ri.low_rank import matrix_pairs
    from .kernel_ri_hessian import _pair_terms

    products, alpha, factor = ri
    base = products.base
    source, target = basis.roots[i], basis.roots[j]
    _, occ, virt, x = source.channels[0]
    ns, nk, nv, nc = x.shape
    scale = 2./nk
    partners = np.array([r.partner for r in basis.roots])
    for (axis, _), d in curvatures(products, frame, partners, minus, rotations=rotations, first=True):
        direct, _ = _pair_terms(basis, d, bool(products.screened), False)
        if factor:
            pair = d.vertex_function(occ, virt)

            def charge(legs):
                return sum(pair(l, L, legs).reshape(base.naux, -1) @ x[:, l].reshape(ns, -1).T
                           for l, L in enumerate(source.partner))

            t = base.transfer(0, source.partner[0])
            potential = d.weighted(charge, t, (), screened=False)
        for a in range(len(out)) if axis is None else range(axis, len(out), 3):
            legs = ((q, a),)
            for k, l, _ in matrix_pairs(nk, products.comm):
                for h, e in direct(k, l, target.partner[k], source.partner[l], legs):
                    # Contract the initial pair before summing auxiliary rows.
                    # No (nv*nc)^2 transition matrix is needed.
                    for n in range(ns):
                        tmp = h.conj() @ x[n, l]
                        out[a, n, k] -= scale*alpha*np.einsum("pib,pab->ia", tmp, e, optimize=True)
            if factor:
                changed = d.weighted(charge, t, legs, screened=False)
                for k in range(products.comm.rank, nk, products.comm.size):
                    K = target.partner[k]
                    for b, v in ((pair(k, K, ()), changed), (pair(k, K, d.reverse(legs)), potential)):
                        out[a, :, k] += scale*factor*(v.T @ b.reshape(base.naux, -1).conj()).reshape(ns, nv, nc)


class KernelColumns:
    """Reuse the Cartesian Hessian's frame, first generators and RI fit."""

    def __init__(self, basis, plus, frame, ri, rotations):
        self.basis, self.frame, self.ri, self.rotations = basis, frame, ri, rotations
        zero = np.argmin(np.linalg.norm(basis.q-np.rint(basis.q), axis=1))
        self.minus = np.argmax(plus == zero, axis=1)
        self.shifts = plus[:, self.minus]

    def __call__(self, j, i):
        """dK X for Q_i -> Q_j, in (direction,root,transition) order."""
        basis, g = self.basis, self.basis.g
        source = basis.roots[i]
        windows = [ch[:3] for ch in source.channels]
        outputs = [np.zeros((3*len(g.sites), *x.shape), complex) for *_, x in source.channels]
        if source.tda is not None:
            for row in range(len(source.energies_ry)):
                batch = _local_column(basis, self.frame, j, i, row, self.shifts[j], self.rotations, windows)
                for out, local in zip(outputs, batch):
                    out[:, row] = local
        if self.ri is not None:
            _ri_columns(basis, self.frame, j, i, self.shifts[j, i], self.minus,
                        self.ri, self.rotations, outputs[0])
        comm = self.ri[0].comm if self.ri is not None else g.comm
        result = np.concatenate([x.reshape(*x.shape[:2], -1) for x in outputs], axis=2)
        if comm.size > 1:
            from mpi4py import MPI
            comm.Allreduce(MPI.IN_PLACE, result)
        return result


def bse_operator(root, ri):
    """Matrix-free resonant BSE in Ry with the original quasiparticle gaps."""
    from .kernel_rotation import _ri_action

    if root.gaps_ry is None:
        raise ValueError("Sternheimer needs BSE quasiparticle gaps from GWScreening.solve_many")
    _, occ, virt, x = root.channels[0]
    comm = ri[0].comm
    gaps = np.asarray(root.gaps_ry).reshape(-1)

    def apply(vector):
        amp = vector.reshape(1, *x.shape[1:])
        out = np.zeros_like(amp, dtype=complex)
        _ri_action(root, [(virt, occ, out.swapaxes(-2, -1))], ri, amplitudes=amp)
        if comm.size > 1:
            from mpi4py import MPI
            comm.Allreduce(MPI.IN_PLACE, out)
        return gaps*vector + out.ravel()

    return apply, gaps


def kernel_with_columns(basis, *, ao_motion, rotations, screening, symmetry):
    """Prepare both orders and the common equilibrium operator for external response."""
    from abacus_io import load_orbitals
    from ao.transport import PolarTransport
    from .kernel_motion import _kernel_setup, _ri_products
    from .kernel_hessian import _kernel_hessian
    from .kernel_rotation import KernelRotation

    g = basis.g
    basis, plus, reduction = _kernel_setup(basis, screening, symmetry, ao_motion=ao_motion)
    if not ao_motion and rotations is None:
        return None, None, None, _ri_products(basis, None, screening)
    frame = (PolarTransport(load_orbitals(g.orbital_files), g.lattice, g.sites, g.species, g.k)
             if ao_motion else None)
    second, ri = _kernel_hessian(basis, plus, reduction, screening, frame, rotations)
    action = None if rotations is None else KernelRotation(basis, plus, ri)
    return KernelColumns(basis, plus, frame, ri, rotations), second, action, ri
