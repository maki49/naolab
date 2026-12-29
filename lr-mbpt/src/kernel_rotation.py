"""Response of a frozen interaction to rotations of valence and conduction states."""
import numpy as np


def kernel_rotation_response(roots, *, screening=None, symmetry=False, rotations=None):
    """Return the linear map and optional Cartesian curvature at fixed AO geometry.

    The map acts on both T^I and T^IJ. With first generators in rotations,
    also differentiate exp(sum u_I T^I) twice, sharing the equilibrium RI fit.
    """
    from .kernel_motion import _kernel_setup, _ri_products

    basis, plus, reduction = _kernel_setup(roots, screening, symmetry, ao_motion=False)
    if rotations is None:
        hessian = None
        ri = _ri_products(basis, None, screening)
    else:
        from .kernel_hessian import _kernel_hessian
        hessian, ri = _kernel_hessian(basis, plus, reduction, screening, None, rotations)
    return KernelRotation(basis, plus, ri), hessian


def _ri_action(root, fields, ri, *, amplitudes=None):
    """K X in selected output windows. Keep at most one k pair of RI vertices."""
    from ri.low_rank import matrix_pairs

    products, alpha, factor = ri
    base = products.base
    _, occ, virt, amp = root.channels[0]
    if amplitudes is not None:
        amp = amplitudes
    nk = len(root.partner)
    scale = 2./nk
    for k, l, _ in matrix_pairs(nk, products.comm):
        K, L = root.partner[k], root.partner[l]
        key = base.transfer(k, l)
        metric = products.screened[key][0] if products.screened else base.vq[key]
        for rows, cols, out in fields:
            hole = products.vertex(k, l, cols, occ)
            electron = products.vertex(K, L, rows, virt)
            w = (metric.conj().T @ hole.reshape(base.naux, -1)).reshape(hole.shape)
            # Contract over occupied strips, never form the full pair-space kernel.
            width = max(1, (32 << 20)//(16*hole.shape[-1]*np.prod(electron.shape[1:])))
            for start in range(0, hole.shape[1], width):
                sl = slice(start, start+width)
                mat = w[:, sl].reshape(base.naux, -1).conj().T @ electron.reshape(base.naux, -1)
                mat = mat.reshape(-1, hole.shape[-1], *electron.shape[1:]).transpose(2, 0, 1, 3)
                out[:, k, :, sl] -= scale*alpha*np.einsum("aijb,njb->nai", mat, amp[:, l], optimize=True)
    if factor:
        charge = sum(products.vertex(k, K, occ, virt).reshape(base.naux, -1)
                     @ amp[:, k].reshape(len(amp), -1).T for k, K in enumerate(root.partner))
        potential = base.vq[base.transfer(0, root.partner[0])] @ charge
        for k in range(products.comm.rank, nk, products.comm.size):
            for rows, cols, out in fields:
                b = products.vertex(k, root.partner[k], cols, rows)
                out[:, k] += scale*factor*np.einsum("pia,pn->nai", b.conj(), potential, optimize=True)


class KernelRotation:
    """Linear map T -> X† K [T,X] + adjoint with the reverse transfer.

    X is an electron-by-hole matrix. Only the vv and cc blocks of K X
    survive a first interband rotation. The same map acts on the unknown
    second generator, so D2 can be projected before either phonon transform.
    """

    def __init__(self, basis, plus, ri):
        self.basis = basis
        g = basis.g
        self.fields = []
        comm = ri[0].comm if ri is not None else g.comm
        for root in basis.roots:
            fields = []
            for spin, occ, virt, x in root.channels:
                windows = [(slice(0, occ.stop), occ), (virt, slice(occ.stop, g.e.shape[-1]))]
                bands = range(g.e.shape[-1])
                fields.append([(e, h, np.zeros((*x.shape[:2], len(bands[e]), len(bands[h])), complex))
                               for e, h in windows])
            if root.tda is not None:
                for row, amps in enumerate(zip(*(x for _, _, _, x in root.channels))):
                    field = root.tda.transition_potential(np.concatenate([a.ravel() for a in amps]))
                    for channel, (s, *_) in enumerate(root.channels):
                        c = g.c[s] if g.nspin == 2 else g.c
                        v = g.grid.project(field[s], root.q)
                        for e, h, out in fields[channel]:
                            out[row] = (root.tda.sqrtw[:, None, None]*c[root.partner, :, e].conj().swapaxes(1, 2)
                                        @ v @ c[:, :, h])
            if ri is not None:
                _ri_action(root, fields[0], ri)
            if comm.size > 1:
                from mpi4py import MPI
                for pair in fields:
                    for _, _, out in pair:
                        comm.Allreduce(MPI.IN_PLACE, out)
            self.fields.append([(v[-1], c[-1]) for v, c in fields])
        self.plus = plus

    def _ket(self, i, j, shift, t):
        result = 0.
        for channel, (s, occ, virt, x) in enumerate(self.basis.roots[i].channels):
            u = t[s] if self.basis.g.nspin == 2 else t
            f, h = self.fields[j][channel]
            e = u[self.basis.roots[i].partner, :occ.stop, virt] @ x.swapaxes(-2, -1)
            v = x[:, shift].swapaxes(-2, -1) @ u[:, occ, occ.stop:]
            result += f.reshape(len(f), -1).conj() @ e.reshape(len(x), -1).T
            result -= h.reshape(len(h), -1).conj() @ v.reshape(len(x), -1).T
        return result

    def __call__(self, q, t):
        shift = self.basis.roots[q].partner
        inverse = np.argsort(shift)
        reverse = -t[..., inverse, :, :].conj().swapaxes(-1, -2)
        return np.stack([self._ket(i, j, shift, t)+self._ket(j, i, inverse, reverse).conj().T
                         for i, j in enumerate(self.plus[q])])
