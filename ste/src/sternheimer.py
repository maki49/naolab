"""Eliminate discarded TDA roots at second order without constructing them."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from periodic.mesh import k_partners


def projected_response(apply, energies_ry, retained, columns, *, diagonal_ry=None, rtol=1.e-9, maxiter=500):
    """Solve R(A-E_i)R y_i = -R f_i for one intermediate momentum.

    retained[transition,root] spans the entire kept space at the intermediate
    momentum. columns[...,initial root,transition] are first-vertex actions in
    Ry. Each shift belongs to an initial root, even across momentum sectors.
    Return y in the layout of columns. A diagonal preconditioner never shifts
    the physical resolvent. A non-converged response is not used.
    """
    x = np.asarray(retained)
    f = np.asarray(columns)
    energy = np.asarray(energies_ry)
    if (x.ndim != 2 or x.shape[1] > x.shape[0] or energy.ndim != 1
            or f.shape[-2:] != (len(energy), len(x))):
        raise ValueError("Inconsistent Sternheimer transition and root dimensions")
    if not np.allclose(x.conj().T @ x, np.eye(x.shape[1]), atol=1.e-7, rtol=0):
        raise ValueError("Sternheimer requires orthonormal retained TDA roots")
    result = np.zeros_like(f, dtype=complex)
    if x.shape[1] == len(x):
        return result
    # Remove small orthogonality errors before repeated applications of R.
    x = np.linalg.qr(x, mode="reduced")[0]
    adjoint = x.conj().T

    def project(z):
        return z - x @ (adjoint @ z)

    shape = (len(x), len(x))
    for i, e in enumerate(energy):
        def shifted(z):
            u = project(z)
            return project(apply(u) - e*u)

        a = LinearOperator(shape, matvec=shifted, dtype=complex)
        m = None
        if diagonal_ry is not None:
            denom = np.maximum(np.abs(np.asarray(diagonal_ry).reshape(len(x))-e), 1.e-4)
            m = LinearOperator(shape, matvec=lambda z: project(project(z)/denom), dtype=complex)
        for batch in np.ndindex(f.shape[:-2]):
            key = (*batch, i)
            rhs = -project(f[key])
            norm = np.linalg.norm(rhs)
            if norm <= 1.e-14:
                continue
            # An external root at another Q can lie below the shift. GMRES
            # does not assume a positive definite projected operator.
            steps = 0

            def count(_):
                nonlocal steps
                steps += 1

            y, info = gmres(a, rhs, M=m, rtol=rtol, atol=0., restart=50, maxiter=maxiter,
                            callback_type="legacy", callback=count)
            y = project(y)
            error = np.linalg.norm(shifted(y)-rhs)/norm
            if info or not error <= rtol:
                raise RuntimeError(f"Sternheimer failed after {steps} steps at {key}, E={e:.10g} Ry, relative residual {error:.3g}. "
                                   "Check convergence and include any resonant roots in the retained space.")
            result[key] = y
    return result


def _one_body(root, shift, op):
    """Open final pair of the electron-minus-hole vertex at transfer q."""
    parts = []
    for spin, occ, virt, x in root.channels:
        d = op[spin] if root.g.nspin == 2 else op
        y = x @ d[root.partner, virt, virt].swapaxes(-1, -2)
        y = y - d[:, occ, occ].swapaxes(-1, -2) @ x[:, shift]
        parts.append(y.reshape(len(x), -1))
    return np.concatenate(parts, axis=1)


def add_response(basis, first, coupling, quadratic, e, z, kernel, ri):
    """Build G and add the Hermitian, phonon-symmetric Taylor coefficient to G2."""
    from lr.kernel_columns import bse_operator

    nq, nm, _, ns, _ = coupling.shape
    plus = np.array([k_partners(basis.q, np.ones(nq), q) for q in basis.q])
    zero = np.argmin(np.linalg.norm(basis.q-np.rint(basis.q), axis=1))
    minus = np.argmax(plus == zero, axis=1)
    # e(-q) = e(q)* U(q). Reverse the conjugated (bra) phonon leg in
    # the original mode gauge, including rotations inside degeneracies.
    sewing = e.transpose(0, 2, 1) @ e[minus]
    valid = np.any(z != 0, axis=1)
    sewing *= valid[:, :, None] & valid[minus, None, :]
    for j, target in enumerate(basis.roots):
        x = np.concatenate([a.reshape(ns, -1) for *_, a in target.channels], axis=1).T
        if target.tda is None:
            apply, gaps = bse_operator(target, ri)
        else:
            apply, gaps = target.tda.apply, target.tda.gaps
        # Only columns meeting at the same intermediate Q can contribute.
        f = np.zeros((nq, nm, ns, len(x)), complex)
        y = np.empty_like(f)
        transfers = plus[j, minus]
        for i, source in enumerate(basis.roots):
            q = transfers[i]
            for nu in np.flatnonzero(valid[q]):
                f[i, nu] = _one_body(source, basis.roots[q].partner, first[q, nu])
            if kernel is not None:
                f[i] += np.tensordot(z[q].T, kernel(j, i), axes=1)
            coupling[q, :, i] = x.conj().T @ f[i].swapaxes(-1, -2)
            y[i] = projected_response(apply, source.energies_ry, x, f[i], diagonal_ry=gaps)
        # The symmetric energy denominators give (F^H Y + Y^H F)/2.
        # This is already a Taylor coefficient. Average the two phonon
        # orderings once, including when both legs coincide.
        for l, i in np.ndindex(nq, nq):
            q, p = minus[transfers[l]], transfers[i]
            fy = f[l].reshape(nm*ns, -1).conj() @ y[i].reshape(nm*ns, -1).T
            yf = y[l].reshape(nm*ns, -1).conj() @ f[i].reshape(nm*ns, -1).T
            pair = .25*(fy+yf).reshape(nm, ns, nm, ns).swapaxes(1, 2)
            value = np.tensordot(sewing[q], pair, axes=1)
            quadratic[q, p, :, :, i] += value
            quadratic[p, q, :, :, i] += value.swapaxes(0, 1)
        del f, y
