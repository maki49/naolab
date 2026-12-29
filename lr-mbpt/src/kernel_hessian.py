"""Cartesian Hessian of a frozen real-space interaction with fixed or transported AOs."""
import numpy as np

from abacus_io import load_orbitals
from ao.transport import PolarTransport
from .kernel_motion import _first_derivative, _kernel_setup, _ri_products


def _density_matrix(root, channel, row):
    spin, occ, virt, x = root.channels[channel]
    p = root.tda.transition_matrix(x[row], occ, virt, spin if root.g.nspin == 2 else None)
    return p * root.tda.sqrtw[:, None, None]


def _project_field(frame, grid, partner, field):
    """<Phi, Xi, Q Phi'' | field | Phi, Xi, Q Phi''> for the needed blocks."""
    nk, n = len(partner), frame.offsets[-1]
    shape = (nk, n, n)
    v = np.zeros(shape, complex)
    left, right = np.zeros((2, 3, *shape), complex)
    ll, rr = np.zeros((2, 6, *shape), complex)
    lr = np.zeros((3, 3, *shape), complex)
    for part, phi, z, zz in frame.tiles(grid, second=True):
        w = field[part, None]*grid.integrator.grid_weight
        for k, K in enumerate(partner):
            a = phi[K].conj().T
            b = w*phi[k]
            v[k] += a @ b
            left[:, k] += z[K].conj().swapaxes(-1, -2) @ b
            right[:, k] += (a*w.T) @ z[k]
            ll[:, k] += zz[K].conj().swapaxes(-1, -2) @ b
            rr[:, k] += (a*w.T) @ zz[k]
            lr[:, :, k] += z[K, :, None].conj().swapaxes(-1, -2) @ (w*z[k])
    return v, left, right, ll, rr, lr


def _one_leg(frame, a, matrix, z, zz, final, intermediate):
    """Contract one moving orbital of <rho_target|K|rho_source>.

    a is the transition AO matrix with the moving index first. Store the
    ordered -Xi_i W_j and normalization terms. The transpose with q,p
    exchanged supplies the opposite ordering, so split Phi_ij in half.
    """
    n = len(frame.ao)
    out = np.empty((n, 3, n, 3), complex)
    offsets = frame.offsets[:-1]
    dual = (frame.inverse[final] @ matrix).conj() @ a.T
    direct = np.einsum('duv,uv->du', zz.conj(), a)
    direct = .5*np.add.reduceat(direct, offsets, axis=1)
    for x in range(3):
        same = z[x].conj() @ a.T
        for y in range(3):
            term = -frame.w[intermediate, y]*same - .5*frame.gram[intermediate, x, y]*dual
            block = np.add.reduceat(np.add.reduceat(term, offsets, axis=0), offsets, axis=1)
            block.flat[::n+1] += direct[frame.component[x][y]]
            out[:, x, :, y] = block
    return out


def _rotated_pair(root, channel, row, k, shift, t):
    """[T_p, X] at (k+Q+p,k), with all Cartesian directions on the first axis."""
    spin, occ, virt, x = root.channels[channel]
    if root.g.nspin == 2:
        t = t[:, spin]
    y = np.zeros((len(t), t.shape[-1], t.shape[-1]), complex)
    y[:, :, occ] = t[:, root.partner[k], :, virt] @ x[row, k].T
    y[:, virt] -= x[row, shift[k]].T @ t[:, k, occ, :]
    return y


def _rotation_end(source, channel, col, k, middle, h, tq, tp, shift, field, band, offsets):
    """Ordered AO(q) [T_p,X] and [T_q,[T_p,X]]/2 on one transition density."""
    spin = source.channels[channel][0]
    c = source.g.c
    if source.g.nspin == 2:
        tq, c = tq[:, spin], c[spin]
    y = _rotated_pair(source, channel, col, k, shift, tp)
    # Pull the outer commutator onto the field. h=k-q is the hole
    # momentum after the outer rotation. No adjoint of a +q mode is assumed.
    dual = tq[:, middle].conj().swapaxes(1, 2) @ band[k]
    dual -= band[h] @ tq[:, h].conj().swapaxes(1, 2)
    mixed = .5*dual.reshape(len(y), -1).conj() @ y.reshape(len(y), -1).T
    if field is not None:
        dm = c[middle] @ y @ c[k].conj().T
        left, right = field
        e = np.einsum("duv,juv->udj", left[:, k].conj(), dm)
        v = np.einsum("duv,juv->vdj", right[:, h].conj(), dm)
        mixed += np.add.reduceat(e+v, offsets, axis=0).reshape(len(y), len(y))
    return source.tda.sqrtw[k]*mixed


def _same_end(basis, frame, plus, minus, result, target, weight, rotations):
    """Both derivatives on the source pair, then the reverse adjoint."""
    roots, g = basis.roots, basis.g
    dest = roots[target]
    offsets = g.grid.blocks.offsets[:-1]
    m = 3*len(g.sites)
    for row, amps in enumerate(zip(*(x for _, _, _, x in dest.channels))):
        fields = dest.tda.transition_potential(np.concatenate([x.ravel() for x in amps]))
        for channel, (spin, *_) in enumerate(dest.channels):
            if frame is None:
                v = g.grid.project(fields[spin], dest.q)
            else:
                v, l, r, ll, rr, lr = _project_field(frame, g.grid, dest.partner, fields[spin].ravel())
            if rotations is not None:
                c = g.c[spin] if g.nspin == 2 else g.c
                band = c[dest.partner].conj().swapaxes(1, 2) @ v @ c
            for i, source in enumerate(roots):
                t = plus[target, minus[i]]
                for col in range(len(source.energies_ry)):
                    if frame is not None:
                        dm = _density_matrix(source, channel, col)
                    for p, shift in enumerate(roots):
                        q = plus[t, minus[p]]
                        block = np.zeros((m, m), complex)
                        for k, K in enumerate(source.partner):
                            if frame is not None:
                                # Electron goes from K to K+t, hole from k to k-t.
                                h = roots[minus[t]].partner[k]
                                hp = roots[minus[p]].partner[k]
                                electron = _one_leg(frame, dm[k], v[k], l[:, k], ll[:, k],
                                                    dest.partner[k], shift.partner[K])
                                hole = _one_leg(frame, dm[k].conj().T, v[h].conj().T,
                                                r[:, h].conj().transpose(0, 2, 1),
                                                rr[:, h].conj().transpose(0, 2, 1), h, hp)
                                # One derivative on each particle, meeting at Q_target.
                                mixed = lr[:, :, hp].conj()*dm[k]
                                mixed = np.add.reduceat(np.add.reduceat(mixed, offsets, axis=2), offsets, axis=3)
                                pair = electron + hole.conj() + mixed.transpose(2, 0, 3, 1)
                                block += pair.reshape(m, m)
                            if rotations is not None:
                                block += _rotation_end(source, channel, col, k, shift.partner[K],
                                                       roots[minus[q]].partner[k], rotations[q], rotations[p],
                                                       shift.partner, None if frame is None else (l, r),
                                                       band, offsets)
                        block *= weight
                        result[q, p, :, :, i, row, col] += block
                        result[p, q, :, :, i, row, col] += block.T
                        result[minus[q], minus[p], :, :, target, col, row] += block.conj()
                        result[minus[p], minus[q], :, :, target, col, row] += block.conj().T


def _density_derivatives(basis, frame, middle, rows, shifts, rotations):
    """First derivatives ending at a common momentum, in an exciton strip."""
    g = basis.g
    offsets = g.grid.blocks.offsets[:-1]
    out = np.zeros((len(rows), len(offsets), 3, g.nspin, g.grid.npoints), complex)
    inverse = np.argsort(middle.partner)
    for channel, (spin, *_) in enumerate(middle.channels):
        if frame is not None:
            matrices = [_density_matrix(basis.roots[i], channel, row) for i, row in rows]
            for part, phi, z, _ in frame.tiles(g.grid, second=False):
                for n, ((i, _), dm) in enumerate(zip(rows, matrices)):
                    for k, K in enumerate(basis.roots[i].partner):
                        e = z[middle.partner[k]]*(phi[k].conj() @ dm[k].T)
                        h = z[inverse[K]].conj()*(phi[K] @ dm[k])
                        total = np.add.reduceat(e+h, offsets, axis=2)
                        out[n, :, :, spin, part] += total.transpose(2, 0, 1)
        if rotations is not None:
            c = g.c[spin] if g.nspin == 2 else g.c
            for n, (i, row) in enumerate(rows):
                source = basis.roots[i]
                p = shifts[i]
                t = rotations[p]
                # Limit the additional AO transition matrices to one strip.
                width = max(1, (32 << 20)//(16*len(g.k)*c.shape[1]**2))
                for start in range(0, len(t), width):
                    batch = t[start:start+width]
                    dm = np.empty((len(batch), len(g.k), c.shape[1], c.shape[1]), complex)
                    for k, K in enumerate(middle.partner):
                        y = _rotated_pair(source, channel, row, k, basis.roots[p].partner, batch)
                        dm[:, k] = c[K] @ y @ c[k].conj().T
                    for a, matrix in enumerate(dm, start):
                        out[n, a//3, a%3, spin] += g.grid.density(matrix, source.tda.sqrtw, middle.q)
    return out.reshape(len(rows), 3*len(offsets), -1)


def _cross_ends(basis, frame, plus, minus, result, target, weight, rotations):
    """<rho^I | K | rho^J> with no occupied/empty orbital samples on the mesh."""
    middle, g = basis.roots[target], basis.g
    tda = middle.tda
    nm = 3*len(g.sites)
    ns = len(middle.energies_ry)
    rows = list(np.ndindex(len(basis.roots), ns))
    # A common strip width on all FFT ranks, including unequal real slabs.
    grid_size = nm*g.nspin*np.prod(g.mesh)
    matrix_size = len(g.k)*g.c.shape[-2]**2
    width = max(1, (64 << 20)//(16*max(grid_size, matrix_size)))
    shape = tda.fft.phase.shape
    shifts = plus[target, minus]
    for start in range(0, len(rows), width):
        cols = rows[start:start+width]
        rho = _density_derivatives(basis, frame, middle, cols, shifts, rotations)
        field = np.empty_like(rho)
        for a, b in np.ndindex(len(cols), nm):
            d = rho[a, b]
            field[a, b] = tda.potential(d if g.nspin == 2 else d.reshape(shape)).ravel()
        for end in range(0, len(rows), width):
            bra = rows[end:end+width]
            left = rho if start == end else _density_derivatives(basis, frame, middle, bra, shifts, rotations)
            for a, (j, row) in enumerate(bra):
                q = plus[j, minus[target]]
                for b, (i, col) in enumerate(cols):
                    p = plus[target, minus[i]]
                    block = (weight*g.dv)*(left[a].conj() @ field[b].T)
                    result[q, p, :, :, i, row, col] += block
                    result[p, q, :, :, i, row, col] += block.T


def kernel_basis_hessian(roots, *, screening=None, symmetry=False, return_first=False, rotations=None):
    """Return d²K[q,p,I,J,Q,final,initial] in Ry/Bohr² before Taylor and mode factors.

    As for kernel_basis_response, supply a closed set of finite-Q TDA
    roots or resonant BSE sectors and their GWScreening. With return_first
    return (dK, d²K), reusing the orbitals, sewing matrices and RI fit.

    With Cartesian rotations T[q,I,...,k,band,band] and return_first,
    return (dK_AO, d²K_exp, action). The Hessian uses C_PT exp(sum u T).
    Add action(q,T) to dK_AO and action(q+p,T2) to d²K_exp. Keeping
    the second generator separate allows streaming the electronic Hessian.
    """
    if rotations is not None and not return_first:
        raise ValueError("Supply return_first=True for interband kernel rotations")
    basis, plus, reduction = _kernel_setup(roots, screening, symmetry)
    g = basis.g
    frame = PolarTransport(load_orbitals(g.orbital_files), g.lattice, g.sites, g.species, g.k)
    result, ri = _kernel_hessian(basis, plus, reduction, screening, frame, rotations)
    if rotations is not None:
        dk, action = _first_derivative(basis, plus, reduction, frame.w, screening, ri, return_rotation=True)
        return dk, result, action
    if return_first:
        return _first_derivative(basis, plus, reduction, frame.w, screening, ri), result
    return result


def _kernel_hessian(basis, plus, reduction, screening, frame, rotations):
    """With a fixed AO basis (frame=None), only exp(sum u T) varies."""
    g, sectors = basis.g, basis.roots
    n, m, ns = len(sectors), 3*len(g.sites), len(sectors[0].energies_ry)
    tda = sectors[0].tda
    zero = np.argmin(np.linalg.norm(basis.q-np.rint(basis.q), axis=1))
    minus = np.argsort(plus, axis=1)[:, zero]
    result = np.zeros((n, n, m, m, n, ns, ns), complex)
    if tda is not None:
        targets = reduction.fields() if reduction else ((j, 1) for j in range(n))
        for j, weight in targets:
            _same_end(basis, frame, plus, minus, result, j, weight, rotations)
            _cross_ends(basis, frame, plus, minus, result, j, weight, rotations)
    ri = None
    if tda is None or tda.alpha:
        from .kernel_ri_hessian import ri_hessian
        connection = None if frame is None else frame.w
        ri = _ri_products(basis, connection, screening, hessians=frame is not None)
        ri_hessian(basis, frame, plus, minus, result, ri, reduction, rotations=rotations)
    comm = g.comm if tda is not None else screening.comm
    if comm.size > 1:
        from mpi4py import MPI
        comm.Allreduce(MPI.IN_PLACE, result)
    if reduction:
        result = reduction.restore_hessian(result, plus)
    return result, ri
