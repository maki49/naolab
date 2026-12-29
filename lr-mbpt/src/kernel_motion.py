"""First-order changes of frozen TDA interactions under AO parallel transport."""
import numpy as np

from abacus_io import load_orbitals
from ao import ao_connection, transported_projection
from periodic.mesh import k_partners
from .excitons import ExcitonBasis


def _local_motion(basis, connection, result, symmetry):
    """Accumulate <F_target|delta rho_source> and its reverse adjoint."""
    g = basis.g
    offsets = g.grid.blocks.offsets
    width = max(1, min(4, (64 << 20)//connection.nbytes))
    targets = symmetry.fields() if symmetry else ((j, 1) for j in range(len(basis.roots)))
    for j, weight in targets:
        target = basis.roots[j]
        inverse = np.argsort(target.partner)
        for start in range(0, len(target.energies_ry), width):
            rows = slice(start, start+width)
            fields = []
            for amplitudes in zip(*(x[rows] for _, _, _, x in target.channels)):
                vector = np.concatenate([x.ravel() for x in amplitudes])
                fields.append(target.tda.transition_potential(vector))
            fields = np.stack(fields).reshape(len(fields), g.nspin, g.grid.npoints)
            for index, (s, occ, virt, _) in enumerate(target.channels):
                spin = s if g.nspin == 2 else None
                # The field carries Q'. A moving electron enters at k+Q',
                # a moving hole at k-(Q'-Q). Both keep the source coefficients.
                electron, hole = transported_projection(g.grid, fields[:, s], target.partner, connection)
                electron = electron.conj()
                for i, source in enumerate(basis.roots):
                    x = source.channels[index][-1]
                    minus = inverse[source.partner]
                    shifted_hole = hole[:, minus].conj()
                    for n, amplitude in enumerate(x):
                        p = source.tda.transition_matrix(amplitude, occ, virt, spin)
                        p *= source.tda.sqrtw[:, None, None]
                        de = np.einsum("mkduv,kuv->udm", electron, p)
                        dh = np.einsum("mkduv,kuv->vdm", shifted_hole, p)
                        block = weight*np.add.reduceat(de + dh, offsets[:-1], axis=0)
                        result[j, i, :, :, rows, n] += block
                        result[i, j, :, :, n, rows] += block.conj()


def _kernel_setup(roots, screening, symmetry, *, ao_motion=True):
    basis = roots if isinstance(roots, ExcitonBasis) else ExcitonBasis(roots)
    g, sectors = basis.g, basis.roots
    ns = len(sectors[0].energies_ry)
    if any(len(r.energies_ry) != ns for r in sectors):
        raise ValueError("Kernel motion requires the same number of roots at every Q")
    tda = sectors[0].tda
    if tda is not None:
        if screening is not None or any(not hasattr(r.tda, "kernel") or
                                        (r.tda.kernel, r.tda.alpha) != (tda.kernel, tda.alpha) for r in sectors):
            raise ValueError("Use a common finite-Q TDA kernel without BSE screening")
    else:
        spin = sectors[0].bse_spin
        if spin is None or any(r.bse_spin != spin for r in sectors):
            raise ValueError("Kernel response requires tda=FiniteQTDA on each sector or same-spin BSE roots "
                             "without interpolated screening")
        if screening is None:
            raise ValueError("Supply screening=gw with the GWScreening used for BSE kernel response")
        if ao_motion and getattr(screening, "ri_options", None) is None:
            raise ValueError("Supply the GWScreening used for BSE with internally fitted RI integrals")
        for name in ("k", "weights", "c", "e", "sites", "lattice"):
            a, b = getattr(g, name), getattr(screening.g, name)
            if a.shape != b.shape or not np.allclose(a, b, atol=1e-9, rtol=0):
                raise ValueError(f"BSE screening and exciton orbitals disagree on {name}")
    n = len(sectors)
    plus = np.array([k_partners(basis.q, np.ones(n), q) for q in basis.q])
    reduction = None
    if symmetry:
        from .kernel_symmetry import KernelSymmetry
        reduction = KernelSymmetry(basis)
    return basis, plus, reduction


def kernel_basis_response(roots, *, screening=None, symmetry=False, return_rotation=False):
    """Return dK[q,3*atom+axis,Q,final,initial] in Ry/Bohr for a closed Q mesh.

    Supply FiniteQTDA roots or ExcitonSector.from_bse roots and their
    GWScreening. Only the AO space moves. Band rotations, f_xc and the
    real-space screened interaction are held fixed. Spatial reduction
    requires scalar TDA roots closed under the mesh-preserving group.
    With return_rotation also return the linear map from an interband
    rotation to the change of the kernel, sharing the equilibrium RI fit.
    """
    basis, plus, reduction = _kernel_setup(roots, screening, symmetry)
    g = basis.g
    connection = ao_connection(load_orbitals(g.orbital_files), g.lattice, g.sites, g.species, g.k)
    return _first_derivative(basis, plus, reduction, connection, screening, return_rotation=return_rotation)


def _first_derivative(basis, plus, reduction, connection, screening, ri=None, *, return_rotation=False):
    g, sectors = basis.g, basis.roots
    n, ns, tda = len(sectors), len(sectors[0].energies_ry), sectors[0].tda
    result = np.zeros((n, n, len(g.sites), 3, ns, ns), complex)
    if tda is not None:
        _local_motion(basis, connection, result, reduction)
    if tda is None or tda.alpha:
        if ri is None:
            ri = _ri_products(basis, connection, screening)
        _ri_motion(basis, ri, result, reduction)
    comm = g.comm if tda is not None else screening.comm
    if comm.size > 1:
        from mpi4py import MPI
        comm.Allreduce(MPI.IN_PLACE, result)
    if reduction:
        result = reduction.restore(result)
    blocks = result[plus, np.arange(n)].reshape(n, n, -1, ns, ns)
    derivative = blocks.swapaxes(1, 2)
    if return_rotation:
        from .kernel_rotation import KernelRotation
        return derivative, KernelRotation(basis, plus, ri)
    return derivative


def _direct(h, dh, e, de, y, x):
    """Form d(ij|ab) in occupied strips, then project in (ia,jb) order."""
    p, ni, nj = h.shape
    _, na, nb = e.shape
    # Bound each temporary pair matrix to 32 MiB (or one occupied row).
    # A single einsum can fall back to summing all eight indices at once.
    width = max(1, (32 << 20)//(h.itemsize*nj*na*nb))
    right = x.reshape(len(x), nj*nb).T
    out = np.zeros((len(dh), len(y), len(x)), complex)
    for start in range(0, ni, width):
        rows = slice(start, start+width)
        left = y[:, rows].conj().reshape(len(y), -1)
        hole = h[:, rows].conj().reshape(p, -1).T
        for atom, (dhi, dei) in enumerate(zip(dh, de)):
            d = hole @ dei.reshape(p, -1)
            d += dhi[:, rows].conj().reshape(p, -1).T @ e.reshape(p, -1)
            mat = d.reshape(-1, nj, na, nb).transpose(0, 2, 1, 3)
            out[atom] += left @ mat.reshape(-1, nj*nb) @ right
    return out


def _bare_exchange(derivative, source, target, plus, minus, occ, virt):
    """One side of the BSE exchange derivative for a pair of Q sectors."""
    x, y = source.channels[0][-1], target.channels[0][-1]
    bra = ket = 0.
    for k, K in enumerate(target.partner):
        b = derivative.vertex(k, K, occ, virt)
        bra += np.einsum("pia,mia->pm", b, y[:, k], optimize=True)
        _, db = derivative.pair(k, source.partner[k], occ, virt, plus, minus)
        ket += np.einsum("dpia,nia->dpn", db, x[:, k], optimize=True)
    return bra.conj().T @ ket


def _ri_products(basis, connection, screening, *, hessians=False):
    from ri.motion import MovingProducts

    g = basis.g
    first = basis.roots[0]
    if screening is None:
        if not first.tda.alpha:
            return None
        ex = first.tda.exchange
        thresholds = dict(c_threshold=ex.ct, v_threshold=ex.vt)
        gradients = dict(c_threshold=float(g.input.get("exx_c_grad_threshold", ex.ct)),
                         v_threshold=float(g.input.get("exx_v_grad_threshold", ex.vt)))
        products = MovingProducts(g, connection, ex.counts, g.comm, ex.options,
                                  thresholds=thresholds, grad_thresholds=gradients, hessians=hessians)
        alpha, factor = first.tda.alpha, 0
    else:
        products = MovingProducts(g, connection, screening.data["ao"], screening.comm, screening.ri_options,
                                  screening=(screening.vq, screening.wq), hessians=hessians,
                                  integrals=(screening.cs, screening.vs) if connection is None else None)
        alpha = 1.
        factor = {"singlet": 2, "triplet": 0, "spinor": 1}[first.bse_spin]

    return products, alpha, factor


def _ri_motion(basis, ri, result, symmetry):
    """Hybrid exchange and the direct and exchange terms of resonant BSE."""
    from ri.low_rank import matrix_pairs

    g = basis.g
    _, occ, virt, _ = basis.roots[0].channels[0]
    products, alpha, factor = ri
    nk = len(g.k)
    reduced = symmetry.pairs(products.comm) if symmetry else None
    scale = 2./nk  # Ha to Ry and uniform k-pair weight
    for axis, derivative in enumerate(products.directions()):
        for j, target in enumerate(basis.roots):
            y = target.channels[0][-1]
            for i, source in enumerate(basis.roots):
                x = source.channels[0][-1]
                plus = target.partner[np.argsort(source.partner)]
                minus = np.argsort(plus)
                block = result[j, i, :, axis]
                work = reduced[j, i] if symmetry else matrix_pairs(nk, products.comm)
                for k, l, weight in work:
                    K, L = target.partner[k], source.partner[l]
                    pairs = derivative.direct_pairs(k, l, K, L, occ, virt, plus, minus,
                                                    screened=bool(products.screened))
                    direct = scale*alpha*weight*_direct(*pairs, y[:, k], x[:, l])
                    del pairs
                    block -= direct
                    if symmetry:
                        result[i, j, :, axis] -= direct.conj().swapaxes(-1, -2)
                if factor and (j*len(basis.roots)+i) % products.comm.size == products.comm.rank:
                    bare = _bare_exchange(derivative, source, target, plus, minus, occ, virt)
                    block += scale*factor*bare
                    result[i, j, :, axis] += scale*factor*bare.conj().swapaxes(-1, -2)
