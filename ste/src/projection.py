"""Build the STE model from one set of TDA roots and DFPT results, one q at a time."""
from collections.abc import Mapping

import numpy as np

from periodic.mesh import same_q
from lr.excitons import ExcitonBasis
from .interband import Interband
from .solver import STEModel


def _check_ground(d, g, masses):
    if "nspin" in d and int(d["nspin"]) != g.nspin:
        raise ValueError("DFPT and LR disagree on nspin")
    for name, ref in (("k", g.k), ("k_weights", g.weights), ("band_energy_Ry", g.e),
                      ("masses_u", masses), ("lattice_bohr", g.lattice), ("positions_bohr", g.sites)):
        if np.shape(d[name]) != np.shape(ref) or not np.allclose(d[name], ref, atol=1e-8, rtol=0):
            raise ValueError(f"DFPT and LR disagree on {name}")


def _momentum_order(basis, q):
    q = np.asarray(q)
    if q.shape != basis.q.shape or q.dtype.kind not in "fiu":
        raise ValueError("Expected second-order momenta q[N,3]")
    match = same_q(q[:, None], basis.q)
    if not (np.all(match.sum(axis=0) == 1) and np.all(match.sum(axis=1) == 1)):
        raise ValueError("Second-order mesh must match the exciton momenta")
    return match.argmax(axis=1)


def _displaced_quadratic(basis, fd, order, e, w2, valid, mixing):
    """Project at transfer t before forming the ordered pair (q,p) with t=q+p."""
    ns = len(basis.roots[0].energies_ry)
    shape = (len(order), ns, ns)

    def project(t, block):
        # On the closed mesh scattering yields exactly one block per source Q.
        if mixing is None:
            return np.stack([value for _, _, value in basis.scattering(t, block)])
        return mixing.project(np.flatnonzero(same_q(basis.q, t))[0], block)

    result = fd.projected_modes(project, shape, w2[order], e[order], valid[order])
    if np.array_equal(order, np.arange(len(order))):
        return result
    inverse = np.argsort(order)
    return result[inverse[:, None], inverse]


def _quadratic(basis, d, masses, e, w2, valid, mixing):
    """Project precomputed full electronic two-phonon vertices."""
    g = basis.g
    _check_ground(d, g, masses)
    N, nm = w2.shape
    ns = len(basis.roots[0].energies_ry)
    order = _momentum_order(basis, d["q"])
    # The two phonon legs must use exactly the first-order gauge, even in a
    # degenerate subspace. Matching only frequencies would not ensure this.
    for key, ref, tol in (("eigenvectors", e, 1e-8), ("omega2_au", w2, 1e-14), ("valid_mode", valid, 0)):
        values = np.asarray(d[key])
        if values.shape != ref.shape or not np.allclose(values, ref[order], atol=tol, rtol=1e-8):
            raise ValueError(f"First- and second-order responses disagree on {key}")
    vertices = np.asarray(d["g2_Ry"])
    partners = np.asarray(d["k_plus_q_qp"])
    if (vertices.shape != (N, N, nm, nm, *g.e.shape, g.e.shape[-1])
            or partners.shape != (N, N, len(g.k))):
        raise ValueError("Inconsistent two-phonon vertices or momentum partners")
    G2 = np.zeros((N, N, nm, nm, N, ns, ns), complex)
    for a, i in enumerate(order):
        for b, j in enumerate(order):
            expected = basis.roots[j].partner[basis.roots[i].partner]
            if not np.array_equal(partners[a, b], expected):
                raise ValueError("Incorrect second-order k_plus_q_qp")
            block = vertices[a, b]
            if np.any(block[~valid[i]]) or np.any(block[:, ~valid[j]]):
                raise ValueError("An excluded mode has nonzero g2_Ry")
            if mixing is None:
                for _, source, projected in basis.scattering(basis.q[i]+basis.q[j], block):
                    G2[i, j, :, :, source] = projected
                continue
            transfer = mixing.plus[i, j]
            for nu, mu in zip(*np.nonzero(valid[i, :, None] & valid[j, None, :])):
                G2[i, j, nu, mu] = mixing.project(transfer, block[nu, mu])
    return G2


def _add_kernel(basis, coupling, z, order, level, mixing, screening, symmetry):
    """Add the first vertex and return the Cartesian part of the second.

    Only level 2 differentiates the AO basis. With mixing, all levels also
    apply the same linear map to the second generator during projection.
    """
    options = dict(screening=screening, symmetry=symmetry)
    first = second = None
    rotations = mixing.cartesian(z) if order == 2 and mixing is not None else None
    if level != 2:
        from lr.kernel_rotation import kernel_rotation_response
        action, second = kernel_rotation_response(basis, rotations=rotations, **options)
    elif order == 2:
        from lr.kernel_hessian import kernel_basis_hessian
        if mixing is None:
            first, second = kernel_basis_hessian(basis, return_first=True, **options)
        else:
            first, second, action = kernel_basis_hessian(basis, return_first=True, rotations=rotations, **options)
    else:
        from lr.kernel_motion import kernel_basis_response
        if mixing is None:
            first = kernel_basis_response(basis, **options)
        else:
            first, action = kernel_basis_response(basis, return_rotation=True, **options)
    if first is not None:
        for i in range(len(basis.q)):
            coupling[i] += np.tensordot(z[i].T, first[i], axes=1)
    if mixing is not None:
        mixing.add_linear(coupling, action)
    return second


def from_dfpt(roots, responses, *, order=None, level=0, interband_mixing=True, sternheimer=True, screening=None,
              kernel_symmetry=False, second_order=None, skip_imaginary=False):
    """Consume dfpt.run.calculate dictionaries in any order, once per exciton Q.

    Select the displacement expansion with order=1 or 2. If omitted, use
    order 2 when second_order is supplied and order 1 otherwise.
    Level 0 uses fixed-AO vertices (the default). Level 1 includes
    one-body Pulay terms. Level 2 also transports both sides of the frozen
    electron-hole kernel through the selected order.
    By default, valence-conduction mixing corrects the one-body Hessian
    and both kernel derivatives at every level. The kernel uses fixed
    AOs at levels 0 and 1, including when the one-body AOs move. Set
    interband_mixing=False to omit these terms while retaining the AO
    response selected by level. Supply full-band one-body derivatives
    without the mixing correction.
    By default, order 2 also eliminates omitted TDA roots within the same
    band window by projected Sternheimer solves. Set sternheimer=False to
    keep only the explicit quadratic vertex. This is independent of level
    and interband_mixing. Complete transition spaces need no extra solves.
    Pass screening=gw for BSE kernel motion or external response.
    Set kernel_symmetry=True for spatial reduction of scalar TDA kernel motion.

    For a quadratic model pass a dfpt.second_order.FiniteDisplacements object
    as second_order to project each mixed derivative immediately. A saved
    dfpt.second_order.calculate mapping remains supported.
    Its ordered pairs may use another momentum order with the same mode gauges.
    Use the same SCF wavefunctions throughout. Energies alone cannot check the
    Bloch gauge. Imaginary modes are rejected unless explicitly omitted.
    For order 2 supply fixed vertices at level 0 and transport or corrected
    vertices at levels 1 and 2. The data never override the selected level.
    """
    if order is None:
        order = 1 if second_order is None else 2
    if order not in (1, 2):
        raise ValueError("Select STE order 1 or 2")
    if level not in (0, 1, 2):
        raise ValueError("Select STE level 0, 1 or 2")
    if order == 2 and second_order is None:
        raise ValueError("STE order 2 requires second_order data")
    if order == 1 and second_order is not None:
        raise ValueError("STE order 1 cannot use second_order data")
    basis = ExcitonBasis(roots)
    g = basis.g
    if len({len(r.energies_ry) for r in basis.roots}) != 1:
        raise ValueError("STE requires the same number of roots at every Q")
    E = np.stack([r.energies_ry for r in basis.roots])
    N, ns = E.shape
    dim = sum(np.prod(x.shape[1:]) for *_, x in basis.roots[0].channels)
    external = order == 2 and sternheimer and ns < dim
    if external:
        for r in basis.roots:
            if not (r.bse_spin or callable(getattr(r.tda, "apply", None))):
                raise ValueError("Sternheimer needs FiniteQTDA or resonant BSE sectors. "
                                 "Set sternheimer=False for projection-only data.")
    fd = None
    if order == 2 and not isinstance(second_order, Mapping):
        from dfpt.second_order import FiniteDisplacements
        if not isinstance(second_order, FiniteDisplacements):
            raise TypeError("second_order requires FiniteDisplacements or a two-phonon result")
        fd = second_order
        q_order = _momentum_order(basis, fd.q)
        inverse = np.argsort(q_order)
        # DFPT flattens the two spinor AO components into a single row axis.
        if hasattr(g, "c"):
            c = g.c.reshape(len(g.k), -1, g.c.shape[-1]) if g.nspin == 4 else g.c
            if c.shape != fd.g.c.shape or not np.allclose(c, fd.g.c, rtol=0, atol=1e-8):
                raise ValueError("Displacements and excitons must use the same KS wavefunctions")
    if order == 2:
        vertex = fd.vertex if fd is not None else str(second_order.get("vertex", "fixed"))
        if vertex not in ("fixed", "transport", "corrected"):
            raise ValueError(f"Unknown second-order vertex {vertex}")
        if (vertex == "fixed") != (level == 0):
            required = "0" if vertex == "fixed" else "1 or 2"
            raise ValueError(f"Second-order vertex {vertex!r} requires STE level {required}")
    vertex_key = "g_pulay_Ry" if level else "g_Ry"
    nm = 3*len(g.sites)
    w = np.zeros((N, nm))
    omega2 = np.empty_like(w)
    e = np.empty((N, nm, nm), complex)
    G = np.zeros((N, nm, N, ns, ns), complex)
    masses = None
    mixing = Interband(basis, keep_diagonal=order == 2) if interband_mixing else None
    first = mixing.first if mixing is not None else {}
    seen = np.zeros(N, bool)
    for d in responses:
        if np.shape(d["q"]) != (3,):
            raise ValueError("Expected a DFPT momentum vector")
        found = np.flatnonzero(same_q(basis.q, d["q"]))
        if len(found) != 1 or seen[found[0]]:
            raise ValueError("Unknown or duplicate DFPT momentum")
        i = found[0]
        if masses is None:
            masses = np.asarray(d["masses_u"])
        seen[i] = True
        _check_ground(d, g, masses)
        if fd is not None:
            fd.check_response(inverse[i], d)
        if not np.array_equal(d["k_plus_q"], basis.roots[i].partner):
            raise ValueError("Incorrect DFPT k_plus_q")
        w2 = np.asarray(d["omega2_au"])
        valid = np.asarray(d["valid_mode"], bool)
        if vertex_key in d:
            vertices = np.asarray(d[vertex_key])
        elif fd is not None and level and "g_Ry" in d:
            # Archives predating D_pulay retain only fixed-endpoint modes.
            # The live displacement object provides their checked ground state.
            from dfpt.pulay import pulay_modes
            vertices = pulay_modes(fd.g, d)
        else:
            raise ValueError(f"Missing first-order DFPT vertex {vertex_key}")
        if (w2.shape != (nm,) or valid.shape != (nm,) or np.iscomplexobj(w2) or not np.isfinite(w2).all()
                or np.any(w2[valid] <= 0) or np.shape(d["eigenvectors"]) != (nm, nm)
                or vertices.shape != (nm, *g.e.shape, g.e.shape[-1])):
            raise ValueError("Inconsistent DFPT modes or electron-phonon vertices")
        if not skip_imaginary and np.any(w2 < 0):
            raise ValueError(f"Imaginary phonon at q={basis.q[i]}")
        e[i] = d["eigenvectors"]
        omega2[i] = w2
        w[i, valid] = 2*np.sqrt(w2[valid])  # Ha to Ry. g_Ry is already normalized.
        if mixing is not None:
            mixing.add(i, vertices, valid)
        elif external:
            for nu in np.flatnonzero(valid):
                first[i, nu] = vertices[nu].copy()
        if not external and valid.any():
            for _, source, block in basis.scattering(basis.q[i], vertices[valid]):
                G[i, valid, source] = block
    if not seen.all():
        raise ValueError("Missing DFPT momentum")
    # Drop the last response from a streaming input before the displaced SCFs.
    del d, vertices
    dk2 = None
    if level == 2 or mixing is not None or external:
        from dfpt.phonons import zero_point_displacements
        z = zero_point_displacements(masses, omega2, e, w > 0)
    if external:
        from lr.kernel_columns import kernel_with_columns
        from .sternheimer import add_response
        kernel = ri = None
        if level == 2 or mixing is not None or basis.roots[0].tda is None:
            rotations = None if mixing is None else mixing.cartesian(z)
            kernel, dk2, action, ri = kernel_with_columns(
                basis, ao_motion=level == 2, rotations=rotations, screening=screening, symmetry=kernel_symmetry)
            if mixing is not None:
                mixing.action = action
    elif level == 2 or mixing is not None:
        dk2 = _add_kernel(basis, G, z, order, level, mixing, screening, kernel_symmetry)
    if dk2 is not None:
        from dfpt.second_order import project_modes
        dk2 = project_modes(dk2, masses, omega2, e, w > 0, inplace=True)
    if external:
        if dk2 is None:
            dk2 = np.zeros((N, N, nm, nm, N, ns, ns), complex)
        add_response(basis, first, G, dk2, e, z, kernel, ri)
        del kernel, ri
        if mixing is None:
            first.clear()
    G2 = None
    if fd is not None:
        G2 = _displaced_quadratic(basis, fd, q_order, e, omega2, w > 0, mixing)
    elif order == 2:
        G2 = _quadratic(basis, second_order, masses, e, omega2, w > 0, mixing)
    if order == 2 and mixing is not None:
        mixing.accumulate(G2)
    if dk2 is not None:
        G2 += dk2
    return STEModel(basis.q, E, w, G, quadratic_ry=G2, eigenvectors=e, masses_u=masses)
