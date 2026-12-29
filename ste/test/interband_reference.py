"""Explicitly rediagonalize a six-band perturbation and transport the two subspaces."""
from unittest.mock import patch

import numpy as np
from scipy.constants import atomic_mass, electron_mass
from scipy.linalg import polar

from ri.integrals import fit_periodic
from ste import from_dfpt


def check_interband(sc, evaluate, screening=None):
    """Physical H2 orbitals and frozen kernel, synthetic first and second KS derivatives.

    Independent complex directions give nonzero off-diagonal blocks of both
    derivatives, including at finite q. One step moves all three cells.
    """
    g, roots = sc.g, sc.basis.roots
    q = sc.basis.q
    nk, nb = g.e.shape
    assert (nk, nb) == (3, 2)
    rng = np.random.default_rng(272)
    k = np.arange(3)
    partner = np.stack([r.partner for r in roots])
    plus = np.argmin(np.linalg.norm((q[:, None, None]+q[None, :, None]-q+.5) % 1-.5, axis=-1), axis=-1)
    zero = np.argmin(np.linalg.norm(q, axis=1))
    minus = np.argmax(plus == zero, axis=1)

    def random(shape):
        return .07*(rng.normal(size=shape)+1j*rng.normal(size=shape))

    first = random((3, 6, 3, 2, 2))
    second = random((3, 3, 6, 6, 3, 2, 2))
    second += second.transpose(1, 0, 3, 2, 4, 5, 6)
    d = np.empty_like(first)
    h = np.empty_like(second)
    for i, j in np.ndindex(3, 3):
        d[i] = first[i] + first[minus[i]][:, partner[i]].conj().swapaxes(-1, -2)
        rev = second[minus[i], minus[j]][:, :, partner[plus[i, j]]]
        h[i, j] = second[i, j] + rev.conj().swapaxes(-1, -2)

    # Unit zero-point lengths and independent complex phases at ±q.
    common = dict(nspin=1, k=g.k, k_weights=g.weights, positions_bohr=g.sites, lattice_bohr=g.lattice,
                  masses_u=np.full(2, electron_mass/atomic_mass), band_energy_Ry=g.e)
    phases = np.exp(1j*rng.normal(size=(3, 6)))
    vectors = np.eye(6)*phases[:, None]
    w2 = np.full((3, 6), .25)
    valid = np.ones((3, 6), bool)
    data = [dict(common, q=point, k_plus_q=partner[i], eigenvectors=vectors[i], valid_mode=valid[i],
                 omega2_au=w2[i], g_pulay_Ry=d[i]*phases[i, :, None, None, None]) for i, point in enumerate(q)]
    g2 = .5*np.einsum('ia,jb,ijabkmn->ijabkmn', phases, phases, h)
    archive = dict(common, q=q, k_plus_q_qp=partner[plus], eigenvectors=vectors,
                   valid_mode=valid, omega2_au=w2, vertex="transport", g2_Ry=g2)
    # Use distinct first and second one-body inputs at L0. The fixed-AO
    # kernel must respond to the generators selected by each level.
    for entry in data:
        entry["g_Ry"] = .7*entry["g_pulay_Ry"]
    u = rng.normal(size=(6, 3))*.3
    cart = np.exp(-2j*np.pi*np.outer(q[:, 0], k)) @ u.reshape(3, 6)/3
    D = np.zeros((3, 2, 3, 2), complex)
    H = np.zeros_like(D)
    for i in range(3):
        D[partner[i], :, k] += np.einsum('a,akmn->kmn', cart[i], d[i])
        for j in range(3):
            H[partner[plus[i, j]], :, k] += np.einsum('a,b,abkmn->kmn', cart[i], cart[j], h[i, j])
    X = sc.x.reshape(9, 9)

    def displaced(t, level):
        sites, all_c = sc.displaced(t*u) if level == 2 else (sc.sites, sc.c)
        d1, d2 = (.7*D, .4*H) if level == 0 else (D, H)
        matrix = np.diag(g.e.ravel())+t*d1.reshape(6, 6)+.5*t*t*d2.reshape(6, 6)
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1.e-12)
        energy, eig = np.linalg.eigh(matrix)
        c = all_c @ eig
        cross = c.conj().T @ sc.overlap(sites, sc.sites) @ sc.c
        sep = np.empty_like(c)
        blocks = []
        for s, inds in enumerate((slice(0, 3), slice(3, 6))):
            w = polar(cross[inds, s::2])[0]
            sep[:, s::2] = c[:, inds] @ w
            blocks.append(w.conj().T @ (energy[inds, None]*w))
        one = np.kron(np.eye(3), blocks[1])-np.kron(blocks[0].T, np.eye(3))
        return X.conj() @ one @ X.T + evaluate(sites, sep)

    def compare(level):
        opts = dict(level=level, screening=screening)
        second = archive if level else dict(archive, vertex="fixed", g2_Ry=.4*g2)
        model = from_dfpt(roots, reversed(data), second_order=second, **opts)
        linear = from_dfpt(roots, data, **opts)
        np.testing.assert_allclose(model.coupling_ry, linear.coupling_ry, atol=2.e-12, rtol=0)
        a, b = model._potentials(-1.5*cart/phases)
        step = .002
        ref = displaced(0., level)
        p, m = displaced(step, level), displaced(-step, level)
        np.testing.assert_allclose(a, (p-m)/(2*step), atol=2.e-6, rtol=0)
        np.testing.assert_allclose(b, (p+m-2*ref)/(2*step**2), atol=8.e-6, rtol=0)

    compare(2)
    with patch("lr.kernel_motion.ao_connection", side_effect=AssertionError("AO connection")), \
         patch("lr.kernel_hessian.PolarTransport", side_effect=AssertionError("AO Hessian")), \
         patch("ri.motion.fit_periodic", wraps=fit_periodic) as fit:
        for level in (0, 1):
            compare(level)
        for call in fit.call_args_list:
            assert not call.kwargs.get("derivatives") and not call.kwargs.get("hessians")
        if screening is not None:
            fit.assert_not_called()
