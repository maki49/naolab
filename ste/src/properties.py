"""Real-space observables of a coherent superposition of finite-Q excitons."""
import numpy as np
from scipy.constants import physical_constants

from lr.excitons import ExcitonBasis


def _cells(cells):
    cells = np.asarray(cells)
    if cells.ndim != 2 or cells.shape[1] != 3 or cells.dtype.kind not in "iu":
        raise ValueError("Expected integer primitive translations [cell,3]")
    return cells


def displacements_bohr(model, b, cells):
    """Return displacement[cell,atom,axis] with the DFPT exp(+2pi i q.R) phase."""
    if model.eigenvectors is None:
        raise ValueError("Displacements need phonon eigenvectors and atomic masses")
    b = model.check_distortion(b)
    w = model.phonon_ry
    # In atomic units 2*omega_Ha = w_Ry.
    mass = model.masses_u * physical_constants["atomic mass constant"][0] / physical_constants["electron mass"][0]
    coeff = np.divide(b, np.sqrt(w), out=np.zeros_like(b), where=w > 0)
    u = np.einsum("qiv,qv->qi", model.eigenvectors, coeff)
    phase = np.exp(2j*np.pi*(_cells(cells) @ model.q.T))
    u = -2/len(model.q) * (phase @ u) / np.sqrt(np.repeat(mass, 3))
    return u.real.reshape(len(cells), len(mass), 3)


def _transfers(basis):
    """Group ordered (Q_i,Q_j) pairs by q=Q_i-Q_j, including partial Q meshes."""
    partner = np.stack([r.partner for r in basis.roots])
    inverse = np.argsort(partner, axis=1)
    # A translation is determined by where it takes the first k point.
    # Use these indices to group momenta modulo G on shifted or reordered meshes.
    target = partner[:, inverse[:, 0]]
    for label in np.unique(target):
        left, right = np.nonzero(target == label)
        i, j = left[0], right[0]
        reverse = target[j, i]
        if label > reverse:
            continue  # rho(-q) = rho(q)*. Count self-inverse transfers only once.
        plus = partner[i, inverse[j]]
        yield basis.q[i]-basis.q[j], plus, list(zip(left, right)), 1 if label == reverse else 2


def _marginals(roots, pairs, plus, amplitudes):
    """Directed band density matrices, with k+q on the left for both particles."""
    nk, nv, nc = amplitudes[0].shape
    electron = np.zeros((nk, nc, nc), complex)
    hole = np.zeros((nk, nv, nv), complex)
    for i, j in pairs:
        x = amplitudes[i].swapaxes(1, 2)
        y = amplitudes[j].conj()
        # Equal hole k leaves the electron at k+Q_i and k+Q_j. For equal
        # electron momenta the conjugated hole orbital reverses the order.
        electron[roots[j].partner] += x @ y
        hole += y[plus] @ x
    return electron, hole


def carrier_densities(roots, a, cells):
    """Electron and hole number densities [cell,local grid point] in Bohr^-3.

    Coherently sum Q before tracing out the other particle. The density is
    normalized per exciton in one period of the Q mesh. Spin is traced out.
    """
    basis = ExcitonBasis(roots)
    g = basis.g
    a = np.asarray(a, complex)
    if (a.ndim != 2 or len(a) != len(basis.q) or any(a.shape[1] != len(r.energies_ry) for r in basis.roots)
            or not np.isclose(np.linalg.norm(a), 1., atol=1e-9, rtol=0)):
        raise ValueError("Expected unit-normalized exciton coefficients a[Q,n]")
    cells = _cells(cells)
    electron = np.zeros((len(cells), g.grid.npoints))
    hole = np.zeros_like(electron)
    nspin = getattr(g, "nspin", 1)
    channels = []
    for channel, (spin, v, c, _) in enumerate(basis.roots[0].channels):
        if nspin == 4:
            components = g.c.swapaxes(0, 1)
        else:
            components = (g.c if nspin == 1 else g.c[spin],)
        amplitudes = [np.einsum("n,nkvc->kvc", coeff, r.channels[channel][-1])
                      for coeff, r in zip(a, basis.roots)]
        channels.append((components, v, c, amplitudes))

    # The TDA amplitudes already contain k weights. Trace the observed
    # particle's spin in the AO basis before doing either grid contraction.
    weights = np.ones(len(g.k))
    nao = g.c.shape[-2]
    pe = np.empty((len(g.k), nao, nao), complex)
    ph = np.empty_like(pe)
    for q, plus, pairs, mult in _transfers(basis):
        pe.fill(0.)
        ph.fill(0.)
        for components, v, c, amplitudes in channels:
            de, dh = _marginals(basis.roots, pairs, plus, amplitudes)
            for coeff in components:
                pe += coeff[plus, :, c] @ de @ coeff[:, :, c].conj().swapaxes(1, 2)
                ph += coeff[plus, :, v] @ dh @ coeff[:, :, v].conj().swapaxes(1, 2)
        phase = (mult/len(basis.q))*np.exp(2j*np.pi*(cells @ q))
        for result, matrix in ((electron, pe), (hole, ph)):
            rho = g.grid.density(matrix, weights, q)
            for row, z in zip(result, phase):
                row += (z*rho).real
    return electron, hole
