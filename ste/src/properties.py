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
    nk = len(g.k)
    phase = np.exp(2j*np.pi*(_cells(cells) @ g.k.T))
    electron = np.zeros((len(cells), g.psi.shape[-2]))
    hole = np.zeros_like(electron)
    nspin = getattr(g, "nspin", 1)
    for channel, (spin, v, c, X) in enumerate(basis.roots[0].channels):
        # Both components of a spinor share one band-pair amplitude. Trace
        # out the observed particle's spin after the coherent sum over Q.
        if nspin == 4:
            components = g.psi.swapaxes(0, 1)
        else:
            components = (g.psi if nspin == 1 else g.psi[spin],)
        nv, nc = X.shape[-2:]
        # Lambda[k,v,K,c] with K=k+Q. Distinct Q have disjoint entries.
        pairs = np.zeros((nk, nv, nk, nc), complex)
        for i, r in enumerate(basis.roots):
            amp = r.channels[channel][-1]
            pairs[np.arange(nk), :, r.partner, :] = np.einsum("n,nkvc->kvc", a[i], amp)
        pairs = pairs.reshape(nk*nv, nk*nc)

        def orbitals(psi, z, window):
            values = psi[:, :, window] * z[:, None, None]
            return values.transpose(1, 0, 2).reshape(psi.shape[1], -1)

        for psi in components:
            for j, z in enumerate(phase):
                electron[j] += np.sum(abs(orbitals(psi, z, c) @ pairs.T)**2, axis=1)
                hole[j] += np.sum(abs(orbitals(psi, z, v).conj() @ pairs)**2, axis=1)
    return electron/len(basis.q), hole/len(basis.q)
