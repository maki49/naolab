"""Length-gauge electron-photon Casida equation in the photon mean-field approximation."""
import numpy as np

from .vertices import _singlet


def _real(array, shape, name):
    """Check that the real-orbital reduction applies before discarding roundoff."""
    x = np.asarray(array)
    if x.shape != shape or not np.isfinite(x).all() or np.any(abs(x.imag) > 1e-10):
        raise ValueError(f"Expected finite real {name} of shape {shape}")
    return x.real


def casida_action(sector, d, omega, lam):
    """Build a joint squared-frequency matvec for real Gamma-point density kernels.

    d[t,xyz] includes singlet and k weights. lam[mode,xyz] is the length-gauge
    coupling vector. omega is in Ha, the returned operator is in Ha squared.
    """
    g = sector.g
    _singlet(g)
    if (sector.kernel not in ("rpa", "lda", "pbe") or len(g.k) != 1
            or np.max(abs(g.k)) > 1e-10 or np.max(abs(sector.q)) > 1e-12
            or np.max(abs(g.c.imag)) > 1e-10):
        raise ValueError("Requires real Gamma orbitals and a density kernel")
    gap = sector.gaps.ravel()/2
    nt, nm = gap.size, np.size(omega)
    w = _real(omega, (nm,), "mode energies")
    if not nm or np.any(w <= 0) or not np.isfinite(gap).all() or np.any(gap <= 0):
        raise ValueError("Positive transition gaps and mode energies required")
    d = _real(d, (nt, 3), "dipoles")
    lam = _real(lam, (nm, 3), "mode vectors")
    S = np.sqrt(2*gap)
    B = S[:, None]*(d @ lam.T)

    def apply(vector):
        """Apply the bare LR block and the shared dipole self-energy and coupling."""
        x = np.asarray(vector).reshape(nt+nm)
        E, P = x[:nt], x[nt:]
        # sector.apply is the TDA A block in Ry. Extract only the density kernel.
        sx = S*E
        kernel = sector.apply(sx)/2 - gap*sx
        u0 = gap**2*E + S*kernel
        y = B.T @ E - w*P
        return np.concatenate((u0 + B @ y, -w*y))

    return apply


def dense_casida(sector, d, omega, lam):
    """Return positive energies (Ha), matter and photon amplitudes, and C (Ha²)."""
    apply = casida_action(sector, d, omega, lam)
    nt = sector.gaps.size
    matrix = np.column_stack([apply(x) for x in np.eye(nt+len(omega))])
    if not np.allclose(matrix, matrix.conj().T, atol=1e-10, rtol=0):
        raise ValueError("The joint response is not Hermitian")
    values, z = np.linalg.eigh(matrix)
    if values[0] <= 0:
        raise ValueError(f"Zero or unstable squared frequency {values[0]}")
    return np.sqrt(values), z[:nt], z[nt:], matrix
