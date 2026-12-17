"""One-electron optical vertices. Emission takes k to [k-q]."""
import numpy as np

from bloch import k_partners


def _vector(value, name, *, real=False):
    """Validate a Cartesian polarization or reciprocal fractional momentum."""
    v = np.asarray(value)
    if v.shape != (3,) or not np.isfinite(v).all() or (real and np.iscomplexobj(v)):
        raise ValueError(f"Invalid {name} vector")
    return v.astype(float if real else complex)


def _singlet(g):
    if getattr(g, "nspin", 1) != 1:
        raise ValueError("QED projections require scalar closed-shell singlets")


def _velocity(g, velocity):
    """Read all same-k KS velocities, in Ha Bohr, once per orbital set."""
    _singlet(g)
    if velocity is None:
        from lr.velocity import ks_velocity
        velocity = ks_velocity(g)
    v = np.asarray(velocity)
    nk, nb = g.e.shape
    if v.shape != (nk, 3, nb, nb) or not np.isfinite(v).all():
        raise ValueError("Expected velocity[k, xyz, bra, ket] for all KS bands")
    return v


def optical_pairs(sector, velocity=None):
    """Return absorption dipoles and currents in the flattened LR pair order."""
    if np.max(abs(sector.q)) > 1e-12:
        raise ValueError("Same-k velocity requires Q=0")
    v = _velocity(sector.g, velocity)
    gap = sector.gaps / 2  # Ry to Ha
    if np.any(gap <= 0):
        raise ValueError("Positive interband gaps required")
    cv = v[:, :, sector.virt, sector.occ].transpose(0, 3, 2, 1)
    j = -np.sqrt(2)*sector.sqrtw[:, None, None, None]*cv
    d = j / (1j*gap[..., None])
    return d.reshape(-1, 3), j.reshape(-1, 3)


def _phase(g, q):
    """Sample exp(-iq.r) on this rank's real-space grid, without folding q."""
    axes = [np.arange(n)[s]/n for n, s in zip(g.mesh, g.domain.real_slice)]
    x, y, z = np.ix_(*axes)
    return np.exp(-2j*np.pi*(q[0]*x + q[1]*y + q[2]*z)).ravel()


def density_vertex(g, q):
    """Project exp(-iq.r) onto all KS pairs, with bra at [k-q]."""
    _singlet(g)
    q = _vector(q, "momentum", real=True)
    minus = k_partners(g.k, g.weights, -q)
    phase = _phase(g, q)
    p = np.empty((len(g.k), g.e.shape[1], g.e.shape[1]), complex)
    for k, K in enumerate(minus):
        p[k] = g.psi[K].conj().T @ (phase[:, None]*g.psi[k])
    return g.domain.sum(p)*g.dv


def kinetic_vertex(g, q, field):
    """Integrate {p,F}/2 for a local emission field F, including its Bloch phase."""
    from ao import bloch_tiles

    _singlet(g)
    q = _vector(q, "momentum", real=True)
    minus = k_partners(g.k, g.weights, -q)
    nk, nr, nb = g.psi.shape
    field = np.asarray(field)
    if field.shape != (nr, 3) or not np.isfinite(field).all():
        raise ValueError("Expected field[local grid point, xyz]")
    p = np.zeros((nk, nb, nb), complex)
    for points, _, grad in bloch_tiles(g.grid_integrator(), g.k, gradients=True):
        f = field[points]
        for k, K in enumerate(minus):
            ket, bra = g.psi[k, points], g.psi[K, points]
            right = np.einsum("pd,dpj->pj", f, grad[k] @ g.c[k])
            left = np.einsum("pd,dpi->pi", f, (grad[K] @ g.c[K]).conj())
            p[k] += bra.conj().T @ right - left.T @ ket
    return g.domain.sum(p)*g.dv/(2j)


def plane_wave_kinetic(g, q, pol):
    """Kinetic part only, for an annihilation mode pol exp(+iq.r) of unit amplitude."""
    q = _vector(q, "momentum", real=True)
    e = _vector(pol, "polarization")
    return kinetic_vertex(g, q, _phase(g, q)[:, None]*e.conj())
