"""One-electron optical vertices. Emission takes k to [k-q]."""
import numpy as np

from periodic.mesh import k_partners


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


def _ks_vertex(g, minus, matrix):
    """Transform the local AO contribution to KS pairs before the MPI sum."""
    return g.domain.sum(g.c[minus].conj().swapaxes(-1, -2) @ matrix @ g.c)


def _rayleigh(g, minus, q, lmax, polarization=None):
    from ao import plane_wave_matrices

    matrix = plane_wave_matrices(g.plane_wave_tables, g.lattice, g.sites, g.species, g.k, -q, lmax,
                                 polarization=polarization, rank=g.comm.rank, size=g.comm.size)
    return _ks_vertex(g, minus, matrix)


def density_vertex(g, q, *, rayleigh_lmax=None):
    """Project exp(-iq.r) onto all KS pairs, with bra at [k-q]."""
    _singlet(g)
    q = _vector(q, "momentum", real=True)
    minus = k_partners(g.k, g.weights, -q)
    if rayleigh_lmax is not None:
        return _rayleigh(g, minus, q, rayleigh_lmax)
    return _ks_vertex(g, minus, g.grid.project(_phase(g, q), -q))


def kinetic_vertex(g, q, field):
    """Integrate {p,F}/2 for a local emission field F, including its Bloch phase."""
    _singlet(g)
    q = _vector(q, "momentum", real=True)
    minus = k_partners(g.k, g.weights, -q)
    field = np.asarray(field)
    if field.shape != (g.grid.npoints, 3) or not np.isfinite(field).all():
        raise ValueError("Expected field[local grid point, xyz]")
    return _ks_vertex(g, minus, g.grid.project_momentum(field, -q))


def plane_wave_kinetic(g, q, pol, *, rayleigh_lmax=None):
    """Kinetic part only, for an annihilation mode pol exp(+iq.r) of unit amplitude."""
    q = _vector(q, "momentum", real=True)
    e = _vector(pol, "polarization")
    if rayleigh_lmax is not None:
        _singlet(g)
        return _rayleigh(g, k_partners(g.k, g.weights, -q), q, rayleigh_lmax, e.conj())
    return kinetic_vertex(g, q, _phase(g, q)[:, None]*e.conj())
