"""Build the STE model from one set of TDA roots and DFPT results, one q at a time."""
import numpy as np

from lr.excitons import ExcitonBasis, same_q
from .solver import STEModel


def from_dfpt(roots, responses, *, skip_imaginary=False):
    """Consume dfpt.run.calculate dictionaries in any order, once per exciton Q.

    Use the same SCF wavefunctions throughout. Energies alone cannot check the
    Bloch gauge. Imaginary modes are rejected unless explicitly omitted.
    """
    basis = ExcitonBasis(roots)
    g = basis.g
    if len({len(r.energies_ry) for r in basis.roots}) != 1:
        raise ValueError("STE requires the same number of roots at every Q")
    E = np.stack([r.energies_ry for r in basis.roots])
    N, ns = E.shape
    nm = 3*len(g.sites)
    w = np.zeros((N, nm))
    e = np.empty((N, nm, nm), complex)
    G = np.zeros((N, nm, N, ns, ns), complex)
    masses = None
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
        if "nspin" in d and int(d["nspin"]) != g.nspin:
            raise ValueError("DFPT and LR disagree on nspin")
        for name, ref in (("k", g.k), ("k_weights", g.weights), ("band_energy_Ry", g.e),
                          ("masses_u", masses), ("lattice_bohr", g.lattice), ("positions_bohr", g.sites)):
            if np.shape(d[name]) != np.shape(ref) or not np.allclose(d[name], ref, atol=1e-8, rtol=0):
                raise ValueError(f"DFPT and LR disagree on {name}")
        if not np.array_equal(d["k_plus_q"], basis.roots[i].partner):
            raise ValueError("Incorrect DFPT k_plus_q")
        w2 = np.asarray(d["omega2_au"])
        valid = np.asarray(d["valid_mode"], bool)
        vertices = np.asarray(d["g_Ry"])
        if (w2.shape != (nm,) or valid.shape != (nm,) or not np.isfinite(w2).all()
                or np.any(w2[valid] <= 0) or np.shape(d["eigenvectors"]) != (nm, nm)
                or vertices.shape != (nm, *g.e.shape, g.e.shape[-1])):
            raise ValueError("Inconsistent DFPT modes or electron-phonon vertices")
        if not skip_imaginary and np.any(w2 < 0):
            raise ValueError(f"Imaginary phonon at q={basis.q[i]}")
        e[i] = d["eigenvectors"]
        w[i, valid] = 2*np.sqrt(w2[valid])  # Ha to Ry. g_Ry is already normalized.
        if valid.any():
            for _, source, block in basis.scattering(basis.q[i], vertices[valid]):
                G[i, valid, source] = block
    if not seen.all():
        raise ValueError("Missing DFPT momentum")
    return STEModel(basis.q, E, w, G, eigenvectors=e, masses_u=masses)
