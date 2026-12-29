"""Cross-geometry overlaps of spin-singlet TDA amplitudes at q=0."""
from dataclasses import dataclass

import numpy as np

from ao import cross_overlap
from linalg.parallel import root_call


@dataclass(frozen=True)
class Reference:
    """One accepted point. x stores transition rows and root columns."""
    sites: np.ndarray
    coefficients: np.ndarray
    x: np.ndarray
    group: tuple
    mixing: np.ndarray


def project_amplitudes(old, new, overlap, x, no):
    """Project old X[k,i,a] with the old-bra/new-ket occupied and empty overlaps.

    X is indexed by hole first, so the projection is Oo.T X Ov.conj().
    The basis is fixed and the active virtuals start at no. No renormalization.
    """
    if old.shape != new.shape or x.shape[0] != len(new)*no*(new.shape[-1]-no):
        raise ValueError("Orbital or active transition window changed during tracking")
    oo = old[:, :, :no].conj().swapaxes(1, 2) @ overlap @ new[:, :, :no]
    vv = old[:, :, no:].conj().swapaxes(1, 2) @ overlap @ new[:, :, no:]
    roots = x.T.reshape(x.shape[1], len(new), no, -1)
    projected = oo.swapaxes(1, 2) @ roots @ vv.conj()
    return projected.reshape(x.shape[1], -1).T


def project_reference(reference, system, c, no, radial, comm):
    """Evaluate the periodic cross overlap once for all trial and reference roots."""
    def project():
        cross = cross_overlap(radial.ao, system.lattice, reference.sites, system.sites,
                              system.species, system.k)
        if not np.iscomplexobj(c) and not np.iscomplexobj(reference.coefficients):
            cross = cross.real
        return project_amplitudes(reference.coefficients, c, cross, reference.x, no)
    return root_call(comm, project, buffers=True)


def select_root(roots, initial, reference=None, projected=None):
    if reference is None:
        return initial, {}
    previous = projected[:, reference.group] @ reference.mixing
    overlap = np.abs(previous.conj() @ roots.x)
    target = int(np.argmax(overlap))
    return target, dict(overlap=float(overlap[target]), score=float(overlap[target]**2))
