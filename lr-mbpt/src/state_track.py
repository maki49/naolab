"""Cross-geometry overlaps of spin-conserving TDA amplitudes at q=0."""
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
    windows: tuple = ()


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


def project_reference(reference, system, c, space, radial, comm):
    """Evaluate the periodic cross overlap once for all trial and reference roots."""
    def project():
        cross = cross_overlap(radial.ao, system.lattice, reference.sites, system.sites,
                              system.species, system.k)
        if not np.iscomplexobj(c) and not np.iscomplexobj(reference.coefficients):
            cross = cross.real
        if reference.windows != space.windows or len(reference.x) != space.size:
            raise ValueError("Spin occupations or transition windows changed during tracking")
        def project_block(b):
            active = slice(b.occ.start, b.virt.stop)
            def bands(coeff):
                channel = coeff[b.spin] if space.unrestricted else coeff
                return channel[..., active]
            return project_amplitudes(bands(reference.coefficients), bands(c), cross,
                                      reference.x[b.rows], b.shape[1])

        return np.concatenate([project_block(b) for b in space.blocks])
    return root_call(comm, project, buffers=True)


def energy_groups(energies, threshold):
    """Bound the entire group width. A chain of near neighbours is insufficient."""
    groups = []
    for i in np.argsort(energies, kind="stable"):
        if not groups or energies[i]-energies[groups[-1][0]] >= threshold:
            groups.append([])
        groups[-1].append(int(i))
    return list(map(tuple, groups))


def select_group(roots, initial, threshold, reference=None, projected=None, *, reference_first=False):
    """Match by subspace overlap, or by the actual JT branch after a distortion."""
    groups = energy_groups(roots.energies_ry, threshold)
    if reference is None:
        return initial, next(group for group in groups if initial in group), {}
    matrix = projected[:, reference.group].conj().T @ roots.x
    branch = np.abs(reference.mixing.conj() @ matrix)
    d = len(reference.group)
    weights = np.array([np.sum(abs(matrix[:, group])**2) for group in groups])
    space = weights / np.maximum(d, list(map(len, groups)))
    character = np.array([np.sum(branch[list(group)]**2) for group in groups])
    scores, secondary = (character, space) if reference_first else (space, character)
    tied = np.flatnonzero(scores.max()-scores <= 1.e-10)
    best = tied[secondary[tied].argmax()]
    group = groups[best]
    target = group[branch[list(group)].argmax()]
    singular = np.linalg.svd(matrix[:, group], compute_uv=False)
    return target, group, dict(overlap=float(branch[target]), score=float(scores[best]),
                               runner_up=float(np.delete(scores, best).max(initial=0.)),
                               subspace_score=float(space[best]), reference_weight=float(character[best]),
                               old_coverage=float(weights[best]/d), new_coverage=float(weights[best]/len(group)),
                               singular_values=singular.tolist(), ambiguous=len(tied) > 1,
                               best_root=int(branch.argmax()))
