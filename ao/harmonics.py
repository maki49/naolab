"""Lift real harmonic rotations to complete atom blocks."""
from pyabacus.ModuleBase import real_rotation
from scipy.linalg import block_diag


def atom_rotations(basis, species, q):
    """Block-diagonal real AO rotations, shared by equivalent atoms."""
    shells = {it: [l for _, l, _, m in basis.orbital_indices(it) if m == 0] for it in set(species)}
    transforms = {l: real_rotation(l, q) for ls in shells.values() for l in set(ls)}
    by_type = {it: block_diag(*(transforms[l] for l in ls)) for it, ls in shells.items()}
    return tuple(by_type[it] for it in species)
