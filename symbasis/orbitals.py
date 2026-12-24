"""Single-particle isometries in the AO overlap metric."""
import numpy as np
from scipy.linalg import solve_triangular

from .basis import intertwiners
from .group import little_group


def orthogonalizer(overlap):
    """X=L^{-H} for S=LL^H. Then X^H S X=I."""
    lower = np.linalg.cholesky(overlap)
    return solve_triangular(lower, np.eye(len(lower)), lower=True).conj().T


def orbital_blocks(operations, k, overlap):
    """One (partner, AO, copy) array per nonempty unitary small irrep at k."""
    reference, little = little_group(operations, k)
    u = np.array([np.exp(-2j*np.pi*(op.row_shift @ k))[:, None]*op.orbital_map.toarray()
                  for op in little])
    blocks = []
    for rep in reference.matrices:
        d = rep.shape[-1]
        columns = intertwiners((u,), rep)
        if not columns.shape[1]:
            continue
        z = columns.toarray().reshape(len(overlap), d, -1).transpose(1, 0, 2)
        # Use the same Cholesky transform for all partners of a copy.
        metric = sum(a.conj().T @ overlap @ a for a in z)/d
        blocks.append(np.real_if_close(z @ orthogonalizer(metric)))
    full = np.column_stack([a for z in blocks for a in z])
    if full.shape != overlap.shape or not np.allclose(full.conj().T @ overlap @ full,
                                                      np.eye(len(overlap)), atol=2.e-6, rtol=0.):
        raise ValueError("Incomplete or nonorthogonal AO symmetry basis")
    return tuple(blocks)
