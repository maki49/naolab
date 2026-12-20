"""Fully relativistic NC projectors in ABACUS real harmonics, spin-major order."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


def spin_diagonal(matrix):
    """Lift a spatial matrix (including rectangular AO-beta overlaps) to both spins."""
    return np.kron(np.eye(2), matrix)


def spin_trace(matrix):
    """Trace the spin axes of a spin-major matrix."""
    n, m = np.array(matrix.shape[-2:])//2
    return matrix[..., :n, :m] + matrix[..., n:, m:]


@lru_cache(maxsize=None)
def angular_projector(l, j):
    """Project l x spin onto j using the two eigenvalues of sigma dot L."""
    if j < 0 or abs(j-l) != .5:
        raise ValueError(f"Invalid relativistic channel l={l}, j={j}")
    # Rows <real|complex>, ordered 0, +1 (cos), -1 (sin), ... as in Soc::rot_ylm.
    rot = np.zeros((2*l+1, 2*l+1), complex)
    rot[0, l] = 1
    for m in range(1, l+1):
        rot[2*m-1, [l-m, l+m]] = np.array([(-1)**m, 1])/np.sqrt(2)
        rot[2*m, [l-m, l+m]] = 1j*np.array([-(-1)**m, 1])/np.sqrt(2)
    m = np.arange(-l, l+1)
    lz = rot @ np.diag(m) @ rot.conj().T
    raising = np.diag(np.sqrt((l-m[:-1])*(l+m[:-1]+1)), -1)
    plus = rot @ raising @ rot.conj().T
    sigma_l = np.block([[lz, plus.conj().T], [plus, -lz]])
    eye = np.eye(len(sigma_l))
    return ((l+1)*eye + sigma_l if j > l else l*eye - sigma_l)/(2*l+1)


@dataclass(frozen=True)
class SpinorProjectors:
    """D in Ry on two copies of the spatial projector axis."""
    coupling: np.ndarray


def _relativistic(root, header, r, rab):
    """Read radial r*beta without merging the two j channels of a given l."""
    from pyabacus.io._upf import numbers

    mesh = len(r)
    n = mesh if mesh % 2 else mesh-1
    count = int(header.attrib["number_of_proj"])
    if count < 1 or sum(node.tag.startswith("PP_RELBETA.") for node in root.findall("PP_SPIN_ORB/*")) != count:
        raise ValueError("PP_RELBETA count differs from number_of_proj")
    radial, channels = [], []
    for i in range(1, count+1):
        node = root.find(f"PP_NONLOCAL/PP_BETA.{i}")
        rel = root.find(f"PP_SPIN_ORB/PP_RELBETA.{i}")
        if node is None or rel is None or any(int(x.get("index", i)) != i for x in (node, rel)):
            raise ValueError(f"Missing or inconsistent relativistic beta index {i}")
        l, j = int(rel.attrib["lll"]), float(rel.attrib["jjj"])
        if l != int(node.attrib["angular_momentum"]) or not 0 <= l <= 20:
            raise ValueError(f"Inconsistent angular momentum for beta {i}")
        channels.append((l, j))
        beta = numbers(node, mesh, node.tag)[:n]
        # Same odd radial cutoff as pyabacus build_projectors and InfoNonlocal.
        beta[abs(beta) < 2.**-99] = 0.
        nz = np.flatnonzero(abs(beta) > 1e-10)
        cut = (int(nz[-1]) if nz.size else n) | 1
        if not 3 <= cut < 10000:
            raise ValueError(f"Unsupported beta mesh length {cut}")
        radial.append((l, beta[:cut]))

    dij = numbers(root.find("PP_NONLOCAL/PP_DIJ"), count**2, "PP_DIJ").reshape(count, count)
    if not np.allclose(dij, dij.T, rtol=1e-12, atol=1e-14):
        raise ValueError("Relativistic PP_DIJ must be symmetric")
    # The radial collection groups by l, preserving file order within l.
    order = sorted(range(count), key=lambda i: channels[i][0])
    offsets = np.cumsum([0]+[2*channels[i][0]+1 for i in order])
    size = offsets[-1]
    indices = {}
    for i, first, last in zip(order, offsets, offsets[1:]):
        indices[i] = np.r_[first:last, size+first:size+last]
    coupling = np.zeros((2*size, 2*size), complex)
    for i, channel in enumerate(channels):
        projector = angular_projector(*channel)
        for k in np.flatnonzero(dij[i]):
            if channels[k] != channel:
                raise ValueError("PP_DIJ connects distinct (l,j) channels")
            coupling[np.ix_(indices[i], indices[k])] = dij[i, k]*projector
    data = (header.attrib["element"].strip(), r[:n], rab[:n], [radial[i] for i in order])
    return data, coupling


def build_spinor_projectors(beta, paths):
    """Use native radial tables for both scalar and fully relativistic species."""
    from pyabacus.ModuleNAO._projectors import read_projectors
    from pyabacus.io._upf import read_nc_upf

    radials, info = [], []
    for path in paths:
        root, header, r, rab = read_nc_upf(Path(path))
        if any(header.get(key, "F").strip().lower() not in ("f", "false", ".false.", "0")
               for key in ("is_ultrasoft", "is_paw")):
            raise ValueError(f"Expected a norm-conserving spinor pseudopotential: {path}")
        if header.get("has_so", "F").strip().lower() in ("t", "true", ".true.", "1"):
            data, coupling = _relativistic(root, header, r, rab)
        else:
            data, scalar = read_projectors(path)
            coupling = spin_diagonal(scalar.coupling)
        radials.append(data)
        info.append(SpinorProjectors(coupling))
    beta._build_projector_radials(radials)
    return info
