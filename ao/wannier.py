"""Wannier90 band overlaps from the Rayleigh two-centre integrals (cell Bloch gauge)."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .two_center import plane_wave_matrices


def _edges(edges, nk):
    edges = np.asarray(edges)
    if (edges.ndim != 2 or edges.shape[1] != 5 or not len(edges) or edges.dtype.kind not in "iu"
            or np.any(edges[:, :2] < 0) or np.any(edges[:, :2] >= nk)
            or len(np.unique(edges, axis=0)) != len(edges)):
        raise ValueError("edges must be distinct integer rows (bra k, ket k, Gx, Gy, Gz), zero based")
    return edges.astype(np.intp, copy=False)


def read_nnkp_edges(path, kpoints):
    """Read the ordered neighbor list for the same k representatives as the KS columns."""
    lines = [line.split("!")[0].split("#")[0].strip().lower()
             for line in Path(path).read_text().splitlines()]
    lines = [line for line in lines if line]

    def block(name):
        begin, end = f"begin {name}", f"end {name}"
        if lines.count(begin) != 1 or lines.count(end) != 1:
            raise ValueError(f"expected one {name} block in the nnkp file")
        rows = lines[lines.index(begin)+1:lines.index(end)]
        if not rows:
            raise ValueError(f"empty {name} block")
        return int(rows[0]), [row.split() for row in rows[1:]]

    nk, points = block("kpoints")
    k = np.asarray(kpoints)
    points = np.asarray(points, float)
    if (k.shape != (nk, 3) or points.shape != k.shape or k.dtype.kind not in "fiu"
            or not np.allclose(points, k, atol=1e-7, rtol=0)):
        raise ValueError("nnkp and KS k representatives and ordering must match")
    nntot, rows = block("nnkpts")
    edges = np.asarray(rows, int)
    if nntot < 1 or edges.shape != (nk*nntot, 5):
        raise ValueError("nnkpts size disagrees with nk and the neighbor count")
    edges[:, :2] -= 1
    edges = _edges(edges, nk)
    if not np.all(np.bincount(edges[:, 0], minlength=nk) == nntot):
        raise ValueError("nnkpts neighbor count differs between points")
    return edges


def wannier_overlaps(tables, lattice, sites, species, kpoints, coefficients, edges, *,
                     lmax, bands=None, comm=None):
    """Return <u_mk|u_n,k'+G> in the ordered edge and band layout, on every rank.

    k and G are reciprocal fractions; lattice rows and sites are Cartesian Bohr.
    Supply C[k,AO,band] for one scalar spin, or C[k,2,AO,band] for spinors.
    lmax truncates the Rayleigh expansion of exp(-ib.r); converge it for the
    largest unfolded b. Pass the same communicator used to construct tables.
    """
    k = np.asarray(kpoints)
    c = np.asarray(coefficients)
    if (k.ndim != 2 or k.shape[1] != 3 or k.dtype.kind not in "fiu" or not np.isfinite(k).all()
            or c.ndim not in (3, 4) or len(c) != len(k) or c.ndim == 4 and c.shape[1] != 2
            or min(c.shape) < 1 or c.dtype.kind not in "fciu" or not np.isfinite(c).all()):
        raise ValueError("invalid kpoints or scalar/spinor KS coefficient columns")
    if not isinstance(lmax, (int, np.integer)) or isinstance(lmax, bool) or lmax < 0:
        raise ValueError("lmax must be a nonnegative integer")
    edges = _edges(edges, len(k))
    ids = np.arange(c.shape[-1]) if bands is None else np.asarray(bands)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
            or min(ids) < 0 or max(ids) >= c.shape[-1] or len(np.unique(ids)) != len(ids)):
        raise ValueError("bands must be distinct valid zero-based KS indices in output order")
    if c.ndim == 3:
        c = c[:, None]
    c = np.take(c, ids, axis=-1)
    left, right = edges[:, 0], edges[:, 1]
    transfers = k[right] + edges[:, 2:] - k[left]
    waves, group = np.unique(transfers, axis=0, return_inverse=True)
    result = np.empty((len(edges), len(ids), len(ids)), complex)
    partition = {} if comm is None else dict(rank=comm.rank, size=comm.size)
    for index, wave in enumerate(waves):
        rows = np.flatnonzero(group == index)
        # plane_wave_matrices takes the ket Bloch momentum and the operator wavevector.
        ao = plane_wave_matrices(tables, lattice, sites, species, k[right[rows]],
                                 -wave, lmax, **partition)
        result[rows] = np.einsum("esim,eij,esjn->emn", c[left[rows]].conj(), ao, c[right[rows]],
                                 optimize=True)
    if comm is not None and comm.size > 1:
        total = np.empty_like(result)
        comm.Allreduce(result, total)
        return total
    return result


def write_mmn(path, nk, edges, overlaps):
    """Write ordered physical links in formatted Wannier90 order (bra band varies fastest)."""
    if not isinstance(nk, (int, np.integer)) or isinstance(nk, bool) or nk < 1:
        raise ValueError("nk must be positive")
    edges = _edges(edges, nk)
    counts = np.bincount(edges[:, 0], minlength=nk)
    m = np.asarray(overlaps)
    if (counts.min() != counts.max() or m.ndim != 3 or m.shape[0] != len(edges)
            or m.shape[1] == 0 or m.shape[1] != m.shape[2] or m.dtype.kind not in "fciu"
            or not np.isfinite(m).all()):
        raise ValueError("require equal neighbor counts and a finite square band matrix per edge")
    path = Path(path)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(f"pyabacus-call Rayleigh band overlaps\n{m.shape[1]} {nk} {counts[0]}\n")
            for (i, j, gx, gy, gz), matrix in zip(edges, m):
                stream.write(f"{i+1} {j+1} {gx} {gy} {gz}\n")
                flat = matrix.ravel(order="F")
                np.savetxt(stream, np.column_stack((flat.real, flat.imag)), fmt="%.16e")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
