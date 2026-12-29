"""Periodic RI geometry and k-to-cell transforms for exact exchange."""
from contextlib import nullcontext

import numpy as np

from periodic.mesh import fft_indices


def atom_rows(natoms, comm):
    n, extra = divmod(natoms, comm.size)
    first = comm.rank*n + min(comm.rank, extra)
    return range(first, first+n+(comm.rank < extra))


def ri_tables(lattice, species, files, options, comm=None):
    """Open one set of radial tables per node of the fitting communicator.

    All ranks in comm enter and leave together, even those without atom rows.
    Pass None for an independent fit, including a root-only calculation.
    """
    from pyabacus.ModuleRI import RIIntegrator

    if not hasattr(RIIntegrator, "shared_table_bytes"):
        # Older wheels own private tables and have no collective close.
        return nullcontext(RIIntegrator(lattice, species, files, **options))
    shared = comm if comm is not None and comm.size > 1 else None
    return RIIntegrator(lattice, species, files, comm=shared, **options)


def fit_periodic(lattice, sites, species, files, repeat, options, comm, *, derivatives=False, hessians=False,
                 rows=None, period=None, return_auxiliary=False, radial=None):
    """Fit and fold one first-atom row at a time, before any screening.

    repeat sets the Spencer volume. The contraction period defaults to repeat
    and doubles on half-shifted axes. Derivatives are for relative atomic
    displacements, not strain (which needs the original image vectors).
    hessians appends the packed relative C and V Hessians before any labels.
    return_auxiliary appends the labels of each primitive atom or None
    for builds without the RI auxiliary index interface.
    """
    if rows is None:
        rows = range(len(sites)) if comm is None else atom_rows(len(sites), comm)
    period = np.asarray(repeat if period is None else period)
    fit = np.asarray(repeat) if options["singularity_correction"] == "spencer" else np.ones(3, int)
    cells = np.indices(fit).reshape(3, -1).T
    images = ((cells @ lattice)[:, None, :] + sites).reshape(-1, 3)
    cs, vs, dc, dv = {}, {}, tuple({} for _ in range(3)), tuple({} for _ in range(3))
    result = cs, vs, dc, dv
    kwargs = {}
    if hessians:
        ddc, ddv = tuple({} for _ in range(6)), tuple({} for _ in range(6))
        result += ddc, ddv
        kwargs["hessians"] = True
    same_period = np.array_equal(fit, period)

    def add_row(ri, i):
        # Release all unmerged images before computing the next row. Native
        # tensors are read-only and can be shared if a residue has one source.
        row = ri.compute(images, derivatives=derivatives, partition=(i, len(images)), **kwargs)
        blocks = list(zip(result[:2], row[:2]))
        for destination, tensors in zip(result[2:], row[2:]):
            blocks.extend(zip(destination, tensors))
        for out, part in blocks:
            for (a, b, r), value in part.items():
                cell, j = divmod(b, len(sites))
                residue = cells[cell] if same_period else (cells[cell]+fit*r) % period
                key = a, j, tuple(residue)
                out[key] = out[key]+value if key in out else value

    tables = ri_tables if radial is None else radial.ri
    with tables(fit[:, None]*lattice, list(species)*len(cells), files, options, comm) as ri:
        for i in rows:
            add_row(ri, i)
        if return_auxiliary:
            labels = None
            if hasattr(ri, "auxiliary_indices"):
                by_type = {it: ri.auxiliary_indices(it) for it in set(species)}
                labels = tuple(by_type[it] for it in species)
            return (*result, labels)
    return result


def density_blocks(p, k, period, offsets, rows):
    """Transform unweighted P(k) into local P(0,R) blocks on a periodic mesh.

    P may contain all AO rows or just the rows of the owned atoms.
    A half-shifted axis uses twice as many residues with alternating signs.
    Only the occupied k mesh contributes to the normalization.
    """
    first, stop = offsets[rows.start], offsets[rows.stop]
    if p.shape[-2] == offsets[-1]:
        p = p[:, first:stop]
    if p.shape != (len(k), stop-first, offsets[-1]):
        raise ValueError("Expected full or owned AO rows of P(k)")
    slab = np.zeros((*period, stop-first, offsets[-1]), complex)
    indices = fft_indices(k, period)
    slab[indices] = p
    slab = np.fft.fftn(slab, axes=(0, 1, 2))/len(k)
    yield from split_blocks(slab, offsets, rows)


def split_blocks(slab, offsets, rows):
    """Yield atom-pair views of a periodic array with only the owned AO rows."""
    first = offsets[rows.start]
    for i in rows:
        u = slice(offsets[i]-first, offsets[i+1]-first)
        for j in range(len(offsets)-1):
            for r in np.ndindex(*slab.shape[:3]):
                yield (i, j, r), slab[r][u, offsets[j]:offsets[j+1]]
