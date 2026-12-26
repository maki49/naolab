"""Periodic RI geometry and k-to-cell transforms for exact exchange."""
from contextlib import nullcontext

import numpy as np


def pbe0_fraction(inp):
    """Use the resolved SCF fraction, including the zero-exchange limit."""
    if "exx_fock_alpha" not in inp:
        raise ValueError("PBE0 response requires the SCF exx_fock_alpha")
    alpha = float(inp["exx_fock_alpha"])
    if not 0 <= alpha <= 1 or float(inp.get("exx_erfc_alpha", 0.)):
        raise ValueError("PBE0 requires a full-range exchange fraction in [0,1] and no screened exchange")
    return alpha


def ri_options(inp, kernel, auxiliary):
    """Rebuild the unit-weight RI kernel from resolved SCF parameters."""
    return dict(kernel="hf" if kernel == "pbe0" else kernel,
                omega=float(inp["exx_erfc_omega"]) if kernel == "hse" else 0.,
                singularity_correction=inp["exx_singularity_correction"], lcao_ecut=float(inp["lcao_ecut"]),
                lcao_dk=float(inp["lcao_dk"]), lcao_dr=float(inp["lcao_dr"]), lcao_rmax=float(inp["lcao_rmax"]),
                rmesh_times=float(inp["exx_ccp_rmesh_times"]), pca_threshold=float(inp["exx_pca_threshold"]),
                cs_inv_thr=float(inp["exx_cs_inv_thr"]), auxiliary_files=auxiliary)


def product_mesh(points, weights, *, allow_shift=True):
    """Return mesh dimensions and half-step shifts, independent of point order."""
    axes = np.sort(np.mod(points+1e-8, 1.), axis=0)
    repeat = 1+np.count_nonzero(np.diff(axes, axis=0) > 3e-8, axis=0)
    scaled = points*repeat
    shift = np.rint(2*scaled[0]).astype(int) % 2
    index = np.rint(scaled-.5*shift).astype(int)
    if ((not allow_shift and np.any(shift)) or np.prod(repeat) != len(points)
            or len(np.unique(index % repeat, axis=0)) != len(points)
            or np.max(abs(scaled-.5*shift-index)/repeat) > 1e-8
            or not np.allclose(weights, 1/len(points), atol=1e-10, rtol=0)):
        kind = "Gamma-centered or half-shifted" if allow_shift else "Gamma-centered"
        raise ValueError(f"Exchange requires a full, uniformly weighted {kind} product k mesh")
    return repeat, shift


def bvk_mesh(points, weights):
    repeat, _ = product_mesh(points, weights, allow_shift=False)
    return repeat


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


def fit_periodic(lattice, sites, species, files, repeat, options, comm, *, derivatives=False,
                 rows=None, period=None, return_auxiliary=False):
    """Fit and fold one first-atom row at a time, before any screening.

    repeat sets the Spencer volume. The contraction period defaults to repeat
    and doubles on half-shifted axes. Derivatives are for relative atomic
    displacements, not strain (which needs the original image vectors).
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
    same_period = np.array_equal(fit, period)

    def add_row(ri, i):
        # Release all unmerged images before computing the next row. Native
        # tensors are read-only and can be shared if a residue has one source.
        c, v, d1, d2 = ri.compute(images, derivatives=derivatives, partition=(i, len(images)))
        for out, part in zip((cs, vs, *dc, *dv), (c, v, *d1, *d2)):
            for (a, b, r), value in part.items():
                cell, j = divmod(b, len(sites))
                residue = cells[cell] if same_period else (cells[cell]+fit*r) % period
                key = a, j, tuple(residue)
                out[key] = out[key]+value if key in out else value

    with ri_tables(fit[:, None]*lattice, list(species)*len(cells), files, options, comm) as ri:
        for i in rows:
            add_row(ri, i)
        if return_auxiliary:
            labels = None
            if hasattr(ri, "auxiliary_indices"):
                by_type = {it: ri.auxiliary_indices(it) for it in set(species)}
                labels = tuple(by_type[it] for it in species)
            return cs, vs, dc, dv, labels
    return cs, vs, dc, dv


def density_blocks(p, k, period, offsets, rows):
    """Transform unweighted P(k) into local P(0,R) blocks on a periodic mesh.

    A half-shifted axis uses twice as many residues with alternating signs.
    Only the occupied k mesh contributes to the normalization.
    """
    first = offsets[rows.start]
    slab = np.zeros((*period, offsets[rows.stop]-first, offsets[-1]), complex)
    indices = tuple(np.rint(k*period).astype(int).T % period[:, None])
    slab[indices] = p[:, first:offsets[rows.stop]]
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
