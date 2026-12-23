"""Periodic RI geometry and k-to-cell transforms for exact exchange."""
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


def fit_periodic(lattice, sites, species, files, repeat, options, comm, *, derivatives=False, rows=None):
    """Fit primitive first-atom rows, using the BvK volume for Spencer truncation."""
    from pyabacus.ModuleRI import RIIntegrator

    # GW passes explicit first-atom rows and no communicator. Honor that
    # partition at Gamma too, or each rank contributes the complete V and C.
    all_rows = rows is None or (comm is None and rows == range(len(sites)))
    if options["singularity_correction"] != "spencer" or (np.prod(repeat) == 1 and all_rows):
        ri = RIIntegrator(lattice, species, files, **options)
        partition = (comm.rank, comm.size) if comm is not None else (0, 1)
        return ri.compute(sites, derivatives=derivatives, partition=partition)

    cells = np.indices(repeat).reshape(3, -1).T
    images = ((cells @ lattice)[:, None, :] + sites).reshape(-1, 3)
    ri = RIIntegrator(repeat[:, None]*lattice, list(species)*len(cells), files, **options)
    cs, vs, dc, dv = {}, {}, tuple({} for _ in range(3)), tuple({} for _ in range(3))
    for i in atom_rows(len(sites), comm) if rows is None else rows:
        c, v, d1, d2 = ri.compute(images, derivatives=derivatives, partition=(i, len(images)))
        for out, part in zip((cs, vs, *dc, *dv), (c, v, *d1, *d2)):
            for (a, b, r), value in part.items():
                cell, j = divmod(b, len(sites))
                out[a, j, tuple(cells[cell]+repeat*r)] = value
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
    for i in rows:
        u = slice(offsets[i]-first, offsets[i+1]-first)
        for j in range(len(offsets)-1):
            for r in np.ndindex(*period):
                yield (i, j, r), slab[r][u, offsets[j]:offsets[j+1]]
