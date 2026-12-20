"""Ground-state and finite-q exchange on a Gamma-centred BvK mesh."""
from itertools import product

import numpy as np

from ao.ri import atom_rows, bvk_mesh, fit_periodic


def _ri_options(g, kernel):
    inp = g.input
    return dict(kernel=kernel, omega=float(inp["exx_erfc_omega"]) if kernel == "hse" else 0.,
                singularity_correction=inp["exx_singularity_correction"], lcao_ecut=float(inp["lcao_ecut"]),
                lcao_dk=float(inp["lcao_dk"]), lcao_dr=float(inp["lcao_dr"]), lcao_rmax=float(inp["lcao_rmax"]),
                rmesh_times=float(inp["exx_ccp_rmesh_times"]), pca_threshold=float(inp["exx_pca_threshold"]),
                cs_inv_thr=float(inp["exx_cs_inv_thr"]), auxiliary_files=g.auxiliary)


def spencer_integrals(g, repeat, rows, options):
    """Primitive RI rows with a Spencer radius set by the BvK volume."""
    return fit_periodic(g.lattice, g.sites, g.species, g.orbital_files, repeat,
                        options, None, rows=rows)[:2]


def ground_exchange_blocks(g, kernel):
    """Return rank-local signed K(i,j,R) in Ry for unit exchange fraction."""
    from pylri import PeriodicRIExchange

    repeat = bvk_mesh(g.k, g.weights)
    counts = list(map(len, g.channels))
    offsets = np.cumsum([0, *counts])
    rows = atom_rows(len(counts), g.comm)
    begin, end = rows.start, rows.stop
    # P(0,R) = sum_k w_k exp(-ikR) C_occ(k) C_occ(k)^H per spin.
    p = np.empty((*repeat, offsets[end]-offsets[begin], offsets[-1]), complex)
    indices = tuple(np.rint(g.k*repeat).astype(int).T % repeat[:, None])
    p[indices] = .5*g.density_matrices(slice(offsets[begin], offsets[end]))
    p = np.fft.fftn(p, axes=(0, 1, 2), norm="forward")
    if g.domain.sum(int(np.any(abs(p.imag) > 1e-7))):
        raise ValueError("Real LibRI requires a time-reversal symmetric ground-state density")
    p = np.ascontiguousarray(p.real)
    density = {}
    for i in rows:
        u = slice(offsets[i]-offsets[begin], offsets[i+1]-offsets[begin])
        for j in range(len(counts)):
            for r in np.ndindex(*repeat):
                density[i, j, r] = p[r][u, offsets[j]:offsets[j+1]]
    cs, vs, _, _ = fit_periodic(g.lattice, g.sites, g.species, g.orbital_files, repeat,
                                _ri_options(g, kernel), g.comm)
    ri = PeriodicRIExchange(g.lattice, g.sites, counts, cs, vs, repeat, comm=g.comm, partitioned=True,
                            c_threshold=float(g.input["exx_c_threshold"]), v_threshold=float(g.input["exx_v_threshold"]))
    return ri.apply_exchange(density)


class PeriodicExchange:
    """Fold both endpoints into real-space cell orbitals. Keep X complex and directed."""
    def __init__(self, g, kernel):
        from pyabacus.ModuleRI import generate_ri_integrals
        from pylri import RIExchange

        self.repeat = bvk_mesh(g.k, g.weights)
        self.cells = np.array(list(product(*(range(n) for n in self.repeat))))
        nk = len(self.cells)
        lattice = self.repeat[:, None]*g.lattice
        sites = ((self.cells @ g.lattice)[:, None, :] + g.sites).reshape(-1, 3)
        species = list(g.species)*nk
        counts = [len(c) for c in g.channels]*nk
        inp = g.input
        # The supercell volume also gives the native nk-dependent Spencer cutoff for HF.
        cs, vs, _, _ = generate_ri_integrals(lattice, sites, species, g.orbital_files, **_ri_options(g, kernel),
                                            derivatives=False, partition=(g.comm.rank, g.comm.size))
        layout = (dict(comm=g.comm, process_grid=g.domain.process_grid, block_size=int(inp["nb2d"]) or 8,
                       partitioned=True) if g.comm.size > 1 else {})
        self.exchange = RIExchange(lattice, sites, counts, cs, vs, c_threshold=float(inp["exx_c_threshold"]),
                                   v_threshold=float(inp["exx_v_threshold"]), **layout)
        phases = np.exp(2j*np.pi*(g.k @ self.cells.T))/np.sqrt(nk)
        def embed(axis):
            cells, ao = np.divmod(axis, g.c.shape[1])
            return phases[:, cells, None]*g.c[:, ao, :]
        full = np.arange(sum(counts))
        self.hole = embed(self.exchange.rows if layout else full)
        self.electron = embed(self.exchange.cols if layout else full)

    def apply(self, x, partner, occ, virt):
        dm = np.zeros((self.hole.shape[1], self.electron.shape[1]), complex)
        for k, K in enumerate(partner):
            dm += self.hole[k, :, occ].conj() @ x[k] @ self.electron[K, :, virt].T
        h = self.exchange.apply_exchange(dm.real) + 1j*self.exchange.apply_exchange(dm.imag)
        return np.array([self.hole[k, :, occ].T @ h @ self.electron[K, :, virt].conj()
                         for k, K in enumerate(partner)])
