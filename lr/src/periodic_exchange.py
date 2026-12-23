"""Ground-state and finite-q exchange on a Gamma-centred BvK mesh."""
import numpy as np

from ao.ri import atom_rows, bvk_mesh, fit_periodic, ri_options, split_blocks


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
                                ri_options(g.input, kernel, g.auxiliary), g.comm)
    ri = PeriodicRIExchange(g.lattice, g.sites, counts, cs, vs, repeat, comm=g.comm, partitioned=True,
                            c_threshold=float(g.input["exx_c_threshold"]), v_threshold=float(g.input["exx_v_threshold"]))
    return ri.apply_exchange(density)


class PeriodicExchange:
    """One active Q-compatible cell shared by all TDA sectors of this ground state."""
    def __init__(self, g, kernel):
        self.mesh = bvk_mesh(g.k, g.weights)
        self.indices = np.rint(g.k*self.mesh).astype(int)
        self.k, self.c, self.comm = g.k, g.c, g.comm
        self.lattice, self.sites, self.species = g.lattice, g.sites, list(g.species)
        self.counts = list(map(len, g.channels))
        self.files = g.orbital_files
        self.options = ri_options(g.input, kernel, g.auxiliary)
        self.ct, self.vt = float(g.input["exx_c_threshold"]), float(g.input["exx_v_threshold"])
        self.repeat = None

    def _prepare(self, partner):
        from pylri import PeriodicRIExchange

        # The Q numerator on each axis fixes the shortest diagonal repeat.
        # A different Q with the same repeat only changes the band pairing.
        delta = self.indices[partner[0]] - self.indices[0]
        repeat = self.mesh//np.gcd(self.mesh, delta)
        if np.array_equal(repeat, self.repeat):
            return
        # TDARoots retain their sectors. Keep only one fit even when all Q
        # roots survive, and allow revisiting an earlier sector.
        self.exchange = self.orbitals = self.repeat = None
        self.period = self.mesh//repeat
        cells = np.indices(repeat).reshape(3, -1).T
        lattice = repeat[:, None]*self.lattice
        sites = (self.sites + (cells @ self.lattice)[:, None]).reshape(-1, 3)
        counts = self.counts*len(cells)
        self.offsets = np.cumsum([0, *counts])
        self.rows = atom_rows(len(sites), self.comm)
        self.local = slice(self.offsets[self.rows.start], self.offsets[self.rows.stop])
        # The remaining mesh times this cell still gives the full Spencer volume.
        cs, vs, _, _ = fit_periodic(lattice, sites, self.species*len(cells), self.files,
                                    self.period, self.options, self.comm)
        self.exchange = PeriodicRIExchange(lattice, sites, counts, cs, vs, self.period,
                                           comm=self.comm, partitioned=True,
                                           c_threshold=self.ct, v_threshold=self.vt)
        phase = np.exp(2j*np.pi*(self.k @ cells.T))/np.sqrt(len(cells))
        self.orbitals = (phase[:, :, None, None]*self.c[:, None]).reshape(len(self.k), -1, self.c.shape[-1])
        self.groups = [tuple(index % self.period) for index in self.indices]
        self.repeat = repeat

    def apply(self, x, partner, occ, virt):
        """Rank-local projection of the signed exchange action on directed X."""
        self._prepare(partner)
        c, rows = self.orbitals, self.local
        dm = np.zeros((*self.period, rows.stop-rows.start, self.offsets[-1]), complex)
        for k, K in enumerate(partner):
            dm[self.groups[k]] += c[k, rows, occ].conj() @ x[k] @ c[K, :, virt].T

        # Hole on the left, electron on the right. Translation of the
        # right endpoint gives +kappa.T, hence ifftn (including 1/N_kappa).
        pairs = dict(split_blocks(np.fft.ifftn(dm, axes=(0, 1, 2)), self.offsets, self.rows))
        dm.fill(0.)
        for factor, part in ((1., np.real), (1j, np.imag)):
            h = self.exchange.apply_exchange({key: part(p) for key, p in pairs.items()})
            for (i, j, r), value in h.items():
                u = slice(self.offsets[i]-rows.start, self.offsets[i+1]-rows.start)
                v = slice(self.offsets[j], self.offsets[j+1])
                dm[tuple(r % self.period)][u, v] += factor*value
        h = np.fft.fftn(dm, axes=(0, 1, 2))
        return np.array([c[k, rows, occ].T @ h[self.groups[k]] @ c[K, :, virt].conj()
                         for k, K in enumerate(partner)])
