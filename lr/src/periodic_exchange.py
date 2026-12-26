"""Ground-state and finite-q exchange on a Gamma-centred BvK mesh."""
import numpy as np

from ao.ri import atom_rows, bvk_mesh, fit_periodic, ri_options, split_blocks


def spencer_integrals(g, repeat, rows, options, *, comm=None):
    """Primitive RI rows with a Spencer radius set by the BvK volume."""
    return fit_periodic(g.lattice, g.sites, g.species, g.orbital_files, repeat,
                        options, comm, rows=rows)[:2]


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
        self.weights = g.weights
        self.products = self.window = None

    def trim_products(self, max_bytes):
        """Drop a previous Q's half transforms if the new grid needs the space."""
        if self.products is not None and self.products.nbytes > max_bytes:
            self.products = None
        return self.products.nbytes if self.products is not None else 0

    def pair_products(self, occ, virt, max_bytes):
        """One primitive-cell RI half transform shared across Q and small irreps."""
        from ao.products import PairProducts

        window = slice(occ.start, virt.stop)
        if self.window != window:
            self.products = None
        if self.products is None:
            thresholds = dict(c_threshold=self.ct, v_threshold=self.vt)
            self.products = PairProducts.fit(self.lattice, self.sites, self.species, self.files,
                                             self.k, self.weights, self.counts, self.c[:, :, window],
                                             self.options, thresholds, self.comm, max_bytes)
            self.window = window
        return self.products

    def cell_repeat(self, partner):
        delta = self.indices[partner[0]] - self.indices[0]
        return self.mesh//np.gcd(self.mesh, delta)

    def _prepare(self, partner, sectors=None):
        from pylri import PeriodicRIExchange

        repeat = self.cell_repeat(partner)
        same = np.array_equal(repeat, self.repeat)
        if same and sectors == self._sectors:
            return
        # Keep one native context. A symmetry-adapted probe can change
        # sectors without changing the geometry or the fitted RI tensors.
        fit = self._fit if same else None
        self.exchange = self.orbitals = self.repeat = self._fit = None
        self.period = self.mesh//repeat
        cells = np.indices(repeat).reshape(3, -1).T
        lattice = repeat[:, None]*self.lattice
        sites = (self.sites + (cells @ self.lattice)[:, None]).reshape(-1, 3)
        counts = self.counts*len(cells)
        self.offsets = np.cumsum([0, *counts])
        self.rows = atom_rows(len(sites), self.comm)
        self.local = slice(self.offsets[self.rows.start], self.offsets[self.rows.stop])
        # The remaining mesh times this cell still gives the full Spencer volume.
        if fit is None:
            fit = fit_periodic(lattice, sites, self.species*len(cells), self.files,
                               self.period, self.options, self.comm)[:2]
        self.exchange = PeriodicRIExchange(lattice, sites, counts, *fit, self.period,
                                           comm=self.comm, partitioned=True, sectors=sectors,
                                           c_threshold=self.ct, v_threshold=self.vt)
        self._sectors = sectors
        self._fit = fit if sectors is not None else None
        phase = np.exp(2j*np.pi*(self.k @ cells.T))/np.sqrt(len(cells))
        self.orbitals = (phase[:, :, None, None]*self.c[:, None]).reshape(len(self.k), -1, self.c.shape[-1])
        self.groups = [tuple(index % self.period) for index in self.indices]
        self.repeat = repeat

    def _density(self, x, partner, occ, virt):
        c, rows = self.orbitals, self.local
        dm = np.zeros((*self.period, rows.stop-rows.start, self.offsets[-1]), complex)
        for k, K in enumerate(partner):
            dm[self.groups[k]] += c[k, rows, occ].conj() @ x[k] @ c[K, :, virt].T

        # Hole on the left, electron on the right. Translation of the
        # right endpoint gives +kappa.T, hence ifftn (including 1/N_kappa).
        return dict(split_blocks(np.fft.ifftn(dm, axes=(0, 1, 2)), self.offsets, self.rows))

    def _contract(self, pairs):
        for factor, part in ((1., np.real), (1j, np.imag)):
            h = self.exchange.apply_exchange({key: part(p) for key, p in pairs.items()})
            for (i, j, r), value in h.items():
                yield (i, j, tuple(r % self.period)), factor*value

    def _project(self, blocks, partner, occ, virt, count):
        c, rows = self.orbitals, self.local
        dm = np.zeros((count, *self.period, rows.stop-rows.start, self.offsets[-1]), complex)
        for (i, j, r), value in blocks:
            u = slice(self.offsets[i]-rows.start, self.offsets[i+1]-rows.start)
            v = slice(self.offsets[j], self.offsets[j+1])
            dm[(slice(None), *r, u, v)] += value
        h = np.fft.fftn(dm, axes=(1, 2, 3))
        return np.stack([c[k, rows, occ].T @ h[(slice(None), *self.groups[k])] @ c[K, :, virt].conj()
                         for k, K in enumerate(partner)], axis=1)

    def apply(self, x, partner, occ, virt):
        """Rank-local projection of the signed exchange action on directed X."""
        self._prepare(partner)
        pairs = self._density(x, partner, occ, virt)
        return self._project(self._contract(pairs), partner, occ, virt, 1)[0]

    def reduced(self, vectors, partner, occ, virt, stars, actions):
        """Full directed input per column, with selected output sectors only."""
        self._prepare(partner, stars.sectors)
        representatives = {}
        for column, x in enumerate(vectors):
            pairs = self._density(x, partner, occ, virt)
            for key, value in self._contract(pairs):
                if key not in representatives:
                    representatives[key] = np.zeros((len(vectors), *value.shape), complex)
                representatives[key][column] += value
        count = next(iter(actions.values())).shape[1]
        return self._project(stars.restore(representatives, actions), partner, occ, virt, count)
