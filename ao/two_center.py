"""Native two-center integrals in the ABACUS cell-phase convention, with positions in Bohr."""
from weakref import finalize

import numpy as np

from periodic.images import image_displacements, image_phases
from .spinor import build_spinor_projectors, spin_diagonal, spin_trace


def _radial_mesh(*collections):
    from pyabacus.ModuleBase import SphericalBesselTransformer

    radius = max(radial.rcut_max() for radial in collections)
    cutoff = 2 * radius
    nr = int(radius / 0.01) + 1
    transformer = SphericalBesselTransformer()
    for radial in collections:
        radial.set_transformer(transformer)
        radial.set_uniform_grid(True, nr, cutoff, "i", True)
    return nr, cutoff


def _table(bra, ket, operator, mesh, **options):
    from pyabacus.ModuleNAO import TwoCenterIntegrator

    table = TwoCenterIntegrator()
    table.tabulate(bra, ket, operator, *mesh, **options)
    return table


def _close_tables(cache):
    for table in cache.values():
        table.close()
    cache.clear()


class TwoCenter:
    """With comm, first access to each shared table and close() are collective."""
    def __init__(self, basis, upf=None, *, spinor=False, comm=None):
        from pyabacus.ModuleNAO import RadialCollection, shared_tables_available

        self._comm = comm if shared_tables_available and comm is not None and comm.size > 1 else None
        self._cache = {}
        if self._comm is not None:
            # Release long-lived QED tables before mpi4py finalizes MPI.
            finalize(self, _close_tables, self._cache)

        self.basis = basis
        self.spinor = spinor
        self.beta = RadialCollection() if upf is not None else None
        if spinor:
            if upf is None:
                raise ValueError("Spinor tables require pseudopotentials")
            self.info = build_spinor_projectors(self.beta, upf)
        else:
            self.info = self.beta.build_projectors(upf) if self.beta is not None else []
        self._mesh = _radial_mesh(basis, self.beta) if self.beta is not None else _radial_mesh(basis)
        self.orbitals = [basis.orbital_indices(it) for it in range(basis.ntype)]
        self.projector_channels = [self.beta.orbital_indices(it) for it in range(len(self.info))]

    @classmethod
    def for_position(cls, basis, upf=None, *, lcao_ecut, lcao_dk=.01, lcao_dr=.01, comm=None):
        """Use a fresh basis with the extended k mesh of ABACUS PosOpBasis.

        Both the first moment and its origin correction use this quadrature.
        Keep the ordinary SCF tables separate for S, T and the momentum integral.
        """
        if min(lcao_ecut, lcao_dk, lcao_dr) <= 0:
            raise ValueError("Position integral mesh parameters must be positive")
        tables = cls(basis, upf, comm=comm)
        kmax = (2 if lcao_ecut < 20 else 1)*np.sqrt(lcao_ecut)
        nk = 4*((int(kmax/lcao_dk)+4) | 1) + 1
        for radial in (tables.basis, tables.beta):
            if radial is not None:
                radial.set_uniform_grid(False, nk, (nk-1)*lcao_dk, "t", False)
        nr = int(np.ceil(tables._mesh[1]/lcao_dr)) + 1
        tables._mesh = (nr, (nr-1)*lcao_dr)
        return tables

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        _close_tables(self._cache)

    def _integral(self, name, ket, op="S", **options):
        if name not in self._cache:
            self._cache[name] = _table(self.basis, ket, op, self._mesh, comm=self._comm, **options)
        return self._cache[name]

    def plane_wave_table(self, magnitude, lmax):
        """Retain only the last radial table, shared by all directions of a shell."""
        key = (magnitude, lmax)
        if "wave" in self._cache and self._wave_key != key:
            self._cache.pop("wave").close()
        self._wave_key = key
        return self._integral("wave", self.basis, plane_wave=key)

    @property
    def s(self):
        return self._integral("s", self.basis)

    @property
    def t(self):
        return self._integral("t", self.basis, "T")

    @property
    def b(self):
        if self.beta is None:
            raise ValueError("AO–projector integrals require UPFs")
        return self._integral("b", self.beta)

    @property
    def position(self):
        from .position import PositionIntegrals
        return PositionIntegrals(self)


def bloch_block(table, bra, ket, displacements, phases, *, gradients=True, hessians=False):
    """Fold a native atom pair. The derivative acts on the ket centre at fixed bra."""
    if hessians:
        values, grad, hess = table.calculate_batch(bra, ket, displacements, cal_hess=True)
        # Same symmetric component order as the native Gint ket Hessian.
        hess = hess[..., (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]
        if phases is None:
            phases = np.ones((1, len(displacements)))
        return (np.einsum("kr,rij->kij", phases, values),
                np.einsum("kr,rija->kaij", phases, grad),
                np.einsum("kr,rija->kaij", phases, hess))
    values, grad = table.calculate_batch(bra, ket, displacements, cal_grad=gradients)
    if phases is None:
        return (values.sum(axis=0, keepdims=True),
                grad.sum(axis=0).transpose(2, 0, 1)[None] if gradients else None)
    return (np.einsum("kr,rij->kij", phases, values),
            np.einsum("kr,rija->kaij", phases, grad) if gradients else None)


def _atom_slices(offsets):
    return [slice(start, stop) for start, stop in zip(offsets[:-1], offsets[1:])]


def _ao_blocks(basis, lattice, sites, species, kpoints, channels, slices, *, rank=0, size=1):
    sites = np.asarray(sites)
    for i, bra in enumerate(channels):
        for j, ket in enumerate(channels):
            if (i*len(channels)+j) % size != rank:
                continue
            reach = basis.rcut_max(species[i]) + basis.rcut_max(species[j])
            r, phase = image_phases(lattice, sites[j] - sites[i], reach, kpoints)
            yield slices[i], slices[j], (bra, ket, r, phase)


def cross_integrals(t, lattice, bra_sites, ket_sites, species, kpoints, tables, atoms):
    """AO columns on selected ket centres, with independently movable bra and ket."""
    atoms = tuple(atoms)
    offsets = np.cumsum([0]+[len(t.orbitals[it]) for it in species])
    cols = np.concatenate([np.arange(offsets[j], offsets[j+1]) for j in atoms])
    out = np.empty((len(tables), len(kpoints), offsets[-1], len(cols)), complex)
    start = 0
    for j in atoms:
        jt = species[j]
        stop = start+len(t.orbitals[jt])
        for i, it in enumerate(species):
            reach = t.basis.rcut_max(it)+t.basis.rcut_max(jt)
            r, phase = image_phases(lattice, ket_sites[j]-bra_sites[i], reach, kpoints)
            for data, table in zip(out, tables):
                block, _ = bloch_block(table, t.orbitals[it], t.orbitals[jt], r, phase, gradients=False)
                data[:, offsets[i]:offsets[i+1], start:stop] = block
        start = stop
    return cols, out


def cross_overlap(tables, lattice, bra_sites, ket_sites, species, kpoints):
    """Ordered <AO(old)|AO(new)> at each k, without same-geometry symmetrization."""
    _, (s,) = cross_integrals(tables, lattice, bra_sites, ket_sites, species, kpoints,
                             [tables.s], range(len(species)))
    return s


def overlap_matrices(basis, lattice, sites, species, kpoints, *, ket_center_derivative=False, hessians=False):
    """Return S(k), optionally paired with <mu,k|d/d(tau_nu) nu,k> of shape (nk,3,nao,nao).

    With hessians=True return S, dS and the six ket Hessians in xx,xy,xz,yy,yz,zz order.
    The bra is fixed, including for two orbitals on the same atom. The corresponding
    spatial gradient carries the opposite sign. Only the overlap is tabulated. Supply
    a separate radial collection if Gint still needs to initialize its orbital mesh.
    """
    mesh = _radial_mesh(basis)
    table = _table(basis, basis, "S", mesh)
    channels = [basis.orbital_indices(it) for it in species]
    slices = _atom_slices(np.cumsum([0, *map(len, channels)]))
    nk, nao = len(kpoints), slices[-1].stop
    overlap = np.empty((nk, nao, nao), complex)
    ket_center_derivative = ket_center_derivative or hessians
    derivative = np.empty((nk, 3, nao, nao), complex) if ket_center_derivative else None
    if hessians:
        second = np.empty((nk, 6, nao, nao), complex)
    for u, v, args in _ao_blocks(basis, lattice, sites, species, kpoints, channels, slices):
        data = bloch_block(table, *args, gradients=ket_center_derivative, hessians=hessians)
        overlap[:, u, v] = data[0]
        if ket_center_derivative:
            derivative[:, :, u, v] = data[1]
        if hessians:
            second[:, :, u, v] = data[2]
    if hessians:
        return overlap, derivative, second
    return (overlap, derivative) if ket_center_derivative else overlap


def _projector_blocks(tables, lattice, sites, species, kpoints, selected, nao, *, gradients=True,
                      projector_sites=None, hessians=False):
    """Yield B=<AO|beta>, its projector-centre derivative and coupling for each atom.

    selected maps each atom's requested channels onto the AO axis of B. At real Gamma
    only the union of this rank's rows and columns is needed, even for long-range KB blocks.
    """
    sites = np.asarray(sites)
    centres = sites if projector_sites is None else np.asarray(projector_sites)
    nk, dtype = (1, float) if kpoints is None else (len(kpoints), complex)
    for j, jt in enumerate(species):
        data = tables.info[jt]
        nch = len(tables.projector_channels[jt])
        b = np.zeros((nk, nao, nch), dtype)
        db = np.zeros((nk, 3, nao, nch), dtype) if gradients else None
        if hessians:
            ddb = np.zeros((nk, 6, nao, nch), dtype)
        for i, (u, bra) in enumerate(selected):
            if not len(bra) or not nch:
                continue
            reach = tables.basis.rcut_max(species[i]) + tables.beta.rcut_max(jt)
            r, phase = image_phases(lattice, centres[j] - sites[i], reach, kpoints)
            blocks = bloch_block(tables.b, bra, tables.projector_channels[jt], r, phase,
                                 gradients=gradients, hessians=hessians)
            b[:, u], grad = blocks[:2]
            if hessians:
                ddb[:, :, u] = blocks[2]
            if gradients:
                db[:, :, u] = grad
        entry = b, db, np.asarray(data.coupling)
        yield (*entry, ddb) if hessians else entry


def _kb_matrix(b, coupling):
    return b @ coupling @ b.conj().swapaxes(-2, -1)


def nonlocal_matrices(tables, lattice, sites, species, kpoints, *, projector_sites=None):
    """Build Vnl(k) in Ry. The projector centres can move independently of the AOs."""
    channels = [tables.orbitals[it] for it in species]
    offsets = np.cumsum([0, *map(len, channels)])
    selected = list(zip(_atom_slices(offsets), channels))
    dim = offsets[-1]*(2 if tables.spinor else 1)
    matrix = np.zeros((len(kpoints), dim, dim), complex)
    for b, _, coupling in _projector_blocks(tables, lattice, sites, species, kpoints, selected, offsets[-1],
                                           gradients=False, projector_sites=projector_sites):
        matrix += _kb_matrix(spin_diagonal(b) if tables.spinor else b, coupling)
    return matrix


def two_center_force(tables, lattice, sites, species, kpoints, p, w):
    """Contract Tr[W dS - P d(T+Vnl)] in Ry/Bohr for Hermitian, k-weighted matrices.

    P and W have shape (nk, nao, nao), with doubled spin-major axes for
    spinor tables; either may be None when streaming the charge and energy
    terms sequentially. Accumulate opposite centre forces without constructing
    a stack of atomic derivatives.
    """
    if p is None and w is None:
        raise ValueError("Supply at least one of the density or energy-density matrices")
    channels = [tables.orbitals[it] for it in species]
    offsets = np.cumsum([0, *map(len, channels)])
    slices = _atom_slices(offsets)
    dim = offsets[-1]*(2 if tables.spinor else 1)
    shape = (len(kpoints), dim, dim)
    if (p is not None and p.shape != shape) or (w is not None and w.shape != shape):
        raise ValueError(f"Expected density and energy-density matrices of shape {shape}")
    force = np.zeros((len(sites), 3))
    terms = []
    if w is not None:
        terms.append((tables.s, spin_trace(w) if tables.spinor else w, 1))
    if p is not None:
        terms.append((tables.t, spin_trace(p) if tables.spinor else p, -1))
    for i, bra in enumerate(channels):
        for j in range(i+1, len(sites)):
            reach = tables.basis.rcut_max(species[i]) + tables.basis.rcut_max(species[j])
            r, phase = image_phases(lattice, sites[j]-sites[i], reach, kpoints)
            if not len(r):
                continue
            # The reversed AO pair contributes the complex conjugate.
            for table, dm, sign in terms:
                _, grad = bloch_block(table, bra, channels[j], r, phase)
                pair = 2*sign*np.einsum("kaij,kji->a", grad, dm[:, slices[j], slices[i]]).real
                force[j] += pair
                force[i] -= pair

    if p is not None:
        selected = list(zip(slices, channels))
        blocks = _projector_blocks(tables, lattice, sites, species, kpoints, selected, offsets[-1])
        for j, (b, db, coupling) in enumerate(blocks):
            # dB is with respect to the beta centre. Moving the AO instead
            # changes its sign. The adjoint term doubles the real part.
            # Keep spin coherences through the product with D. Only dB is spin diagonal.
            factor = spin_trace(p @ spin_diagonal(b) @ coupling) if tables.spinor else p @ b @ coupling
            rows = 2*np.einsum("kaip,kip->ia", db, factor.conj()).real
            for i, u in enumerate(slices):
                if i != j:
                    pair = rows[u].sum(axis=0)
                    force[i] += pair
                    force[j] -= pair
    return force


class BlochIntegrals:
    """Cache S, T and AO–projector factors at each k for arbitrary pairs (K,k).

    ds and dt are unmasked ket-centre derivatives, the negative of the spatial gradient.
    For spinors the AO labels, gradients and projector overlaps stay spatial.
    S, T and the returned operators have spin-major rows and columns.
    """
    def __init__(self, tables, lattice, sites, species, kpoints, *, hessians=False):
        self.spinor = tables.spinor
        channels = [tables.orbitals[it] for it in species]
        self.offsets = np.cumsum([0, *map(len, channels)])
        self.slices = _atom_slices(self.offsets)
        self.atoms = np.repeat(np.arange(len(sites)), list(map(len, channels)))
        nk, nao = len(kpoints), len(self.atoms)
        self.s = np.empty((nk, nao, nao), complex)
        self.t = np.empty_like(self.s)
        self.ds = np.empty((nk, 3, nao, nao), complex)
        self.dt = np.empty_like(self.ds)
        if hessians:
            self.dds = np.empty((nk, 6, nao, nao), complex)
            self.ddt = np.empty_like(self.dds)
        for u, v, args in _ao_blocks(tables.basis, lattice, sites, species, kpoints, channels, self.slices):
            for table, val, grad, hess in ((tables.s, self.s, self.ds, self.dds if hessians else None),
                                           (tables.t, self.t, self.dt, self.ddt if hessians else None)):
                data = bloch_block(table, *args, hessians=hessians)
                val[:, u, v], grad[:, :, u, v] = data[:2]
                if hessians:
                    hess[:, :, u, v] = data[2]
        self.s, self.t = self.lift(self.s), self.lift(self.t)
        selected = list(zip(self.slices, channels))
        self.projectors = []
        if hessians:
            self.ddb = []
        for data in _projector_blocks(tables, lattice, sites, species, kpoints, selected, nao, hessians=hessians):
            self.projectors.append(data[:3])
            if hessians:
                self.ddb.append(data[3])

    def lift(self, matrix):
        """Represent a spin-independent matrix in the same basis as S and T."""
        return spin_diagonal(matrix) if self.spinor else matrix

    def nonlocal_matrix(self, k):
        """Return the ionic AO matrix Vnl(k) = sum_a B_a(k) D_a B_a(k)^H, in Ry."""
        matrix = np.zeros_like(self.s[k])
        for b, _, coupling in self.projectors:
            matrix += _kb_matrix(self.lift(b[k]), coupling)
        return matrix

    def derivative(self, k, K, atom, axis):
        """Return moving dS, moving d(T+Vnl), and fixed-AO dVnl, with bra K and ket k."""
        mask = self.atoms == atom
        def moving(grad):
            return self.lift(grad[K, axis]*mask[None, :] - grad[k, axis]*mask[:, None])
        ds = moving(self.ds)
        core = moving(self.dt)
        fixed = np.zeros_like(ds)
        if self.spinor:
            mask = np.tile(mask, 2)
        for j, (b, db, coupling) in enumerate(self.projectors):
            # Only the displaced projector needs all AO rows. For every
            # other centre the moving AO rows suffice, even for spinor D.
            rows = slice(None) if j == atom else self.slices[atom]
            dk = self.lift(db[k, axis, rows]) @ coupling
            bk = self.lift(b[k])
            if K == k:
                dK, bK = dk, bk
            else:
                dK = self.lift(db[K, axis, rows]) @ coupling
                bK = self.lift(b[K])
            if j == atom:
                left = dK @ bk.conj().T
                fixed = left + (left.conj().T if K == k else bK @ dk.conj().T)
                if K == k:
                    core[mask, :] -= left[mask]
                    core[:, mask] -= left[mask].conj().T
                    continue
                dk, dK = dk[mask], dK[mask]
            left = dk @ bk.conj().T
            core[mask, :] -= left
            core[:, mask] -= left.conj().T if K == k else bK @ dK.conj().T
        return ds, core + fixed, fixed


def two_center_derivatives(basis, projectors, lattice, sites, species, layout, rows=None, cols=None, *, tables=None):
    """Return real Gamma S, atomic dS, dT, dVnl and global AO offsets for the requested axes.

    layout supplies the AO–AO image list. AO–projector images use their own radial cutoffs.
    """
    if tables is None:
        tables = TwoCenter(basis, projectors)
    channels = [tables.orbitals[it] for it in species]
    offsets = np.cumsum([0, *map(len, channels)])
    if rows is None and cols is None:
        rows = cols = np.arange(offsets[-1])
    elif rows is None or cols is None:
        raise ValueError("specify both local AO axes")
    def ao_axis(indices):
        axis = np.asarray(indices)
        if axis.ndim != 1 or (axis.size and
                (axis.dtype.kind not in "iu" or axis.min() < 0 or axis.max() >= offsets[-1])):
            raise ValueError("Local AO axes must contain global integer orbital indices")
        return axis.astype(np.intp, copy=False)

    rows, cols = ao_axis(rows), ao_axis(cols)
    shape = (len(rows), len(cols))
    overlap = np.zeros(shape)
    ds = np.zeros((len(sites), 3, *shape))
    dt = np.zeros_like(ds)
    dvnl = np.zeros_like(ds)

    def local_channels(indices):
        result = []
        for i, orbitals in enumerate(channels):
            local = np.flatnonzero((offsets[i] <= indices) & (indices < offsets[i+1]))
            result.append((local, orbitals[indices[local]-offsets[i]]))
        return result

    row_channels = local_channels(rows)
    col_channels = local_channels(cols)
    images = {}
    for block in layout:
        i, j, translation = block[:3]
        images.setdefault((i, j), []).append(translation)
    for (i, j), shifts in images.items():
        u, bra = row_channels[i]
        v, ket = col_channels[j]
        if not len(u) or not len(v):
            continue
        r = sites[j] + np.asarray(shifts) @ lattice - sites[i]
        values, grad_s = bloch_block(tables.s, bra, ket, r, None, gradients=(i != j))
        overlap[np.ix_(u, v)] = values[0]
        if i != j:
            _, grad_t = bloch_block(tables.t, bra, ket, r, None)
            for derivative, tensor in ((grad_s[0], ds), (grad_t[0], dt)):
                tensor[i][:, u[:, None], v] -= derivative
                tensor[j][:, u[:, None], v] += derivative

    axes = np.union1d(rows, cols)
    row = np.searchsorted(axes, rows)
    col = np.searchsorted(axes, cols)
    same_axes = np.array_equal(row, col)
    factors = _projector_blocks(tables, lattice, sites, species, None, local_channels(axes), len(axes))
    for centre, (b, db, coupling) in enumerate(factors):
        b, db = b[0], db[0]
        left = db[:, row] @ coupling @ b[col].T
        right = left.swapaxes(1, 2) if same_axes else b[row] @ coupling @ db[:, col].swapaxes(1, 2)
        dvnl[centre] += left + right
        for atom, ((u, _), (v, _)) in enumerate(zip(row_channels, col_channels)):
            dvnl[atom][:, u, :] -= left[:, u, :]
            dvnl[atom][:, :, v] -= right[:, :, v]
    return overlap, ds, dt, dvnl, offsets


def plane_wave_matrices(tables, lattice, sites, species, kpoints, q, lmax, *,
                        polarization=None, rank=0, size=1):
    """Local AO blocks of exp(i q.r) or its symmetrized momentum along polarization.

    q is the full (unfolded) transfer in reciprocal fractions. Each rank
    handles a disjoint set of ordered atom pairs. Sum contributions once.
    """
    reciprocal = 2*np.pi*np.linalg.inv(lattice).T
    wave = np.asarray(q) @ reciprocal
    k_cart = np.asarray(kpoints) @ reciprocal
    table = tables.plane_wave_table(np.linalg.norm(wave), lmax)
    channels = [tables.orbitals[it] for it in species]
    offsets = np.cumsum([0, *map(len, channels)])
    slices = _atom_slices(offsets)
    result = np.zeros((len(kpoints), offsets[-1], offsets[-1]), complex)
    # Each ordered pair contributes half to both orientations, including diagonal pairs.
    sites = np.asarray(sites)
    for pair in range(rank, len(species)**2, size):
        i, j = divmod(pair, len(species))
        reach = tables.basis.rcut_max(species[i]) + tables.basis.rcut_max(species[j])
        images, _ = image_displacements(lattice, sites[j]-sites[i], reach)
        if not len(images):
            continue
        forward, reverse = table.plane_wave_bloch_batch(
            channels[i], channels[j], images @ lattice, k_cart, wave,
            bra_center=sites[i], ket_center=sites[j], polarization=polarization)
        result[:, slices[i], slices[j]] += forward
        result[:, slices[j], slices[i]] += reverse
    return result
