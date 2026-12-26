"""Local fields in the AO basis using native real Gint."""
import numpy as np


def vlocal(grid, field):
    """Project a real field at Gamma. A distributed integrator returns its local AO block."""
    return grid.local_matrix(field)


def density(grid, dm, *, symmetric=False, packed=False):
    """Contract a Gamma AO matrix (rank-local for distributed Gint), or packed real-space blocks."""
    if packed:
        return grid.cal_gint_rho(dm, symmetric=symmetric)
    return grid.density(dm, symmetric=symmetric)


def _ao_offsets(grid, offsets):
    if offsets is None:
        widths = {}
        for i, j, _, _, nr, nc in grid.block_layout:
            widths[i], widths[j] = nr, nc
        if sorted(widths) != list(range(len(widths))) or sum(widths.values()) != grid.nao:
            raise ValueError("Pass global AO offsets when the grid slice omits atoms")
        offsets = np.cumsum([0, *(widths[i] for i in range(len(widths)))])
    offsets = np.asarray(offsets)
    if (offsets.ndim != 1 or offsets.size < 2 or offsets.dtype.kind not in "iu"
            or offsets[0] != 0 or offsets[-1] != grid.nao or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("AO offsets must partition the grid's orbitals in atom order")
    return offsets


def _dvlocal_blocks(grid, field):
    """Integrate once and expose views of both orientations in native packed storage."""
    if not hasattr(grid, "cal_gint_dvlocal"):
        raise NotImplementedError("Matrix-valued dvlocal requires a native GridIntegrator with block_layout")
    packed = grid.cal_gint_dvlocal(field)
    return ((i, j, packed[:, start:start+nr*nc].reshape(3, nr, nc))
            for i, j, _, start, nr, nc in grid.block_layout)


def dvlocal(grid, field, offsets=None):
    """Return <mu|field|grad_r nu> at Gamma, shape (3,nao,nao), for a GridIntegrator.

    A grid slice contributes only its own quadrature points. If it omits atoms, pass
    global AO offsets in atom order. The native integral differentiates the ket at fixed field.
    """
    blocks = _dvlocal_blocks(grid, field)
    offsets = _ao_offsets(grid, offsets)
    result = np.zeros((3, grid.nao, grid.nao))
    for i, j, block in blocks:
        result[:, offsets[i]:offsets[i+1], offsets[j]:offsets[j+1]] += block
    return result


def gamma_local_derivatives(grid, ions, nao_per_atom):
    """Yield (atom, axis, dH_ion,loc) in Ry/Bohr, including field and both AO derivatives."""
    offsets = _ao_offsets(grid, np.cumsum([0, *nao_per_atom]))
    by_ket = [[] for _ in offsets[1:]]
    for i, j, block in _dvlocal_blocks(grid, ions.field):
        by_ket[j].append((slice(offsets[i], offsets[i+1]), block))
    for atom, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        for axis in range(3):
            dh = vlocal(grid, ions.derivative_field(atom, axis))
            for bra, block in by_ket[atom]:
                dh[bra, start:stop] -= block[axis]
                dh[start:stop, bra] -= block[axis].T
            yield atom, axis, dh


class BlochGridBlocks:
    """Dual Bloch transforms between AO matrices and the native Gint layout.

    Retain every image in Gint. Only the k sum is shared, and only within
    a directed atom pair with identical phases on the entire sampled mesh.
    """
    def __init__(self, grid, kpoints, offsets=None):
        self.offsets = _ao_offsets(grid, offsets)
        k = np.asarray(kpoints)
        if k.ndim != 2 or k.shape[1] != 3:
            raise ValueError("Expected (nk,3) k points")
        self.dim = (len(k), grid.nao, grid.nao)
        self.size = 0
        translations, classes, pairs = {}, {}, {}
        for i, j, r, start, n, m in grid.block_layout:
            if self.offsets[i+1]-self.offsets[i] != n or self.offsets[j+1]-self.offsets[j] != m:
                raise ValueError("AO offsets disagree with the native atom block")
            if r not in translations:
                # No mesh assumption or tolerance that could merge distinct phases.
                turns = np.remainder(k @ r, 1.)
                key = turns.tobytes()
                if key not in classes:
                    classes[key] = len(classes), np.exp(2j*np.pi*turns)
                translations[r] = classes[key]
            index, phase = translations[r]
            key = i, j, index
            if key not in pairs:
                pairs[key] = (slice(self.offsets[i], self.offsets[i+1]),
                              slice(self.offsets[j], self.offsets[j+1]), phase, [])
            self.size = start+n*m
            pairs[key][-1].append(slice(start, self.size))
        self.groups = list(pairs.values())

    def pack(self, dm, weights=None, *, real=False, pad=False):
        """Apply exp(-ik.R). Optional zero padding is for disjoint tile images."""
        if np.shape(dm) != self.dim or (weights is not None and np.shape(weights) != self.dim[:1]):
            raise ValueError("Expected density (nk,nao,nao) and weights (nk,)")
        packed = np.empty(self.size+int(pad), float if real else complex)
        if pad:
            packed[-1] = 0.
        for u, v, phase, images in self.groups:
            w = phase.conj() if weights is None else weights*phase.conj()
            block = np.einsum("k,kij->ij", w, dm[:, u, v]).ravel()
            if real:
                block = block.real
            for image in images:
                packed[image] = block
        return packed

    def fold(self, data):
        """Adjoint with exp(+ik.R). Sum the different image integrals first."""
        result = np.zeros(self.dim, complex)
        for u, v, phase, images in self.groups:
            block = data[images[0]]
            if len(images) > 1:
                block = block.copy()
                for image in images[1:]:
                    block += data[image]
            result[:, u, v] += phase[:, None, None]*block.reshape(u.stop-u.start, v.stop-v.start)
        return result


def pack_density(grid, dm, offsets=None, *, kpoints=None):
    """Pack a Gamma AO matrix or the real part of sum_k exp(-2 pi i k.R) P(k).

    The caller includes occupations and k weights. Both block orientations are retained.
    The resulting array can be reused by native rho and fvl on this grid.
    """
    dm = np.asarray(dm)
    if kpoints is not None:
        return BlochGridBlocks(grid, kpoints, offsets).pack(dm, real=True)
    offsets = _ao_offsets(grid, offsets)
    if dm.shape != (grid.nao, grid.nao) or np.iscomplexobj(dm):
        raise ValueError("Gamma packing requires a real (nao,nao) matrix")
    layout = grid.block_layout
    size = 0
    if layout:
        start, nr, nc = layout[-1][3:]
        size = start + nr*nc
    packed = np.empty(size)
    for i, j, _, start, nr, nc in layout:
        block = dm[offsets[i]:offsets[i+1], offsets[j]:offsets[j+1]]
        if block.shape != (nr, nc):
            raise ValueError("AO offsets disagree with the native atom block")
        packed[start:start+nr*nc].reshape(nr, nc)[:] = block
    return packed


def fvl(grid, field, dm, *, offsets=None, packed=False):
    """Native AO-basis force (natoms,3), twice the directed ket contraction.

    Pass a rank-local 2D Gamma DM to a distributed integrator (collective). On a
    GridIntegrator, supply a dense Gamma DM (optional global AO offsets) or set packed=True
    to reuse a real-space DM. Spin factors, occupations and k weights belong to the caller.
    """
    if packed:
        return grid.cal_gint_fvl(field, dm)
    if hasattr(grid, "basis_force"):
        return grid.basis_force(field, dm)
    return grid.cal_gint_fvl(field, pack_density(grid, dm, offsets))
