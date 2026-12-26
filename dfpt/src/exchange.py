"""Closed-shell, static full-range Fock response in a commensurate cell."""
from functools import cached_property

import numpy as np

from ao import fold_blocks
from periodic.mesh import bvk_mesh
from ri.integrals import density_blocks, fit_periodic
from ri.low_rank import Factors, RIBlocks, exchange_matrix, factor_density
from ri.products import PairProducts
from symbasis.force_orbits import BondOrbits, derivative_pairs, displacement_line, project_derivative, ri_operations
from .phonons import Supercell
from .symmetry import cell_operations


def _screen(blocks, threshold):
    """Screen folded tensors before forming the directional derivatives."""
    return {key: value for key, value in blocks.items() if np.max(abs(value)) > threshold}


class Fock:
    """Unweighted, spin-summed P(k) in, alpha K[P/2] in Ry out."""
    def __init__(self, g, lattice, sites, species, k, *, derivatives=False, low_rank_exchange="off"):
        self.alpha, self.lattice, self.sites, self.k = g.alpha, lattice, sites, k
        self.offsets = np.cumsum([0]+[len(g.tables.orbitals[it]) for it in species])
        self.period = bvk_mesh(k, np.full(len(k), 1/len(k)))
        self.rows = range(len(sites))
        cs, vs, dc, dv, self.auxiliary = fit_periodic(
            lattice, sites, species, g.orbitals, self.period, g.ri, None,
            derivatives=derivatives, rows=self.rows, return_auxiliary=True)
        inp = g.exchange_input
        ct, vt = float(inp["exx_c_threshold"]), float(inp["exx_v_threshold"])
        self.c = _screen(cs, ct)
        self.v = _screen(vs, vt)
        self.low_rank = low_rank_exchange
        if derivatives:
            self.screened = any((ct, vt, float(inp.get("exx_c_grad_threshold", ct)),
                                 float(inp.get("exx_v_grad_threshold", vt))))
            self.dc = [_screen(d, float(inp.get("exx_c_grad_threshold", ct))) for d in dc]
            self.dv = [_screen(d, float(inp.get("exx_v_grad_threshold", vt))) for d in dv]

    @cached_property
    def ri(self):
        return self._operator(self.c, self.v)

    def _blocks(self, gradients=None):
        return RIBlocks(self.period, self.k, np.diff(self.offsets), self.c, self.v,
                        gradients, auxiliary=self.auxiliary)

    @cached_property
    def products(self):
        return self._blocks().products()

    def _operator(self, c, v, *, sectors=None):
        from pylri import PeriodicRIExchange
        # A derivative partition can be empty by symmetry (e.g. transverse
        # derivatives of s-only orbitals in a linear molecule).
        return PeriodicRIExchange(self.lattice, self.sites, np.diff(self.offsets), c, v, self.period,
                                  partitioned=True, sectors=sectors)

    def _density(self, p):
        return dict(density_blocks(p/2, self.k, self.period, self.offsets, self.rows))

    def _contract(self, ri, blocks):
        return self.alpha*fold_blocks(ri.apply_exchange(blocks), self.lattice, self.k, self.offsets)

    def apply(self, p, *, hermitian=False):
        # GMRES probes are complex and need not obey Hermiticity or time reversal.
        if self.low_rank == "all":
            return .5*self.alpha*exchange_matrix(self.products, factor_density(p, hermitian=hermitian))
        d = self._density(p)
        h = self._contract(self.ri, {k: x.real for k, x in d.items()})
        if any(x.imag.any() for x in d.values()):
            h += 1j*self._contract(self.ri, {k: x.imag for k, x in d.items()})
        return h

    def _real_density(self, p):
        d = self._density(p)
        if any(np.max(abs(x.imag)) > 1e-7 for x in d.values()):
            raise ValueError("Static PBE0 DFPT needs a time-reversal invariant real-space density")
        return {key: x.real for key, x in d.items()}

    def force(self, p, *, operations=()):
        bonds = BondOrbits(operations, self.screened)
        if self.low_rank != "off" or bonds.weights is not None:
            # The displaced geometry and density are used once. Keep only
            # the signed range of P+h*dP, without projecting onto the GS group.
            force = self._blocks((self.dc, self.dv)).force(p, bonds=bonds.weights)
            return .25*self.alpha*bonds.restore(force)
        self.ri.set_derivatives(self.dc, self.dv)
        return 2*self.alpha*self.ri.exchange_force(self._real_density(p))

    def derivative(self, p, u, axis):
        """Exact directional derivative at fixed P, for a real displacement."""
        def tangent(gradient):
            return {(i, j, r): (u[j]-u[i])*x for (i, j, r), x in gradient[axis].items()
                    if u[j] != u[i]}

        dc, dv = tangent(self.dc), tangent(self.dv)
        if self.low_rank == "all":
            # A directional derivative need not contain on-site C blocks.
            # Keep the auxiliary layout of the unperturbed operator.
            products = self.products
            aux = [s.stop-s.start for s in products.aux]
            deriv = PairProducts(self.period, self.k, np.diff(self.offsets), aux, None,
                                 dc, dv, None, None)
            return .5*self.alpha*exchange_matrix(products, factor_density(p), tangent=deriv)
        d = self._real_density(p)
        result = np.zeros_like(p, dtype=complex)
        # The contraction is quadratic in C and linear in V. Polarization
        # gives both dC terms exactly, without a displacement step or refit.
        if dc:
            for sign in (1, -1):
                c = self.c.copy()
                for key, value in dc.items():
                    c[key] = c.get(key, 0.) + sign*value
                result += sign*.5*self._contract(self._operator(c, self.v), d)
        if dv:
            result += self._contract(self._operator(self.c, dv), d)
        return result


class ExchangeSectors:
    """Orbits of cell blocks for one displacement, including its translation character."""
    def __init__(self, wave, cell, atom, axis):
        self.period = cell.exx.period
        actions = {}
        for action in cell_operations(wave, cell, atom, axis, self.period):
            actions.setdefault(id(action.primitive), []).append(action)
        if not actions:
            raise ValueError("No compatible action for exchange reduction")
        nat = len(cell.sites)
        self.orbits = {}
        seen = set()
        for i, j, *r in np.ndindex(nat, nat, *self.period):
            key = (i, j, tuple(r))
            if key in seen:
                continue
            images = []
            for copies in actions.values():
                rot = copies[0].primitive.rotations
                translations = []
                for action in copies:
                    a, b = action.perm[i], action.perm[j]
                    shift = action.w @ r + action.shift[j] - action.shift[i]
                    translations.append(((a, b, tuple(shift % self.period)), action.character, False))
                    if wave.real_gmres:
                        translations.append(((b, a, tuple(-shift % self.period)), action.character, True))
                images.append((rot[i % len(rot)], rot[j % len(rot)], translations))
            targets = {target for _, _, copies in images for target, _, _ in copies}
            if key not in targets or not targets.isdisjoint(seen):
                raise ValueError("Inconsistent DFPT exchange orbits")
            seen.update(targets)
            self.orbits[key] = images

    def project(self, blocks):
        """Average arbitrary Krylov probes into the displacement symmetry subspace."""
        representatives = {}
        for key, images in self.orbits.items():
            value = np.zeros_like(blocks[key])
            count = 0
            for left, right, copies in images:
                # Keep stabilizer multiplicities when averaging a general probe.
                combined = np.zeros_like(value)
                for target, character, transpose in copies:
                    block = blocks[target]
                    combined += character*(block.T if transpose else block)
                value += left.conj().T @ combined @ right
                count += len(copies)
            representatives[key] = value/count
        return self.restore(representatives)

    def restore(self, blocks):
        # LibRI can return nearest-image translations outside the residue box.
        result = {}
        for (i, j, r), block in blocks.items():
            images = self.orbits[i, j, tuple(np.remainder(r, self.period))]
            for left, right, copies in images:
                value = None
                for target, character, transpose in copies:
                    if target not in result:
                        if value is None:
                            value = left @ block @ right.T
                        # U dP U† = character * dP, so restore with its inverse.
                        result[target] = np.conj(character)*(value.T if transpose else value)
        return result


class ExchangeResponse(Supercell):
    """Only expand the phonon period. The remaining k mesh stays in LibRI."""
    def __init__(self, wave):
        g = wave.g
        indices = np.rint(g.period*wave.q).astype(int)
        super().__init__(g, g.period//np.gcd(g.period, indices))
        self.partner = wave.partner
        self.exx = Fock(g, self.lattice, self.sites, self.species, self.super_k, derivatives=True,
                         low_rank_exchange=wave.low_rank_exchange)
        # Supercell.fold includes the supercell k weight. LibRI takes unweighted P.
        self.operations = ri_operations(wave.derivative_operations, self.exx.screened)
        self.pair_counts = {}
        self.q = wave.q
        if not self.operations:
            self.p = len(self.super_k)*self.fold(g.p, np.arange(len(g.k)))
        self.cosine = np.cos(2*np.pi*(self.cells @ wave.q))
        self.scale = 1 if np.all(self.repeat <= 2) else 2
        self.dual = np.linalg.solve(g.ints.s, g.fock)

    def induced(self, dp):
        if self.exx.low_rank == "all":
            # Keep the directed (k+q,k) density in the primitive cell. Folding
            # every GMRES probe would multiply both AO dimensions by Ncell.
            f = factor_density(dp, hermitian=False)
            return .5*self.exx.alpha*exchange_matrix(self._ao_products, f, partner=self.partner)
        p = len(self.super_k)*self.fold(dp, self.partner)
        return self.unfold(self.exx.apply(p), self.partner)

    @cached_property
    def _ao_products(self):
        if len(self.cells) == 1:
            return self.exx.products
        return self.primitive_products(None, np.inf)

    def primitive_products(self, frame, max_bytes):
        """Reuse the screened supercell fit for AO or KS screening at any q."""
        g = self.g
        labels = self.exx.auxiliary
        return PairProducts.from_blocks(
            g.period, g.k, np.diff(g.ints.offsets), frame,
            self.primitive_blocks(self.exx.c), self.primitive_blocks(self.exx.v),
            max_bytes, auxiliary=None if labels is None else labels[:len(g.sites)])

    def primitive_blocks(self, blocks):
        """View the first primitive rows of a screened C or V on the full BvK mesh."""
        nat = len(self.g.sites)
        if len(self.cells) == 1:
            return blocks
        out = {}
        for (i, b, r), tensor in blocks.items():
            if i < nat:
                cell, j = divmod(b, nat)
                # R_prim = cell inside the q supercell + repeat * R_super.
                out[i, j, tuple(self.cells[cell]+self.repeat*r)] = tensor
        return out

    def real_induced(self, dp):
        """For real-space GMRES only. The folded single-spin input is real by construction."""
        if self.exx.low_rank == "all":
            return self.induced(dp)
        p = len(self.super_k)*self.fold(dp, self.partner)
        h = self.exx._contract(self.exx.ri, self.exx._real_density(p))
        return self.unfold(h, self.partner)

    def reduced_action(self, wave, atom, axis):
        """Select native output blocks only for the induced exchange."""
        stars = ExchangeSectors(wave, self, atom, axis)
        f = self.exx
        ri = f._operator(f.c, f.v, sectors=stars.orbits.keys())

        def apply(dp):
            p = len(self.super_k)*self.fold(dp, self.partner)
            if wave.real_gmres:
                blocks = ri.apply_exchange(stars.project(f._real_density(p)))
            else:
                density = stars.project(f._density(p))
                blocks = ri.apply_exchange({k: x.real for k, x in density.items()})
                if any(x.imag.any() for x in density.values()):
                    imag = ri.apply_exchange({k: x.imag for k, x in density.items()})
                    for key, value in imag.items():
                        blocks[key] = blocks.get(key, 0.)+1j*value
            blocks = stars.restore(blocks)
            h = f.alpha*fold_blocks(blocks, f.lattice, f.k, f.offsets)
            return self.unfold(h, self.partner)

        return apply

    def _directional_products(self, atom, axis, component):
        """Real or imaginary part of the derivative of each folded primitive block."""
        g = self.g
        def directional(grad):
            out = {}
            for key, block in self.primitive_blocks(grad[axis]).items():
                i, j, r = key
                if i != atom and j != atom:
                    continue
                # A periodic copy of atom i need not move with i at nonzero q.
                delta = (np.exp(2j*np.pi*(self.q @ r)) if j == atom else 0.) - (i == atom)
                weight = component(delta)
                if abs(weight) > 1.e-14:
                    out[key] = weight*block
            return out

        dc, dv = directional(self.exx.dc), directional(self.exx.dv)
        if dc or dv:
            aux = [s.stop-s.start for s in self._ao_products.aux]
            return PairProducts(g.period, g.k, np.diff(g.ints.offsets), aux, None, dc, dv, None, None)

    def _primitive_derivative(self, atom, axis):
        """Explicit unit-displacement derivative on the primitive k-pair orbits."""
        g = self.g
        line = tuple(displacement_line(self.operations, self.q, atom, axis))
        # P = 2 O O^H. Its spin degeneracy cancels the 1/2 in the Fock action.
        factors = [Factors(c, np.ones(g.no)) for c in g.o]
        partial = np.zeros_like(g.p, dtype=complex)
        partner = None if np.max(abs(self.q)) < 1.e-12 else self.partner
        # Count ordered orbits by Burnside's lemma without storing the pair list.
        indices = np.arange(len(g.k))
        fixed = [np.count_nonzero(op.targets == indices) for op, _ in line]
        self.pair_counts[atom, axis] = sum(n*n for n in fixed)//len(line)
        components = [(np.real, 1.)]
        if np.max(abs(2*self.q-np.rint(2*self.q))) > 1.e-10:
            components.append((np.imag, 1j))
        for component, scale in components:
            tangent = self._directional_products(atom, axis, component)
            if tangent is not None:
                partial += scale*exchange_matrix(self._ao_products, factors, tangent=tangent,
                                                 partner=partner, pairs=derivative_pairs(line))
                del tangent
        return g.alpha*project_derivative(line, g.k, self.q, partial)

    def explicit(self, atom, axis):
        """Moving-AO derivative and external-leg motion of the projected Fock operator."""
        g, K = self.g, self.partner
        if self.operations:
            total = self._primitive_derivative(atom, axis)
        else:
            u = np.zeros((len(self.cells), len(g.sites)))
            u[:, atom] = self.cosine
            total = self.scale*self.unfold(self.exx.derivative(self.p, u.ravel(), axis), K)
        # The finite-basis operator is Phi S^-1 F S^-1 Phi^H. Remove the
        # bra and ket derivatives from dF only for the fixed-orbital vertex.
        mask = g.ints.atoms == atom
        ket = g.ints.ds[K, axis]*mask[None, None, :]
        bra = -g.ints.ds[:, axis]*mask[None, :, None]
        external = bra @ self.dual + self.dual[K].conj().swapaxes(-1, -2) @ ket
        return total, external
