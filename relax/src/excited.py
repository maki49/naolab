"""State-following TDA potential energy surfaces at fixed cell."""
import warnings

import numpy as np

from lr.gamma_force import GammaForce
from xc.hybrids import HYBRIDS
from lr.state_track import Reference, project_reference, select_group
from .surface import DFTSurface


class LRSurface(DFTSurface):
    def __init__(self, case, *, target, nroots=None, nocc=None, nvirt=None, unrestricted=None, lr_tol=1e-11,
                 casida_solver="iterative", z_solver="iterative", distributed=False,
                 symmetry=None, degen_mode="state", degen_thr=1.e-6, **scf):
        super().__init__(case, symmetry=symmetry, **scf)
        g = self.system
        if g.nspin not in (1, 2) or g.functional not in ("lda", "pbe", *HYBRIDS) or g.nlcc:
            raise ValueError("LR relaxation requires collinear orbitals and a supported functional without NLCC")
        if not isinstance(target, (int, np.integer)) or target < 0 or not 0 < lr_tol < np.inf:
            raise ValueError("Expected a nonnegative root index and a positive LR tolerance")
        if nroots is not None and (not isinstance(nroots, (int, np.integer)) or nroots <= target):
            raise ValueError("nroots must include the initial target")
        self.target, self.nroots = int(target), nroots
        if degen_mode not in ("state", "average", "jt") or not 0 <= degen_thr < np.inf:
            raise ValueError("Choose state, average or jt and a nonnegative degeneracy threshold (Ry)")
        if self.mode == 1 and degen_mode != "average":
            if symmetry == 1:
                raise ValueError("Use average for a symmetry-constrained excited-state relaxation")
            self.mode = -1
        self.degen_mode = degen_mode
        self.degen_thr = 0. if degen_mode == "state" else degen_thr
        self.lr_tol = lr_tol
        self.gamma = len(g.k) == 1 and not np.any(g.k)
        self.response = dict(casida_solver=casida_solver, z_solver=z_solver, libxc=scf.get("libxc"))
        self.response.update(nvirt=nvirt)
        if self.gamma:
            self.response.update(distributed=distributed, device=scf.get("device", "cpu"),
                                 nocc=nocc, unrestricted=unrestricted)
        elif g.nspin != 1 or g.functional not in ("lda", "hse") or unrestricted or nocc is not None:
            raise ValueError("Periodic gradients require closed-shell LDA or HSE and all occupied bands")
        if self.gamma and g.functional in HYBRIDS:
            self.response.update(exchange_backend=scf.get("exx_backend", "libri"),
                                 low_rank_exchange=scf.get("low_rank_exchange", "off"))

    def settings(self):
        return dict(super().settings(), target=self.target, nroots=self.nroots,
                    lr_tol=self.lr_tol, degen_mode=self.degen_mode, degen_thr=self.degen_thr,
                    response=self.response)

    def start_jt(self):
        """Start a fresh ASE optimization at the last accepted average geometry."""
        if self.degen_mode != "average" or self.accepted is None:
            raise ValueError("Expected an accepted average point")
        self.mode = -1
        self.degen_mode = "jt"

    def _match(self, op, previous, projected):
        count = self.nroots or min(op.gaps.size, max(6, self.target+2))
        if not self.target < count <= op.gaps.size:
            raise ValueError("Target or root count outside the active transition space")
        guess = projected
        if previous is not None:
            count = max(count, previous.x.shape[1])
        while True:
            roots = op.solve(count, tol=self.lr_tol, initial_guess=guess)
            count = len(roots.energies_ry)
            target, group, info = select_group(
                roots, self.target, self.degen_thr, previous, projected, reference_first=self.degen_mode == "jt")
            if not self.degen_thr or count-1 not in group or count == op.gaps.size:
                break
            # Request at least one root above the group to certify its upper edge.
            guess = roots.x
            count = min(op.gaps.size, count+max(2, len(group)))
        if not self.comm.rank and info:
            if info["ambiguous"]:
                warnings.warn("Ambiguous subspace match. Check the tracking scores", RuntimeWarning)
            if info["score"] < .5:
                warnings.warn("Low state overlap. Increase nroots or reduce maxstep", RuntimeWarning)
            if info["best_root"] not in group:
                warnings.warn("Matched subspace excludes the largest individual overlap", RuntimeWarning)
        return roots, target, group, info

    def _finish(self, point, state):
        operator = GammaForce
        if not self.gamma:
            from lr.periodic_force import PeriodicForce
            operator = PeriodicForce
        options = dict(self.response)
        if self.gamma and self.mode == 1:
            options["symmetry"] = True
        op = operator.from_scf(state, radial=self.radial, comm=self.comm, **options)
        if self.gamma and op.symmetry is not None:
            point.info.update(lr_operations=len(op.symmetry.operations),
                              lr_spin_swaps=sum(o.flip for o in op.symmetry.operations),
                              lr_blocks=int(np.count_nonzero(op.symmetry.multiplicities)))
        c = state["coefficients"]
        c = (c.real if self.gamma else c).copy()
        if op.space.unrestricted and c.ndim == 3:
            c = np.broadcast_to(c, (2, *c.shape))
        previous = self.accepted.reference if self.accepted is not None else None
        projected = None
        if previous is not None:
            g = self.system.with_positions(point.sites)
            projected = project_reference(previous, g, c, op.space, self.radial, self.comm)
        roots, target, group, info = self._match(op, previous, projected)
        energies = roots.energies_ry[list(group)]
        x = roots.amplitudes[list(group)]
        omega = float(energies.mean())
        if self.degen_mode == "jt" and len(group) > 1:
            from lr.jt import find_direction, force_matrix
            if np.ptp(energies) > max(10*self.lr_tol, 1.e-8) and not self.comm.rank:
                warnings.warn("JT group has a finite splitting. Check degen_thr and the reported spread", RuntimeWarning)
            matrix, residuals = force_matrix(op, x, point.forces)
            branch = find_direction(matrix, self.system.movable)
            mixing, point.forces = branch.mixing, branch.force
            distortion = float(np.linalg.norm((point.forces-branch.symmetric)*self.system.movable))
            if not self.comm.rank and distortion < 1.e-8:
                warnings.warn("No accessible first-order Jahn-Teller distortion", RuntimeWarning)
            info.update(jt_slope=branch.slope, jt_force=distortion,
                        jt_symmetric=float(np.linalg.norm(branch.symmetric*self.system.movable)),
                        jt_iterations=branch.iterations, jt_agreeing=branch.agreeing, jt_starts=branch.starts,
                        jt_mixing=mixing.tolist(), jt_direction=branch.displacement.tolist())
        else:
            result = op.excitation_forces(x)
            residuals = result.z_residuals
            mixing = np.eye(len(group))[group.index(target)]
            point.forces = point.forces + result.forces.mean(axis=0)
        point.info.update(info, degen_mode=self.degen_mode, target=target, group=group, dimension=len(group),
                          omega_Ry=omega, spread_Ry=float(np.ptp(energies)), nroots=roots.x.shape[1],
                          lr_residual=float(roots.residuals_ry.max()), z_residual=float(residuals.max()))
        point.reference = Reference(point.sites, c, roots.x, group, mixing, op.space.windows)
        point.energy += omega
        return point
