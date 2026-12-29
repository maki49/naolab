"""State-following TDA potential energy surfaces at fixed cell."""
import warnings

import numpy as np

from lr.gamma_force import GammaForce
from lr.state_track import Reference, project_reference, select_root
from .surface import DFTSurface


class LRSurface(DFTSurface):
    def __init__(self, case, *, target, nroots=None, nvirt=None, lr_tol=1e-11,
                 casida_solver="iterative", z_solver="iterative", distributed=False,
                 symmetry=None, **scf):
        super().__init__(case, symmetry=symmetry, **scf)
        g = self.system
        if g.nspin != 1 or g.functional not in ("lda", "hse") or g.nlcc:
            raise ValueError("LR relaxation requires a closed-shell LDA or HSE system without NLCC")
        if not isinstance(target, (int, np.integer)) or target < 0 or not 0 < lr_tol < np.inf:
            raise ValueError("Expected a nonnegative root index and a positive LR tolerance")
        if nroots is not None and (not isinstance(nroots, (int, np.integer)) or nroots <= target):
            raise ValueError("nroots must include the initial target")
        self.target, self.nroots, self.nvirt = int(target), nroots, nvirt
        self.lr_tol = lr_tol
        self.response = dict(casida_solver=casida_solver, z_solver=z_solver, distributed=distributed,
                             libxc=scf.get("libxc"), device=scf.get("device", "cpu"))
        if g.functional == "hse":
            self.response.update(exchange_backend=scf.get("exx_backend", "libri"),
                                 low_rank_exchange=scf.get("low_rank_exchange", "off"))

    def _finish(self, point, state):
        op = GammaForce.from_scf(state, nvirt=self.nvirt, radial=self.radial, comm=self.comm, **self.response)
        no, nv = op.gaps.shape[-2:]
        c = state["coefficients"][:, :, :no+nv].real.copy()
        previous = self.accepted.reference if self.accepted is not None else None
        projected = None
        if previous is not None:
            projected = project_reference(previous, self.system.with_positions(point.sites), c, no, self.radial, self.comm)
        count = self.nroots or min(op.gaps.size, max(6, self.target+2))
        if not self.target < count <= op.gaps.size:
            raise ValueError("Target or root count outside the active transition space")
        roots = op.solve(count, tol=self.lr_tol, initial_guess=projected)
        target, info = select_root(roots, self.target, previous, projected)
        if info.get("score", 1.) < .5 and not self.comm.rank:
            warnings.warn("Low state overlap. Increase nroots or reduce maxstep", RuntimeWarning)
        result = op.excitation_forces(roots.amplitudes[target])
        omega = float(roots.energies_ry[target])
        point.info.update(info, target=target, omega_Ry=omega, nroots=count,
                          lr_residual=float(roots.residuals_ry.max()), z_residual=float(result.z_residuals.max()))
        point.reference = Reference(point.sites, c, roots.x, (target,), np.ones(1))
        point.energy += omega
        point.forces = point.forces + result.forces[0]
        return point
