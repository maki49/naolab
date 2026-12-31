"""Relax a fixed-cell LCAO structure with ASE."""
import argparse

from .src.driver import OPTIMIZERS, run_relax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="bfgs")
    parser.add_argument("--fmax", type=float, default=.03, help="Maximum force in eV/Å")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--maxstep", type=float, default=.1, help="Maximum displacement in Å")
    parser.add_argument("--symmetry", choices=(-1, 0, 1), type=int)
    parser.add_argument("--symmetry-tol", type=float, help="Space-group tolerance in Bohr")
    parser.add_argument("--trajectory", default="relax.traj")
    parser.add_argument("--checkpoint", help="Save accepted steps to this NPZ")
    parser.add_argument("--resume", action="store_true", help="Continue from --checkpoint")
    parser.add_argument("--libxc")
    parser.add_argument("--target", type=int, help="Initial zero-based TDA root")
    parser.add_argument("--nroots", type=int)
    parser.add_argument("--nocc", type=int, nargs="+", help="Occupied counts, one or up down")
    parser.add_argument("--nvirt", type=int, nargs="+", help="Virtual counts, one or up down")
    parser.add_argument("--unrestricted", action="store_true", default=None)
    parser.add_argument("--lr-tol", type=float)
    parser.add_argument("--casida-solver", choices=("direct", "iterative"))
    parser.add_argument("--z-solver", choices=("direct", "iterative"))
    parser.add_argument("--distributed", action="store_true", default=None, help="Distribute Gamma LR grid")
    parser.add_argument("--degen-mode", choices=("state", "average", "jt"))
    parser.add_argument("--degen-thr", type=float, help="Maximum group width in Ry")
    args = {k: v for k, v in vars(parser.parse_args()).items() if v is not None}
    lr = {"nroots", "nocc", "nvirt", "unrestricted", "lr_tol", "degen_mode", "degen_thr", "casida_solver", "z_solver", "distributed"}
    if "target" not in args and lr & args.keys():
        parser.error("LR options require --target")
    if args["resume"] and "checkpoint" not in args:
        parser.error("--resume requires --checkpoint")
    result = run_relax(**args, logfile="-")
    if not result.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
