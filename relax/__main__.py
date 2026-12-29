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
    parser.add_argument("--trajectory", default="relax.traj")
    parser.add_argument("--libxc")
    result = run_relax(**vars(parser.parse_args()), logfile="-")
    if not result.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
