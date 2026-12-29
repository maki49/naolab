"""Fixed-cell ionic relaxation. ASE is optional for single-point calculations."""
from .src.surface import DFTSurface


def __getattr__(name):
    if name in ("optimize", "run_relax", "RelaxResult"):
        from .src import driver
        return getattr(driver, name)
    if name == "NaolabCalculator":
        from .src.calculator import NaolabCalculator
        return NaolabCalculator
    if name == "LRSurface":
        from .src.excited import LRSurface
        return LRSurface
    raise AttributeError(name)
