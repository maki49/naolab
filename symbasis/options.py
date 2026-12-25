"""Storage policy for optional symmetry-adapted integrals."""
from dataclasses import dataclass
from operator import index


GRID = ("ao", "auto", "table", "orbitals")
EXCHANGE = ("ao", "auto", "matrix", "ri", "ri-aux")


@dataclass(frozen=True)
class Integrals:
    grid: str = "ao"
    exchange: str = "ao"
    memory_mib: int = 1024

    def __post_init__(self):
        if self.grid not in GRID:
            raise ValueError(f"Choose symmetry_grid from {GRID}")
        if self.exchange not in EXCHANGE:
            raise ValueError(f"Choose symmetry_exchange from {EXCHANGE}")
        if index(self.memory_mib) <= 0:
            raise ValueError("symmetry_memory_mib must be a positive integer")

    @property
    def limit(self):
        return self.memory_mib << 20

    @property
    def factorized(self):
        return self.exchange in ("ri", "ri-aux")

    @property
    def require_exchange(self):
        return self.exchange == "matrix" or self.factorized

    def fits(self, required):
        if required <= self.limit:
            return True
        if self.require_exchange:
            raise MemoryError("Projected exchange exceeds symmetry_memory_mib; use auto or ao")
        return False

    @property
    def enabled(self):
        return self.exchange != "ao" or self.grid != "ao"

    def required_grid(self, samples, table):
        """Reserve explicit requests before considering an optional exchange cache."""
        if self.grid in ("auto", "ao"):
            return 0
        self.grid_mode(samples, table, 0)
        return samples + (table if self.grid == "table" else 0)

    def grid_mode(self, samples, table, reserved):
        """Include the temporary orbital samples during table construction."""
        if self.grid == "ao":
            return "ao"
        if self.grid != "orbitals" and reserved+samples+table <= self.limit:
            return "table"
        if self.grid != "table" and reserved+samples <= self.limit:
            return "orbitals"
        if self.grid == "auto":
            return "ao"
        raise MemoryError("Representative grid exceeds symmetry_memory_mib; use auto or ao")


def add_integral_arguments(parser):
    parser.add_argument("--symmetry-exchange", choices=EXCHANGE, default="ao",
                        help="Use AO exchange, a projected matrix or matrix-free RI factors")
    parser.add_argument("--symmetry-grid", choices=GRID, default="ao",
                        help="Store pair density tables or orbitals on grid representatives")
    parser.add_argument("--symmetry-memory-mib", type=int, default=1024,
                        help="Per-rank budget for projected integrals in MiB")
