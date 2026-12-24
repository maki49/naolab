"""Storage policy for optional symmetry-adapted integrals."""
from dataclasses import dataclass
from operator import index


EXCHANGE = ("ao", "auto", "matrix")


@dataclass(frozen=True)
class Integrals:
    exchange: str = "ao"
    memory_mib: int = 1024

    def __post_init__(self):
        if self.exchange not in EXCHANGE:
            raise ValueError(f"Choose symmetry_exchange from {EXCHANGE}")
        if index(self.memory_mib) <= 0:
            raise ValueError("symmetry_memory_mib must be a positive integer")

    @property
    def limit(self):
        return self.memory_mib << 20

    def fits(self, required):
        if required <= self.limit:
            return True
        if self.exchange == "matrix":
            raise MemoryError("Projected exchange exceeds symmetry_memory_mib; use auto or ao")
        return False
