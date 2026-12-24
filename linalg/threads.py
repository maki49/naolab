"""Share each rank's OpenMP CPU budget with non-OpenMP worker pools."""
import os


def cpu_workers():
    """Use the outer OpenMP team size. Keep unconfigured MPI jobs serial per rank."""
    try:
        count = int(os.environ.get("OMP_NUM_THREADS", "1").split(",")[0])
        limit = int(os.environ.get("OMP_THREAD_LIMIT", count))
    except ValueError:
        return 1
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(count, limit, available))
