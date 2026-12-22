"""retype - Automatic keyboard layout switcher for Linux (Wayland / GNOME)."""

import os as _os

# Prevent OpenBLAS / OpenMP / MKL from spawning multi-thread pools for tiny GRU
# matmuls, which causes wakeup/futex latency spikes on hybrid laptop CPUs.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    _os.environ.setdefault(_var, "1")

__version__ = "0.2.5"
