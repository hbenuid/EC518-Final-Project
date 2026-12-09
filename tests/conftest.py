"""Run in parallel (pyproject's `-n auto`, pytest-xdist): each worker is a process of its own, so each keeps torch and
the BLAS libraries to one thread, and the workers share the cores instead of each spreading over all of them."""

import os

if os.environ.get("PYTEST_XDIST_WORKER"):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")
