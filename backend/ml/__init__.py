"""Level 1 autonomous CPU scoring, deduplication, and training package."""

import os

# Prevent macOS dual-libomp deadlock/segfault between LightGBM and PyTorch.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    import lightgbm  # noqa: F401
except Exception:
    pass


