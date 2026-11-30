"""Method registry: stage methods (single matrix) and fusion methods."""

from . import graph, linear, ssl  # noqa: F401  (registers stage methods)
from .base import STAGES, StageContext
from .fusion import FUSIONS

__all__ = ["STAGES", "FUSIONS", "StageContext"]
