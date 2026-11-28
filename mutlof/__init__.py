"""MutLoF: continuous LoF scores from reference sequences and MutCodes."""

__version__ = "1.0.0"

from mutlof.model import load_model
from mutlof.score import score_table

__all__ = ["__version__", "load_model", "score_table"]
