"""MutLoF: continuous LoF scores from reference sequences and MutCodes."""

__version__ = "1.1.1"

from mutlof.model import load_ladder, load_model
from mutlof.score import score_table

__all__ = ["__version__", "load_ladder", "load_model", "score_table"]
