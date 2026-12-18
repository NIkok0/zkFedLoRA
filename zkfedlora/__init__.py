"""CPU reference and experiment modules under one stable public namespace."""

from pathlib import Path

# Physical source groups share one namespace so old -m commands and relative
# imports resolve to the same module, without wrappers or eager ML imports.
_groups = ("training", "aggregation", "benchmarks", "archive")
__path__.extend(str(Path(__file__).parent / group) for group in _groups)
