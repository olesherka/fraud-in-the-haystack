"""Project paths and the global random seed.

Everything is resolved relative to the repository root, so notebooks, scripts
and tests work from any working directory.
"""
from pathlib import Path

SEED = 42
SEEDS = [0, 1, 2, 3, 4]  # every result that depends on randomness is repeated over these


def find_root(start: Path | None = None) -> Path:
    """Walk up from `start` until a folder containing both README.md and src/ is found."""
    here = (start or Path(__file__)).resolve()
    for p in [here, *here.parents]:
        if (p / "README.md").exists() and (p / "src").is_dir():
            return p
    raise FileNotFoundError("Repository root not found (README.md + src/)")


ROOT = find_root()
DATA_RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
RESULTS = REPORTS / "results"

for _p in (FIGURES, RESULTS, MODELS):
    try:
        _p.mkdir(parents=True, exist_ok=True)
    except OSError:  # read-only install (the Docker image runs as a non-root user)
        pass
