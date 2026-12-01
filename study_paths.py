"""Installed sources, input data, run records and publication outputs."""
import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent
CONFIG = REPOSITORY / "data"
ROOT = Path(os.environ.get("SST_RUN_ROOT", REPOSITORY)).resolve()
DATA = Path(os.environ.get("SST_DATA_DIR", CONFIG)).resolve()
OUT = ROOT / "results"
OUTPUT = Path(os.environ.get("SST_OUTPUT_DIR", REPOSITORY / "build")).resolve()
SOURCE_DIRS = tuple(sorted(p for top in ("simulation_platform", "case_studies")
                           for p in (REPOSITORY / top).iterdir() if p.is_dir() and any(p.glob("*.py"))))
def module_path(name):
    for directory in SOURCE_DIRS:
        path = directory / (name + ".py")
        if path.is_file():
            return path
    raise FileNotFoundError(name + ".py")

def derivative_library():
    return OUTPUT / "derivatives" / ("port_physics.dll" if os.name == "nt" else "port_physics.so")

