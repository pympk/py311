import sys
from pathlib import Path

# Base Directory Resolution
# core/paths.py always resides at <NOTEBOOKS_RLVR_ROOT>/core/paths.py
NOTEBOOKS_RLVR_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = NOTEBOOKS_RLVR_ROOT.parent

# 1. Global Data Directories (stocks/data)
GLOBAL_DATA_DIR = PROJECT_ROOT / "data"
GLOBAL_PROCESSED_DIR = GLOBAL_DATA_DIR / "processed"

# 2. Local Data Directories (stocks/notebooks_RLVR_v3/data)
LOCAL_DATA_DIR = NOTEBOOKS_RLVR_ROOT / "data"
OUTPUT_DIR = NOTEBOOKS_RLVR_ROOT / "output"
TRADES_DIR = NOTEBOOKS_RLVR_ROOT / "trades"

# Ensure necessary directories exist
GLOBAL_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TRADES_DIR.mkdir(parents=True, exist_ok=True)

# Environment detection
RUNNING_IN_COLAB = "google.colab" in sys.modules

print(f"NOTEBOOKS_RLVR_ROOT: {NOTEBOOKS_RLVR_ROOT}")
print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"GLOBAL_DATA_DIR: {GLOBAL_DATA_DIR}")
print(f"GLOBAL_PROCESSED_DIR: {GLOBAL_PROCESSED_DIR}")
print(f"LOCAL_DATA_DIR: {LOCAL_DATA_DIR}")
print(f"OUTPUT_DIR: {OUTPUT_DIR}")
print(f"TRADES_DIR: {TRADES_DIR}\n")
