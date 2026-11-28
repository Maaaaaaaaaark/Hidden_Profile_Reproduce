"""Independent Oracle-disclosure experiment; original HiddenBench is unchanged."""

from pathlib import Path
import sys

# Prefer this checkout, even if a different hiddenbench is installed in the cluster venv.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
