from pathlib import Path
from runpy import run_path
run_path(str(Path(__file__).resolve().parent / "scripts" / "24_allocation_decisions.py"),run_name="__main__")
