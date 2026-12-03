#!/usr/bin/env python3
"""Run every download script (~11 GB in total, of which Swiss AI 7 GB and GitHub Copilot 3.2 GB)."""
import subprocess
import sys
from pathlib import Path

scripts = sorted(p for p in Path(__file__).resolve().parent.glob("download_*.py") if p.name != "download_all.py")
failed = [s.name for s in scripts if subprocess.run([sys.executable, str(s)]).returncode]
if failed:
    sys.exit(f"\nfailed: {', '.join(failed)}. Run them again; finished files are skipped.")
print("\nraw_data/ is complete. Next: cd ../parser_scripts && python3 parse_all.py")
