#!/usr/bin/env python3
"""Run every parser (about 3 minutes, most of it for GitHub Copilot and Swiss AI)."""
import subprocess
import sys
from pathlib import Path

scripts = sorted(p for p in Path(__file__).resolve().parent.glob("parse_*.py") if p.name != "parse_all.py")
failed = [s.name for s in scripts if subprocess.run([sys.executable, str(s)]).returncode]
if failed:
    sys.exit(f"\nfailed: {', '.join(failed)}")
print("\nparsed_data/ is complete. Next: python3 fetch_model_specs.py (model architectures from Hugging Face)")
