#!/usr/bin/env python3
"""Download the raw fine-tuning traces into raw_data/, in the layout parser_scripts/ expects.

    python3 download_raw_data.py           # download sources that are missing
    python3 download_raw_data.py --force   # delete and re-download every source

Each source is fetched with a shallow, sparse git clone (only the needed files), arranged in a
temporary folder, and moved into raw_data/ only when complete, so a failed run leaves no partial data.

raw_data/
  mlperf/training_results_<round>/   <company>/systems/, <company>/results/<system>/llama2_70b_lora/, LICENSE.md
  QLoRA-Experiment/                  *.log, LICENSE.txt
  AcmeTrace/                         trace_kalos.csv, trace_seren.csv, LICENSE.txt
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent / "raw_data"
MLPERF_ROUNDS = ["v4.0", "v4.1", "v5.0", "v5.1"]
LICENSE = "/LICENSE*"


def keep_repo_layout(repo, out):
    """Use the sparse checkout as-is (MLPerf): only the .git folder is dropped."""
    shutil.rmtree(repo / ".git")
    repo.rename(out)


def flatten(subdir, pattern):
    """Move <repo>/<subdir>/<pattern> and the LICENSE file directly into the output folder."""
    def arrange(repo, out):
        out.mkdir()
        for f in [*(repo / subdir).glob(pattern), *repo.glob("LICENSE*")]:
            f.rename(out / f.name)
    return arrange


# name -> (repo URL, sparse-checkout patterns, function that arranges the clone into raw_data/<name>)
SOURCES = {
    f"mlperf/training_results_{r}": (f"https://github.com/mlcommons/training_results_{r}",
                                     ["/*/systems/", "/*/results/*/llama2_70b_lora/", LICENSE],
                                     keep_repo_layout)
    for r in MLPERF_ROUNDS
}
SOURCES["QLoRA-Experiment"] = ("https://github.com/hibagus/QLoRA-Experiment",
                               ["/logfiles/*.log", LICENSE], flatten("logfiles", "*.log"))
SOURCES["AcmeTrace"] = ("https://github.com/InternLM/AcmeTrace",
                        ["/data/job_trace/*.csv", LICENSE], flatten("data/job_trace", "*.csv"))


def git(*args):
    subprocess.run(["git", *args], check=True, capture_output=True, text=True)


def download(name, url, patterns, arrange):
    target = RAW_DIR / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".download_") as tmp:
        repo, out = Path(tmp) / "repo", Path(tmp) / "out"
        git("clone", "--quiet", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(repo))
        git("-C", str(repo), "sparse-checkout", "set", "--no-cone", *patterns)
        git("-C", str(repo), "checkout", "--quiet")
        arrange(repo, out)
        files = [f for f in out.rglob("*") if f.is_file()]
        data = [f for f in files if not f.name.startswith("LICENSE")]
        if not data:
            raise RuntimeError(f"no data files matched {patterns}; did the upstream layout change?")
        if len(data) == len(files):
            print(f"  note: {url} has no LICENSE file at its root")
        out.rename(target)
    print(f"  done: {len(files)} files -> {target.relative_to(RAW_DIR.parent)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="delete and re-download sources that already exist")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # show progress live, also when output is redirected
    if shutil.which("git") is None:
        sys.exit("error: git is not installed")

    failed = []
    for name, (url, patterns, arrange) in SOURCES.items():
        target = RAW_DIR / name
        if target.exists() and any(target.iterdir()):
            if not args.force:
                print(f"skip {name}: already in {target.relative_to(RAW_DIR.parent)} (use --force to re-download)")
                continue
            print(f"removing {target.relative_to(RAW_DIR.parent)} (--force)")
            shutil.rmtree(target)
        elif target.exists():
            target.rmdir()  # empty leftover folder
        print(f"downloading {name} from {url}")
        try:
            download(name, url, patterns, arrange)
        except subprocess.CalledProcessError as e:
            failed.append(name)
            print(f"  ERROR: '{' '.join(e.cmd)}' failed:\n  {e.stderr.strip()}", file=sys.stderr)
        except (OSError, RuntimeError) as e:
            failed.append(name)
            print(f"  ERROR: {e}", file=sys.stderr)

    if failed:
        sys.exit(f"\n{len(failed)} source(s) failed: {', '.join(failed)}. Fix the error and rerun; "
                 "finished sources are skipped.")
    print("\nraw_data/ is ready. Next: cd parser_scripts && python parse_mlperf.py (see README.md)")


if __name__ == "__main__":
    main()
