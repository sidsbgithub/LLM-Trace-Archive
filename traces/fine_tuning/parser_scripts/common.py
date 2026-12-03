"""Shared helpers for the fine-tuning trace parsers: paths, logging, UTC timestamps, report."""
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_data"
OUT_DIR = ROOT / "parsed_data"


def setup(source):
    """Create parsed_data/<source>/ and a logger that writes to stderr and parse.log."""
    out_dir = OUT_DIR / source
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(source)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(out_dir / "parse.log", mode="w")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return out_dir, logger


def rel(path):
    """Path relative to raw_data/, used as `source_file`."""
    return str(Path(path).resolve().relative_to(RAW_DIR))


def ms_to_utc(ms):
    """Epoch milliseconds -> ISO 8601 UTC string, or None if not convertible."""
    try:
        dt = datetime.fromtimestamp(float(ms) / 1000, tz=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return None
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Report:
    """Collects files read/skipped/with problems and the written CSVs; prints and saves a summary."""

    def __init__(self, source, out_dir, logger):
        self.source, self.out_dir, self.log = source, out_dir, logger
        self.files_read = 0
        self.skipped = []   # (file, reason)
        self.problems = []  # (file, message): file was read, but only partially
        self.outputs = {}   # csv name -> (rows, columns)
        self.notes = []

    def read(self):
        self.files_read += 1

    def skip(self, path, reason):
        self.skipped.append((rel(path), reason))
        self.log.warning(f"SKIPPED {rel(path)}: {reason}")

    def problem(self, path, message):
        self.problems.append((rel(path), message))
        self.log.warning(f"PARTIAL {rel(path)}: {message}")

    def write_csv(self, df, name):
        """Write a CSV; a name ending in .gz is gzip-compressed (mtime=0 so reruns give identical files)."""
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        df.to_csv(self.out_dir / name, index=False, compression=compression)  # NaN/None -> empty field
        self.outputs[name] = (len(df), list(df.columns))
        self.log.info(f"wrote {name}: {len(df)} rows x {len(df.columns)} columns")

    def _text(self, full):
        lines = [f"===== Report: {self.source} =====",
                 f"Files read:    {self.files_read}",
                 f"Files skipped: {len(self.skipped)}"]
        by_reason = defaultdict(list)
        for f, reason in self.skipped:
            by_reason[reason].append(f)
        for reason, files in by_reason.items():
            lines.append(f"  - {reason}: {len(files)} file(s)")
            shown = files if full else files[:3]
            lines += [f"      {f}" for f in shown]
            if len(shown) < len(files):
                lines.append(f"      ... ({len(files) - len(shown)} more, see report.txt)")
        lines.append(f"Files read with problems (partial rows kept): {len(self.problems)}")
        shown = self.problems if full else self.problems[:10]
        lines += [f"  - {f}: {msg}" for f, msg in shown]
        if len(shown) < len(self.problems):
            lines.append(f"  ... ({len(self.problems) - len(shown)} more, see report.txt)")
        for name, (rows, cols) in self.outputs.items():
            lines.append(f"{name}: {rows} rows, {len(cols)} columns")
            lines.append("  columns: " + ", ".join(cols))
        if self.notes:
            lines.append("Notes:")
            lines += [f"  - {n}" for n in self.notes]
        return "\n".join(lines) + "\n"

    def finish(self):
        print(self._text(full=False))
        (self.out_dir / "report.txt").write_text(self._text(full=True))
