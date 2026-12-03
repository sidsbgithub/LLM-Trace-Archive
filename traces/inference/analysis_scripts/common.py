"""Shared code of the analysis scripts: loading traces, chart style, and reports (CSV tables, PNG charts, report.md)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "parsed_data"
OUT_DIR = ROOT / "analysis_results"

# Colour-blind safe, always assigned in this order
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#c9c9c9"
SEQUENTIAL = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": 9.5, "axes.titlelocation": "left", "lines.linewidth": 2,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 160,
    "figure.constrained_layout.use": True,
})


def traces():
    """Metadata of the traces whose parquet file is present (ghcp-2026 and swissai are not in git)."""
    found = []
    for t in json.loads((DATA_DIR / "metadata" / "traces.json").read_text()):
        if t["file"] and (DATA_DIR / t["file"]).exists():
            found.append(t)
        elif t["file"]:
            print(f"  skip {t['trace_id']}: {t['file']} not found (run the download and parser scripts)", file=sys.stderr)
    return found


def has(trace, *columns):
    return all(trace["column_fill"][c] > 0 for c in columns)


def load(trace, columns):
    """Columns of a trace as a DataFrame; repeated text (model, status) as categories to save memory."""
    text = [c for c in columns if c in ("model_id", "status", "initiator", "input_type")]
    return pq.read_table(DATA_DIR / trace["file"], columns=list(columns), read_dictionary=text).to_pandas()


def pct(x, digits=1):
    return "-" if pd.isna(x) else f"{x:.{digits}%}"


def num(x, digits=0):
    return "-" if pd.isna(x) else f"{x:,.{digits}f}"


def tokens(x, _=None):
    """Axis label: 500, 10K, 1M."""
    return f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}K" if x >= 1e3 else f"{x:g}"


def seconds(x):
    return "-" if pd.isna(x) else f"{x:.3g}" if abs(x) < 100 else f"{x:,.0f}"


class Report:
    """Collects the tables and charts of one topic in <out_dir>/<topic>/ and writes them to report.md."""

    def __init__(self, topic, title, intro, out_dir=OUT_DIR):
        self.dir = out_dir / topic
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in [*self.dir.glob("*.csv"), *self.dir.glob("*.png"), *self.dir.glob("report.md")]:
            old.unlink()  # no leftovers of traces that are not present any more
        self.parts = [f"# {title}\n\n{intro.strip()}\n"]
        print(f"{topic}:")

    def text(self, text):
        self.parts.append(text.strip() + "\n")

    def chart(self, fig, name, caption):
        fig.savefig(self.dir / f"{name}.png", facecolor="white")
        plt.close(fig)
        self.parts.append(f"![{caption}]({name}.png)\n\n*{caption}*\n")
        print(f"  {name}.png")

    def table(self, df, name, title, formats):
        """Every column goes to <name>.csv; report.md shows the columns in `formats`: column -> (heading, function or None)."""
        df.to_csv(self.dir / f"{name}.csv", index=False, float_format="%.6g")
        lines = [f"## {title}", "", "| " + " | ".join(h for h, _ in formats.values()) + " |",
                 "|" + "|".join("---" if f is None else "---:" for _, f in formats.values()) + "|"]
        for row in df.to_dict("records"):
            cells = [str(row[c]) if f is None else f(row[c]) for c, (_, f) in formats.items()]
            lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
        self.parts.append("\n".join(lines) + f"\n\nAll columns: [{name}.csv]({name}.csv)\n")
        print(f"  {name}.csv ({len(df)} rows)")

    def write(self):
        (self.dir / "report.md").write_text("\n".join(self.parts))
