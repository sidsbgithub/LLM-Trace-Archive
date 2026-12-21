#!/usr/bin/env python3
"""The charts of the Splitwise scenario as compact LaTeX figures (pgfplots) -> kavier_results/splitwise/latex/

    python3 splitwise_scenario.py      # first: writes the CSV files that this script reads
    python3 splitwise_latex.py

Reads gpu_per_phase.csv and configurations.csv of kavier_results/splitwise/ and writes one file per chart, each a whole figure
with its caption and label, the values written into the file (no paths to get wrong):

    gpu_per_phase.tex         time, energy and cost of a token, per phase and GPU          \\label{fig:splitwise-gpu-per-phase}
    kavier_vs_measured.tex    Kavier's times next to those measured in the paper            \\label{fig:splitwise-kavier-vs-measured}
    configurations.tex        the four ways to combine the GPUs, on whole requests          \\label{fig:splitwise-configurations}

In the document:  \\usepackage{pgfplots} \\usepgfplotslibrary{groupplots} \\pgfplotsset{compat=1.18}  and  \\input{.../gpu_per_phase.tex}.
The figures take the width of the line (\\linewidth): in a document with two columns, change figure to figure* for the whole page.
preview.tex puts the three figures in one document; with pdflatex installed it is compiled to preview.pdf.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from splitwise_scenario import CONFIGS, GPUS, MEASURED, OUT_DIR, PHASES, captions

IN_DIR = OUT_DIR / "splitwise"
TEX_DIR = IN_DIR / "latex"
COLORS = {"swA100": "257DE0", "swH100": "F47230", "swBest": "00B894", "swOther": "C9C9C9", "swInk": "191919"}  # as in the PNG charts
SHORT = {config: f"{prefill} / {decode}" for config, (prefill, decode) in CONFIGS.items()}  # GPU of the prefill / of the decode
HEADROOM = 1.45  # room right of the longest bar for its value

# Style of every panel: horizontal bars, no x axis (each bar carries its value), small fonts
STYLE = r"""scale only axis, xbar, xmin=0, clip=false, y dir=reverse, axis x line=none, axis y line*=left,
    ytick style={draw=none}, tick label style={font=\scriptsize}, label style={font=\scriptsize},
    title style={font=\scriptsize, yshift=-0.8ex}, every axis plot/.append style={draw=none},
    nodes near coords, nodes near coords align=horizontal, point meta=explicit symbolic,
    every node near coord/.append style={anchor=west, font=\tiny, text=swInk, inner sep=1pt}"""
TOP, BOTTOM = "2.2pt", "-2.2pt"  # bar shift of two bars in one row (here a positive shift goes up)


def tex(text):
    """Text -> LaTeX: escapes the special characters."""
    special = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
               "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(special.get(char, char) for char in text)


def bar(color, points, shift="0pt"):
    """One series: points = [(value, y, label)]; shift moves it off the centre of its row (two bars in one row)."""
    options = f"fill={color}, bar shift={shift}"
    return f"\\addplot[{options}] coordinates {{{' '.join(f'({v:.6g},{y}) [{{{tex(label)}}}]' for v, y, label in points)}}};"


def panel(values, ticks, first, title=None, ylabel=None):
    """Options of one panel of a groupplot: ticks names the rows, top to bottom, only in the first column (first);
    the x axis ends HEADROOM past the longest bar."""
    labels = ",".join(tex(t) for t in ticks) if first else ""
    options = [f"xmax={max(values) * HEADROOM:.6g}", f"ytick={{{','.join(map(str, range(len(ticks))))}}}", f"yticklabels={{{labels}}}",
               f"ymin=-0.5, ymax={len(ticks) - 0.5}"]
    if title:
        options.append(f"title={{{tex(title)}}}")
    if ylabel:
        options.append(f"ylabel={{{tex(ylabel)}}}")
    return "\\nextgroupplot[" + ", ".join(options) + "]"


def legend(entries):
    """A row of swatches over the figure: entries = [(colors, text)]."""
    items = [" ".join(f"\\textcolor{{{c}}}{{\\rule{{1.6ex}}{{1.6ex}}}}" for c in colors) + f"~{tex(text)}" for colors, text in entries]
    return f"\\node[anchor=south, font=\\scriptsize, inner sep=0pt] at ([yshift=1.2ex]current bounding box.north) {{{'\\quad '.join(items)}}};"


def figure(name, columns, rows, left, height, bar_width, body, caption, extra=()):
    """A figure with a groupplot of columns x rows panels; left is the room for the labels left of the first column."""
    colors = "\n".join(f"\\definecolor{{{n}}}{{HTML}}{{{h}}}" for n, h in COLORS.items())
    sep = "0.35cm"
    return "\n".join([
        f"% {name}: written by kavier_scripts/splitwise_latex.py from the CSV files of kavier_results/splitwise/, do not edit by hand",
        "% Needs \\usepackage{pgfplots} \\usepgfplotslibrary{groupplots} \\pgfplotsset{compat=1.18}",
        "\\begin{figure}[tbp]", "\\centering", colors,
        f"\\pgfmathsetlengthmacro\\swpanel{{(\\linewidth - {left} - {columns - 1}*{sep}) / {columns}}}",
        "\\begin{tikzpicture}",
        f"\\begin{{groupplot}}[group style={{group size={columns} by {rows}, horizontal sep={sep}, vertical sep=0.45cm, "
        "ylabels at=edge left},",
        f"    width=\\swpanel, height={height}, /pgf/bar width={bar_width},",
        f"    {STYLE}]",
        *body, "\\end{groupplot}", *extra, "\\end{tikzpicture}",
        f"\\caption{{{tex(caption)}.}}", f"\\label{{fig:splitwise-{name.replace('_', '-')}}}", "\\end{figure}", ""])


def short(trace):
    return trace.split("/")[-1]


def gpu_per_phase(phases, caption):
    """Rows: phases; columns: time, energy, cost per token; in each panel the traces, with a bar per GPU."""
    metrics = {"time": ("ms per token", lambda v: f"{v:.3g}"), "energy": ("Wh per 1M tokens", lambda v: f"{v:,.0f}"),
               "cost": ("$ per 1M tokens", lambda v: f"${v:.2f}")}
    body = []
    for r, phase in enumerate(PHASES):
        df = phases[phases["phase"] == phase].reset_index(drop=True)
        for c, (metric, (unit, fmt)) in enumerate(metrics.items()):
            values = {g: df[f"{metric}_{g.lower()}"].tolist() for g in GPUS}
            body.append(panel([v for vs in values.values() for v in vs], [short(t) for t in df["trace"]], c == 0,
                              unit if r == 0 else None, phase if c == 0 else None))
            body += [bar(f"sw{g}", [(v, y, fmt(v)) for y, v in enumerate(values[g])], shift) for g, shift in zip(GPUS, (TOP, BOTTOM))]
    return figure("gpu_per_phase", 3, len(PHASES), "1.5cm", "0.95cm", "4pt", body,
                  caption + ". Prefill per input token, decode per output token",
                  [legend([([f"sw{g}"], g) for g in GPUS])])


def kavier_vs_measured(configs, phases, caption):
    """Rows: traces; columns: first token, between tokens; in each panel a row per GPU with Kavier's bar over the measured one."""
    body = []
    for r, name in enumerate(MEASURED):
        ttft = configs[configs["trace"] == name].set_index("config")["ttft_median_s"] * 1000
        decode = phases[(phases["trace"] == name) & (phases["phase"] == "decode")].iloc[0]
        kavier = {"prefill": {g: ttft[f"{g} only"] for g in GPUS}, "decode": {g: decode[f"time_{g.lower()}"] for g in GPUS}}
        for c, (phase, title) in enumerate({"prefill": "first token, median ms", "decode": "between tokens, median ms"}.items()):
            paper = dict(zip(GPUS, MEASURED[name][phase]))
            body.append(panel([*kavier[phase].values(), *paper.values()], list(GPUS), c == 0, title if r == 0 else None,
                              short(name) if c == 0 else None))
            for y, g in enumerate(GPUS):
                body += [bar(f"sw{g}", [(kavier[phase][g], y, f"{kavier[phase][g]:,.0f}")], TOP),
                         bar(f"sw{g}!35", [(paper[g], y, f"{paper[g]:,.0f}")], BOTTOM)]
    return figure("kavier_vs_measured", 2, len(MEASURED), "1.5cm", "0.95cm", "4pt", body, caption,
                  [legend([([f"sw{g}" for g in GPUS], "Kavier, 1 GPU"), ([f"sw{g}!35" for g in GPUS], "measured, 8 GPUs")])])


def configurations(configs, phases, caption):
    """Rows: traces; columns: latency, energy, cost; in each panel a bar per combination, the winner of the two phases in green."""
    metrics = {"latency_median_s": ("median latency, s", lambda v: f"{v:.2f}"),
               "wh_per_1000_requests": ("energy, Wh", lambda v: f"{v:,.0f}"),
               "usd_per_1000_requests": ("cost, $", lambda v: f"${v:.2f}")}
    names = list(dict.fromkeys(configs["trace"]))
    body = []
    for r, name in enumerate(names):
        df = configs[configs["trace"] == name].set_index("config").loc[list(CONFIGS)]
        best = tuple(phases[phases["trace"] == name].set_index("phase")["best"][list(PHASES)])
        for c, (column, (title, fmt)) in enumerate(metrics.items()):
            points = [(v, y, fmt(v), CONFIGS[config] == best) for y, (config, v) in enumerate(df[column].items())]
            body.append(panel(df[column], [SHORT[config] for config in df.index], c == 0, title if r == 0 else None,
                              short(name) if c == 0 else None))
            body += [bar(color, [p[:3] for p in points if p[3] == won]) for color, won in (("swOther", False), ("swBest", True))]
    return figure("configurations", 3, len(names), "2.7cm", "1.3cm", "3.6pt", body,
                  caption + ". Rows: GPU of the prefill / GPU of the decode")


PREVIEW = r"""\documentclass{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\begin{document}
\input{gpu_per_phase.tex}
\input{kavier_vs_measured.tex}
\input{configurations.tex}
\end{document}
"""


def compile_preview():
    """preview.tex -> preview.pdf in a temporary folder, so that no auxiliary files stay behind."""
    if shutil.which("pdflatex") is None:
        print("  no pdflatex: preview.pdf not made")
        return
    with tempfile.TemporaryDirectory() as tmp:
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={tmp}", "preview.tex"],
                             cwd=TEX_DIR, capture_output=True, text=True)
        if run.returncode:
            raise SystemExit(f"pdflatex failed:\n{run.stdout[-3000:]}")
        shutil.copy(Path(tmp) / "preview.pdf", TEX_DIR / "preview.pdf")
    print("  preview.pdf")


def main():
    phases, configs = (pd.read_csv(IN_DIR / f"{name}.csv") for name in ("gpu_per_phase", "configurations"))
    caption = captions(configs, phases)
    TEX_DIR.mkdir(exist_ok=True)
    files = {"gpu_per_phase": gpu_per_phase(phases, caption["gpu_per_phase"]),
             "kavier_vs_measured": kavier_vs_measured(configs, phases, caption["kavier_vs_measured"]),
             "configurations": configurations(configs, phases, caption["configurations"]), "preview": PREVIEW}
    for name, text in files.items():
        (TEX_DIR / f"{name}.tex").write_text(text)
        print(f"  {name}.tex")
    compile_preview()


if __name__ == "__main__":
    main()
