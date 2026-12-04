# Website

A static site for the inference and fine-tuning traces, made to sit next to the Workflow Trace Archive
(wta.atlarge-research.com): the same Bootstrap 4 navbar, footer, home page sections and trace page structure,
jQuery DataTables 1.10.24 for the traces table. Long pages are split into Bootstrap tabs and pills;
`static/sections.js` opens the section named in the URL hash (`format.html#ft-example`).

```
pip install -r website/requirements.txt
python website/build.py                        # -> docs/, graphs included (about a minute)
python website/build.py --keep-graphs          # reuse the graphs of the last build
python -m http.server 8000 -d docs             # open http://localhost:8000
```

- `build.py` loads everything, draws the graphs and renders `templates/` with Jinja2.
- `archive.py` reads the data: `traces/inference/parsed_data/` (parquet files and `metadata/*.json`),
  `traces/inference/analysis_results/`, `traces/inference/kavier_results/splitwise/`, `kavier_output/`,
  `traces/fine-tuning/` (unified parquet files) and the Kavier fork in `external/kavier` (model and GPU specs,
  and which models our commits added).
- `plots.py` draws the graphs of the trace pages with matplotlib. The compare page gets the CDF points of every
  trace (240 steps each) and `static/compare.js` draws them as SVG, on axes fitted to the selected traces.
- `texts.py` holds the text: column descriptions, the two workflows, the team (footer), sources of the
  fine-tuning traces.
- `data/copilot_example.json` is the worked example of the format page: one request of the GitHub Copilot trace
  (from the first 5 MB of `date.2026-06-01.tar.gz`), converted with the rules of `parse_ghcp_2026.py` and run
  through `kavier inference`.
- `data/ft_example.json` is the fine-tuning worked example: one job of the LLM power trace, parsed, in the unified
  format, and run through `kavier training`.
- Downloads link to the parquet files in this repository (`.../raw/main/traces/...`), so `docs/` holds no copy of
  the data; `--copy-data` copies them into `docs/data/` instead. `ghcp-2026` (208 MB, over GitHub's limit) and
  `swissai` (licence unclear, not redistributed) have no download.
- Hosting: `docs/` is the GitHub Pages folder (Settings > Pages > Deploy from a branch > `main`, `/docs`). Rebuild
  and commit `docs/` after a change to the data or the templates.
