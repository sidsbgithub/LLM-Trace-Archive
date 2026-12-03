"""Parse MLPerf Training llama2_70b_lora results into CSV.

Outputs (parsed_data/mlperf/):
  mlperf_runs.csv.gz    one row per result_*.txt (MLLOG keys, timestamps, system JSON, scaling, power summary)
  mlperf_events.csv.gz  every MLLOG event of the result logs (eval accuracy, train loss, throughput, ...)
  mlperf_power.csv.gz   every MLLOG event of the power logs (power/<run>/node_*.txt, sw_*.txt)
"""
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from common import RAW_DIR, Report, ms_to_utc, rel, setup

SOURCE = "mlperf"
BENCHMARK = "llama2_70b_lora"
PERSONAL_KEYS = {"submission_poc_name", "submission_poc_email"}
NOISE_META = {"file", "lineno"}  # source-code location of the logging call

RESULT_RE = re.compile(r"RESULT,([^,]*),([^,]*),([^,]*),([^,]*),(.*)$")
TIMING_RE = re.compile(r"(STARTING|ENDING) TIMING RUN AT (.+)$")
TOTAL_POWER_RE = re.compile(r"Total Power Usage:\s*([\d.]+)\s*kWh")
EXPORT_RE = re.compile(r"^\s*export\s+(\w+)=(.*)$")


def local_time(text):
    """'2025-10-05 08:56:28 PM' -> '2025-10-05T20:56:28' (timezone unknown, so not UTC)."""
    try:
        return datetime.strptime(text.strip(), "%Y-%m-%d %I:%M:%S %p").isoformat()
    except ValueError:
        return text.strip()


def flatten(obj, prefix):
    """Flatten nested dicts (and lists of dicts) into {'prefix.key': value}."""
    out = {}
    for key, val in obj.items():
        name = f"{prefix}{key}"
        if isinstance(val, dict):
            out.update(flatten(val, name + "."))
        elif isinstance(val, list) and all(isinstance(x, dict) for x in val):
            for item in val:
                out.update(flatten(item, name + "."))
        elif isinstance(val, list):
            out[name] = json.dumps(val)
        else:
            out[name] = val
    return out


def read_mllog(path, report, dedupe):
    """Return (events, summary_lines, n_bad_lines). Each event gets its line number.
    summary_lines: the few non-MLLOG lines with run info (RESULT / TIMING RUN); the rest is noise.
    With dedupe=True identical MLLOG lines (printed by several ranks) are kept once."""
    events, other, bad, seen = [], [], 0, set()
    with open(path, errors="replace") as fh:
        for line_no, line in enumerate(fh, 1):
            i = line.find(":::MLLOG")
            if i < 0:
                if "RESULT," in line or "TIMING RUN" in line:
                    other.append(line)
                continue
            payload = line[i + len(":::MLLOG"):].strip()
            if dedupe:
                if payload in seen:
                    continue
                seen.add(payload)
            try:
                ev = json.loads(payload)
                ev["key"] = str(ev["key"]).strip()
            except (json.JSONDecodeError, KeyError, TypeError):
                bad += 1
                continue
            ev["line_no"] = line_no
            events.append(ev)
    if bad:
        report.problem(path, f"{bad} malformed MLLOG line(s) skipped")
    return events, other, bad


def event_row(ev, source_file):
    """One flat CSV row for an MLLOG event (dict values -> value.<k>, metadata -> meta.<k>)."""
    row = {"source_file": source_file, "line_no": ev["line_no"],
           "time_ms": ev.get("time_ms"), "time_utc": ms_to_utc(ev.get("time_ms")),
           "event_type": ev.get("event_type"), "key": ev["key"]}
    val = ev.get("value")
    if isinstance(val, dict):
        row.update(flatten(val, "value."))
    elif isinstance(val, list):
        row["value"] = json.dumps(val)
    else:
        row["value"] = None if val == "null" else val
    meta = ev.get("metadata")
    if isinstance(meta, dict):
        row.update({f"meta.{k}": v for k, v in meta.items() if k not in NOISE_META})
    return row


def run_level_fields(events):
    """Summarize a result log's events into job-level columns.
    Point-in-time keys: last value (config keys never conflict). Interval keys: <key>_time_utc
    (first *_start, last *_stop). Keys seen more than once also get <key>_count."""
    row, first_ms, last_ms = {}, {}, {}
    counts = Counter(ev["key"] for ev in events if ev["key"] not in PERSONAL_KEYS)
    for ev in events:
        key, val = ev["key"], ev.get("value")
        if key in PERSONAL_KEYS:
            continue
        first_ms.setdefault(key, ev.get("time_ms"))
        last_ms[key] = ev.get("time_ms")
        if ev.get("event_type") in ("INTERVAL_START", "INTERVAL_END"):
            if val not in (None, "null", ""):
                row[key] = val
        elif isinstance(val, dict):
            row.update(flatten(val, key + "."))
        else:
            row[key] = val
        if key == "run_stop" and isinstance(ev.get("metadata"), dict):
            row.update({f"run_stop.{k}": v for k, v in ev["metadata"].items() if k not in NOISE_META})
    # dict, not set: keeps first-appearance order so the column order is the same on every run
    interval_keys = dict.fromkeys(ev["key"] for ev in events if str(ev.get("event_type")).startswith("INTERVAL"))
    for key in interval_keys:
        ms = first_ms[key] if key.endswith("start") else last_ms[key]
        row[f"{key}_time_utc"] = ms_to_utc(ms)
    for key, n in counts.items():
        if n > 1:
            row[f"{key}_count"] = n
    # MLPerf score = run_start -> run_stop; init time = init_start -> init_stop.
    for name, start, stop in (("time_to_train_s", "run_start", "run_stop"),
                              ("init_duration_s", "init_start", "init_stop")):
        try:
            row[name] = (float(last_ms[stop]) - float(first_ms[start])) / 1000
        except (KeyError, TypeError, ValueError):
            pass
    return row


def other_line_fields(lines):
    """Run-level info from non-MLLOG lines (all other lines are NCCL/NeMo/shell noise)."""
    row = {}
    for line in lines:
        m = RESULT_RE.search(line)
        if m:
            row.update({"log_result.benchmark": m[1], "log_result.field2": m[2] or None,
                        "log_result.seconds": m[3], "log_result.vendor": m[4],
                        "log_result.start_local": local_time(m[5])})
        m = TIMING_RE.search(line)
        if m:
            row[f"log_timing_{'start' if m[1] == 'STARTING' else 'end'}_local"] = local_time(m[2])
    return row


def system_dir_fields(bench_dir, report):
    """Per-system metadata: systems/<system>.json, scaling.json, config_*.sh, package_checker_params."""
    company_dir, system = bench_dir.parents[2], bench_dir.parent.name
    row = {}
    sys_json = company_dir / "systems" / f"{system}.json"
    if sys_json.exists():
        try:
            row.update(flatten(json.loads(sys_json.read_text(errors="replace")), "system."))
            row["system_json_file"] = rel(sys_json)
            report.read()
        except json.JSONDecodeError as e:
            report.skip(sys_json, f"invalid JSON ({e})")
    else:
        report.log.warning(f"no system JSON for {rel(bench_dir)}")
    for path in sorted(bench_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            if path.name == "scaling.json":
                row.update(flatten(json.loads(path.read_text()), "scaling."))
            elif path.name.startswith("config_") and path.suffix == ".sh":
                for line in path.read_text(errors="replace").splitlines():
                    m = EXPORT_RE.match(line)
                    if m:
                        row[f"config.{m[1]}"] = m[2].strip().strip('"')
            elif path.name == "package_checker_params":
                row["package_checker_params"] = path.read_text().strip()
            elif not path.name.startswith("result_"):
                report.skip(path, "unknown file type")
                continue
            else:
                continue  # result logs are handled per run
            report.read()
        except (OSError, json.JSONDecodeError) as e:
            report.skip(path, f"unreadable ({e})")
    return row


def parse_power_dir(power_dir, result_source, report):
    """Return (power event rows, job-level power fields) for power/<run>/."""
    rows, summary = [], {"power_dir": rel(power_dir), "n_power_files": 0}
    for path in sorted(power_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name == "total_power.txt":
            m = TOTAL_POWER_RE.search(path.read_text(errors="replace"))
            if m:
                summary["total_power_kwh"] = float(m[1])
                report.read()
            else:
                report.skip(path, "no 'Total Power Usage' line")
        elif path.suffix == ".txt":
            events, _, _ = read_mllog(path, report, dedupe=False)
            if not events:
                report.skip(path, "no MLLOG power events")
                continue
            report.read()
            summary["n_power_files"] += 1
            for ev in events:
                row = event_row(ev, rel(path))
                row.update({"result_source_file": result_source, "device": path.stem})
                rows.append(row)
        else:
            report.skip(path, f"not a log file ({path.suffix or 'no extension'})")
    return rows, summary


def parse_result(path, sys_fields, report):
    source_file = rel(path)
    bench_dir = path.parent
    round_dir, company, system = bench_dir.parents[2].parent.name, bench_dir.parents[2].name, bench_dir.parent.name
    run_id = path.stem.removeprefix("result_")
    m = re.search(r"_?(\d+)$", run_id)
    row = {"source_file": source_file,
           "round": round_dir.removeprefix("training_results_"),
           "submitter_dir": company, "system_dir": system, "benchmark_dir": bench_dir.name,
           "run_id": run_id, "run_index": int(m[1]) if m else None}

    events, other, bad = read_mllog(path, report, dedupe=True)
    if not events:
        report.skip(path, "no MLLOG events")
        return None, [], []
    report.read()
    row.update(run_level_fields(events))
    row.update(other_line_fields(other))
    row.update({"n_mllog_events": len(events), "n_malformed_lines": bad})
    if "run_stop_time_utc" not in row:
        report.problem(path, "no run_stop event (incomplete run)")
    row.update(sys_fields)

    power_rows = []
    power_dir = bench_dir / "power" / path.stem
    if power_dir.is_dir():
        power_rows, summary = parse_power_dir(power_dir, source_file, report)
        row.update(summary)
    event_rows = [event_row(ev, source_file) for ev in events if ev["key"] not in PERSONAL_KEYS]
    return row, event_rows, power_rows


def main():
    out_dir, log = setup(SOURCE)
    report = Report(SOURCE, out_dir, log)
    runs, events, power = [], [], []
    bench_dirs = sorted(p for p in (RAW_DIR / SOURCE).glob(f"training_results_*/*/results/*/{BENCHMARK}") if p.is_dir())
    log.info(f"{len(bench_dirs)} {BENCHMARK} system directories")
    for bench_dir in bench_dirs:
        sys_fields = system_dir_fields(bench_dir, report)
        for path in sorted(bench_dir.glob("result_*.txt")):
            try:
                row, ev_rows, pw_rows = parse_result(path, sys_fields, report)
            except Exception as e:  # never crash on one bad file
                report.skip(path, f"unexpected error: {type(e).__name__}: {e}")
                continue
            if row:
                runs.append(row)
                events += ev_rows
                power += pw_rows
        # power dirs without a matching result_<run>.txt
        for power_dir in sorted((bench_dir / "power").glob("*")):
            if power_dir.is_dir() and not (bench_dir / f"{power_dir.name}.txt").exists():
                pw_rows, _ = parse_power_dir(power_dir, None, report)
                power += pw_rows
                report.problem(power_dir, "power logs without a matching result file")

    runs = pd.DataFrame(runs)
    system_cols = [c for c in runs.columns if c.startswith(("system.", "system_json", "scaling.", "config.", "package_"))]
    runs = runs[[c for c in runs.columns if c not in system_cols] + system_cols]
    report.write_csv(runs, "mlperf_runs.csv.gz")
    report.write_csv(pd.DataFrame(events), "mlperf_events.csv.gz")
    report.write_csv(pd.DataFrame(power), "mlperf_power.csv.gz")
    report.notes += [
        f"Only the {BENCHMARK} benchmark is parsed; other benchmarks are out of scope and not listed as skipped.",
        "Dropped as personal data: submission_poc_name, submission_poc_email.",
        "Dropped as noise: MLLOG metadata.file/lineno (logger source location) and non-MLLOG lines "
        "(NCCL/NeMo/shell output), except RESULT and TIMING RUN lines.",
        "Identical MLLOG lines repeated by several ranks in a result log are kept once.",
        "time_*_utc come from MLLOG time_ms (epoch, UTC). *_local columns come from shell output "
        "with unknown timezone and are NOT UTC.",
        "System-level fields (system.*, scaling.*, config.*) are repeated on every run of that system.",
    ]
    report.finish()


if __name__ == "__main__":
    main()
