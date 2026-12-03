"""Parse QLoRA-Experiment Hugging Face Trainer console logs into CSV.

Outputs (parsed_data/QLoRA-Experiment/):
  qlora_runs.csv.gz           one row per log file (file-name metadata, CLI args, model/param stats,
                              final train result, train/eval metrics blocks, status/error)
  qlora_training_log.csv.gz   every Trainer log dict: train ({'loss',...}), eval ({'eval_loss',...}),
                              mmlu ({'mmlu_loss',...}) records in the order they were printed
  qlora_flops_profile.csv.gz  DeepSpeed flops-profiler summaries (multi-GPU runs only)
"""
import ast
import re
import shlex
from datetime import datetime

import pandas as pd

from common import RAW_DIR, Report, rel, setup

SOURCE = "QLoRA-Experiment"

# 20230801-203656-1xA10080GB-qlora-oasst1-fp4-bf16-True
FNAME_RE = re.compile(r"^(?P<date>\d{8})-(?P<time>\d{6})-(?P<num_gpus>\d+)x(?P<gpu>[^-]+)-(?P<method>[^-]+)"
                      r"-(?P<dataset>[^-]+)-(?P<quant_type>[^-]+)-(?P<compute_dtype>[^-]+)"
                      r"-(?P<double_quant>True|False)$")
GPU_RE = re.compile(r"^(?P<model>.*)(?P<mem>\d{2})GB$")  # A10080GB -> A100, 80
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
DICT_RE = re.compile(r"\{'[^{}]*\}")
PARAMS_RE = re.compile(r"trainable params: ([\d.]+) \|\| all params: (\d+) \|\| trainable: ([\d.eE+-]+)")
DTYPE_RE = re.compile(r"^torch\.(\w+) (\d+) ([\d.eE+-]+)$")
METRIC_RE = re.compile(r"^\s+(\w+)\s+=\s+(.+?)\s*$")
TIMESTAMP_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3})\]")
DEEPSPEED_RE = re.compile(r"\b(dist_world_size|nnodes|num_local_procs|node_rank)=(\d+)")
ERROR_RE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Interrupt))\b(.*)$")
HOME_RE = re.compile(r"/home/[^/\s]+")  # strip user names from paths
NAN_RE = re.compile(r"(?<=: )(nan|-?inf)(?=[,}])")
# DeepSpeed flops profiler
PROFILE_START_RE = re.compile(r"^Profile Summary at step (\d+):")
PROFILE_VALUE_RE = re.compile(r"^(.+?):\s{2,}(\S.*)$")  # 'fwd latency:      82.93 ms'
PROFILE_DEPTH_RE = re.compile(r"^depth (\d+):$")
PROFILE_TOP_RE = re.compile(r"^(params|MACs|fwd latency)\s+- \{'(\w+)': '(.+)'\}$")

SECTIONS = {
    "Base Model Configuration": "base_model",
    "Adapter-attached Model Configuration": "adapter_attached",
    "After Adapter-attached Data Type": "adapter_attached",
    "Before Training Model Configuration": "before_training",
    "Before Training Data Type": "before_training",
}
METRIC_BLOCKS = {"***** train metrics *****": "train_metrics", "***** eval metrics *****": "eval_metrics"}


def number(text):
    """'1.895' -> 1.895, '4:48:14.22' stays a string."""
    try:
        return float(text)
    except ValueError:
        return text


def filename_fields(stem):
    m = FNAME_RE.match(stem)
    if not m:
        return None
    d = m.groupdict()
    row = {"filename.start_time_local": datetime.strptime(d["date"] + d["time"], "%Y%m%d%H%M%S").isoformat(),
           "filename.num_gpus": int(d["num_gpus"]), "filename.gpu": d["gpu"]}
    g = GPU_RE.match(d["gpu"])
    if g:
        row.update({"filename.gpu_model": g["model"], "filename.gpu_memory_gb": int(g["mem"])})
    row.update({f"filename.{k}": d[k] for k in ("method", "dataset", "quant_type", "compute_dtype")})
    row["filename.double_quant"] = d["double_quant"] == "True"
    return row


def parse_args(tokens, prefix):
    """['--a', '1', '--flag', '--b=2'] -> {prefix.a: '1', prefix.flag: True, prefix.b: '2'}."""
    out, i = {}, 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            name, _, val = tok[2:].partition("=")
            if not val and i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                val, i = tokens[i + 1], i + 1
            out[f"{prefix}.{name}"] = val if val else True
        else:
            out.setdefault(f"{prefix}.positional", tok)
        i += 1
    return out


def command_fields(line):
    """'+ deepspeed --num_gpus=8 ../../finetune.py --method std ...' -> launcher/script/args."""
    try:
        tokens = shlex.split(line[2:])
    except ValueError:
        tokens = line[2:].split()
    script_idx = next((i for i, t in enumerate(tokens) if t.endswith(".py")), None)
    if script_idx is None:
        return {}
    row = {"launcher": tokens[0], "script": tokens[script_idx]}
    row.update(parse_args(tokens[1:script_idx], "launcher_arg"))
    row.update(parse_args(tokens[script_idx + 1:], "arg"))
    return row


def classify(record):
    if "train_runtime" in record:
        return "train_result"
    if "loss" in record:
        return "train"
    if "eval_loss" in record:
        return "eval"
    if any(k.startswith("mmlu") for k in record):
        return "mmlu"
    return "other"


def trainer_dicts(seg):
    """Trainer log dicts in a segment: alone, or right after a progress bar ('...it]{'loss': ...}').
    Other dicts (DeepSpeed WORLD INFO, profiler) are preceded by other text and ignored."""
    for m in DICT_RE.finditer(seg):
        before = seg[:m.start()].strip()
        if not before or before.endswith("it]"):
            yield m.group()


def profile_line(s, profile, depth):
    """Add one DeepSpeed flops-profiler line to `profile`; returns the current depth."""
    if m := PROFILE_DEPTH_RE.match(s):
        return int(m[1])
    if (m := PROFILE_TOP_RE.match(s)) and depth is not None:
        profile[f"depth{depth}.{m[1]}.module"] = m[2]
        profile[f"depth{depth}.{m[1]}"] = m[3]
    elif m := PROFILE_VALUE_RE.match(s):
        label = m[1].split(" = ")[0].strip()  # drop the formula, e.g. 'fwd FLOPS per GPU = ...'
        profile.setdefault(label, m[2].strip())
    return depth


def parse_log(path, report):
    source_file = rel(path)
    row = {"source_file": source_file}
    fname = filename_fields(path.stem)
    if fname is None:
        report.problem(path, "file name does not match the expected pattern")
    else:
        row.update(fname)

    text = ANSI_RE.sub("", path.read_text(errors="replace"))
    records, counts, profiles = [], {}, []
    section, block, error = "base_model", None, None
    profile, depth = None, None  # open flops-profiler summary
    for line_no, line in enumerate(text.split("\n"), 1):
        for seg in line.split("\r"):  # '\r' separates progress-bar redraws
            s = seg.strip()
            if not s:
                continue
            if m := PROFILE_START_RE.match(s):
                profile, depth = {"source_file": source_file, "line_no": line_no,
                                  "profile_index": len(profiles) + 1, "step": int(m[1])}, None
                profiles.append(profile)
                continue
            if profile is not None:
                if "Detailed Profile per GPU" in s:  # per-module tree is not parsed
                    profile = None
                else:
                    depth = profile_line(s, profile, depth)
                continue
            if s.startswith("+ ") and ".py" in s and "launcher" not in row:
                row.update(command_fields(s))
            elif s.startswith("loading base model"):
                row.setdefault("base_model_name", s.removeprefix("loading base model").strip(" ."))
            elif s in SECTIONS:
                section = SECTIONS[s]
            elif m := PARAMS_RE.search(s):
                row.setdefault(f"{section}.trainable_params", float(m[1]))
                row.setdefault(f"{section}.all_params", int(m[2]))
                row.setdefault(f"{section}.trainable_pct", float(m[3]))
            elif m := DTYPE_RE.match(s):
                row.setdefault(f"{section}.dtype.{m[1]}.params", int(m[2]))
                row.setdefault(f"{section}.dtype.{m[1]}.fraction", float(m[3]))
            elif s in METRIC_BLOCKS:
                block = METRIC_BLOCKS[s]
                continue
            elif block and (m := METRIC_RE.match(seg)):
                row.setdefault(f"{block}.{m[1]}", number(m[2]))
                continue
            elif m := ERROR_RE.match(s):
                error = HOME_RE.sub("/home/<user>", (m[1] + m[2]).strip())
            if m := TIMESTAMP_RE.match(s):
                row.setdefault("first_log_time_local", f"{m[1].replace(' ', 'T')}.{m[2]}")
            for k, v in DEEPSPEED_RE.findall(s):
                row.setdefault(f"deepspeed.{k}", int(v))
            for d in trainer_dicts(s):
                try:
                    rec = ast.literal_eval(NAN_RE.sub("None", d))
                except (ValueError, SyntaxError):
                    report.problem(path, f"line {line_no}: unparsable log dict")
                    continue
                kind = classify(rec)
                if kind == "train_result":
                    row.update({f"train_result.{k}": v for k, v in rec.items()})
                    continue
                counts[kind] = counts.get(kind, 0) + 1
                records.append({"source_file": source_file, "line_no": line_no, "record_type": kind,
                                "record_index": counts[kind], **rec})
            block = None  # a metrics block ends at the first non-metric line

    row.update({f"n_{k}_records": n for k, n in counts.items()})
    row["n_flops_profiles"] = len(profiles)
    row["error"] = error
    if "train_result.train_runtime" in row:
        row["status"] = "completed"
    else:
        row["status"] = "failed" if error else "incomplete"
        report.problem(path, f"no final train result ({row['status']}{': ' + error if error else ''})")
    if "launcher" not in row:
        report.problem(path, "no command line found")
    return row, records, profiles


def main():
    out_dir, log = setup(SOURCE)
    report = Report(SOURCE, out_dir, log)
    runs, records, profiles = [], [], []
    for path in sorted((RAW_DIR / SOURCE).rglob("*")):
        if not path.is_file() or path.name.startswith("LICENSE"):
            continue
        if path.suffix != ".log":
            report.skip(path, "not a .log file")
            continue
        if path.stat().st_size == 0:
            report.skip(path, "empty file")
            continue
        try:
            row, recs, profs = parse_log(path, report)
        except Exception as e:  # never crash on one bad file
            report.skip(path, f"unexpected error: {type(e).__name__}: {e}")
            continue
        report.read()
        runs.append(row)
        records += recs
        profiles += profs

    report.write_csv(pd.DataFrame(runs), "qlora_runs.csv.gz")
    report.write_csv(pd.DataFrame(records), "qlora_training_log.csv.gz")
    report.write_csv(pd.DataFrame(profiles), "qlora_flops_profile.csv.gz")
    report.notes += [
        "filename.* columns come from the file name: <date>-<time>-<N>x<GPU>-<method>-<dataset>-"
        "<quant_type>-<compute_dtype>-<double_quant> (checked against the CLI args).",
        "Timezone of the logs is unknown: filename.start_time_local and first_log_time_local are local "
        "times and NOT UTC; no UTC conversion is possible without the timezone.",
        "Step numbers are not printed in the logs; training records carry epoch and record_index "
        "(1, 2, ... per record_type). Progress-bar redraws are dropped as noise.",
        "Dropped as personal data: home-directory user names in paths (replaced by /home/<user> in errors).",
        "Dropped as noise: warnings, download/progress bars, dataset cache paths, shell output.",
        "<section>.* columns are the 'trainable params' and torch dtype breakdowns printed for the base model, "
        "after attaching adapters, and before training (first occurrence when several ranks print them).",
        "qlora_flops_profile.csv.gz: DeepSpeed flops-profiler summaries (one row per printed summary; every rank "
        "prints one, rank id is not logged). Values are kept as printed ('82.93 ms'). The per-module "
        "'Detailed Profile per GPU' tree is not parsed.",
        "nan values in Trainer log dicts are written as empty fields.",
    ]
    report.finish()


if __name__ == "__main__":
    main()
