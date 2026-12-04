"""Parse MLPerf Training result logs for llama2_70b_lora into one CSV (one row per run log).

Writes one CSV per MLPerf version: mlperf_v<ver>_llama2_70b_lora.csv.

Usage: python parse_mlperf.py [raw_dir] [out_dir]
"""
import csv, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data"
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "raw_data" / "mlperf"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "parsed_data" / "mlperf"

BENCH = "llama2_70b_lora"
COLS = ["company", "system_name", "gpu", "num_gpus", "num_nodes", "global_batch_size", "log_file", "status", "run_start_ms", "run_stop_ms",
        "time_to_train_s", "init_time_s", "final_eval_accuracy", "num_evals", "samples_count_at_stop"]

MLLOG = re.compile(r":::MLLOG (\{.*\})")


def parse_log(path):
    ev = {}
    n_eval, last_acc = 0, None
    with open(path, errors="replace") as f:
        for line in f:
            m = MLLOG.search(line)
            if not m:
                continue
            try:
                d = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            k = d.get("key")
            if k == "eval_accuracy":
                n_eval += 1
                last_acc = d["value"]
            else:
                ev.setdefault(k, d)
    row = {"global_batch_size": ev["global_batch_size"]["value"] if "global_batch_size" in ev else ""}
    start, stop = ev.get("run_start"), ev.get("run_stop")
    init_s, init_e = ev.get("init_start"), ev.get("init_stop")
    row["run_start_ms"] = start["time_ms"] if start else ""
    row["run_stop_ms"] = stop["time_ms"] if stop else ""
    row["time_to_train_s"] = (stop["time_ms"] - start["time_ms"]) / 1000 if start and stop else ""
    row["init_time_s"] = (init_e["time_ms"] - init_s["time_ms"]) / 1000 if init_s and init_e else ""
    row["status"] = stop["metadata"].get("status", "") if stop else "no_run_stop"
    row["samples_count_at_stop"] = stop["metadata"].get("samples_count", "") if stop else ""
    row["final_eval_accuracy"] = last_acc if last_acc is not None else ""
    row["num_evals"] = n_eval
    return row


# ordered: first match wins (NVL/GB/GH variants before their base chips)
GPU_NAMES = [(r"H200-NVL", "H200-NVL"), (r"GB200", "GB200"), (r"GB300", "GB300"), (r"GH200", "GH200"),
             (r"B200", "B200"), (r"B300", "B300"), (r"H100", "H100"), (r"H200", "H200"),
             (r"A100", "A100"), (r"L40S", "L40S"), (r"Rubin", "Rubin"), (r"Gaudi\(R\) 2|Gaudi2", "Gaudi2"),
             (r"MI3\d\d[XB]?", None)]


def normalize_gpu(raw):
    for pat, name in GPU_NAMES:
        m = re.search(pat, raw)
        if m:
            return name or m.group(0)
    raise ValueError(f"unknown accelerator: {raw}")


def system_info(ver_dir, company, system):
    """gpu model, total gpus, nodes from the submission's systems/<system>.json."""
    d = json.loads((ver_dir / company / "systems" / f"{system}.json").read_text())
    nodes, per = int(d["number_of_nodes"]), int(d["accelerators_per_node"])
    return {"gpu": normalize_gpu(d["accelerator_model_name"]), "num_gpus": nodes * per, "num_nodes": nodes}


def main():
    by_ver = {}
    for p in sorted(RAW.glob(f"training_results_v*/*/results/*/{BENCH}/result*.txt")):
        ver = p.parents[4].name.replace("training_results_", "")
        r = parse_log(p)
        r.update(system_info(p.parents[4], p.parents[3].name, p.parents[1].name))
        r.update(company=p.parents[3].name, system_name=p.parents[1].name, log_file=p.name)
        by_ver.setdefault(ver, []).append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    for ver, rows in by_ver.items():
        out = OUT / f"mlperf_{ver}_{BENCH}.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, COLS)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
