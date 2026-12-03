#!/usr/bin/env python3
"""Parse GitHub Copilot Coding Agent 2026: one trace from seven daily archives, one row per LLM call.

Reads date.<day>.tar.gz directly (gzipped JSONL shards, one JSON object per session), one process per day.
"""
import gzip
import tarfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import orjson
import pyarrow as pa

from common import add_models, main, raw_file, utc, write_trace

SOURCE = {
    "source_id": "ghcp-2026", "name": "GitHub Copilot Coding Agent Traces 2026",
    "paper": "Agentic Coding in the Wild: Characterizing GitHub Copilot Traces at Production Scale", "venue": "arXiv preprint 2026",
    "link": "https://arxiv.org/abs/2608.00101",
    "repository": "https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md",
    "license": "CC-BY-4.0",
}
DAYS = [f"2026-06-0{d}" for d in range(1, 8)]
WEEK = np.array(["2026-06-01", "2026-06-08"], dtype="datetime64[ns]").astype(np.int64)  # published period (UTC)
STATUS = {"Success": "ok", "UserCancel": "cancelled", "Failure": "error", "UserFault": "error"}  # anything else: unknown


def codes(values, index):
    """Values -> integer codes, adding new values to `index` (value -> code)."""
    return np.array([index.setdefault(v, len(index)) for v in values], dtype=np.int32)


def parse_day(day):
    """All LLM calls of one archive, in file order -> (dict of arrays, session hashes, model names, result values, empty turns)."""
    parts, sessions, models, results, empty_turns = [], {}, {}, {}, 0
    with tarfile.open(raw_file("ghcp-2026", f"date.{day}.tar.gz"), "r:gz") as tar:
        for member in tar:
            if not member.name.endswith(".jsonl.gz"):
                continue
            calls, session, turn, call = [], [], [], []
            for line in gzip.decompress(tar.extractfile(member).read()).splitlines():
                rec = orjson.loads(line)
                if rec["session_id"] in sessions:
                    raise ValueError(f"{member.name}: session {rec['session_id']} occurs twice in one day")
                s = sessions[rec["session_id"]] = len(sessions)
                for t, entry in enumerate(rec["turns"]):
                    found = entry["llm_calls"]
                    empty_turns += not found
                    calls += found
                    session += [s] * len(found)
                    turn += [t] * len(found)
                    call += range(len(found))
            tokens = [c["tokens"] for c in calls]
            parts.append({
                "time": np.array([c["timestamp"][:-1] for c in calls], dtype="datetime64[ns]").astype(np.int64),
                "latency_s": np.array([c["duration_ms"] for c in calls], dtype=float) / 1000,
                "num_input_tokens": np.array([t["prompt"] for t in tokens], dtype=float),
                "num_output_tokens": np.array([t["completion"] for t in tokens], dtype=float),
                "num_cached_tokens": np.array([t["cached"] for t in tokens], dtype=float),
                "initiator": np.array([{"user": 0, "agent": 1, "": -1}[c["initiator_type"]] for c in calls], dtype=np.int8),
                "model": codes([c["model"] for c in calls], models),
                "result": codes([c["result"] for c in calls], results),
                "session": np.array(session), "turn": np.array(turn), "call": np.array(call),
            })
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, list(sessions), list(models), list(results), empty_turns


def merge_codes(days, key, names_of_day):
    """Codes that are only valid within one day -> codes for the whole week, and the names they stand for."""
    index = {}
    merged = [codes(names, index)[day[key]] for day, names in zip(days, names_of_day)]
    return np.concatenate(merged), list(index)


def parse(trace):
    for day in DAYS:
        raw_file("ghcp-2026", f"date.{day}.tar.gz")  # fail before the work starts if a day is missing
    with ProcessPoolExecutor() as pool:
        days, sessions, models, results, empty_turns = zip(*pool.map(parse_day, DAYS))
    if len(set().union(*sessions)) != sum(map(len, sessions)):
        raise ValueError("a session occurs on several days; turn_id would restart")
    session, _ = merge_codes(days, "session", sessions)
    model, model_names = merge_codes(days, "model", models)
    result, result_names = merge_codes(days, "result", results)
    col = {k: np.concatenate([d[k] for d in days]) for k in days[0] if k not in ("session", "model", "result")}
    del days
    ids = [f"ghcp-2026/{m}" for m in model_names]
    mapping = {r: STATUS.get(r, "unknown") for r in sorted(result_names)}
    statuses = sorted(set(mapping.values()))
    col.update(session=session, model=model, status=np.array([statuses.index(mapping[r]) for r in result_names], dtype=np.int8)[result])
    in_week = (col["time"] >= WEEK[0]) & (col["time"] < WEEK[1])
    outside = len(in_week) - in_week.sum()
    cut, gone = (len(np.unique(session[~in_week])), len(np.unique(session)) - len(np.unique(session[in_week])))
    col = {k: v[in_week] for k, v in col.items()}
    add_models({ids[i]: model_names[i] for i in np.unique(col["model"])})
    negative = col["latency_s"] < 0
    col["latency_s"][negative] = np.nan
    start = col["time"].min()
    no_tokens = np.isnan(col["num_input_tokens"]) | np.isnan(col["num_output_tokens"])
    ok = col["status"] == statuses.index("ok")
    write_trace("ghcp-2026", trace, {
        "num_input_tokens": col["num_input_tokens"],
        "num_output_tokens": col["num_output_tokens"],
        "arrival_s": (col["time"] - start) / 1e9,
        "model_id": pa.DictionaryArray.from_arrays(col["model"], ids),
        "session_id": col["session"], "turn_id": col["turn"], "call_id": col["call"],
        "initiator": pa.DictionaryArray.from_arrays(pa.array(col["initiator"], mask=col["initiator"] < 0), ["user", "agent"]),
        "num_cached_tokens": col["num_cached_tokens"],
        "status": pa.DictionaryArray.from_arrays(col["status"], statuses),
        "latency_s": col["latency_s"],
    }, rows_read=len(session), dropped={"timestamp outside the published week (2026-06-01 to 2026-06-07 UTC)": int(outside)},
        start_time_utc=utc(np.datetime64(int(start), "ns")), status_mapping=mapping,
        description="Uniform sample of agentic coding sessions of non-enterprise GitHub Copilot users, one week. One row per LLM "
                    "call: a session has turns (user messages), a turn has one or more LLM calls. Model names are anonymized "
                    "(Model A is the most used) and the GPU is not disclosed.",
        known_issues=[
            f"{outside:,} calls with a timestamp outside the published week (2019 to July 2026: resumed older sessions and wrong "
            f"clocks) are dropped. {gone:,} sessions disappear completely and {cut - gone:,} lose some of their calls.",
            f"{no_tokens.sum():,} calls have no token counts ({(no_tokens & ok).sum():,} of them with status ok); they are kept "
            "because they have a status. Remove them before a simulation.",
            "The tool calls between the LLM calls (name, status, duration) and the composition of the prompt by message type are "
            "not part of the unified format and are left out.",
            f"{negative.sum():,} calls have a negative duration in the raw data; their latency_s is null. A few others are "
            f"implausibly long (maximum {np.nanmax(col['latency_s']) / 86400:.0f} days).",
            f"{(col['initiator'] < 0).sum():,} calls have an empty initiator in the raw data (null here).",
            "session_id, turn_id and call_id are positions in the raw files and replace the hashed IDs of the source. "
            f"{sum(empty_turns):,} turns without any LLM call have no row. Together with the dropped calls this leaves gaps in "
            "session_id, turn_id and call_id.",
        ])


if __name__ == "__main__":
    main(SOURCE, {"coding-agent": parse}, __doc__)
