#!/usr/bin/env python3
"""Fill the architecture fields in parsed_data/metadata/models.json from the public model configs on Hugging Face.

    python3 fetch_model_specs.py            # only models without a spec; run it after the parsers

The fields are the arguments of Kavier's LLMSpec. Models that are anonymized, proprietary or unknown keep empty fields.
Some repositories (Llama, Gemma) need a login; there the same config is read from an open copy, named in spec_source.
"""
import json
import re
import urllib.error
import urllib.request

from common import META_DIR, upsert

HF = "https://huggingface.co/"
APERTUS = {"8b": "swiss-ai/Apertus-8B-Instruct-2509", "70b": "swiss-ai/Apertus-70B-Instruct-2509"}
OPEN_COPY = {  # login required -> same weights without login
    "meta-llama/Llama-3.3-70B-Instruct": "unsloth/Llama-3.3-70B-Instruct",
    "meta-llama/Meta-Llama-3.1-70B-Instruct": "unsloth/Meta-Llama-3.1-70B-Instruct",
    "meta-llama/Llama-3.1-70B-Instruct": "unsloth/Meta-Llama-3.1-70B-Instruct",
    "meta-llama/Meta-Llama-3.1-8B-Instruct": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/Meta-Llama-3.1-8B": "unsloth/Meta-Llama-3.1-8B",
    "meta-llama/Llama-3.1-8B": "unsloth/Meta-Llama-3.1-8B",
    "meta-llama/Meta-Llama-3-8B-Instruct": "unsloth/llama-3-8b-Instruct",
    "meta-llama/Llama-3.2-90B-Vision-Instruct": "unsloth/Llama-3.2-90B-Vision-Instruct",
    "meta-llama/Llama-3.2-1B": "unsloth/Llama-3.2-1B",
    "meta-llama/Llama-3.2-1B-Instruct": "unsloth/Llama-3.2-1B-Instruct",
    "google/gemma-3-12b-it": "unsloth/gemma-3-12b-it",
    "google/gemma-2-9b-it": "unsloth/gemma-2-9b-it",
}
# Mixture-of-experts models: parameters used per token, as stated by the publisher (A3B in the name; gpt-oss model card)
ACTIVE = {"Qwen/Qwen3-Next-80B-A3B-Instruct": 3e9, "Qwen/Qwen3-Next-80B-A3B-Thinking": 3e9,
          "Qwen/Qwen3-30B-A3B-Instruct-2507": 3e9, "Qwen/Qwen3-30B-A3B-Thinking-2507": 3e9,
          "Qwen/Qwen3-Coder-30B-A3B-Instruct": 3e9, "openai/gpt-oss-120b": 5.1e9}
BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "llm-trace-archive"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def repository(name):
    """Hugging Face repository with the architecture of a logged model name -> (repository, note), or None."""
    apertus = re.match(r"(swissai/|swiss-ai/)?apertus3?-(8b|70b)\b", name.replace("_", "-"), re.IGNORECASE)
    if apertus:
        repo = APERTUS[apertus[2].lower()]
        return repo, "" if name == repo else " (same family and size, judging by the name)"
    if name in OPEN_COPY:
        return OPEN_COPY[name], f" (open copy of {name})"
    return (name, "") if re.fullmatch(r"[\w.-]+/[\w.-]+", name) else None


def spec(name):
    found = repository(name)
    if not found:
        return None
    repo, note = found
    try:
        config = get(f"{HF}{repo}/resolve/main/config.json")
        params = get(f"{HF}api/models/{repo}").get("safetensors", {}).get("total")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            return None
        raise
    text = config.get("text_config") or config.get("llm_config") or config  # vision models nest the language model
    layers, d_model, heads = (text.get(k) for k in ("num_hidden_layers", "hidden_size", "num_attention_heads"))
    if not (layers and d_model and heads and params):
        return None
    if (config.get("quantization_config") or {}).get("quant_method") == "mxfp4":
        p_bytes = 0.5  # 4-bit weights
    else:
        p_bytes = BYTES.get(next((c[k] for c in (text, config) for k in ("torch_dtype", "dtype") if c.get(k)), None))
    moe = any(text.get(k) for k in ("num_experts", "num_local_experts", "n_routed_experts"))
    if p_bytes is None or (moe and name not in ACTIVE):
        return None
    return {"n_layers": layers, "d_model": d_model, "n_heads": heads, "d_head": text.get("head_dim") or d_model // heads,
            "p_bytes": p_bytes, "m_params": params, "active_params": int(ACTIVE.get(name, params)),
            "spec_source": f"{HF}{repo}{note}"}


def main():
    models = json.loads((META_DIR / "models.json").read_text())
    todo = [m for m in models if m["n_layers"] is None and not m["model_id"].startswith("ghcp-2026/")]
    filled = []
    for m in todo:
        found = spec(m["name"])
        if found:
            filled.append({**m, **found})
    upsert("models.json", "model_id", filled)
    known = len(models) - sum(m["n_layers"] is None for m in models) + len(filled)
    print(f"filled {len(filled)} models; {known} of {len(models)} have a spec")


if __name__ == "__main__":
    main()
