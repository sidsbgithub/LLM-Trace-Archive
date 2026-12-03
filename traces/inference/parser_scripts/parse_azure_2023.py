#!/usr/bin/env python3
"""Parse Azure LLM Inference 2023 (Splitwise): code and conv, one CSV file each."""
import pandas as pd

from common import main, raw_file, utc, write_trace

SOURCE = {
    "source_id": "azure-2023", "name": "Azure LLM Inference Trace 2023",
    "paper": "Splitwise: Efficient Generative LLM Inference Using Phase Splitting", "venue": "ISCA 2024",
    "link": "https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/",
    "repository": "https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md",
    "license": "CC-BY-4.0",
}
SETUP = ("Model and GPU are not disclosed; the paper's own experiments use Llama2-70B and BLOOM-176B on DGX-A100 and DGX-H100.")
DESCRIPTION = {
    "code": "About one hour of requests to a coding service in Azure. " + SETUP,
    "conv": "About one hour of requests to a conversation service in Azure. " + SETUP,
}
ISSUES = [
    "The raw timestamps have no time zone; start_time_utc assumes they are UTC.",
    "The dataset page says the data was collected on 2023-11-11, but the timestamps are from 2023-11-16.",
]


def parse(trace):
    df = pd.read_csv(raw_file("azure-2023", f"AzureLLMInferenceTrace_{trace}.csv"))
    time = pd.to_datetime(df["TIMESTAMP"], format="ISO8601")
    write_trace("azure-2023", trace, {
        "num_input_tokens": df["ContextTokens"],
        "num_output_tokens": df["GeneratedTokens"],
        "arrival_s": (time - time.min()).dt.total_seconds(),
    }, rows_read=len(df), start_time_utc=utc(time.min()), description=DESCRIPTION[trace], known_issues=ISSUES)


if __name__ == "__main__":
    main(SOURCE, {t: parse for t in DESCRIPTION}, __doc__)
