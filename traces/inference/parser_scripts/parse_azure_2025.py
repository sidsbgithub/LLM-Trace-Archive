#!/usr/bin/env python3
"""Parse Azure LMM Inference 2025 (ModServe): multimodal, one compressed CSV file."""
import pandas as pd

from common import main, raw_file, utc, write_trace

SOURCE = {
    "source_id": "azure-2025", "name": "Azure LMM Inference Trace 2025",
    "paper": "ModServe: Modality- and Stage-Aware Resource Disaggregation for Scalable Multimodal Model Serving",
    "venue": "SoCC 2025", "link": "https://arxiv.org/abs/2502.00937",
    "repository": "https://github.com/Azure/AzurePublicDataset/blob/master/AzureLMMInferenceDataset2025.md",
    "license": "CC-BY-4.0",
}


def parse(trace):
    df = pd.read_csv(raw_file("azure-2025", "AzureLMMInferenceTrace_multimodal.csv.gz"))
    time = pd.to_datetime(df["TIMESTAMP"], format="ISO8601", utc=True)
    no_input, no_output = (df["ContextTokens"] == 0).sum(), (df["GeneratedTokens"] == 0).sum()
    write_trace("azure-2025", trace, {
        "num_input_tokens": df["ContextTokens"],
        "num_output_tokens": df["GeneratedTokens"],
        "arrival_s": (time - time.min()).dt.total_seconds(),
        "image_count": df["NumImages"],
    }, rows_read=len(df), start_time_utc=utc(time.min()),
        description="One week of requests to a multimodal inference cluster in Azure (text and image input, text output). "
                    "num_input_tokens includes the image tokens. Model and GPU are not disclosed.",
        known_issues=[
            f"Exactly {(df['NumImages'] == 0).sum():,} requests have no image and {(df['NumImages'] > 0).sum():,} have at least "
            "one, so the sample looks balanced by type: do not read the share of image requests as the production share.",
            f"{no_input:,} requests have 0 input tokens and {no_output:,} have 0 output tokens; the source gives no status, so "
            "it is unknown whether they failed. They are kept as logged.",
            f"The image counts have a very long tail (maximum {df['NumImages'].max():,} in one request).",
        ])


if __name__ == "__main__":
    main(SOURCE, {"multimodal": parse}, __doc__)
