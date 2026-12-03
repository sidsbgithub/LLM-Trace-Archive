#!/usr/bin/env python3
"""Azure LLM Inference 2023 (Splitwise): code and conv, ~1 MB."""
from common import File, main

BASE = "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/"
FILES = [
    File("code", BASE + "AzureLLMInferenceTrace_code.csv",
         "54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6"),
    File("conv", BASE + "AzureLLMInferenceTrace_conv.csv",
         "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"),
]

if __name__ == "__main__":
    main("azure-2023", FILES, __doc__)
