#!/usr/bin/env python3
"""Azure LMM Inference 2025 (ModServe): multimodal, ~9 MB."""
from common import File, main

FILES = [
    File("multimodal", "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/"
                       "AzureLMMInferenceTrace_multimodal.csv.gz",
         "1393ef21cc7e5e5a3155beea168edbb1b86b26d016464f102b580ff81e474e15"),
]

if __name__ == "__main__":
    main("azure-2025", FILES, __doc__)
