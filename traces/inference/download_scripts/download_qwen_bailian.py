#!/usr/bin/env python3
"""Qwen Bailian: to-c, to-b, thinking and coder, ~313 MB.

The files are stored with Git LFS; these URLs give the real files, and git-lfs is not needed.
"""
from common import File, main

BASE = "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/"
FILES = [
    File("to-c", BASE + "qwen_traceA_blksz_16.jsonl",
         "07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17"),
    File("to-b", BASE + "qwen_traceB_blksz_16.jsonl",
         "68e3f98e2d601d60d0abf4b89bc8a3654372abab7b1cde6373a13d0054379d59"),
    File("thinking", BASE + "qwen_thinking_blksz_16.jsonl",
         "41ac36d9d1b54d084eeb6b05e9d142ba9d02f8bf79cfc9fff418d8ab7cdee906"),
    File("coder", BASE + "qwen_coder_blksz_16.jsonl",
         "3d74974cebb7bccb69b1ca6ea210a44d9a3033443c0271ed015327284dea1aff"),
]

if __name__ == "__main__":
    main("qwen-bailian", FILES, __doc__)
