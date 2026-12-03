#!/usr/bin/env python3
"""Mooncake (FAST'25): conversation, toolagent and synthetic, ~9 MB."""
from common import File, main

BASE = "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/"
FILES = [
    File("conversation", BASE + "conversation_trace.jsonl",
         "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df"),
    File("toolagent", BASE + "toolagent_trace.jsonl",
         "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71"),
    File("synthetic", BASE + "synthetic_trace.jsonl",
         "bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131"),
]

if __name__ == "__main__":
    main("mooncake", FILES, __doc__)
