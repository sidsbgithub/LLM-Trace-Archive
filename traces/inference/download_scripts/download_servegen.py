#!/usr/bin/env python3
"""ServeGen (Alibaba Cloud Model Studio): conversations (~50 MB) and offline batch jobs a to f (~49 MB)."""
from common import File, main

BASE = "https://raw.githubusercontent.com/alibaba/ServeGen/main/data/"
OFFLINE = {
    "a": "f082b94654e2ca3e3a57143aaeaea69d77941207b30bf8f0c52b9097f176f86e",
    "b": "4936246aba7754f86578f27cad735aba25b2ee0edecc08c05220b82055c500a2",
    "c": "7681ab2b03b86ecebdb309643e96146f40ef5408b39e45745000e1f44f2de312",
    "d": "97020d80c426066b177f182f820668f9e4a3f6b4a5d293652d7b8408a3d63f92",
    "e": "b30de50ecb56b6e7ce1154ac8de6cd3650de3a73551380886d1ddd3f13f9558c",
    "f": "6dcd0eaeedf6d42582e3e80686058bb0907f382630b34b632cb83d76a27953e1",
}
FILES = [
    File("conversations", BASE + "conversations/conversations_hashed.json",
         "cff99af3a2bb610fd76c6933e34fcf6d32e92cf2d67705e820c36950e25e9d24"),
    *(File(f"offline-{x}", f"{BASE}offline/trace_{x}.jsonl", sha) for x, sha in OFFLINE.items()),
]

if __name__ == "__main__":
    main("servegen", FILES, __doc__)
