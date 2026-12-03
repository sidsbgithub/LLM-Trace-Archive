#!/usr/bin/env python3
"""GitHub Copilot Coding Agent 2026: one trace, one archive per day (2026-06-01 to 2026-06-07), ~3.2 GB.

The archives are not unpacked; the parser reads them directly. The checksums are the ones published with the release.
"""
from common import File, main

BASE = "https://github.com/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026/"
SHA256 = {
    "date.2026-06-01.tar.gz": "cacad69f23d3c87ac54d788fec3f8e9c84df82c0cc9638d693340423c14e68e9",
    "date.2026-06-02.tar.gz": "95b0450041095dbe88181b88841c64b1e42f55a0127aa7abe91c1c9d3b424240",
    "date.2026-06-03.tar.gz": "622a5b0742eeb196d69d9a5ee5f6457cf82d432ddc435b9eb76eb5bb4363f1d0",
    "date.2026-06-04.tar.gz": "fd81d45e0149cae10aa193f2c2536ae709a5eba61b5aa886e534587e80473028",
    "date.2026-06-05.tar.gz": "ababba256966dc8bb005c98fbb4b72faea5301e17dcd949fd5b69e71b8239c50",
    "date.2026-06-06.tar.gz": "9546e3fd156d379e2420b8a0ada496ff507cf74aab32b9fc97bd1b6b353fa182",
    "date.2026-06-07.tar.gz": "8b6da125b486aea3eb37c752adf6be14d61dd1e6a584f5967bca7077fafe8c3c",
}
FILES = [File("coding-agent", BASE + name, sha) for name, sha in SHA256.items()]

if __name__ == "__main__":
    main("ghcp-2026", FILES, __doc__)
