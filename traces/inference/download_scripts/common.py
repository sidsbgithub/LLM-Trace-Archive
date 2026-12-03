"""Shared downloader: fetches the raw files of one source into raw_data/<source>/ (standard library only).

Every file has a pinned sha256, so a changed or damaged upstream file is reported instead of being parsed silently.
Interrupted downloads continue where they stopped; finished files are skipped.
"""
import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

RAW_DIR = Path(__file__).resolve().parent.parent / "raw_data"
CHUNK = 4 << 20
TRIES = 5


@dataclass
class File:
    trace: str                        # trace the file belongs to; several files can form one trace
    url: str
    sha256: str                       # of the file as stored in raw_data/
    name: Optional[str] = None        # file name in raw_data/<source>/; default: last part of the URL
    first_bytes: Optional[int] = None  # only fetch the start of the file, cut after the last complete line

    def __post_init__(self):
        self.name = self.name or self.url.rsplit("/", 1)[1]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(file, part):
    """Download file.url to `part`, continuing after the bytes that are already there."""
    done = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "llm-trace-archive-downloader"}
    if file.first_bytes:
        done = 0
        headers["Range"] = f"bytes=0-{file.first_bytes - 1}"
    elif done:
        headers["Range"] = f"bytes={done}-"
    with urllib.request.urlopen(urllib.request.Request(file.url, headers=headers), timeout=60) as resp:
        if done and resp.status != 206:  # the server ignored the range: start again
            done = 0
        left = resp.headers.get("Content-Length")
        total = done + int(left) if left else None
        next_print = time.time() + 10
        with open(part, "ab" if done else "wb") as out:
            while True:
                size = CHUNK if not file.first_bytes else min(CHUNK, file.first_bytes - done)
                chunk = resp.read(size) if size else b""
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if time.time() >= next_print:
                    print(f"    {done / 1e6:,.0f}" + (f" / {total / 1e6:,.0f} MB" if total else " MB"))
                    next_print = time.time() + 10
    if total is not None and done < total:
        raise OSError(f"connection closed after {done} of {total} bytes")
    if file.first_bytes:
        data = part.read_bytes()
        part.write_bytes(data[:data.rfind(b"\n") + 1])


def download(source, file, force):
    path = RAW_DIR / source / file.name
    shown = path.relative_to(RAW_DIR.parent)
    if path.exists() and not force:
        if sha256(path) == file.sha256:
            print(f"  skip {shown}: already downloaded")
            return
        print(f"  {shown} does not match its checksum, downloading it again")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    if force:
        part.unlink(missing_ok=True)
    print(f"  fetching {file.url}")
    for attempt in range(1, TRIES + 1):
        try:
            fetch(file, part)
            break
        except OSError as e:  # includes URLError, HTTPError, timeouts and dropped connections
            if isinstance(e, urllib.error.HTTPError) and e.code == 416:  # nothing left to fetch; the checksum decides
                break
            if attempt == TRIES or (isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404)):
                raise
            print(f"    {type(e).__name__}: {e}; retrying ({attempt}/{TRIES - 1})")
            time.sleep(2 ** attempt)
    found = sha256(part)
    if found != file.sha256:
        part.unlink()
        raise RuntimeError(f"{file.url} has sha256 {found}, expected {file.sha256}: damaged, or changed upstream")
    part.replace(path)
    print(f"  done {shown} ({path.stat().st_size / 1e6:,.1f} MB)")


def main(source, files, doc):
    """Command line of every download script: optional trace names, --force."""
    sys.stdout.reconfigure(line_buffering=True)  # show progress live, also when output is redirected
    traces = list(dict.fromkeys(f.trace for f in files))
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="*", metavar="trace", help=f"traces to download (default: all): {', '.join(traces)}")
    parser.add_argument("--force", action="store_true", help="download again even if the file is already there")
    args = parser.parse_args()
    unknown = set(args.traces) - set(traces)
    if unknown:
        parser.error(f"unknown trace(s): {', '.join(sorted(unknown))}; choose from {', '.join(traces)}")

    print(f"{source}:")
    failed = []
    for file in files:
        if args.traces and file.trace not in args.traces:
            continue
        try:
            download(source, file, args.force)
        except (OSError, RuntimeError) as e:
            failed.append(file.name)
            print(f"  ERROR {file.name}: {type(e).__name__}: {e}", file=sys.stderr)
    if failed:
        sys.exit(f"{source}: {len(failed)} file(s) failed: {', '.join(failed)}. Run again; finished files are skipped.")

