"""Download one large file over several parallel HTTP range requests.

Some dataset hosts cap the speed of each connection; splitting the file into
pieces fetched in parallel gets around that. Every piece re-requests the
original URL (so short-lived redirect links are refreshed) and is retried on
failure. The finished file is checked against the size the server reported.

Usage:
  .venv\\Scripts\\python.exe -I scripts\\download.py URL DEST [--connections 8]
"""

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

PIECE = 16 * 1024**2
UA = {"User-Agent": "dataset-downloader/1.0"}


def total_size(url: str) -> int:
    with requests.get(url, headers={**UA, "Range": "bytes=0-0"}, stream=True,
                      allow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        if r.status_code != 206 or "Content-Range" not in r.headers:
            sys.exit(f"server does not support range requests (HTTP {r.status_code})")
        return int(r.headers["Content-Range"].split("/")[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("dest", type=Path)
    ap.add_argument("--connections", type=int, default=8)
    args = ap.parse_args()

    size = total_size(args.url)
    tmp = args.dest.with_name(args.dest.name + ".part")
    with open(tmp, "wb") as f:
        f.truncate(size)

    done = [0]
    lock = threading.Lock()
    t0 = time.time()

    def fetch(start: int, end: int):
        for attempt in range(1, 7):
            try:
                with requests.get(args.url, headers={**UA, "Range": f"bytes={start}-{end}"},
                                  stream=True, allow_redirects=True, timeout=60) as r:
                    if r.status_code != 206:
                        raise IOError(f"HTTP {r.status_code}")
                    pos = start
                    with open(tmp, "r+b") as f:
                        f.seek(start)
                        for chunk in r.iter_content(1024 * 1024):
                            f.write(chunk)
                            pos += len(chunk)
                    if pos != end + 1:
                        raise IOError(f"short read {pos - start} of {end - start + 1} bytes")
                with lock:
                    done[0] += end - start + 1
                return
            except Exception as e:
                if attempt == 6:
                    raise
                print(f"  piece {start}-{end} attempt {attempt} failed ({e}); retrying",
                      flush=True)
                time.sleep(5 * attempt)

    pieces = [(s, min(s + PIECE, size) - 1) for s in range(0, size, PIECE)]
    print(f"{args.dest.name}: {size / 1024**2:,.0f} MB in {len(pieces)} pieces, "
          f"{args.connections} connections", flush=True)
    last = 0.0
    with ThreadPoolExecutor(args.connections) as pool:
        futures = [pool.submit(fetch, s, e) for s, e in pieces]
        for fut in as_completed(futures):
            fut.result()
            now = time.time()
            if now - last > 30:
                last = now
                mbps = done[0] / 1024**2 / (now - t0)
                print(f"  {done[0] / size:6.1%}  {mbps:5.1f} MB/s", flush=True)

    tmp.replace(args.dest)
    secs = time.time() - t0
    print(f"{args.dest.name}: done, {size:,} bytes in {secs / 60:.1f} min "
          f"({size / 1024**2 / secs:.1f} MB/s)", flush=True)


if __name__ == "__main__":
    main()
