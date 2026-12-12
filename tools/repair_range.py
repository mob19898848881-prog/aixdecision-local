#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Repair a byte range of a downloaded file, fetching the range in parallel pieces.

A single connection is slow here, so the range is split and fetched concurrently, then the pieces are assembled and
written back at the same offsets. The file's size and its central directory are untouched.
"""
from __future__ import annotations

import concurrent.futures
import os
import sys
import urllib.request


def fetch_piece(url: str, start: int, end: int, attempts: int = 8) -> tuple[int, int, bytes]:
    last = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                                           "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=900) as response:
                data = response.read()
            if len(data) == end - start + 1:
                return start, end, data
            last = RuntimeError(f"short read {len(data)} != {end - start + 1}")
        except Exception as exc:                                   # noqa: BLE001
            last = exc
    raise RuntimeError(f"piece {start}-{end} failed: {last}")


def repair(path: str, url: str, start: int, end: int, pieces: int = 8) -> dict:
    span = end - start + 1
    step = (span + pieces - 1) // pieces
    jobs = []
    for index in range(pieces):
        piece_start = start + index * step
        piece_end = min(piece_start + step - 1, end)
        if piece_start > end:
            break
        jobs.append((piece_start, piece_end))

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(fetch_piece, url, s, e) for s, e in jobs]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    results.sort()

    buffer = bytearray()
    for piece_start, piece_end, data in results:
        if piece_start != start + len(buffer):
            raise RuntimeError(f"gap in the assembled range at {piece_start}")
        buffer += data
    if len(buffer) != span:
        raise RuntimeError(f"assembled {len(buffer)} bytes, expected {span}")

    with open(path, "rb") as handle:
        handle.seek(start)
        current = handle.read(span)
    differing = sum(1 for a, b in zip(current, buffer) if a != b)

    with open(path, "r+b") as handle:
        handle.seek(start)
        handle.write(bytes(buffer))
    return {"changed": differing > 0, "bytes_differing": differing, "range": [start, end],
            "size": os.path.getsize(path)}


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("usage: repair_range.py <file> <url> <start> <end> [pieces]")
        raise SystemExit(2)
    pieces = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    print(repair(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), pieces))
