#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Add or replace one boolean key in a GGUF file.

The upstream converter of this llama.cpp build has no --override-kv, so the prompt-bidirectional flag
(qwen35.attention.causal = false) has to be written into the finished GGUF here.

The GGUF layout is: magic, version, tensor count, KV count, the KV block, the tensor-info block, then the tensor
data. Adding a key grows the KV block, so every tensor's data offset shifts by the same amount. The file is
therefore rewritten: header + tensor infos + data, with the offsets inside the tensor infos rebased.

Only a boolean value is supported on purpose: that is all the flag needs, and a narrower writer is a safer one.
The original file is kept as <file>.bak until the rewrite is verified.
"""
from __future__ import annotations

import os
import shutil
import struct
import sys

# GGUF value types
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32 = 0, 1, 2, 3, 4, 5
T_FLOAT32, T_BOOL, T_STRING, T_ARRAY = 6, 7, 8, 9
T_INT64, T_UINT64, T_FLOAT64 = 10, 11, 12

_FIXED = {
    T_UINT8: ("<B", 1), T_INT8: ("<b", 1), T_UINT16: ("<H", 2), T_INT16: ("<h", 2),
    T_UINT32: ("<I", 4), T_INT32: ("<i", 4), T_FLOAT32: ("<f", 4), T_BOOL: ("<?", 1),
    T_INT64: ("<q", 8), T_UINT64: ("<Q", 8), T_FLOAT64: ("<d", 8),
}


class Reader:
    def __init__(self, handle):
        self.h = handle

    def string(self) -> str:
        length, = struct.unpack("<Q", self.h.read(8))
        return self.h.read(length).decode("utf-8", "replace")

    def value(self, vtype: int):
        """Return (parsed, raw_bytes) without consuming more than the value needs."""
        if vtype == T_STRING:
            raw = self.h.read(8)
            length, = struct.unpack("<Q", raw)
            raw += self.h.read(length)
            return raw[8:].decode("utf-8", "replace"), raw
        if vtype == T_ARRAY:
            header = self.h.read(12)                  # elem_type uint32 + count uint64
            etype, = struct.unpack("<I", header[:4])
            count, = struct.unpack("<Q", header[4:])
            body = bytearray()
            for _ in range(count):
                if etype == T_STRING:
                    length, = struct.unpack("<Q", self.h.read(8))
                    body += self.h.read(length)
                elif etype in (T_UINT32, T_INT32, T_FLOAT32):
                    body += self.h.read(4)
                elif etype in (T_UINT8, T_INT8, T_BOOL):
                    body += self.h.read(1)
                elif etype in (T_UINT16, T_INT16):
                    body += self.h.read(2)
                elif etype in (T_INT64, T_UINT64, T_FLOAT64):
                    body += self.h.read(8)
                else:
                    raise RuntimeError(f"unknown GGUF array element type {etype}")
            return bytes(body), header + bytes(body)
        if vtype in _FIXED:
            fmt, size = _FIXED[vtype]
            raw = self.h.read(size)
            return struct.unpack(fmt, raw)[0], raw
        raise RuntimeError(f"unknown GGUF value type {vtype}")


def _encode_string(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def set_bool(path: str, key: str, value: bool) -> dict:
    """Set (or add) a boolean key. Returns a report dict."""
    with open(path, "rb") as handle:
        reader = Reader(handle)
        assert handle.read(4) == b"GGUF", "not a GGUF file"
        version, = struct.unpack("<I", handle.read(4))
        tensor_count, = struct.unpack("<Q", handle.read(8))
        kv_count, = struct.unpack("<Q", handle.read(8))

        entries = []
        for _ in range(kv_count):
            name = reader.string()
            vtype, = struct.unpack("<I", handle.read(4))
            parsed, raw = reader.value(vtype)
            entries.append([name, vtype, parsed, raw])

        # tensor infos: name, n_dims, dims[], type, offset
        tensor_infos = []
        for _ in range(tensor_count):
            name = reader.string()
            n_dims, = struct.unpack("<I", handle.read(4))
            dims = struct.unpack("<%dQ" % n_dims, handle.read(8 * n_dims)) if n_dims else ()
            ttype, = struct.unpack("<I", handle.read(4))
            offset, = struct.unpack("<Q", handle.read(8))
            tensor_infos.append([name, n_dims, dims, ttype, offset])

        data_start = handle.tell()

    # ---- build the new KV block
    found = False
    old = None
    for entry in entries:
        if entry[0] == key:
            found = True
            old = bool(entry[2])
            if entry[1] != T_BOOL:
                raise RuntimeError(f"{key} already exists with type {entry[1]}, not a boolean")
            entry[2] = value
    if not found:
        entries.append([key, T_BOOL, value, b"\x01" if value else b"\x00"])

    kv_bytes = bytearray()
    kv_bytes += struct.pack("<Q", len(entries))
    for name, vtype, parsed, raw in entries:
        kv_bytes += _encode_string(name)
        kv_bytes += struct.pack("<I", vtype)
        if vtype == T_BOOL:
            kv_bytes += b"\x01" if parsed else b"\x00"
        else:
            kv_bytes += raw

    # ---- rebuild the tensor info block, rebasing the offsets
    # The tensor data offsets are relative to the start of the data section, so only the growth of the
    # header (magic + counts + KV block + tensor info block) shifts them.
    header_len = 4 + 4 + 8 + 8
    old_kv_len = len(kv_bytes) - 8 - sum(len(_encode_string(n)) + 4 + len(r) for n, _, _, r in entries) + 8
    old_kv_len = 0
    with open(path, "rb") as handle:
        handle.seek(header_len)
        reader = Reader(handle)
        for _ in range(kv_count):
            reader.string()
            vtype, = struct.unpack("<I", handle.read(4))
            reader.value(vtype)
        old_kv_len = handle.tell() - header_len

    info_bytes = bytearray()
    for name, n_dims, dims, ttype, offset in tensor_infos:
        info_bytes += _encode_string(name)
        info_bytes += struct.pack("<I", n_dims)
        if n_dims:
            info_bytes += struct.pack("<%dQ" % n_dims, *dims)
        info_bytes += struct.pack("<I", ttype)
        info_bytes += struct.pack("<Q", offset)
    old_info_len = len(info_bytes)

    info_bytes = bytearray()
    for name, n_dims, dims, ttype, offset in tensor_infos:
        info_bytes += _encode_string(name)
        info_bytes += struct.pack("<I", n_dims)
        if n_dims:
            info_bytes += struct.pack("<%dQ" % n_dims, *dims)
        info_bytes += struct.pack("<I", ttype)
        info_bytes += struct.pack("<Q", offset)
    new_info_len = len(info_bytes)

    # data section start moves by the change of (KV block + tensor info block) length
    shift = (len(kv_bytes) - old_kv_len) + (new_info_len - old_info_len)
    if shift:
        info_bytes = bytearray()
        for name, n_dims, dims, ttype, offset in tensor_infos:
            info_bytes += _encode_string(name)
            info_bytes += struct.pack("<I", n_dims)
            if n_dims:
                info_bytes += struct.pack("<%dQ" % n_dims, *dims)
            info_bytes += struct.pack("<I", ttype)
            info_bytes += struct.pack("<Q", offset + shift)

    backup = path + ".bak"
    shutil.copy2(path, backup)
    tmp = path + ".tmp"
    with open(path, "rb") as source, open(tmp, "wb") as target:
        target.write(b"GGUF")
        target.write(struct.pack("<I", version))
        target.write(struct.pack("<Q", tensor_count))
        target.write(struct.pack("<Q", len(entries)))
        target.write(bytes(kv_bytes))
        target.write(bytes(info_bytes))
        source.seek(data_start)
        while True:
            chunk = source.read(1 << 22)
            if not chunk:
                break
            target.write(chunk)
    os.replace(tmp, path)

    return {"found_before": found, "old": old, "added": not found, "value": value,
            "size_before": os.path.getsize(backup), "size_after": os.path.getsize(path), "backup": backup}


def read_bool(path: str, key: str):
    with open(path, "rb") as handle:
        reader = Reader(handle)
        assert handle.read(4) == b"GGUF"
        handle.read(4)
        handle.read(8)
        kv_count, = struct.unpack("<Q", handle.read(8))
        for _ in range(kv_count):
            name = reader.string()
            vtype, = struct.unpack("<I", handle.read(4))
            parsed, _ = reader.value(vtype)
            if name == key:
                return parsed
    return None


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: set_gguf_bool.py <file.gguf> <key> [true|false]")
        raise SystemExit(2)
    target, key = sys.argv[1], sys.argv[2]
    want = (sys.argv[3].lower() == "true") if len(sys.argv) > 3 else False
    report = set_bool(target, key, want)
    print(report)
    print(f"read back: {read_bool(target, key)}")
