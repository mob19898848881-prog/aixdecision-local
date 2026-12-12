#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Convert the aiXdecision-261115 checkpoint to GGUF with the prompt-bidirectional flag.
#
# The checkpoint declares "jev_prompt_attention": "bidirectional" in config.json. The stock converter only looks for
# "is_causal" / "use_bidirectional_attention", so the flag would be lost and llama.cpp would read the prompt
# causally. For this model the correct behaviour is: the full-attention layers attend over the whole prompt while
# the linear-attention layers stay causal, which is exactly what qwen35.attention.causal=false selects in
# llama.cpp. The flag is therefore injected with --override-kv.
set -euo pipefail

ROOT="D:/aiXdecision"
SRC="$ROOT/weights/aiXdecision-261115"
LLAMA="$ROOT/tools/llama.cpp-b13171"
OUT="$ROOT/weights/gguf"
QUANT="${1:-Q4_K_M}"

mkdir -p "$OUT"
cd "$LLAMA"

echo "[1/3] converting safetensors -> f16 GGUF"
if [ ! -f "$OUT/aiXdecision-261115-f16.gguf" ]; then
  python convert_hf_to_gguf.py "$SRC" \
    --outfile "$OUT/aiXdecision-261115-f16.gguf" \
    --outtype f16 \
    --override-kv qwen35.attention.causal=bool:false
else
  echo "      f16 GGUF already present, skip"
fi

echo "[2/3] quantising to $QUANT"
if [ ! -f "$OUT/aiXdecision-261115-$QUANT.gguf" ]; then
  "$LLAMA/build/bin/Release/llama-quantize.exe" \
    "$OUT/aiXdecision-261115-f16.gguf" \
    "$OUT/aiXdecision-261115-$QUANT.gguf" "$QUANT"
else
  echo "      quantised GGUF already present, skip"
fi

echo "[3/3] verifying the bidirectional flag"
python - "$OUT/aiXdecision-261115-$QUANT.gguf" <<'PY'
import struct, sys
path = sys.argv[1]
with open(path, "rb") as handle:
    magic = handle.read(4)
    if magic != b"GGUF":
        raise SystemExit(f"{path} is not a GGUF file")
    version, = struct.unpack("<I", handle.read(4))
    count, = struct.unpack("<Q", handle.read(8))
    kv = {}
    reader = handle.read
    def read_str():
        n, = struct.unpack("<Q", reader(8))
        return reader(n).decode("utf-8", "replace")
    for _ in range(count):
        key = read_str()
        vtype, = struct.unpack("<I", reader(4))
        if vtype == 8:                                   # string
            kv[key] = read_str()
        elif vtype == 9:                                 # array
            etype, = struct.unpack("<I", reader(4))
            n, = struct.unpack("<Q", reader(8))
            for _ in range(n):
                if etype == 8:
                    read_str()
                elif etype == 4:
                    reader(4)
                else:
                    reader(8)
        elif vtype == 1:
            kv[key] = struct.unpack("<b", reader(1))[0]
        elif vtype == 2:
            kv[key] = struct.unpack("<h", reader(2))[0]
        elif vtype == 3:
            kv[key] = struct.unpack("<i", reader(4))[0]
        elif vtype == 4:
            kv[key] = struct.unpack("<f", reader(4))[0]
        elif vtype == 5:
            kv[key] = struct.unpack("<B", reader(1))[0]
        elif vtype == 6:
            kv[key] = struct.unpack("<h", reader(2))[0]
        elif vtype == 7:
            kv[key] = struct.unpack("<?" , reader(1))[0]
        elif vtype == 10:
            kv[key] = struct.unpack("<q", reader(8))[0]
        elif vtype == 11:
            kv[key] = struct.unpack("<Q", reader(8))[0]
        elif vtype == 12:
            kv[key] = struct.unpack("<d", reader(8))[0]
        else:
            raise SystemExit(f"unknown GGUF value type {vtype}")
    print("gguf_version      :", version)
    print("qwen35.attention.causal =", kv.get("qwen35.attention.causal", "<absent>"))
    if kv.get("qwen35.attention.causal") is not False:
        raise SystemExit("FATAL: the bidirectional flag is missing; the read-out would be causal")
    print("OK: prompt-bidirectional flag present")
PY

echo "conversion complete"
ls -la "$OUT"
