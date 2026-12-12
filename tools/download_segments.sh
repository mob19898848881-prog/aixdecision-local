#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Parallel segment download of a release asset.
#
# Notes on this machine's network:
#   - a single connection to the release CDN runs at roughly 50-100 KB/s;
#   - the proxy answers Range requests correctly (206 with a correct Content-Range), but curl's -r flag
#     returns an empty body through it, so the Range header is set explicitly;
#   - every segment is fetched into its own file in one request, never appended, so an interrupted
#     segment can never shift the bytes that follow it.
#
# usage: download_segments.sh <url> <output> <total_bytes> [segments]
set -u

URL="$1"
OUT="$2"
TOTAL="$3"
SEGS="${4:-16}"
CHUNK=$(( (TOTAL + SEGS - 1) / SEGS ))

echo "[dl] total=$TOTAL segs=$SEGS chunk=$CHUNK"

seg_size() {
  local i="$1" start end
  start=$((i * CHUNK))
  end=$((start + CHUNK - 1))
  if [ "$end" -ge "$TOTAL" ]; then end=$((TOTAL - 1)); fi
  echo $((end - start + 1))
}

round=0
while :; do
  round=$((round + 1))
  pids=()
  for i in $(seq 0 $((SEGS - 1))); do
    start=$((i * CHUNK))
    end=$((start + CHUNK - 1))
    if [ "$end" -ge "$TOTAL" ]; then end=$((TOTAL - 1)); fi
    if [ "$start" -ge "$TOTAL" ]; then break; fi
    want=$(seg_size "$i")
    part="${OUT}.part${i}"
    have=0
    [ -f "$part" ] && have=$(stat -c%s "$part")
    if [ "$have" -eq "$want" ]; then continue; fi
    # a wrong-sized part is discarded rather than resumed
    if [ "$have" -ne 0 ] && [ "$have" -ne "$want" ]; then rm -f "$part"; fi
    (
      curl -sL --retry 4 --retry-all-errors --retry-delay 3 --max-time 1800 \
           -H "Range: bytes=${start}-${end}" -o "$part" "$URL" 2>/dev/null
    ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done

  complete=0
  total_have=0
  for i in $(seq 0 $((SEGS - 1))); do
    want=$(seg_size "$i")
    part="${OUT}.part${i}"
    have=0
    [ -f "$part" ] && have=$(stat -c%s "$part")
    total_have=$((total_have + have))
    [ "$have" -eq "$want" ] && complete=$((complete + 1))
  done
  echo "[dl] round $round: $complete/$SEGS complete, $((total_have/1024)) KB / $((TOTAL/1024)) KB"
  if [ "$complete" -eq "$SEGS" ]; then break; fi
  if [ "$round" -ge 60 ]; then echo "[dl] giving up after $round rounds"; break; fi
done

echo "[dl] concatenating..."
: > "$OUT"
for i in $(seq 0 $((SEGS - 1))); do
  cat "${OUT}.part${i}" >> "$OUT" 2>/dev/null || true
done

python - "$OUT" "$TOTAL" <<'PYEOF'
import os, sys, zipfile
path, total = sys.argv[1], int(sys.argv[2])
size = os.path.getsize(path)
if size != total:
    print(f"[dl] SIZE MISMATCH: {size} != {total}")
    raise SystemExit(1)
try:
    z = zipfile.ZipFile(path)
    bad = z.testzip()
    if bad:
        print(f"[dl] ZIP CORRUPT at {bad}")
        raise SystemExit(1)
    print(f"[dl] ZIP OK entries={len(z.namelist())}")
except zipfile.BadZipFile as exc:
    print(f"[dl] ZIP CORRUPT: {exc}")
    raise SystemExit(1)
PYEOF
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "[dl] verification failed, the parts are kept"
  exit 1
fi
rm -f "${OUT}.part"* 2>/dev/null || true
echo "[dl] DONE: $OUT"
