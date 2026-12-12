#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Parallel segment download with per-segment resume and per-segment locking.
#
# Notes on this machine's network:
#   - a single connection to the release CDN runs at roughly 50-100 KB/s;
#   - the proxy answers Range requests correctly (206 with a correct Content-Range), but curl's -r flag
#     returns an empty body through it, so the Range header is set explicitly;
#   - each segment is written through a temporary file and only then appended, so an interrupted segment
#     never leaves a half-written chunk in place;
#   - a lock per segment keeps two rounds from writing the same segment at once, which is what corrupted
#     the bytes in an earlier attempt.
#
# usage: download_segments.sh <url> <output> <total_bytes> [segments]
set -u

URL="$1"
OUT="$2"
TOTAL="$3"
SEGS="${4:-16}"
CHUNK=$(( (TOTAL + SEGS - 1) / SEGS ))
LOCKDIR="${OUT}.locks"

echo "[dl] total=$TOTAL segs=$SEGS chunk=$CHUNK"
mkdir -p "$LOCKDIR"

seg_size() {
  local i="$1" start end
  start=$((i * CHUNK))
  end=$((start + CHUNK - 1))
  if [ "$end" -ge "$TOTAL" ]; then end=$((TOTAL - 1)); fi
  echo $((end - start + 1))
}

fetch_segment() {
  local i="$1"
  local start=$((i * CHUNK))
  local end=$((start + CHUNK - 1))
  if [ "$end" -ge "$TOTAL" ]; then end=$((TOTAL - 1)); fi
  local want part lock have got
  want=$(seg_size "$i")
  part="${OUT}.part${i}"
  lock="${LOCKDIR}/seg${i}.lock"

  # only one worker per segment
  mkdir "$lock" 2>/dev/null || return 0

  have=0
  [ -f "$part" ] && have=$(stat -c%s "$part")
  if [ "$have" -gt "$want" ]; then
    rm -f "$part"; have=0
  fi
  if [ "$have" -eq "$want" ]; then
    rmdir "$lock" 2>/dev/null
    return 0
  fi
  if [ "$have" -gt 0 ]; then
    echo "[dl]   seg$i resuming at $have/$want"
  fi

  # fetch the missing tail into a temporary file, then append it
  curl -sL --retry 5 --retry-all-errors --retry-delay 3 --max-time 1800 \
       -H "Range: bytes=$((start + have))-${end}" -o "${part}.tmp" "$URL" 2>/dev/null

  got=0
  [ -f "${part}.tmp" ] && got=$(stat -c%s "${part}.tmp")
  if [ "$got" -gt 0 ]; then
    cat "${part}.tmp" >> "$part"
  fi
  rm -f "${part}.tmp" 2>/dev/null
  rmdir "$lock" 2>/dev/null
}

round=0
while :; do
  round=$((round + 1))
  for i in $(seq 0 $((SEGS - 1))); do
    start=$((i * CHUNK))
    if [ "$start" -ge "$TOTAL" ]; then break; fi
    fetch_segment "$i" &
  done
  wait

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
  if [ "$round" -ge 80 ]; then echo "[dl] giving up after $round rounds"; break; fi
done

rm -rf "$LOCKDIR" 2>/dev/null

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
