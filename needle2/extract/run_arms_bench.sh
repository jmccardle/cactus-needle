#!/usr/bin/env bash
# Stage 0: `bench_arms.py` over all 200 examples x 3 arms, sharded across cores.
#
# One shard per process, round-robin over the example list so every shard sees a mix
# of domains (generation length varies a lot by domain -- a contiguous split would
# leave one worker holding all of set_waypoint). Each process compiles its own copy of
# the forward, so shards cost ~1 compile each; that is why this is 6 and not 12.
#
#   ./run_grammar_bench.sh            # full run, 6 shards
#   ./run_grammar_bench.sh 2 4        # 2 shards, 4 examples per domain (smoke)
set -euo pipefail
cd "$(dirname "$0")"

SHARDS=${1:-6}
LIMIT=${2:-}
OUT=${OUT:-/tmp/needle2_arms}
ARMS=${ARMS:-base,jump,spec,both,switch}
VENV=/storage/needle-e1/repo/.venv/bin/python

mkdir -p "$OUT"
rm -f "$OUT"/rows.*.jsonl "$OUT"/log.*.txt

# JAX's CPU backend will otherwise take every core in every shard and thrash.
THREADS=$(( $(nproc) / SHARDS ))
[ "$THREADS" -lt 1 ] && THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1"
export OMP_NUM_THREADS=$THREADS
export JAX_PLATFORMS=cpu

for i in $(seq 0 $((SHARDS - 1))); do
  $VENV -u bench_arms.py run \
      --shard "$i/$SHARDS" --out "$OUT/rows.$i.jsonl" --arms "$ARMS" \
      ${LIMIT:+--limit "$LIMIT"} > "$OUT/log.$i.txt" 2>&1 &
done
wait

echo "shards done -> $OUT"
$VENV bench_arms.py report "$OUT/rows.*.jsonl" | tee "$OUT/report.txt"
