#!/bin/sh
# Run every step under asciinema, one cast per step, at a fixed 110x35 size.
# Render later with: agg --idle-time-limit 2 casts/03_sweep.cast 03_sweep.gif
set -eu
cd "$(dirname "$0")"
mkdir -p casts
for s in 01_stock 02_direction 03_sweep 04_flip 05_heldout 06_tripwire; do
  COLUMNS=110 asciinema rec --overwrite -q --cols 110 --rows 35 \
    -c "sh scripts/step.sh $s" "casts/$s.cast"
done
