#!/bin/bash
# build.sh [OUT]: the programs below for the phone and for this Mac (one arm64 binary) into OUT (default: a new temporary folder), then runs them here: Apple's GPU has to pass them all.
# On the phone run them as the user of the desktop, from any folder: they print what they compare and end with PASS or FAILED.
set -euo pipefail
cd "$(dirname "$0")"; out=${1:-$(mktemp -d)}; mkdir -p "$out"; bad=0
for d in */; do n=${d%/}
  nice -n 15 xcrun clang++ -std=c++20 -O1 -fobjc-arc -Wall -Wextra -mmacosx-version-min=26.0 -framework Foundation -framework Metal "$n/$n.mm" -o "$out/$n"
  if "$out/$n" >"$out/$n.txt" 2>&1; then tail -1 "$out/$n.txt"; else echo "$n FAILED on this Mac, see $out/$n.txt"; bad=1; fi
done
echo "programs in $out"; exit $bad
