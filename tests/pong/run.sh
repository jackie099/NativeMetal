#!/bin/bash
# run.sh: the host tests of this driver, no phone needed. Builds in a temporary folder, ends with an error if one test fails.
#   NM_CFFDUMP     the program `cffdump` of a Mesa build with -Dtools=freedreno (it decodes the emitted words); default: the one in PATH
#   CARGO, PYTHON  default: cargo in PATH, or Homebrew's rustup; python3
#   KEEP=1         keep the folder with the logs
set -uo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
if [ -z "${CARGO:-}" ] && ! command -v cargo >/dev/null && command -v brew >/dev/null; then PATH="$(brew --prefix rustup)/bin:$PATH"; fi
[ -z "${CARGO:-}" ] || PATH="$(dirname "$CARGO"):$PATH"
command -v cargo >/dev/null || { echo "no cargo: set CARGO"; exit 2; }
NM_CFFDUMP=${NM_CFFDUMP:-$(command -v cffdump)}
[ -x "$NM_CFFDUMP" ] || { echo "set NM_CFFDUMP, see the head of $0"; exit 2; }
work=$(mktemp -d); [ -n "${KEEP:-}" ] || trap 'rm -rf "$work"' EXIT
export NM_CFFDUMP RNN_PATH="$root/cpp/pm4-a740/third_party/mesa-registers/xml" CARGO_TARGET_DIR="$work/target" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 PYTHONDONTWRITEBYTECODE=1
bad=0
t() { # NAME COMMAND...
    local name=$1 start=$SECONDS; shift
    if (cd "$root" && nice -n 15 "$@") >"$work/$name.log" 2>&1; then echo "ok     $name ($((SECONDS - start)) s)"
    else echo "FAILED $name"; tail -n 30 "$work/$name.log"; bad=1; fi
}
t schemas "${PYTHON:-python3}" -B tools/verify_schemas.py
t cpp "${PYTHON:-python3}" -B tools/run_cpp_tests.py
t rust-cpp "${PYTHON:-python3}" -B tools/verify_rust_cpp_e2e.py
t metal-plan cargo test --locked -p metal-plan
t ffi cargo test --locked -p native-metal-v2-ffi --lib
t backend cargo test --locked -p backend-xnu-adreno
t cache-sync sh -c "cd cpp/air-to-nir && xcrun clang++ -std=c++20 -Iinclude -w -fsanitize=address,undefined -Wl,-dead_strip tests/test_cache_sync_macos.cpp src/mtlb_parser.cpp -o $work/cache-sync && $work/cache-sync"
t io-texture sh -c "xcrun clang++ -std=c++20 -fobjc-arc -w -framework Foundation -framework Metal -lcompression tests/pong/io_texture.mm -o $work/io_texture && $work/io_texture"
[ -z "${KEEP:-}" ] || echo "logs in $work"
[ $bad = 0 ] && echo "ALL PASS"
exit $bad
