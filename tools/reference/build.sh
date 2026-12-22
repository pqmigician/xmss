#!/bin/sh
# Builds the XMSS reference implementation benchmarks and KAT generator.
#
#   tools/reference/build.sh
#
# Fetches https://github.com/XMSS/xmss-reference (pinned) via third_party/fetch.sh if needed.
# On macOS, SHA-2 comes from CommonCrypto through a small <openssl/sha.h> shim
# (tools/reference/shim); elsewhere it links OpenSSL's libcrypto.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
REF="$ROOT/third_party/xmss-reference"
OUT="$ROOT/target"
mkdir -p "$OUT"
[ -d "$REF" ] || "$ROOT/third_party/fetch.sh"

COMMON="params.c hash.c fips202.c hash_address.c randombytes.c wots.c xmss.c xmss_commons.c utils.c"
SRC=""
for f in $COMMON; do SRC="$SRC $REF/$f"; done

if [ "$(uname)" = Darwin ]; then
  INC="-I$ROOT/tools/reference/shim -I$REF"; LIBS=""
else
  INC="-I$REF"; LIBS="-lcrypto"
fi
CFLAGS="-O3 -march=native -w"

cc $CFLAGS $INC -DIMPL_NAME='"ref"'      -o "$OUT/refbench"      "$ROOT/tools/reference/refbench.c" $SRC "$REF/xmss_core.c" $LIBS
cc $CFLAGS $INC -DIMPL_NAME='"ref-fast"' -o "$OUT/refbench_fast" "$ROOT/tools/reference/refbench.c" $SRC "$REF/xmss_core_fast.c" $LIBS
cc $CFLAGS $INC -o "$OUT/refkat" "$ROOT/tools/reference/kat.c" $SRC "$REF/xmss_core.c" $LIBS
echo "built $OUT/refbench $OUT/refbench_fast $OUT/refkat"
