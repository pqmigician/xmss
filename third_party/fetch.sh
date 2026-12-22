#!/bin/sh
# Fetches the third-party sources used by tools/ at pinned commits.
#
#   third_party/fetch.sh
#
# The checkouts are gitignored; this script is the record of what is used.
set -eu
DIR=$(cd "$(dirname "$0")" && pwd)

# XMSS reference implementation (Hülsing, Rijneveld et al.), CC0.
# Used by tools/reference for known-answer checks and benchmarks.
XMSS_REF_URL=https://github.com/XMSS/xmss-reference.git
XMSS_REF_COMMIT=171ccbd26f098542a67eb5d2b128281c80bd71a6

if [ ! -d "$DIR/xmss-reference/.git" ]; then
  git clone "$XMSS_REF_URL" "$DIR/xmss-reference"
fi
git -C "$DIR/xmss-reference" fetch --quiet origin
git -C "$DIR/xmss-reference" checkout --quiet "$XMSS_REF_COMMIT"
echo "xmss-reference at $XMSS_REF_COMMIT"
