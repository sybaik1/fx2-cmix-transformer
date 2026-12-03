#!/bin/bash -x

set -euo pipefail

#SEED="$1"
#UPDATE_LIMIT="$2"

SEED="923"
UPDATE_LIMIT="3000"

# The decompressor verifies the dictionary it recovers from the archive against
# the size and hash hard-coded in src/readalike_prepr/self_extract.h. Keep the
# two in sync: if the dictionary is ever replaced, that check has to be updated
# or every decompression run will abort.
EXPECTED_DICT_MD5=b3a9cf9fac570b2dc9a0375534792980
if command -v md5sum > /dev/null; then
  actual_dict_md5=$(md5sum dictionary/english.dic | awk '{print $1}')
else
  actual_dict_md5=$(md5 -q dictionary/english.dic)
fi
if [ "$actual_dict_md5" != "$EXPECTED_DICT_MD5" ]; then
  echo "ERROR: dictionary/english.dic has changed (md5 $actual_dict_md5," >&2
  echo "expected $EXPECTED_DICT_MD5). Update kExpectedDictSize and" >&2
  echo "kExpectedDictHash in src/readalike_prepr/self_extract.h (FNV-1a 64) and" >&2
  echo "EXPECTED_DICT_MD5 here." >&2
  exit 1
fi

rm -rf pgo_data

# Non-PGO/non-LTO selective -O3/-Os/-Oz maximizes UPX --ultra-brute LZMA ratio
# without sacrificing fast-path throughput.
CFLAGS_DEFINES="${CFLAGS_DEFINES:--DSEED=$SEED -DUPDATE_LIMIT=$UPDATE_LIMIT -DFX2_SUBMISSION_MINIMAL}"
make CFLAGS_DEFINES="$CFLAGS_DEFINES" clean
make CFLAGS_DEFINES="$CFLAGS_DEFINES" cmix -j

check_avx2_only() {
  local bin="$1" dis bad=0
  if ! command -v objdump > /dev/null; then
    echo "WARNING: objdump not found, skipping the AVX2-only check on $bin" >&2
    return 0
  fi
  dis=$(objdump -d --insn-width=16 "$bin")
  for pat in '%zmm' '%k[0-7]' '\{vex\}' $'\t62 [0-9a-f][0-9a-f] ' '\bvpdp(busd|busds|wssd|wssds)\b' '\b(extrq|insertq|movntsd|movntss)\b'; do
    if grep -qE "$pat" <<< "$dis"; then
      echo "ERROR: $bin uses instructions beyond the AVX2 baseline (matched '$pat'):" >&2
      grep -E "$pat" <<< "$dis" | head -3 >&2
      bad=1
    fi
  done
  if [ "$bad" -ne 0 ]; then
    echo "Build the submission with the default -march=x86-64-v3 (no NATIVE=1)." >&2
    return 1
  fi
  echo "AVX2-only check passed for $bin"
}

check_no_recip_estimate() {
  local bin="$1" dis
  if ! command -v objdump > /dev/null; then
    echo "WARNING: objdump not found, skipping the reciprocal-estimate check on $bin" >&2
    return 0
  fi
  dis=$(objdump -d "$bin")
  if grep -qE '\b(v?rcpps|v?rcpss|v?rsqrtps|v?rsqrtss)\b' <<< "$dis"; then
    echo "ERROR: $bin uses reciprocal-estimate instructions, whose results" >&2
    echo "differ between Intel and AMD CPUs:" >&2
    grep -E '\b(v?rcpps|v?rcpss|v?rsqrtps|v?rsqrtss)\b' <<< "$dis" | head -3 >&2
    echo "Build with -mrecip=none and do not use _mm256_rcp_ps/_mm256_rsqrt_ps." >&2
    return 1
  fi
  echo "no reciprocal-estimate instructions in $bin"
}

if [ "$(uname -m)" = "x86_64" ]; then
  check_avx2_only ./cmix
  check_no_recip_estimate ./cmix
fi

if [ "$(uname -s)" != "Darwin" ]; then
  if [ -n "${UPX:-}" ]; then
    :
  elif [ -x ../.tools/upx/upx ]; then
    UPX=../.tools/upx/upx
  elif command -v upx > /dev/null; then
    UPX=upx
  elif command -v upx-ucl > /dev/null; then
    UPX=upx-ucl
  else
    echo "ERROR: upx or upx-ucl not found (set UPX=/path/to/upx or run ./setup.sh)" >&2
    exit 1
  fi
  "$UPX" --ultra-brute cmix
fi

# this is a directory where the compressor binary will be placed 
DIR=run
mkdir -p ./$DIR
ROOT=$(pwd)
cp ./cmix $DIR/cmix_orig
# git diff > $DIR/patch
# exit
# building a selfextracting binary 
pushd $DIR
# creating a compressed version of dictionary
if [[ "${FORCE_SELFEXTRACT_REBUILD:-0}" == "1" || ! -s ./comp_dict ]]; then
  ./cmix_orig -c $ROOT/dictionary/english.dic ./comp_dict --transformer $ROOT/models/6m-q4-fp32.tfwc3 --raw-wrt
else
  echo "Reusing cached ./comp_dict ($(wc -c < ./comp_dict) bytes)"
fi
# creating a compressed version of a file with new order (build-time helper)
if [[ "${FORCE_SELFEXTRACT_REBUILD:-0}" == "1" || ! -s ./comp_order ]]; then
  CXX_HOST=""
  for cand in "${CXX:-}" "$ROOT/../.tools/llvm/bin/clang++" clang++-18 clang++-17 clang++; do
    if [[ -n "$cand" ]] && command -v "$cand" > /dev/null 2>&1; then
      CXX_HOST="$cand"
      break
    fi
  done
  if [[ -z "$CXX_HOST" ]]; then
    echo "ERROR: no C++ host compiler found for building comp_order helper" >&2
    exit 1
  fi
  ENWIK9_FILE=""
  for cand in "${ENWIK9_PATH:-}" "$ROOT/data/enwik9" "$ROOT/../data/enwik9" "$ROOT/enwik9"; do
    if [[ -n "$cand" && -f "$cand" ]]; then
      ENWIK9_FILE="$cand"
      break
    fi
  done
  if [[ -z "$ENWIK9_FILE" ]]; then
    echo "ERROR: ORD8 comp_order build requires enwik9. Run 'make data/enwik9' or set ENWIK9_PATH=/path/to/enwik9." >&2
    exit 1
  fi
  cat << 'EOF' > /tmp/ord_pack_main.cpp
#include "r1_reorder_transform.h"
int main(int argc, char** argv) {
  if (argc < 3) return 2;
  return r1_reorder::CompressArticleOrder(argv[1], argv[2], argc >= 4 ? argv[3] : "") ? 0 : 1;
}
EOF
  "$CXX_HOST" -O2 -std=c++17 -I"$ROOT/src" /tmp/ord_pack_main.cpp "$ROOT/src/r1_reorder_transform.cpp" -o /tmp/ord_pack
  /tmp/ord_pack "$ROOT/src/readalike_prepr/data/new_article_order" ./comp_order "$ENWIK9_FILE"
  rm -f /tmp/ord_pack_main.cpp /tmp/ord_pack
else
  echo "Reusing cached ./comp_order ($(wc -c < ./comp_order) bytes)"
fi
# the transformer weights are already losslessly compressed (FX2TFWC4, made by
# pysrc/weights_compress.py from the export of models/6m-q4-fp32.tch) and are
# loaded directly in that format, so they are appended as-is
cp $ROOT/models/6m-q4-fp32.tfwc3 ./comp_tfweights
# creating a header with size of the above files
./cmix_orig -h $(wc -c ./comp_dict | awk '{print $1}') $(wc -c ./comp_order | awk '{print $1}') 0 $(wc -c ./comp_tfweights | awk '{print $1}')

# merging the above files and setting permissions for the final executable file
if [ "$(uname -s)" = "Darwin" ]; then
  cp ./cmix_orig ./cmix
  cat ./comp_dict ./comp_order ./comp_tfweights header.dat > ./cmix.payload
else
  cat ./cmix_orig ./comp_dict ./comp_order ./comp_tfweights header.dat > ./cmix
fi
chmod +x ./cmix
