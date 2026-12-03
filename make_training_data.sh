#!/bin/bash
set -euo pipefail

# Data extraction requires the non-minimal build because --ppmd-only,
# --save-ppmd-probs, and --save-article-boundaries are compiled out when
# -DFX2_SUBMISSION_MINIMAL is set. Re-run `FORCE_SELFEXTRACT_REBUILD=1
# ./build_and_construct_comp.sh` afterwards to restore the submission binary.
[ -f data/enwik9 ] || make data/enwik9
CFLAGS_DEFINES="-DSEED=923 -DUPDATE_LIMIT=3000" FORCE_SELFEXTRACT_REBUILD=1 ./build_and_construct_comp.sh

pushd run
./cmix -e ../data/enwik9 enwik9.comp --ppmd-only --save-ppmd-bytes ../data/ppmd-bytes.uint8 --save-ppmd-probs ../data/ppmd-probs.float16 --save-article-boundaries ../data/article-boundaries.int32
popd
