#!/usr/bin/env bash
# Everything, in order. Expect about half an hour: every image is described
# patch by patch on a CPU, which is the constraint the method was chosen for.
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/fetch.py       2>&1 | tee fetch.log
mouldline run                 2>&1 | tee run.log
python scripts/make_readme.py 2>&1 | tee readme.log
