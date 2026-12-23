#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ASCEND_HOME_PATH:?source CANN first}"
cmake -S native/panda -B build/panda -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION="${SOC_VERSION:-Ascend910B3}"
cmake --build build/panda --parallel 1
test -s build/panda/lib/libpanda_step.so || test -s build/panda/libpanda_step.so
