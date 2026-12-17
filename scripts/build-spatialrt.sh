#!/usr/bin/env bash
# Compile the pinned SpatialRT kernels without modifying the Ascend installation.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
build="$PWD/build/spatialrt"
cmake -S third_party/spatialrt/ascend_npu -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION="${SOC_VERSION:-Ascend910B3}" \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build "$build" --parallel 1
test -s "$build/libspatialrt_ascend910b.so"
