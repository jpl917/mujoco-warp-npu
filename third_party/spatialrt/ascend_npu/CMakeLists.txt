# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.16)
project(SpatialRTAscendNPU LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Release required by CANN merge_mix_obj.sh)" FORCE)
endif()

if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B2")
endif()
set(RUN_MODE "npu")

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann-8.5.2")
    endif()
endif()

if(NOT DEFINED ASCEND_PYTHON_EXECUTABLE)
    find_program(_PY3_BIN NAMES python3 python PATHS /usr/local/python3.11.15/bin ENV PATH)
    if(_PY3_BIN)
        set(ASCEND_PYTHON_EXECUTABLE "${_PY3_BIN}")
    else()
        set(ASCEND_PYTHON_EXECUTABLE "python3")
    endif()
endif()

message(STATUS "[SpatialRT-Ascend] SOC_VERSION=${SOC_VERSION}, CANN=${ASCEND_CANN_PACKAGE_PATH}, PYTHON=${ASCEND_PYTHON_EXECUTABLE}")

include(${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/csrc)

# One __global__ __aicore__ kernel per .cpp target so CANN ascendc_pack_kernel registers each AIV ELF cleanly
ascendc_library(spatialrt_ascend910b_lf SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/k_ascend_render_lightfield.cpp
)

ascendc_library(spatialrt_ascend910b_gb SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/k_ascend_render_gbuffer.cpp
)

add_library(spatialrt_ascend910b SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/host_acl_helpers.cpp
)
target_include_directories(spatialrt_ascend910b PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${ASCEND_CANN_PACKAGE_PATH}/include
)
target_link_directories(spatialrt_ascend910b PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
)
target_link_options(spatialrt_ascend910b PRIVATE
    "-Wl,-rpath,$ORIGIN:$ORIGIN/lib"
)
target_link_libraries(spatialrt_ascend910b PRIVATE
    ascendcl
    spatialrt_ascend910b_lf
    spatialrt_ascend910b_gb
)
