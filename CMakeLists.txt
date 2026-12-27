cmake_minimum_required(VERSION 3.20)
project(veriton LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Path to a CMake file exporting TRITON_TOOL_INCLUDE_DIRS, TRITON_TOOL_DEFINES,
# TRITON_TOOL_OBJECTS, TRITON_TOOL_LINK_LIBS (and optionally Z3_* variables).
set(TRITON_LINK_CMAKE "" CACHE FILEPATH "Path to triton_link.cmake generated from a Triton build")

if(NOT TRITON_LINK_CMAKE OR NOT EXISTS "${TRITON_LINK_CMAKE}")
  message(FATAL_ERROR
    "TRITON_LINK_CMAKE not found. Pass -DTRITON_LINK_CMAKE=/path/to/triton_link.cmake "
    "(see README.md for instructions on generating it from a Triton build).")
endif()

include("${TRITON_LINK_CMAKE}")

if(NOT Z3_INCLUDE_DIR)
  find_path(Z3_INCLUDE_DIR NAMES z3.h)
endif()
if(NOT Z3_LIBRARY)
  find_library(Z3_LIBRARY NAMES z3)
endif()
if(NOT Z3_INCLUDE_DIR OR NOT Z3_LIBRARY)
  message(FATAL_ERROR "Z3 headers/library not found. Set -DZ3_INCLUDE_DIR=... -DZ3_LIBRARY=...")
endif()

if(NOT Z3_LIB_DIR)
  get_filename_component(Z3_LIB_DIR "${Z3_LIBRARY}" DIRECTORY)
endif()

set(VERITON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Shared zero-Z3 MLIR / CLI helpers (compiled once, used by all three tools)
add_library(veriton_common OBJECT
  lib/Common/Common.cpp
)
target_include_directories(veriton_common PRIVATE ${VERITON_INCLUDE_DIR} ${TRITON_TOOL_INCLUDE_DIRS})
target_compile_definitions(veriton_common PRIVATE ${TRITON_TOOL_DEFINES})
target_compile_options(veriton_common PRIVATE -O2 -fno-exceptions -fno-rtti -D__STDC_FORMAT_MACROS)

# Shared Z3 symbolic memory model, control flow, per-op ::toSMT semantics, solver, and verifier
add_library(veriton_smt OBJECT
  lib/SMT/KnownBits.cpp
  lib/SMT/Z3Wrap.cpp
  lib/SMT/Solver.cpp
  lib/SMT/MemoryAnalysis.cpp
  lib/SMT/Memory.cpp
  lib/SMT/SharedMemory.cpp
  lib/SMT/ControlFlow.cpp
  lib/SMT/CFGExecutor.cpp
  lib/SMT/Semantics.cpp
  lib/SMT/Ops/ArithIntOps.cpp
  lib/SMT/Ops/ArithFpOps.cpp
  lib/SMT/Ops/ArithCastOps.cpp
  lib/SMT/Ops/MathOps.cpp
  lib/SMT/Ops/TritonElemOps.cpp
  lib/SMT/Ops/TritonShapeOps.cpp
  lib/SMT/Ops/TritonReduceDotOps.cpp
  lib/SMT/Ops/TritonMemOps.cpp
  lib/SMT/Ops/TritonDescOps.cpp
  lib/SMT/Ops/GpuOps.cpp
  lib/SMT/Verifier.cpp
  lib/SMT/AxisInfoVerifier.cpp
  lib/SMT/SingleExec.cpp
)
target_include_directories(veriton_smt PRIVATE ${VERITON_INCLUDE_DIR} ${TRITON_TOOL_INCLUDE_DIRS} ${Z3_INCLUDE_DIR})
target_compile_definitions(veriton_smt PRIVATE ${TRITON_TOOL_DEFINES})
target_compile_options(veriton_smt PRIVATE -O2 -fno-exceptions -fno-rtti -D__STDC_FORMAT_MACROS)

# Zero-Z3 concrete MLIR evaluator library (never links Z3)
add_library(veriton_eval OBJECT
  lib/Eval/EvalState.cpp
  lib/Eval/EvalControlFlow.cpp
  lib/Eval/Ops/ArithIntOps.cpp
  lib/Eval/Ops/ArithFpCastOps.cpp
  lib/Eval/Ops/MathOps.cpp
  lib/Eval/Ops/TritonElemShapeOps.cpp
  lib/Eval/Ops/TritonReduceDotOps.cpp
  lib/Eval/Ops/TritonMemDescOps.cpp
  lib/Eval/Ops/GpuOps.cpp
  lib/Eval/ConcretePrecheck.cpp
)
target_include_directories(veriton_eval PRIVATE ${VERITON_INCLUDE_DIR} ${TRITON_TOOL_INCLUDE_DIRS})
target_compile_definitions(veriton_eval PRIVATE ${TRITON_TOOL_DEFINES})
target_compile_options(veriton_eval PRIVATE -O2 -fno-exceptions -fno-rtti -D__STDC_FORMAT_MACROS)

function(add_veriton_tool name src use_smt)
  if(use_smt)
    add_executable(${name} ${src} $<TARGET_OBJECTS:veriton_common> $<TARGET_OBJECTS:veriton_smt> $<TARGET_OBJECTS:veriton_eval>)
    target_include_directories(${name} PRIVATE ${VERITON_INCLUDE_DIR} ${TRITON_TOOL_INCLUDE_DIRS} ${Z3_INCLUDE_DIR})
    target_link_options(${name} PRIVATE -fuse-ld=lld "-Wl,-rpath,${Z3_LIB_DIR}")
    target_link_libraries(${name} PRIVATE ${TRITON_TOOL_OBJECTS} ${TRITON_TOOL_LINK_LIBS} ${Z3_LIBRARY})
  else()
    add_executable(${name} ${src} $<TARGET_OBJECTS:veriton_common> $<TARGET_OBJECTS:veriton_eval>)
    target_include_directories(${name} PRIVATE ${VERITON_INCLUDE_DIR} ${TRITON_TOOL_INCLUDE_DIRS})
    target_link_options(${name} PRIVATE -fuse-ld=lld)
    target_link_libraries(${name} PRIVATE ${TRITON_TOOL_OBJECTS} ${TRITON_TOOL_LINK_LIBS})
  endif()
  target_compile_definitions(${name} PRIVATE ${TRITON_TOOL_DEFINES})
  target_compile_options(${name} PRIVATE -O2 -fno-exceptions -fno-rtti -D__STDC_FORMAT_MACROS)
endfunction()

add_veriton_tool(veriton-tv   tools/veriton-tv.cpp   ON)
add_veriton_tool(veriton-exec tools/veriton-exec.cpp ON)
add_veriton_tool(veriton-eval tools/veriton-eval.cpp OFF)

add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/triton-exec"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/tools/triton_exec.py"
                                   "${CMAKE_CURRENT_BINARY_DIR}/triton-exec"
  COMMAND chmod +x "${CMAKE_CURRENT_BINARY_DIR}/triton-exec"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/triton_exec.py"
  COMMENT "Installing triton-exec wrapper into build directory"
)
add_custom_target(triton-exec-bin ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/triton-exec")

find_program(LIT_EXECUTABLE NAMES lit llvm-lit)
if(LIT_EXECUTABLE)
  add_custom_target(check-veriton
    COMMAND ${CMAKE_COMMAND} -E env VERITON_BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}
            ${LIT_EXECUTABLE} -v -j 4 ${CMAKE_CURRENT_SOURCE_DIR}/tests
    DEPENDS veriton-tv veriton-exec veriton-eval triton-exec-bin
    COMMENT "Running Veriton lit regression suite"
  )
endif()
