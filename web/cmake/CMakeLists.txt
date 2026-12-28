cmake_minimum_required(VERSION 3.20)
project(veriton_web C CXX)

if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "Configure web/cmake with emcmake")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(VERITON_ROOT "" CACHE PATH "Path to Veriton repository root")
set(TRITON_SRC_DIR "" CACHE PATH "Path to isolated Triton source checkout")
set(TRITON_BUILD_DIR "" CACHE PATH "Path to Emscripten Triton build directory")
set(Z3_INCLUDE_DIR "" CACHE PATH "Path to Z3 headers")
set(Z3_LIBRARY "" CACHE FILEPATH "Path to static Emscripten libz3.a")

find_package(MLIR REQUIRED CONFIG)
find_package(LLVM REQUIRED CONFIG)

set(VERITON_INCLUDE_DIR "${VERITON_ROOT}/include")
set(TRITON_INCLUDES
  "${TRITON_SRC_DIR}/bin"
  "${TRITON_SRC_DIR}/include"
  "${TRITON_SRC_DIR}"
  "${TRITON_BUILD_DIR}/include"
  "${TRITON_SRC_DIR}/third_party"
  "${TRITON_BUILD_DIR}/third_party"
  "${TRITON_SRC_DIR}/third_party/amd/include"
  "${TRITON_BUILD_DIR}/third_party/amd/include"
  "${TRITON_SRC_DIR}/third_party/nvidia/include"
  "${TRITON_BUILD_DIR}/third_party/nvidia/include"
  "${TRITON_SRC_DIR}/third_party/nvidia/hopper/include"
  "${TRITON_BUILD_DIR}/third_party/nvidia/hopper/include"
)

# Collect compiled Triton object files from the Emscripten Triton build.
set(TRITON_OBJECT_SUBDIRS
  lib/Analysis/CMakeFiles/TritonAnalysis.dir
  lib/Dialect/Triton/IR/CMakeFiles/TritonIR.dir
  lib/Dialect/Triton/Transforms/CMakeFiles/TritonTransforms.dir
  lib/Dialect/TritonGPU/IR/CMakeFiles/TritonGPUIR.dir
  lib/Dialect/TritonGPU/Transforms/CMakeFiles/TritonGPUTransforms.dir
  lib/Dialect/TritonNvidiaGPU/IR/CMakeFiles/TritonNvidiaGPUIR.dir
  lib/Dialect/TritonNvidiaGPU/Transforms/CMakeFiles/TritonNvidiaGPUTransforms.dir
  lib/Dialect/TritonInstrument/IR/CMakeFiles/TritonInstrumentIR.dir
  lib/Dialect/TritonInstrument/Transforms/CMakeFiles/TritonInstrumentTransforms.dir
  lib/Dialect/Gluon/IR/CMakeFiles/GluonIR.dir
  lib/Dialect/Gluon/Transforms/CMakeFiles/GluonTransforms.dir
  lib/Conversion/TritonToTritonGPU/CMakeFiles/TritonToTritonGPU.dir
  lib/Conversion/TritonGPUToLLVM/CMakeFiles/TritonGPUToLLVM.dir
  lib/Conversion/TritonInstrumentToLLVM/CMakeFiles/TritonInstrumentToLLVM.dir
  lib/Tools/CMakeFiles/TritonTools.dir
  third_party/f2reduce/CMakeFiles/f2reduce.dir
  third_party/nvidia/lib/Dialect/NVGPU/IR/CMakeFiles/NVGPUIR.dir
  third_party/nvidia/lib/Dialect/NVWS/IR/CMakeFiles/NVWSIR.dir
  third_party/nvidia/lib/Dialect/NVWS/Transforms/CMakeFiles/NVWSTransforms.dir
  third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/CMakeFiles/TritonNVIDIAGPUToLLVM.dir
  third_party/nvidia/hopper/lib/Transforms/CMakeFiles/NVHopperTransforms.dir
  third_party/amd/lib/Analysis/CMakeFiles/TritonAMDAnalysis.dir
  third_party/amd/lib/Dialect/TritonAMDGPU/IR/CMakeFiles/TritonAMDGPUIR.dir
  third_party/amd/lib/Dialect/TritonAMDGPU/Utility/CMakeFiles/TritonAMDUtils.dir
  third_party/amd/lib/Target/MFMASchedule/CMakeFiles/TritonAMDMFMASchedule.dir
  third_party/amd/lib/TritonAMDGPUToLLVM/CMakeFiles/TritonAMDGPUToLLVM.dir
  third_party/amd/lib/TritonAMDGPUDialectToLLVM/CMakeFiles/TritonAMDGPUDialectToLLVM.dir
  third_party/amd/lib/TritonAMDGPUTransforms/CMakeFiles/TritonAMDGPUTransforms.dir
)

set(TRITON_WEB_OBJECTS "")
foreach(subdir IN LISTS TRITON_OBJECT_SUBDIRS)
  file(GLOB_RECURSE objs "${TRITON_BUILD_DIR}/${subdir}/*.o")
  if(NOT objs)
    message(FATAL_ERROR "No compiled Triton objects found in ${TRITON_BUILD_DIR}/${subdir}")
  endif()
  list(APPEND TRITON_WEB_OBJECTS ${objs})
endforeach()

# Bundle Triton objects into a static archive so wasm-ld dead-strips unused units cleanly.
add_custom_command(
  OUTPUT "${CMAKE_BINARY_DIR}/libtriton_web.a"
  COMMAND "${CMAKE_AR}" rcs "${CMAKE_BINARY_DIR}/libtriton_web.a" ${TRITON_WEB_OBJECTS}
  DEPENDS ${TRITON_WEB_OBJECTS}
  COMMENT "Archiving Emscripten Triton libraries"
)
add_custom_target(triton_web_archive DEPENDS "${CMAKE_BINARY_DIR}/libtriton_web.a")

set(VERITON_COMMON_SRCS
  "${VERITON_ROOT}/lib/Common/Common.cpp"
)

set(VERITON_SMT_SRCS
  "${VERITON_ROOT}/lib/SMT/KnownBits.cpp"
  "${VERITON_ROOT}/lib/SMT/Z3Wrap.cpp"
  "${VERITON_ROOT}/lib/SMT/Solver.cpp"
  "${VERITON_ROOT}/lib/SMT/MemoryAnalysis.cpp"
  "${VERITON_ROOT}/lib/SMT/Memory.cpp"
  "${VERITON_ROOT}/lib/SMT/SharedMemory.cpp"
  "${VERITON_ROOT}/lib/SMT/ControlFlow.cpp"
  "${VERITON_ROOT}/lib/SMT/CFGExecutor.cpp"
  "${VERITON_ROOT}/lib/SMT/Semantics.cpp"
  "${VERITON_ROOT}/lib/SMT/Ops/ArithIntOps.cpp"
  "${VERITON_ROOT}/lib/SMT/Ops/ArithFpOps.cpp"
  "${VERITON_ROOT}/lib/SMT/Ops/ArithCastOps.cpp"
  "${VERITON_ROOT}/lib/SMT/Ops/MathOps.cpp"
  "${VERITON_ROOT}/lib/SMT/Ops/TritonElemOps.cpp"
  "${VERITON_ROOT}/lib/SMT/Ops/TritonShapeOps.cpp"
  "${VERITON_ROOT}/lib/SMT/Ops/TritonReduceDotOps.cpp"
  "${VERITON_ROOT}/lib/SMT/Ops/TritonMemOps.cpp"
  "${VERITON_ROOT}/lib/SMT/Ops/TritonDescOps.cpp"
  "${VERITON_ROOT}/lib/SMT/Ops/GpuOps.cpp"
  "${VERITON_ROOT}/lib/SMT/Verifier.cpp"
  "${VERITON_ROOT}/lib/SMT/AxisInfoVerifier.cpp"
  "${VERITON_ROOT}/lib/SMT/SingleExec.cpp"
)

set(VERITON_EVAL_SRCS
  "${VERITON_ROOT}/lib/Eval/EvalState.cpp"
  "${VERITON_ROOT}/lib/Eval/EvalControlFlow.cpp"
  "${VERITON_ROOT}/lib/Eval/Ops/ArithIntOps.cpp"
  "${VERITON_ROOT}/lib/Eval/Ops/ArithFpCastOps.cpp"
  "${VERITON_ROOT}/lib/Eval/Ops/MathOps.cpp"
  "${VERITON_ROOT}/lib/Eval/Ops/TritonElemShapeOps.cpp"
  "${VERITON_ROOT}/lib/Eval/Ops/TritonReduceDotOps.cpp"
  "${VERITON_ROOT}/lib/Eval/Ops/TritonMemDescOps.cpp"
  "${VERITON_ROOT}/lib/Eval/Ops/GpuOps.cpp"
  "${VERITON_ROOT}/lib/Eval/ConcretePrecheck.cpp"
)

add_executable(veriton
  veriton-web-main.cpp
  WebRegisterTritonDialects.cpp
  ${VERITON_COMMON_SRCS}
  ${VERITON_SMT_SRCS}
  ${VERITON_EVAL_SRCS}
  "${VERITON_ROOT}/tools/veriton-tv.cpp"
  "${VERITON_ROOT}/tools/veriton-exec.cpp"
  "${VERITON_ROOT}/tools/veriton-eval.cpp"
)

add_dependencies(veriton triton_web_archive)

set_source_files_properties("${VERITON_ROOT}/tools/veriton-tv.cpp" PROPERTIES
  COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/veriton-web-shim.h;-DVERITON_WEB_TOOL_TV")
set_source_files_properties("${VERITON_ROOT}/tools/veriton-exec.cpp" PROPERTIES
  COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/veriton-web-shim.h;-DVERITON_WEB_TOOL_EXEC")
set_source_files_properties("${VERITON_ROOT}/tools/veriton-eval.cpp" PROPERTIES
  COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/veriton-web-shim.h;-DVERITON_WEB_TOOL_EVAL")

target_include_directories(veriton PRIVATE
  "${VERITON_INCLUDE_DIR}"
  "${Z3_INCLUDE_DIR}"
  ${TRITON_INCLUDES}
)
target_include_directories(veriton SYSTEM PRIVATE
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
)

target_compile_definitions(veriton PRIVATE
  "TRITON_BACKENDS_TUPLE=(nvidia,amd)"
  __STDC_FORMAT_MACROS
)
target_compile_options(veriton PRIVATE -Os -fno-exceptions -fno-rtti)

target_link_libraries(veriton PRIVATE
  "${CMAKE_BINARY_DIR}/libtriton_web.a"
  "${Z3_LIBRARY}"
  MLIRParser
  MLIRPass
  MLIRTransforms
  MLIRTransformUtils
  MLIRAnalysis
  MLIRArithDialect
  MLIRArithTransforms
  MLIRArithToLLVM
  MLIRControlFlowDialect
  MLIRControlFlowToLLVM
  MLIRFuncDialect
  MLIRFuncTransforms
  MLIRGPUDialect
  MLIRGPUTransforms
  MLIRGPUToNVVMTransforms
  MLIRGPUToROCDLTransforms
  MLIRIndexDialect
  MLIRIndexToLLVM
  MLIRIR
  MLIRLLVMDialect
  MLIRLLVMCommonConversion
  MLIRMathDialect
  MLIRMathToLLVM
  MLIRNVVMDialect
  MLIRNVVMToLLVM
  MLIRROCDLDialect
  MLIRReconcileUnrealizedCasts
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRSCFToControlFlow
  MLIRUBDialect
  MLIRUBToLLVM
  MLIRSupport
  LLVMCore
  LLVMSupport
)

set_target_properties(veriton PROPERTIES
  SUFFIX ".mjs"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Export an ES6 factory so every browser/Node run executes in a fresh instance.
target_link_options(veriton PRIVATE
  -Os
  -fexceptions
  "-sMODULARIZE=1"
  "-sEXPORT_ES6=1"
  "-sINVOKE_RUN=0"
  "-sALLOW_MEMORY_GROWTH=1"
  "-sSTACK_SIZE=8388608"
  "-sEXPORTED_RUNTIME_METHODS=['callMain','FS','HEAPU8']"
  "-sENVIRONMENT=web,worker,node"
)
