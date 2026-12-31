# Shared source manifest included by both native CMakeLists.txt and web/cmake/CMakeLists.txt.
if(NOT DEFINED VERITON_SOURCES_ROOT)
  get_filename_component(VERITON_SOURCES_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
endif()

set(VERITON_COMMON_SOURCES
  "${VERITON_SOURCES_ROOT}/lib/Common/Common.cpp"
)

set(VERITON_SMT_SOURCES
  "${VERITON_SOURCES_ROOT}/lib/SMT/KnownBits.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Z3Wrap.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Solver.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/MemoryAnalysis.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Memory.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/SharedMemory.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/NvidiaAsyncMemory.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/ControlFlow.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/CFGExecutor.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Semantics.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/ArithIntOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/ArithFpOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/ArithCastOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/MathOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/TritonElemOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/TritonShapeOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/TritonReduceDotOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/TritonMemOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/TritonDescOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/GpuOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Ops/NvidiaAsyncOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/Verifier.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/AxisInfoVerifier.cpp"
  "${VERITON_SOURCES_ROOT}/lib/SMT/SingleExec.cpp"
)

set(VERITON_EVAL_SOURCES
  "${VERITON_SOURCES_ROOT}/lib/Eval/EvalState.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/NvidiaAsyncState.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/EvalControlFlow.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/EvalCompare.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/Ops/ArithIntOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/Ops/ArithFpCastOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/Ops/MathOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/Ops/TritonElemShapeOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/Ops/TritonReduceDotOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/Ops/TritonMemDescOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/Ops/GpuOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/Ops/NvidiaAsyncOps.cpp"
  "${VERITON_SOURCES_ROOT}/lib/Eval/ConcretePrecheck.cpp"
)
