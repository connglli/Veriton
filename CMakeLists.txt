cmake_minimum_required(VERSION 3.20)
project(veriton LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Path to a CMake file exporting TRITON_TOOL_INCLUDE_DIRS, TRITON_TOOL_DEFINES,
# TRITON_TOOL_OBJECTS, TRITON_TOOL_LINK_LIBS (and optionally Z3_* variables).
set(TRITON_LINK_CMAKE "" CACHE FILEPATH "Path to triton_link.cmake generated from a Triton build")
set(VERITON_TEST_JOBS 4 CACHE STRING "Parallel lit jobs for check-veriton")

if(NOT TRITON_LINK_CMAKE OR NOT EXISTS "${TRITON_LINK_CMAKE}")
  message(FATAL_ERROR
    "TRITON_LINK_CMAKE not found. Pass -DTRITON_LINK_CMAKE=/path/to/triton_link.cmake "
    "(see README.md for instructions on generating it from a Triton build).")
endif()

include("${TRITON_LINK_CMAKE}")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/VeritonSources.cmake")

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

find_program(VERITON_LLD_EXE NAMES ld.lld)
set(VERITON_LINKER_FLAGS "")
if(VERITON_LLD_EXE AND CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|GNU)$")
  list(APPEND VERITON_LINKER_FLAGS -fuse-ld=lld)
endif()

set(VERITON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")

set(VERITON_FUNC_INLINER_LIB "")
if(TARGET MLIRFuncInlinerExtension)
  set(VERITON_FUNC_INLINER_LIB MLIRFuncInlinerExtension)
else()
  unset(_veriton_func_inliner CACHE)
  foreach(_lib IN LISTS TRITON_TOOL_LINK_LIBS)
    if(_lib MATCHES "MLIRFuncDialect")
      get_filename_component(_mlir_lib_dir "${_lib}" DIRECTORY)
      find_library(_veriton_func_inliner NAMES MLIRFuncInlinerExtension
                   PATHS "${_mlir_lib_dir}" NO_DEFAULT_PATH)
      if(_veriton_func_inliner)
        set(VERITON_FUNC_INLINER_LIB "${_veriton_func_inliner}")
        break()
      endif()
      unset(_veriton_func_inliner CACHE)
    endif()
  endforeach()
  if(NOT VERITON_FUNC_INLINER_LIB)
    find_library(_veriton_func_inliner NAMES MLIRFuncInlinerExtension)
    if(_veriton_func_inliner)
      set(VERITON_FUNC_INLINER_LIB "${_veriton_func_inliner}")
    endif()
  endif()
  unset(_veriton_func_inliner CACHE)
endif()
if(NOT VERITON_FUNC_INLINER_LIB)
  message(FATAL_ERROR "MLIRFuncInlinerExtension library not found alongside MLIRFuncDialect.")
endif()

# Shared zero-Z3 MLIR / CLI helpers (compiled once, used by all three tools)
add_library(veriton_common OBJECT ${VERITON_COMMON_SOURCES})
target_include_directories(veriton_common PRIVATE ${VERITON_INCLUDE_DIR} ${TRITON_TOOL_INCLUDE_DIRS})
target_compile_definitions(veriton_common PRIVATE ${TRITON_TOOL_DEFINES} __STDC_FORMAT_MACROS)
target_compile_options(veriton_common PRIVATE -fno-exceptions -fno-rtti)

# Shared Z3 symbolic memory model, control flow, per-op ::toSMT semantics, solver, and verifier
add_library(veriton_smt STATIC ${VERITON_SMT_SOURCES})
target_include_directories(veriton_smt PRIVATE ${VERITON_INCLUDE_DIR} ${TRITON_TOOL_INCLUDE_DIRS} ${Z3_INCLUDE_DIR})
target_compile_definitions(veriton_smt PRIVATE ${TRITON_TOOL_DEFINES} __STDC_FORMAT_MACROS)
target_compile_options(veriton_smt PRIVATE -fno-exceptions -fno-rtti)

# Zero-Z3 concrete MLIR evaluator library (never links Z3)
add_library(veriton_eval OBJECT ${VERITON_EVAL_SOURCES})
target_include_directories(veriton_eval PRIVATE ${VERITON_INCLUDE_DIR} ${TRITON_TOOL_INCLUDE_DIRS})
target_compile_definitions(veriton_eval PRIVATE ${TRITON_TOOL_DEFINES} __STDC_FORMAT_MACROS)
target_compile_options(veriton_eval PRIVATE -fno-exceptions -fno-rtti)

function(add_veriton_tool name src use_smt use_eval)
  set(_objs $<TARGET_OBJECTS:veriton_common>)
  if(use_eval)
    list(APPEND _objs $<TARGET_OBJECTS:veriton_eval>)
  endif()
  add_executable(${name} ${src} ${_objs})
  if(use_smt)
    target_include_directories(${name} PRIVATE ${VERITON_INCLUDE_DIR} ${TRITON_TOOL_INCLUDE_DIRS} ${Z3_INCLUDE_DIR})
    target_link_options(${name} PRIVATE ${VERITON_LINKER_FLAGS})
    if(UNIX AND Z3_LIB_DIR)
      target_link_options(${name} PRIVATE "-Wl,-rpath,${Z3_LIB_DIR}")
    endif()
    target_link_libraries(${name} PRIVATE veriton_smt ${TRITON_TOOL_OBJECTS} ${VERITON_FUNC_INLINER_LIB} ${TRITON_TOOL_LINK_LIBS} ${Z3_LIBRARY})
  else()
    target_include_directories(${name} PRIVATE ${VERITON_INCLUDE_DIR} ${TRITON_TOOL_INCLUDE_DIRS})
    target_link_options(${name} PRIVATE ${VERITON_LINKER_FLAGS})
    target_link_libraries(${name} PRIVATE ${TRITON_TOOL_OBJECTS} ${VERITON_FUNC_INLINER_LIB} ${TRITON_TOOL_LINK_LIBS})
  endif()
  target_compile_definitions(${name} PRIVATE ${TRITON_TOOL_DEFINES} __STDC_FORMAT_MACROS)
  target_compile_options(${name} PRIVATE -fno-exceptions -fno-rtti)
endfunction()

add_veriton_tool(veriton-tv   tools/veriton-tv.cpp   ON  ON)
add_veriton_tool(veriton-exec tools/veriton-exec.cpp ON  OFF)
add_veriton_tool(veriton-eval tools/veriton-eval.cpp OFF ON)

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
            ${LIT_EXECUTABLE} -v -j ${VERITON_TEST_JOBS} ${CMAKE_CURRENT_SOURCE_DIR}/tests
    DEPENDS veriton-tv veriton-exec veriton-eval triton-exec-bin
    COMMENT "Running Veriton lit regression suite"
  )
endif()
