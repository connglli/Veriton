#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace veriton {

// Escapes a string for JSON output (without surrounding quotes).
std::string jsonEscape(llvm::StringRef s);

//===----------------------------------------------------------------------===//
// Shared zero-Z3 MLIR / CLI utilities (used by veriton-tv, veriton-exec, veriton-eval)
//===----------------------------------------------------------------------===//

mlir::OwningOpRef<mlir::ModuleOp> parseMLIRFile(mlir::MLIRContext &ctx, llvm::StringRef path,
                                                std::string &errOut);

mlir::Operation *findFuncByName(mlir::ModuleOp mod, llvm::StringRef name);

std::vector<std::pair<std::string, mlir::Operation *>>
listDefinedFuncs(mlir::ModuleOp mod, llvm::StringRef filter = "");

// Default Triton TTIR optimization pipeline (matching Triton's make_ttir) used
// when a single input file does not define an @src/@tgt pair and --passes is omitted.
inline constexpr const char *kDefaultPassPipeline =
    "inline,canonicalize,triton-combine,triton-reorder-broadcast,cse,"
    "triton-licm,symbol-dce,triton-loop-unroll";

// Runs an MLIR pass pipeline on `mod` (stripping an outer `builtin.module(...)`
// wrapper if present) and verifies the resulting module.
// Returns true iff pipeline ran and MLIR verification succeeded.
bool runPassPipeline(mlir::MLIRContext &ctx, mlir::ModuleOp mod, llvm::StringRef pipeline,
                     std::string &errOut, bool &verifierFailed);

// Parses `--arg=<idx>=<val>` entries into a map.
bool parseArgAssignments(llvm::ArrayRef<std::string> rawArgs, std::map<unsigned, std::string> &out,
                         std::string &errOut);

// Exception-free numeric parsers (safe under -fno-exceptions).
bool parseU64(llvm::StringRef s, uint64_t &out, unsigned radix = 0);
bool parseI64(llvm::StringRef s, int64_t &out, unsigned radix = 0);

//===----------------------------------------------------------------------===//
// Shared scalar / tensor shape & indexing helpers
//===----------------------------------------------------------------------===//

inline constexpr size_t kMaxTensorElements = 1u << 20;

mlir::Type getElemType(mlir::Type ty);
llvm::SmallVector<int64_t, 4> getShapeVec(mlir::Type ty);
size_t numelFromShape(llvm::ArrayRef<int64_t> shape);
bool numelFromShapeChecked(llvm::ArrayRef<int64_t> shape, size_t &out,
                           size_t limit = kMaxTensorElements);
void coordsFromFlat(size_t flat, llvm::ArrayRef<int64_t> shape,
                    llvm::SmallVectorImpl<int64_t> &coords);
size_t flatFromCoords(llvm::ArrayRef<int64_t> coords, llvm::ArrayRef<int64_t> shape);
unsigned mlirScalarBitWidth(mlir::Type ty);
unsigned mlirScalarByteWidth(mlir::Type ty);

// True if two MLIR types have matching structural kind, shape, and element type
// (ignoring Triton tensor/descriptor layout encodings).
bool typesStructurallyCompatible(mlir::Type a, mlir::Type b);

// Safely extracts 64-bit signed hint values from IntegerAttr, DenseIntElementsAttr,
// or DenseI32ArrayAttr without asserting on non-signless, wide, or non-int attrs.
llvm::SmallVector<int64_t, 4> parseHintIntVec(mlir::Attribute attr);

// Validates that all tt.divisibility/tt.contiguity/tt.constancy attributes in a
// module are compatible with Triton's ModuleAxisInfoAnalysis without aborting.
bool validateModuleAxisHints(mlir::ModuleOp mod, std::string &errOut);

} // namespace veriton
