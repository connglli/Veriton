#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace veriton {

// Escapes a string for JSON output (without surrounding quotes).
std::string jsonEscape(llvm::StringRef s);

//===----------------------------------------------------------------------===//
// Shared zero-Z3 MLIR / CLI utilities (used by veriton-tv, veriton-exec, veriton-eval)
//===----------------------------------------------------------------------===//

// Registers all Triton, MLIR, and func/inliner dialects required by Veriton tools.
void registerVeritonDialects(mlir::DialectRegistry &registry);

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
bool runPassPipeline(mlir::MLIRContext &ctx, mlir::ModuleOp mod, llvm::StringRef pipeline,
                     std::string &errOut, bool &verifierFailed);

struct ComparisonPair {
  std::string label;
  mlir::Operation *src = nullptr;
  mlir::Operation *tgt = nullptr;
};

struct LoadedComparison {
  mlir::OwningOpRef<mlir::ModuleOp> srcMod;
  mlir::OwningOpRef<mlir::ModuleOp> tgtMod;
  std::vector<ComparisonPair> pairs;
  bool isSingleFilePair = false;
  bool verifierFailed = false;
  std::string error;
};

// Loads (src, tgt) function pairs from 1 or 2 MLIR inputs, optional --passes,
// or the default TTIR pipeline when a single file omits @src/@tgt and --passes.
bool loadComparisonPairs(mlir::MLIRContext &ctx, llvm::ArrayRef<std::string> inputFiles,
                         llvm::StringRef passes, llvm::StringRef funcFilter, LoadedComparison &out);

// Parses `--arg=<idx>=<val>` entries into a map.
bool parseArgAssignments(llvm::ArrayRef<std::string> rawArgs, std::map<unsigned, std::string> &out,
                         std::string &errOut);

// Checks that all `--arg` indices are in range for at least one target function.
bool validateArgIndices(llvm::ArrayRef<mlir::Operation *> funcs,
                        const std::map<unsigned, std::string> &argMap, std::string &errOut);

// Exception-free numeric parsers (safe under -fno-exceptions).
bool parseU64(llvm::StringRef s, uint64_t &out, unsigned radix = 0);
bool parseI64(llvm::StringRef s, int64_t &out, unsigned radix = 0);

//===----------------------------------------------------------------------===//
// Shared scalar / tensor literal parsing (zero-Z3, used by Eval and SingleExec)
//===----------------------------------------------------------------------===//

// Returns the IEEE/FP8 llvm::fltSemantics for supported MLIR FloatTypes, or nullptr.
const llvm::fltSemantics *getMLIRFloatSemantics(mlir::Type ty);

struct ParsedScalarAtom {
  bool isPoison = false;
  bool exactBits = true; // false for non-bit-specified NaN literals
  llvm::APInt bits;
};

// Parses a scalar literal ("poison", hex/bin/dec int, float decimal, or SMT-LIB2 FP).
std::optional<ParsedScalarAtom> parseScalarAtom(llvm::StringRef raw, mlir::Type elemTy);

// Tokenizes a scalar or bracketed `[a, b, ...]` tensor argument literal.
// For non-bracketed inputs, sets `isSplat = true` and emits a single trimmed token.
bool splitTensorArgTokens(llvm::StringRef raw, bool allowBracketList,
                          std::vector<std::string> &tokensOut, bool &isSplat, bool &hasEllipsis,
                          std::string *errOut = nullptr);

//===----------------------------------------------------------------------===//
// Shared bit, shape, indexing, and formatting helpers
//===----------------------------------------------------------------------===//

inline constexpr size_t kMaxTensorElements = 1u << 20;

inline uint64_t maskBits(uint64_t v, unsigned bw) {
  return (bw >= 64) ? v : (v & ((1ULL << bw) - 1ULL));
}

inline int64_t sextBits(uint64_t v, unsigned bw) {
  v = maskBits(v, bw);
  if (bw == 0 || bw >= 64)
    return static_cast<int64_t>(v);
  uint64_t sign = 1ULL << (bw - 1);
  return static_cast<int64_t>((v ^ sign) - sign);
}

mlir::Type getElemType(mlir::Type ty);
llvm::SmallVector<int64_t, 4> getShapeVec(mlir::Type ty);
llvm::SmallVector<size_t, 4> computeRowMajorStrides(llvm::ArrayRef<int64_t> shape);
size_t numelFromShape(llvm::ArrayRef<int64_t> shape);
bool numelFromShapeChecked(llvm::ArrayRef<int64_t> shape, size_t &out,
                           size_t limit = kMaxTensorElements);
void coordsFromFlat(size_t flat, llvm::ArrayRef<int64_t> shape,
                    llvm::SmallVectorImpl<int64_t> &coords);
size_t flatFromCoords(llvm::ArrayRef<int64_t> coords, llvm::ArrayRef<int64_t> shape);
bool sortedInt64Overlap(llvm::ArrayRef<int64_t> a, llvm::ArrayRef<int64_t> b);
unsigned mlirScalarBitWidth(mlir::Type ty);
unsigned mlirScalarByteWidth(mlir::Type ty);

// Formats a Value's defining op (or the Value itself for block args) as text.
std::string formatValueOrDefOp(mlir::Value val);

// Formats a return-value mismatch description with tensor coordinates when ranked.
std::string formatMismatchLane(size_t retIdx, size_t flatIdx, llvm::ArrayRef<int64_t> shape,
                               llvm::StringRef srcStr, llvm::StringRef tgtStr);

//===----------------------------------------------------------------------===//
// Shared MLIR signature, op, call, and AxisInfo validation helpers
//===----------------------------------------------------------------------===//

// True if two MLIR types have matching structural kind, shape, and element type
// (ignoring Triton tensor/descriptor layout encodings).
bool typesStructurallyCompatible(mlir::Type a, mlir::Type b);

// Checks that two defined FunctionOpInterface ops have matching, compatible signatures.
bool checkFuncPairCompatible(mlir::Operation *srcFunc, mlir::Operation *tgtFunc,
                             std::string &errOut, bool evalStyle = false);

// Returns callee name for tt.call / func.call, or empty StringRef otherwise.
llvm::StringRef getDirectCalleeName(mlir::Operation *op);

// Collects all private functions called via tt.call / func.call in `mod`.
llvm::SmallPtrSet<mlir::Operation *, 16> collectCalledPrivateFuncs(mlir::ModuleOp mod);

// Returns true if `r` has multiple blocks or its single block ends with a
// branching terminator (e.g., a single-block cf.br / cf.cond_br self-loop).
inline bool regionUsesCFG(mlir::Region &r) {
  return !r.empty() &&
         (!r.hasOneBlock() || (!r.front().empty() && r.front().back().getNumSuccessors() > 0));
}

// RAII guard that snapshots and restores original argument attributes for all
// FunctionOpInterface ops (including external callees) in `mod`.
class ScopedArgAttrGuard {
public:
  explicit ScopedArgAttrGuard(mlir::ModuleOp mod);
  ~ScopedArgAttrGuard();
  ScopedArgAttrGuard(const ScopedArgAttrGuard &) = delete;
  ScopedArgAttrGuard &operator=(const ScopedArgAttrGuard &) = delete;
  void restore();
  const std::vector<mlir::DictionaryAttr> *origAttrs(mlir::Operation *fn) const;

private:
  llvm::DenseMap<mlir::Operation *, std::vector<mlir::DictionaryAttr>> saved_;
};

// Safely extracts 64-bit signed hint values from IntegerAttr or DenseIntElementsAttr
// (matching Triton's AxisInfo::initDimVectorFromHint).
llvm::SmallVector<int64_t, 4> parseHintIntVec(mlir::Attribute attr);

// Validates that all tt.divisibility/tt.contiguity/tt.constancy attributes and calls
// in a module are compatible with Triton's ModuleAxisInfoAnalysis without aborting.
bool validateModuleAxisHints(mlir::ModuleOp mod, std::string &errOut);

struct DotDims {
  int64_t batch = 1;
  int64_t M = 0;
  int64_t K = 0;
  int64_t N = 0;
  bool isFP = false;
};

bool validateDotOp(mlir::Operation &op, DotDims &dims, std::string &errOut);
bool validateAtomicRMWOp(mlir::Operation &op, size_t ptrNumel, size_t valNumel,
                         std::optional<size_t> maskNumel, std::string &errOut);
bool isLayoutOnlyConversionCast(mlir::Operation &op, std::string &errOut);
bool isValidRankReducedDescShape(llvm::ArrayRef<int64_t> accessShape,
                                 llvm::ArrayRef<int64_t> descBlockShape);

inline bool hasApproxFastMathFlags(mlir::arith::FastMathFlags fmf) {
  return mlir::arith::bitEnumContainsAny(
      fmf, mlir::arith::FastMathFlags::reassoc | mlir::arith::FastMathFlags::arcp |
               mlir::arith::FastMathFlags::contract | mlir::arith::FastMathFlags::afn);
}

} // namespace veriton
