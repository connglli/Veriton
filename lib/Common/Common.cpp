#include "veriton/Common.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <limits>

using namespace mlir;

namespace veriton {

std::string jsonEscape(llvm::StringRef s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (static_cast<unsigned char>(c) < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
        out += buf;
      } else {
        out.push_back(c);
      }
      break;
    }
  }
  return out;
}

OwningOpRef<ModuleOp> parseMLIRFile(MLIRContext &ctx, llvm::StringRef path, std::string &errOut) {
  auto bufOrErr = llvm::MemoryBuffer::getFileOrSTDIN(path);
  if (!bufOrErr) {
    errOut = "Cannot open " + path.str() + ": " + bufOrErr.getError().message();
    return nullptr;
  }
  llvm::SourceMgr sm;
  sm.AddNewSourceBuffer(std::move(*bufOrErr), llvm::SMLoc());
  auto mod = parseSourceFile<ModuleOp>(sm, &ctx);
  if (!mod)
    errOut = "Failed to parse MLIR file: " + path.str();
  return mod;
}

Operation *findFuncByName(ModuleOp mod, llvm::StringRef name) {
  for (Operation &op : mod.getBody()->getOperations()) {
    if (auto sym = dyn_cast<SymbolOpInterface>(op)) {
      if (sym.getName() == name && isa<FunctionOpInterface>(op))
        return &op;
    }
  }
  return nullptr;
}

std::vector<std::pair<std::string, Operation *>> listDefinedFuncs(ModuleOp mod,
                                                                  llvm::StringRef filter) {
  std::vector<std::pair<std::string, Operation *>> out;
  for (Operation &op : mod.getBody()->getOperations()) {
    auto sym = dyn_cast<SymbolOpInterface>(op);
    auto fi = dyn_cast<FunctionOpInterface>(op);
    if (!sym || !fi || fi.isExternal())
      continue;
    if (!filter.empty() && sym.getName() != filter)
      continue;
    out.emplace_back(sym.getName().str(), &op);
  }
  return out;
}

bool runPassPipeline(MLIRContext &ctx, ModuleOp mod, llvm::StringRef pipeline, std::string &errOut,
                     bool &verifierFailed) {
  verifierFailed = false;
  PassManager pm(&ctx);
  std::string pipe = pipeline.str();

  // PassManager is already anchored on builtin.module; strip an outer
  // builtin.module(...) wrapper if the caller passed triton-opt syntax.
  const std::string prefix = "builtin.module(";
  if (pipe.rfind(prefix, 0) == 0 && pipe.size() > prefix.size() && pipe.back() == ')') {
    int depth = 0;
    bool wrapsAll = true;
    for (size_t i = prefix.size() - 1; i < pipe.size(); ++i) {
      if (pipe[i] == '(')
        ++depth;
      else if (pipe[i] == ')') {
        --depth;
        if (depth == 0 && i + 1 != pipe.size()) {
          wrapsAll = false;
          break;
        }
      }
    }
    if (wrapsAll)
      pipe = pipe.substr(prefix.size(), pipe.size() - prefix.size() - 1);
  }

  if (failed(parsePassPipeline(pipe, pm))) {
    errOut = "Failed to parse pass pipeline: " + pipe;
    return false;
  }
  if (failed(pm.run(mod))) {
    if (failed(verify(mod))) {
      verifierFailed = true;
      errOut = "Pass pipeline produced invalid MLIR (verifier failure)!";
    } else {
      errOut = "Pass pipeline failed on module!";
    }
    return false;
  }
  if (failed(verify(mod))) {
    verifierFailed = true;
    errOut = "Pass pipeline produced invalid MLIR (verifier failure)!";
    return false;
  }
  return true;
}

bool parseU64(llvm::StringRef s, uint64_t &out, unsigned radix) {
  s = s.trim();
  if (s.empty() || s.front() == '-' || s.front() == '+')
    return false;
  return !s.getAsInteger(radix, out);
}

bool parseI64(llvm::StringRef s, int64_t &out, unsigned radix) {
  s = s.trim();
  if (s.empty())
    return false;
  return !s.getAsInteger(radix, out);
}

bool parseArgAssignments(llvm::ArrayRef<std::string> rawArgs, std::map<unsigned, std::string> &out,
                         std::string &errOut) {
  for (const std::string &a : rawArgs) {
    auto pos = a.find('=');
    if (pos == std::string::npos || pos == 0) {
      errOut = "Expected --arg=<idx>=<val>, got: " + a;
      return false;
    }
    uint64_t idx = 0;
    if (!parseU64(llvm::StringRef(a).substr(0, pos), idx, 10) ||
        idx > std::numeric_limits<unsigned>::max()) {
      errOut = "Invalid argument index in --arg=" + a;
      return false;
    }
    out[static_cast<unsigned>(idx)] = a.substr(pos + 1);
  }
  return true;
}

Type getElemType(Type ty) {
  if (auto st = dyn_cast<ShapedType>(ty))
    return st.getElementType();
  return ty;
}

llvm::SmallVector<int64_t, 4> getShapeVec(Type ty) {
  llvm::SmallVector<int64_t, 4> res;
  if (auto st = dyn_cast<ShapedType>(ty); st && st.hasRank()) {
    for (int64_t d : st.getShape())
      res.push_back(d);
  }
  return res;
}

size_t numelFromShape(llvm::ArrayRef<int64_t> shape) {
  size_t n = 1;
  for (int64_t d : shape)
    n *= static_cast<size_t>(d);
  return n;
}

bool numelFromShapeChecked(llvm::ArrayRef<int64_t> shape, size_t &out, size_t limit) {
  size_t n = 1;
  for (int64_t d : shape) {
    if (d <= 0)
      return false;
    size_t ud = static_cast<size_t>(d);
    if (ud > limit / n)
      return false;
    n *= ud;
  }
  out = n;
  return true;
}

void coordsFromFlat(size_t flat, llvm::ArrayRef<int64_t> shape,
                    llvm::SmallVectorImpl<int64_t> &coords) {
  coords.assign(shape.size(), 0);
  size_t rem = flat;
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
    coords[d] = static_cast<int64_t>(rem % static_cast<size_t>(shape[d]));
    rem /= static_cast<size_t>(shape[d]);
  }
}

size_t flatFromCoords(llvm::ArrayRef<int64_t> coords, llvm::ArrayRef<int64_t> shape) {
  size_t idx = 0;
  size_t stride = 1;
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
    idx += static_cast<size_t>(coords[d]) * stride;
    stride *= static_cast<size_t>(shape[d]);
  }
  return idx;
}

unsigned mlirScalarBitWidth(Type ty) {
  if (isa<IndexType>(ty) || isa<triton::PointerType>(ty))
    return 64;
  if (auto it = dyn_cast<IntegerType>(ty))
    return it.getWidth();
  if (auto ft = dyn_cast<FloatType>(ty))
    return ft.getWidth();
  return 8;
}

unsigned mlirScalarByteWidth(Type ty) {
  unsigned bits = mlirScalarBitWidth(ty);
  return std::max(1u, (bits + 7) / 8);
}

static bool isKnownSupportedPointee(Type ty) {
  if (isa<IndexType>(ty))
    return true;
  if (auto it = dyn_cast<IntegerType>(ty))
    return it.getWidth() > 0;
  if (isa<Float16Type, BFloat16Type, Float32Type, Float64Type, Float8E5M2Type, Float8E4M3FNType>(
          ty))
    return true;
  if (auto pt = dyn_cast<triton::PointerType>(ty))
    return isKnownSupportedPointee(pt.getPointeeType());
  return false;
}

bool typesStructurallyCompatible(Type a, Type b) {
  if (a == b)
    return true;
  if (auto ta = dyn_cast<RankedTensorType>(a)) {
    auto tb = dyn_cast<RankedTensorType>(b);
    return tb && ta.getShape() == tb.getShape() &&
           typesStructurallyCompatible(ta.getElementType(), tb.getElementType());
  }
  if (auto da = dyn_cast<triton::TensorDescType>(a)) {
    auto db = dyn_cast<triton::TensorDescType>(b);
    return db && da.getShape() == db.getShape() &&
           typesStructurallyCompatible(da.getSignlessBlockType().getElementType(),
                                       db.getSignlessBlockType().getElementType());
  }
  if (auto pa = dyn_cast<triton::PointerType>(a)) {
    auto pb = dyn_cast<triton::PointerType>(b);
    if (!pb)
      return false;
    if (!isKnownSupportedPointee(pa.getPointeeType()) ||
        !isKnownSupportedPointee(pb.getPointeeType()))
      return false;
    return mlirScalarByteWidth(pa.getPointeeType()) == mlirScalarByteWidth(pb.getPointeeType());
  }
  return false;
}

static std::optional<int64_t> apIntToSafeI64(const llvm::APInt &ap, bool isUnsigned) {
  if (isUnsigned) {
    if (ap.getActiveBits() > 63)
      return std::nullopt;
    return static_cast<int64_t>(ap.getZExtValue());
  }
  if (ap.getSignificantBits() > 64)
    return std::nullopt;
  return ap.getSExtValue();
}

llvm::SmallVector<int64_t, 4> parseHintIntVec(Attribute attr) {
  llvm::SmallVector<int64_t, 4> out;
  if (!attr)
    return out;
  if (auto ia = dyn_cast<IntegerAttr>(attr)) {
    bool isUnsigned = false;
    if (auto it = dyn_cast<IntegerType>(ia.getType()))
      isUnsigned = it.isUnsigned();
    if (auto v = apIntToSafeI64(ia.getValue(), isUnsigned))
      out.push_back(*v);
  } else if (auto da = dyn_cast<DenseIntElementsAttr>(attr)) {
    bool isUnsigned = false;
    if (auto it = dyn_cast<IntegerType>(da.getElementType()))
      isUnsigned = it.isUnsigned();
    for (const llvm::APInt &ap : da.getValues<llvm::APInt>()) {
      if (auto v = apIntToSafeI64(ap, isUnsigned))
        out.push_back(*v);
      else
        out.push_back(0);
    }
  } else if (auto arr = dyn_cast<DenseI32ArrayAttr>(attr)) {
    for (int32_t v : arr.asArrayRef())
      out.push_back(v);
  }
  return out;
}

static int64_t axisInfoExpectedRank(Type ty) {
  if (auto tt = dyn_cast<TensorType>(ty))
    return tt.hasRank() ? tt.getRank() : -1;
  if (auto pt = dyn_cast<triton::PointerType>(ty))
    if (auto tt = dyn_cast<TensorType>(pt.getPointeeType()))
      return tt.hasRank() ? tt.getRank() : -1;
  return 1;
}

static bool isSafeTritonAxisHintAttr(Attribute attr, int64_t expectedRank) {
  if (!attr)
    return true;
  if (auto ia = dyn_cast<IntegerAttr>(attr)) {
    Type ty = ia.getType();
    if (!ty.isIndex() && !ty.isSignlessInteger())
      return false;
    const llvm::APInt &ap = ia.getValue();
    if (ap.getActiveBits() > 64 || ap.getSignificantBits() > 64 || ap.getSExtValue() <= 0)
      return false;
    return expectedRank == 1;
  }
  if (auto da = dyn_cast<DenseElementsAttr>(attr)) {
    auto it = dyn_cast<IntegerType>(da.getElementType());
    if (!it || !it.isSignless() || it.getWidth() != 32)
      return false;
    if (expectedRank < 0 || da.getNumElements() != expectedRank)
      return false;
    for (int32_t v : da.getValues<int32_t>())
      if (v <= 0)
        return false;
    return true;
  }
  return true;
}

static bool isSafeAxisInfoType(Type ty) {
  if (auto pt = dyn_cast<triton::PointerType>(ty))
    return isSafeAxisInfoType(pt.getPointeeType());
  if (auto st = dyn_cast<ShapedType>(ty)) {
    if (!st.hasRank())
      return false;
    for (int64_t d : st.getShape())
      if (d <= 0)
        return false;
  }
  return true;
}

bool validateModuleAxisHints(ModuleOp mod, std::string &errOut) {
  constexpr llvm::StringLiteral kHints[] = {"tt.divisibility", "tt.contiguity", "tt.constancy"};
  mlir::SymbolTableCollection symTables;
  llvm::DenseMap<Operation *, llvm::SmallVector<Operation *, 4>> callEdges;
  bool ok = true;
  mod.walk([&](Operation *op) {
    if (!ok)
      return;
    if (auto callOp = dyn_cast<CallOpInterface>(op)) {
      Operation *resolved = callOp.resolveCallableInTable(&symTables);
      auto callee = dyn_cast_or_null<FunctionOpInterface>(resolved);
      if (!callee) {
        errOut = "Unsupported indirect or unresolved call for AxisInfo analysis";
        ok = false;
        return;
      }
      if (callOp->getNumOperands() > callee.getNumArguments()) {
        errOut = "Unsupported variadic or mismatched call arity for AxisInfo analysis";
        ok = false;
        return;
      }
      auto caller = op->getParentOfType<FunctionOpInterface>();
      if (!caller) {
        errOut = "Unsupported call outside function for AxisInfo analysis";
        ok = false;
        return;
      }
      callEdges[caller.getOperation()].push_back(callee.getOperation());
    }
    for (Type rt : op->getResultTypes()) {
      if (!isSafeAxisInfoType(rt)) {
        errOut = "Unsupported unranked, dynamic, or zero-sized type for AxisInfo analysis";
        ok = false;
        return;
      }
    }
    for (Region &reg : op->getRegions()) {
      for (Block &blk : reg) {
        for (BlockArgument arg : blk.getArguments()) {
          if (!isSafeAxisInfoType(arg.getType())) {
            errOut = "Unsupported unranked, dynamic, or zero-sized type for AxisInfo analysis";
            ok = false;
            return;
          }
        }
      }
    }
    if (auto ucast = dyn_cast<UnrealizedConversionCastOp>(op)) {
      if (ucast.getInputs().size() != 1 || ucast.getOutputs().size() != 1 ||
          axisInfoExpectedRank(ucast.getInputs()[0].getType()) !=
              axisInfoExpectedRank(ucast.getOutputs()[0].getType())) {
        errOut = "Unsupported rank-changing unrealized_conversion_cast for AxisInfo analysis";
        ok = false;
        return;
      }
    }
    for (llvm::StringLiteral name : kHints) {
      Attribute a = op->getDiscardableAttr(name);
      if (!a)
        continue;
      if (op->getNumResults() == 0) {
        if (!isSafeTritonAxisHintAttr(a, 1)) {
          errOut = "Unsupported AxisInfo hint attribute format for " + name.str();
          ok = false;
          return;
        }
      } else {
        for (Type rt : op->getResultTypes()) {
          if (!isSafeTritonAxisHintAttr(a, axisInfoExpectedRank(rt))) {
            errOut = "Unsupported AxisInfo hint attribute format for " + name.str();
            ok = false;
            return;
          }
        }
      }
    }
    if (auto fi = dyn_cast<FunctionOpInterface>(op)) {
      auto argTys = fi.getArgumentTypes();
      for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
        if (!isSafeAxisInfoType(argTys[i])) {
          errOut = "Unsupported unranked, dynamic, or zero-sized type for AxisInfo analysis";
          ok = false;
          return;
        }
        if (DictionaryAttr attrs = fi.getArgAttrDict(i)) {
          int64_t expectedRank = axisInfoExpectedRank(argTys[i]);
          for (llvm::StringLiteral name : kHints) {
            if (!isSafeTritonAxisHintAttr(attrs.get(name), expectedRank)) {
              errOut = "Unsupported AxisInfo hint attribute format for " + name.str();
              ok = false;
              return;
            }
          }
        }
      }
      for (Type rt : fi.getResultTypes()) {
        if (!isSafeAxisInfoType(rt)) {
          errOut = "Unsupported unranked, dynamic, or zero-sized type for AxisInfo analysis";
          ok = false;
          return;
        }
      }
    }
  });
  if (!ok)
    return false;
  llvm::DenseMap<Operation *, uint8_t> color;
  auto hasCycle = [&](auto &self, Operation *u) -> bool {
    color[u] = 1;
    auto it = callEdges.find(u);
    if (it != callEdges.end()) {
      for (Operation *v : it->second) {
        uint8_t c = color.lookup(v);
        if (c == 1)
          return true;
        if (c == 0 && self(self, v))
          return true;
      }
    }
    color[u] = 2;
    return false;
  };
  for (const auto &kv : callEdges) {
    if (color.lookup(kv.first) == 0 && hasCycle(hasCycle, kv.first)) {
      errOut = "Unsupported cyclic call graph for AxisInfo analysis";
      return false;
    }
  }
  return true;
}

} // namespace veriton
