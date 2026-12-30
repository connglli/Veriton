#include "veriton/Common.h"

#include "RegisterTritonDialects.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <limits>
#include <sstream>

using namespace mlir;

namespace veriton {

void registerVeritonDialects(DialectRegistry &registry) {
  registerTritonDialects(registry);
  registry.insert<mlir::func::FuncDialect>();
  mlir::func::registerInlinerExtension(registry);
}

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

bool loadComparisonPairs(MLIRContext &ctx, llvm::ArrayRef<std::string> inputFiles,
                         llvm::StringRef passes, llvm::StringRef funcFilter,
                         LoadedComparison &out) {
  out = LoadedComparison{};
  auto collectPairs = [&](ModuleOp sMod, ModuleOp tMod, bool skipDeletedPrivate) -> bool {
    auto funcs = listDefinedFuncs(sMod, funcFilter);
    for (const auto &[nm, sf] : funcs) {
      Operation *tf = findFuncByName(tMod, nm);
      if (!tf && skipDeletedPrivate && funcFilter.empty()) {
        if (auto sym = dyn_cast<SymbolOpInterface>(sf); sym && sym.isPrivate())
          continue;
      }
      out.pairs.push_back(ComparisonPair{nm, sf, tf});
    }
    if (out.pairs.empty()) {
      out.error = "No matching defined functions found";
      return false;
    }
    return true;
  };

  auto runPipeline = [&](llvm::StringRef pipeline) -> bool {
    out.tgtMod = cast<ModuleOp>(out.srcMod->clone());
    if (!runPassPipeline(ctx, *out.tgtMod, pipeline, out.error, out.verifierFailed))
      return false;
    return collectPairs(*out.srcMod, *out.tgtMod, /*skipDeletedPrivate=*/true);
  };

  out.srcMod = parseMLIRFile(ctx, inputFiles[0], out.error);
  if (!out.srcMod)
    return false;

  if (inputFiles.size() == 2) {
    out.tgtMod = parseMLIRFile(ctx, inputFiles[1], out.error);
    if (!out.tgtMod)
      return false;
    return collectPairs(*out.srcMod, *out.tgtMod, /*skipDeletedPrivate=*/false);
  }

  if (!passes.empty())
    return runPipeline(passes);

  Operation *sf = findFuncByName(*out.srcMod, "src");
  Operation *tf = findFuncByName(*out.srcMod, "tgt");
  if (sf && tf) {
    if (!funcFilter.empty()) {
      out.error = "cannot use --func in single-file @src/@tgt mode";
      return false;
    }
    out.isSingleFilePair = true;
    out.pairs.push_back(ComparisonPair{"src => tgt", sf, tf});
    return true;
  }
  return runPipeline(kDefaultPassPipeline);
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

bool validateArgIndices(llvm::ArrayRef<Operation *> funcs,
                        const std::map<unsigned, std::string> &argMap, std::string &errOut) {
  if (argMap.empty())
    return true;
  unsigned maxArgs = 0;
  for (Operation *fn : funcs)
    if (auto fi = dyn_cast_or_null<FunctionOpInterface>(fn))
      maxArgs = std::max(maxArgs, fi.getNumArguments());
  for (const auto &[idx, _] : argMap) {
    if (idx >= maxArgs) {
      errOut = "--arg index " + std::to_string(idx) + " out of range (max function arity is " +
               std::to_string(maxArgs) + ")";
      return false;
    }
  }
  return true;
}

const llvm::fltSemantics *getMLIRFloatSemantics(Type ty) {
  if (isa<Float16Type>(ty))
    return &llvm::APFloat::IEEEhalf();
  if (isa<BFloat16Type>(ty))
    return &llvm::APFloat::BFloat();
  if (isa<Float32Type>(ty))
    return &llvm::APFloat::IEEEsingle();
  if (isa<Float64Type>(ty))
    return &llvm::APFloat::IEEEdouble();
  if (isa<Float8E5M2Type>(ty))
    return &llvm::APFloat::Float8E5M2();
  if (isa<Float8E4M3FNType>(ty))
    return &llvm::APFloat::Float8E4M3FN();
  return nullptr;
}

std::optional<ParsedScalarAtom> parseScalarAtom(llvm::StringRef raw, Type elemTy) {
  llvm::StringRef sr = raw.trim();
  if (sr.empty())
    return std::nullopt;
  unsigned bw = mlirScalarBitWidth(elemTy);
  if (bw == 0)
    return std::nullopt;
  if (sr == "poison")
    return ParsedScalarAtom{true, false, llvm::APInt(bw, 0)};

  auto parseUnsignedBits = [&](llvm::StringRef digits, unsigned radix, llvm::APInt &outAP) -> bool {
    if (digits.empty() || digits.front() == '-' || digits.front() == '+')
      return false;
    if (digits.getAsInteger(radix, outAP))
      return false;
    if (outAP.getActiveBits() > bw)
      return false;
    outAP = outAP.zextOrTrunc(bw);
    return true;
  };

  if (isa<FloatType>(elemTy)) {
    const llvm::fltSemantics *sem = getMLIRFloatSemantics(elemTy);
    if (!sem || bw > 64)
      return std::nullopt;
    auto fromAPF = [&](const llvm::APFloat &f, bool exact) -> ParsedScalarAtom {
      return ParsedScalarAtom{false, exact, f.bitcastToAPInt().zextOrTrunc(bw)};
    };
    if (sr.starts_with("#x") || sr.starts_with("0x") || sr.starts_with("0X")) {
      uint64_t bits = 0;
      if (!parseU64(sr.drop_front(2), bits, 16) || (bw < 64 && bits >= (1ULL << bw)))
        return std::nullopt;
      return ParsedScalarAtom{false, true, llvm::APInt(bw, bits)};
    }
    if (sr.starts_with("#b") || sr.starts_with("0b") || sr.starts_with("0B")) {
      uint64_t bits = 0;
      if (!parseU64(sr.drop_front(2), bits, 2) || (bw < 64 && bits >= (1ULL << bw)))
        return std::nullopt;
      return ParsedScalarAtom{false, true, llvm::APInt(bw, bits)};
    }
    if (sr.starts_with("(_ +zero"))
      return fromAPF(llvm::APFloat::getZero(*sem, false), true);
    if (sr.starts_with("(_ -zero"))
      return fromAPF(llvm::APFloat::getZero(*sem, true), true);
    if (sr.starts_with("(_ +oo")) {
      if (isa<Float8E4M3FNType>(elemTy))
        return std::nullopt;
      return fromAPF(llvm::APFloat::getInf(*sem, false), true);
    }
    if (sr.starts_with("(_ -oo")) {
      if (isa<Float8E4M3FNType>(elemTy))
        return std::nullopt;
      return fromAPF(llvm::APFloat::getInf(*sem, true), true);
    }
    if (sr.starts_with("(_ NaN"))
      return fromAPF(llvm::APFloat::getNaN(*sem), false);
    if (sr.starts_with("(fp ") && sr.ends_with(")")) {
      std::istringstream iss(sr.drop_front(4).drop_back(1).str());
      std::string sg, ex, si, extra;
      if (!(iss >> sg >> ex >> si) || (iss >> extra))
        return std::nullopt;
      auto parseBitTok = [](llvm::StringRef t, unsigned &nbits, uint64_t &out) -> bool {
        if (t.starts_with("#x")) {
          nbits = static_cast<unsigned>(t.size() - 2) * 4;
          return parseU64(t.drop_front(2), out, 16);
        }
        if (t.starts_with("#b")) {
          nbits = static_cast<unsigned>(t.size() - 2);
          return parseU64(t.drop_front(2), out, 2);
        }
        return false;
      };
      unsigned sb = 0, eb = 0, mb = 0;
      uint64_t sv = 0, ev = 0, mv = 0;
      if (!parseBitTok(sg, sb, sv) || !parseBitTok(ex, eb, ev) || !parseBitTok(si, mb, mv))
        return std::nullopt;
      if (sb != 1 || eb == 0 || mb == 0 || sb + eb + mb != bw)
        return std::nullopt;
      return ParsedScalarAtom{false, true, llvm::APInt(bw, (sv << (eb + mb)) | (ev << mb) | mv)};
    }
    if (isa<Float8E4M3FNType>(elemTy)) {
      std::string lo = sr.lower();
      if (lo == "inf" || lo == "+inf" || lo == "-inf" || lo == "infinity" || lo == "+infinity" ||
          lo == "-infinity")
        return std::nullopt;
    }
    llvm::APFloat f(*sem);
    auto res = f.convertFromString(sr, llvm::APFloat::rmNearestTiesToEven);
    if (!res) {
      llvm::consumeError(res.takeError());
      return std::nullopt;
    }
    return fromAPF(f, !f.isNaN());
  }

  if (!isa<IntegerType, IndexType, triton::PointerType>(elemTy))
    return std::nullopt;

  llvm::APInt ap(bw, 0);
  if (sr.starts_with("#x") || sr.starts_with("0x") || sr.starts_with("0X")) {
    if (!parseUnsignedBits(sr.drop_front(2), 16, ap))
      return std::nullopt;
    return ParsedScalarAtom{false, true, ap};
  }
  if (sr.starts_with("#b") || sr.starts_with("0b") || sr.starts_with("0B")) {
    if (!parseUnsignedBits(sr.drop_front(2), 2, ap))
      return std::nullopt;
    return ParsedScalarAtom{false, true, ap};
  }
  if (sr.starts_with("-0x") || sr.starts_with("-0X")) {
    if (!parseUnsignedBits(sr.drop_front(3), 16, ap))
      return std::nullopt;
    return ParsedScalarAtom{false, true, -ap};
  }
  if (sr.starts_with("-0b") || sr.starts_with("-0B")) {
    if (!parseUnsignedBits(sr.drop_front(3), 2, ap))
      return std::nullopt;
    return ParsedScalarAtom{false, true, -ap};
  }
  bool neg = sr.starts_with("-");
  llvm::StringRef magStr = neg ? sr.drop_front(1) : (sr.starts_with("+") ? sr.drop_front(1) : sr);
  if (magStr.empty() || magStr.front() == '-' || magStr.front() == '+')
    return std::nullopt;
  unsigned parseBits = std::max(bw + 1, 65u);
  llvm::APInt mag(parseBits, 0);
  if (magStr.getAsInteger(10, mag))
    return std::nullopt;
  if (neg)
    mag = -mag;
  return ParsedScalarAtom{false, true, mag.sextOrTrunc(bw)};
}

bool splitTensorArgTokens(llvm::StringRef raw, bool allowBracketList,
                          std::vector<std::string> &tokensOut, bool &isSplat, bool &hasEllipsis,
                          std::string *errOut) {
  tokensOut.clear();
  isSplat = false;
  hasEllipsis = false;
  llvm::StringRef trimmed = raw.trim();
  if (trimmed.empty()) {
    if (errOut)
      *errOut = "Empty tensor argument value";
    return false;
  }
  if (!allowBracketList || trimmed.front() != '[') {
    isSplat = true;
    tokensOut.push_back(trimmed.str());
    return true;
  }
  if (trimmed.size() < 2 || trimmed.back() != ']') {
    if (errOut)
      *errOut = "Malformed tensor list (missing closing ']'): " + raw.str();
    return false;
  }
  llvm::StringRef inner = trimmed.drop_front(1).drop_back(1);
  int dep = 0;
  bool sawComma = false;
  std::string cur;
  auto pushTok = [&]() -> bool {
    llvm::StringRef tok = llvm::StringRef(cur).trim();
    if (tok.empty()) {
      if (errOut)
        *errOut = "Invalid tensor element value: " + cur;
      return false;
    }
    if (hasEllipsis) {
      if (errOut)
        *errOut = "Ellipsis '...' is only allowed as the last element in tensor list: " + raw.str();
      return false;
    }
    if (tok == "...") {
      hasEllipsis = true;
      return true;
    }
    tokensOut.push_back(tok.str());
    return true;
  };
  for (char c : inner) {
    if (c == '(')
      ++dep;
    else if (c == ')')
      --dep;
    if (c == ',' && dep == 0) {
      sawComma = true;
      if (!pushTok())
        return false;
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  if (sawComma || !llvm::StringRef(cur).trim().empty()) {
    if (!pushTok())
      return false;
  }
  if (tokensOut.empty()) {
    if (errOut)
      *errOut = "Empty tensor list argument: " + raw.str();
    return false;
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

llvm::SmallVector<size_t, 4> computeRowMajorStrides(llvm::ArrayRef<int64_t> shape) {
  llvm::SmallVector<size_t, 4> strides(shape.size(), 1);
  for (int d = static_cast<int>(shape.size()) - 2; d >= 0; --d)
    strides[d] = strides[d + 1] * static_cast<size_t>(shape[d + 1]);
  return strides;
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

bool sortedInt64Overlap(llvm::ArrayRef<int64_t> a, llvm::ArrayRef<int64_t> b) {
  if (a.empty() || b.empty())
    return false;
  std::vector<int64_t> sa, sb;
  sa.reserve(a.size());
  sb.reserve(b.size());
  for (int64_t v : a)
    if (v >= 0)
      sa.push_back(v);
  for (int64_t v : b)
    if (v >= 0)
      sb.push_back(v);
  if (sa.empty() || sb.empty())
    return false;
  std::sort(sa.begin(), sa.end());
  std::sort(sb.begin(), sb.end());
  size_t i = 0, j = 0;
  while (i < sa.size() && j < sb.size()) {
    if (sa[i] == sb[j])
      return true;
    if (sa[i] < sb[j])
      ++i;
    else
      ++j;
  }
  return false;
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

std::string formatValueOrDefOp(Value val) {
  std::string out;
  llvm::raw_string_ostream os(out);
  if (Operation *def = val.getDefiningOp())
    def->print(os);
  else
    val.print(os);
  return out;
}

std::string formatMismatchLane(size_t retIdx, size_t flatIdx, llvm::ArrayRef<int64_t> shape,
                               llvm::StringRef srcStr, llvm::StringRef tgtStr) {
  llvm::SmallVector<int64_t, 4> coords;
  coordsFromFlat(flatIdx, shape, coords);
  std::string loc = "ret_" + std::to_string(retIdx) + "[";
  for (size_t d = 0; d < coords.size(); ++d) {
    if (d)
      loc += ", ";
    loc += std::to_string(coords[d]);
  }
  loc += "] (src=" + srcStr.str() + ", tgt=" + tgtStr.str() + ")";
  return loc;
}

static bool isKnownSupportedPointee(Type ty) {
  if (isa<IndexType>(ty))
    return true;
  if (auto it = dyn_cast<IntegerType>(ty))
    return it.getWidth() > 0;
  if (getMLIRFloatSemantics(ty))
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

bool checkFuncPairCompatible(Operation *srcFunc, Operation *tgtFunc, std::string &errOut,
                             bool evalStyle) {
  auto srcFI = dyn_cast_or_null<FunctionOpInterface>(srcFunc);
  auto tgtFI = dyn_cast_or_null<FunctionOpInterface>(tgtFunc);
  if (!srcFI || !tgtFI) {
    errOut = "Operations are not FunctionOpInterface";
    return false;
  }
  if (srcFI.isExternal() || tgtFI.isExternal()) {
    errOut = evalStyle ? "Cannot execute external function declaration"
                       : "Cannot verify external function declaration";
    return false;
  }
  auto srcArgTys = srcFI.getArgumentTypes();
  auto tgtArgTys = tgtFI.getArgumentTypes();
  auto srcResTys = srcFI.getResultTypes();
  auto tgtResTys = tgtFI.getResultTypes();
  const char *argPfx = evalStyle ? "argument " : "Argument ";
  const char *retPfx = evalStyle ? "return " : "Return ";
  if (srcArgTys.size() != tgtArgTys.size()) {
    errOut = std::string(argPfx) + "count mismatch";
    return false;
  }
  if (srcResTys.size() != tgtResTys.size()) {
    errOut = std::string(retPfx) + "count mismatch";
    return false;
  }
  for (unsigned i = 0; i < srcArgTys.size(); ++i) {
    if (!typesStructurallyCompatible(srcArgTys[i], tgtArgTys[i])) {
      errOut = std::string(argPfx) + std::to_string(i) + " type mismatch";
      return false;
    }
  }
  for (unsigned i = 0; i < srcResTys.size(); ++i) {
    if (!typesStructurallyCompatible(srcResTys[i], tgtResTys[i])) {
      errOut = std::string(retPfx) + std::to_string(i) + " type mismatch";
      return false;
    }
  }
  return true;
}

llvm::StringRef getDirectCalleeName(Operation *op) {
  if (auto tc = dyn_cast<triton::CallOp>(op))
    return tc.getCallee();
  if (auto fc = dyn_cast<func::CallOp>(op))
    return fc.getCallee();
  return {};
}

llvm::SmallPtrSet<Operation *, 16> collectCalledPrivateFuncs(ModuleOp mod) {
  llvm::DenseMap<Operation *, llvm::SmallVector<Operation *, 4>> calleesOf;
  llvm::SmallPtrSet<Operation *, 16> hasCaller;
  llvm::SmallVector<Operation *, 16> definedFuncs;
  for (Operation &topOp : mod.getBody()->getOperations()) {
    auto fi = dyn_cast<FunctionOpInterface>(topOp);
    if (!fi || fi.isExternal())
      continue;
    definedFuncs.push_back(&topOp);
    topOp.walk([&](Operation *op) {
      llvm::StringRef calleeName = getDirectCalleeName(op);
      if (calleeName.empty())
        return;
      if (auto callee = mod.lookupSymbol<FunctionOpInterface>(calleeName)) {
        if (!callee.isExternal()) {
          calleesOf[&topOp].push_back(callee.getOperation());
          hasCaller.insert(callee.getOperation());
        }
      }
    });
  }
  // Seed reachability from public defined functions and uncalled private roots so
  // mutually-recursive private cycles with no external entry are never all skipped.
  llvm::SmallVector<Operation *, 16> worklist;
  llvm::SmallPtrSet<Operation *, 16> reachable;
  for (Operation *fn : definedFuncs) {
    auto fi = cast<FunctionOpInterface>(fn);
    if (!fi.isPrivate() || !hasCaller.contains(fn)) {
      if (reachable.insert(fn).second)
        worklist.push_back(fn);
    }
  }
  llvm::SmallPtrSet<Operation *, 16> calledPrivate;
  while (!worklist.empty()) {
    Operation *cur = worklist.pop_back_val();
    for (Operation *dst : calleesOf.lookup(cur)) {
      auto dstFI = cast<FunctionOpInterface>(dst);
      if (dstFI.isPrivate())
        calledPrivate.insert(dst);
      if (reachable.insert(dst).second)
        worklist.push_back(dst);
    }
  }
  return calledPrivate;
}

ScopedArgAttrGuard::ScopedArgAttrGuard(ModuleOp mod) {
  for (Operation &topOp : mod.getBody()->getOperations()) {
    auto fi = dyn_cast<FunctionOpInterface>(topOp);
    if (!fi)
      continue;
    std::vector<DictionaryAttr> attrs;
    attrs.reserve(fi.getNumArguments());
    for (unsigned i = 0; i < fi.getNumArguments(); ++i)
      attrs.push_back(fi.getArgAttrDict(i));
    saved_[&topOp] = std::move(attrs);
  }
}

ScopedArgAttrGuard::~ScopedArgAttrGuard() { restore(); }

void ScopedArgAttrGuard::restore() {
  for (auto &[op, attrs] : saved_) {
    if (auto fi = dyn_cast<FunctionOpInterface>(op))
      for (unsigned i = 0; i < attrs.size() && i < fi.getNumArguments(); ++i)
        fi.setArgAttrs(i, attrs[i]);
  }
}

const std::vector<DictionaryAttr> *ScopedArgAttrGuard::origAttrs(Operation *fn) const {
  auto it = saved_.find(fn);
  return (it == saved_.end()) ? nullptr : &it->second;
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
  auto isUnsignedInt = [](Type ty) {
    auto it = dyn_cast<IntegerType>(ty);
    return it && it.isUnsigned();
  };
  if (auto ia = dyn_cast<IntegerAttr>(attr)) {
    if (auto v = apIntToSafeI64(ia.getValue(), isUnsignedInt(ia.getType())))
      out.push_back(*v);
  } else if (auto da = dyn_cast<DenseIntElementsAttr>(attr)) {
    bool isUnsigned = isUnsignedInt(da.getElementType());
    for (const llvm::APInt &ap : da.getValues<llvm::APInt>())
      out.push_back(apIntToSafeI64(ap, isUnsigned).value_or(0));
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
  constexpr const char *kBadTypeMsg =
      "Unsupported unranked, dynamic, or zero-sized type for AxisInfo analysis";
  mlir::SymbolTableCollection symTables;
  llvm::DenseMap<Operation *, llvm::SmallVector<Operation *, 4>> callEdges;
  bool ok = true;
  auto fail = [&](std::string msg) {
    errOut = std::move(msg);
    ok = false;
  };
  auto checkType = [&](Type ty) -> bool {
    if (!isSafeAxisInfoType(ty)) {
      fail(kBadTypeMsg);
      return false;
    }
    return true;
  };
  auto checkHint = [&](Attribute a, int64_t expectedRank, llvm::StringLiteral name) -> bool {
    if (!isSafeTritonAxisHintAttr(a, expectedRank)) {
      fail("Unsupported AxisInfo hint attribute format for " + name.str());
      return false;
    }
    return true;
  };

  mod.walk([&](Operation *op) {
    if (!ok)
      return;
    if (auto callOp = dyn_cast<CallOpInterface>(op)) {
      auto callee =
          dyn_cast_or_null<FunctionOpInterface>(callOp.resolveCallableInTable(&symTables));
      if (!callee)
        return fail("Unsupported indirect or unresolved call for AxisInfo analysis");
      if (callOp->getNumOperands() > callee.getNumArguments())
        return fail("Unsupported variadic or mismatched call arity for AxisInfo analysis");
      auto caller = op->getParentOfType<FunctionOpInterface>();
      if (!caller)
        return fail("Unsupported call outside function for AxisInfo analysis");
      callEdges[caller.getOperation()].push_back(callee.getOperation());
    }
    for (Type rt : op->getResultTypes())
      if (!checkType(rt))
        return;
    for (Region &reg : op->getRegions())
      for (Block &blk : reg)
        for (BlockArgument arg : blk.getArguments())
          if (!checkType(arg.getType()))
            return;
    if (auto ucast = dyn_cast<UnrealizedConversionCastOp>(op)) {
      if (ucast.getInputs().size() != 1 || ucast.getOutputs().size() != 1 ||
          axisInfoExpectedRank(ucast.getInputs()[0].getType()) !=
              axisInfoExpectedRank(ucast.getOutputs()[0].getType()))
        return fail("Unsupported rank-changing unrealized_conversion_cast for AxisInfo analysis");
    }
    for (llvm::StringLiteral name : kHints) {
      Attribute a = op->getDiscardableAttr(name);
      if (!a)
        continue;
      if (op->getNumResults() == 0) {
        if (!checkHint(a, 1, name))
          return;
      } else {
        for (Type rt : op->getResultTypes())
          if (!checkHint(a, axisInfoExpectedRank(rt), name))
            return;
      }
    }
    if (auto fi = dyn_cast<FunctionOpInterface>(op)) {
      auto argTys = fi.getArgumentTypes();
      for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
        if (!checkType(argTys[i]))
          return;
        if (DictionaryAttr attrs = fi.getArgAttrDict(i)) {
          int64_t expectedRank = axisInfoExpectedRank(argTys[i]);
          for (llvm::StringLiteral name : kHints)
            if (!checkHint(attrs.get(name), expectedRank, name))
              return;
        }
      }
      for (Type rt : fi.getResultTypes())
        if (!checkType(rt))
          return;
    }
  });
  if (!ok)
    return false;

  llvm::DenseMap<Operation *, uint8_t> color;
  auto hasCycle = [&](auto &self, Operation *u) -> bool {
    color[u] = 1;
    if (auto it = callEdges.find(u); it != callEdges.end()) {
      for (Operation *v : it->second) {
        uint8_t c = color.lookup(v);
        if (c == 1 || (c == 0 && self(self, v)))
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

bool validateDotOp(Operation &op, DotDims &dims, std::string &errOut) {
  auto o = cast<triton::DotOp>(op);
  auto aShape = getShapeVec(o.getA().getType());
  auto bShape = getShapeVec(o.getB().getType());
  auto cShape = getShapeVec(o.getC().getType());
  Type aElem = getElemType(o.getA().getType());
  Type bElem = getElemType(o.getB().getType());
  Type cElem = getElemType(o.getC().getType());

  dims = DotDims{};
  if (aShape.size() == 2 && bShape.size() == 2 && cShape.size() == 2 && aShape[1] == bShape[0] &&
      cShape[0] == aShape[0] && cShape[1] == bShape[1]) {
    dims.M = aShape[0];
    dims.K = aShape[1];
    dims.N = bShape[1];
  } else if (aShape.size() == 3 && bShape.size() == 3 && cShape.size() == 3 &&
             aShape[0] == bShape[0] && aShape[0] == cShape[0] && aShape[2] == bShape[1] &&
             cShape[1] == aShape[1] && cShape[2] == bShape[2]) {
    dims.batch = aShape[0];
    dims.M = aShape[1];
    dims.K = aShape[2];
    dims.N = bShape[2];
  } else {
    errOut = "Unsupported tt.dot rank or shape mismatch";
    return false;
  }
  if (getShapeVec(o.getType()) != cShape || getElemType(o.getType()) != cElem) {
    errOut = "Unsupported tt.dot result type mismatch";
    return false;
  }
  bool aIsFP = isa<FloatType>(aElem);
  bool bIsFP = isa<FloatType>(bElem);
  dims.isFP = isa<FloatType>(cElem);
  if (aIsFP != dims.isFP || bIsFP != dims.isFP) {
    errOut = "Unsupported mixed float/integer tt.dot operand types";
    return false;
  }
  if (!dims.isFP) {
    if (!isa<IntegerType>(aElem) || !isa<IntegerType>(bElem) || !isa<IntegerType>(cElem)) {
      errOut = "Unsupported non-integer tt.dot operand types";
      return false;
    }
    unsigned cbw = mlirScalarBitWidth(cElem);
    if (mlirScalarBitWidth(aElem) > cbw || mlirScalarBitWidth(bElem) > cbw) {
      errOut = "Unsupported integer tt.dot operand wider than accumulator";
      return false;
    }
  }
  return true;
}

bool validateAtomicRMWOp(Operation &op, size_t ptrNumel, size_t valNumel,
                         std::optional<size_t> maskNumel, std::string &errOut) {
  auto o = cast<triton::AtomicRMWOp>(op);
  Type valTy = o.getVal().getType();
  Type ety = getElemType(valTy);
  if (getElemType(o.getType()) != ety || getShapeVec(o.getType()) != getShapeVec(valTy) ||
      ptrNumel != valNumel || (maskNumel && *maskNumel != ptrNumel)) {
    errOut = "Unsupported tt.atomic_rmw operand/result type mismatch";
    return false;
  }
  bool isFP = isa<FloatType>(ety);
  auto rmwOp = o.getAtomicRmwOp();
  if (rmwOp == triton::RMWOp::FADD && !isFP) {
    errOut = "Unsupported tt.atomic_rmw fadd on non-float type";
    return false;
  }
  if (isFP && (rmwOp == triton::RMWOp::ADD || rmwOp == triton::RMWOp::AND ||
               rmwOp == triton::RMWOp::OR || rmwOp == triton::RMWOp::XOR ||
               rmwOp == triton::RMWOp::UMAX || rmwOp == triton::RMWOp::UMIN)) {
    errOut = "Unsupported integer tt.atomic_rmw op on float type";
    return false;
  }
  return true;
}

bool isLayoutOnlyConversionCast(Operation &op, std::string &errOut) {
  if (op.getNumOperands() != 1 || op.getNumResults() != 1) {
    errOut = "Unsupported conversion cast arity";
    return false;
  }
  Type inTy = op.getOperand(0).getType();
  Type outTy = op.getResult(0).getType();
  bool okTy = false;
  if (isa<triton::gpu::MemDescType>(inTy) && isa<triton::gpu::MemDescType>(outTy))
    okTy = getShapeVec(inTy) == getShapeVec(outTy) && getElemType(inTy) == getElemType(outTy);
  else
    okTy = typesStructurallyCompatible(inTy, outTy);
  if (!okTy) {
    errOut = "Unsupported non-layout-only conversion cast";
    return false;
  }
  return true;
}

bool isValidRankReducedDescShape(llvm::ArrayRef<int64_t> accessShape,
                                 llvm::ArrayRef<int64_t> descBlockShape) {
  if (accessShape.size() > descBlockShape.size())
    return false;
  size_t drop = descBlockShape.size() - accessShape.size();
  for (size_t i = 0; i < drop; ++i)
    if (descBlockShape[i] != 1)
      return false;
  for (size_t i = 0; i < accessShape.size(); ++i)
    if (descBlockShape[drop + i] != accessShape[i])
      return false;
  return true;
}

} // namespace veriton
