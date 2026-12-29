#include "EvalDetail.h"

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <chrono>
#include <iomanip>
#include <sstream>

using namespace mlir;

namespace veriton {

namespace {

static std::string fmtHexAtom(const CElem &e, Type ty) {
  if (e.poison)
    return "poison";
  unsigned bw = mlirScalarBitWidth(ty);
  uint64_t v = maskU(e.bits, bw);
  std::ostringstream oss;
  if (bw % 4 == 0) {
    oss << "#x" << std::hex << std::setw(static_cast<int>(bw / 4)) << std::setfill('0') << v;
  } else {
    oss << "#b";
    for (int b = static_cast<int>(bw) - 1; b >= 0; --b)
      oss << (((v >> b) & 1ULL) ? '1' : '0');
  }
  return oss.str();
}

static std::string fmtTensorHex(const CTensor &tv, bool cexFull) {
  if (tv.elems.size() == 1)
    return fmtHexAtom(tv.elems[0], tv.elemTy);
  std::string s = "[";
  size_t lim = cexFull ? tv.elems.size() : std::min<size_t>(tv.elems.size(), 8);
  for (size_t k = 0; k < lim; ++k) {
    if (k)
      s += ", ";
    s += fmtHexAtom(tv.elems[k], tv.elemTy);
  }
  if (tv.elems.size() > lim)
    s += ", ...";
  return s + "]";
}

static uint64_t seedBitsForType(Type ety, unsigned probeIdx, unsigned argIdx, size_t lane) {
  if (isa<triton::PointerType>(ety))
    return 0x10000ULL + (static_cast<uint64_t>(argIdx) * 0x10000ULL) +
           static_cast<uint64_t>(probeIdx * 0x1000ULL) + static_cast<uint64_t>(lane * 64);
  if (isa<FloatType>(ety)) {
    double d = 0.0;
    if (probeIdx == 1) {
      d = 1.0 + static_cast<double>((argIdx + lane) % 5) * 0.25;
    } else if (probeIdx == 2) {
      uint64_t mix = (lane * 0x9E3779B97F4A7C15ULL) ^ ((argIdx + 1ULL) * 0xBF58476D1CE4E5B9ULL);
      int signedBucket = static_cast<int>((mix >> 24) % 129ULL) - 64;
      d = static_cast<double>(signedBucket) * 0.25 + ((lane == 1) ? 32.0 : 0.0);
    } else if (probeIdx == 3) {
      d = -(1.25 + static_cast<double>((argIdx + lane) % 5) * 0.5);
    }
    llvm::APFloat f(d);
    bool loses = false;
    f.convert(fpSem(ety), llvm::APFloat::rmNearestTiesToEven, &loses);
    return fromAPF(f);
  }
  unsigned bw = mlirScalarBitWidth(ety);
  if (probeIdx == 0)
    return 0;
  if (probeIdx == 1)
    return maskU(1ULL + lane, bw);
  if (probeIdx == 3)
    return maskU(static_cast<uint64_t>(-static_cast<int64_t>(1 + argIdx + lane)), bw);
  uint64_t mix = (0x5A3C19ULL * (argIdx + 1) + 17ULL * lane + 3ULL);
  return maskU(mix, bw);
}

static std::string fmtDescHex(const CTensorDesc &td, MLIRContext *ctx) {
  Type i32Ty = IntegerType::get(ctx, 32);
  Type i64Ty = IntegerType::get(ctx, 64);
  std::string s = "{base=" + fmtHexAtom(td.base, i64Ty) + ", shape=[";
  for (size_t d = 0; d < td.shape.size(); ++d) {
    if (d)
      s += ", ";
    s += fmtHexAtom(td.shape[d], i32Ty);
  }
  s += "], strides=[";
  for (size_t d = 0; d < td.strides.size(); ++d) {
    if (d)
      s += ", ";
    s += fmtHexAtom(td.strides[d], i64Ty);
  }
  s += "], pad=";
  s += td.padNaN ? "nan}" : "zero}";
  return s;
}

static std::string fmtBufDescHex(const CBufferDesc &bd, MLIRContext *ctx) {
  Type i32Ty = IntegerType::get(ctx, 32);
  Type i64Ty = IntegerType::get(ctx, 64);
  return "{base=" + fmtHexAtom(bd.base, i64Ty) +
         ", num_records=" + fmtHexAtom(bd.numRecords, i32Ty) + "}";
}

static std::map<std::string, std::string>
buildCexMap(MLIRContext *ctx, const std::vector<CVal> &args, const std::vector<CVal> &sRets,
            const std::vector<CVal> &tRets, bool cexFull, bool includeMismatchLane) {
  std::map<std::string, std::string> cex;
  for (size_t i = 0; i < args.size(); ++i) {
    if (std::holds_alternative<CTensor>(args[i]))
      cex["%arg" + std::to_string(i)] = fmtTensorHex(std::get<CTensor>(args[i]), cexFull);
    else if (std::holds_alternative<CTensorDesc>(args[i]))
      cex["%arg" + std::to_string(i)] = fmtDescHex(std::get<CTensorDesc>(args[i]), ctx);
    else if (std::holds_alternative<CBufferDesc>(args[i]))
      cex["%arg" + std::to_string(i)] = fmtBufDescHex(std::get<CBufferDesc>(args[i]), ctx);
  }
  for (size_t i = 0; i < sRets.size() && i < tRets.size(); ++i) {
    if (std::holds_alternative<CTensor>(sRets[i]) && std::holds_alternative<CTensor>(tRets[i])) {
      const auto &sr = std::get<CTensor>(sRets[i]);
      const auto &tr = std::get<CTensor>(tRets[i]);
      cex["src_ret_" + std::to_string(i)] = fmtTensorHex(sr, cexFull);
      cex["tgt_ret_" + std::to_string(i)] = fmtTensorHex(tr, cexFull);
      if (includeMismatchLane && sr.elems.size() > 1 && sr.elems.size() == tr.elems.size() &&
          !cex.count("mismatch_lane")) {
        for (size_t k = 0; k < sr.elems.size(); ++k) {
          if (!elemRefines(sr.elems[k], tr.elems[k], sr.elemTy)) {
            llvm::SmallVector<int64_t, 4> coords;
            coordsFromFlat(k, sr.shape, coords);
            std::string cs = "ret_" + std::to_string(i) + "[";
            for (size_t d = 0; d < coords.size(); ++d) {
              if (d)
                cs += ", ";
              cs += std::to_string(coords[d]);
            }
            cs += "] (src=" + fmtHexAtom(sr.elems[k], sr.elemTy) +
                  ", tgt=" + fmtHexAtom(tr.elems[k], tr.elemTy) + ")";
            cex["mismatch_lane"] = std::move(cs);
            break;
          }
        }
      }
    } else if (std::holds_alternative<CTensorDesc>(sRets[i]) &&
               std::holds_alternative<CTensorDesc>(tRets[i])) {
      cex["src_ret_" + std::to_string(i)] = fmtDescHex(std::get<CTensorDesc>(sRets[i]), ctx);
      cex["tgt_ret_" + std::to_string(i)] = fmtDescHex(std::get<CTensorDesc>(tRets[i]), ctx);
    } else if (std::holds_alternative<CBufferDesc>(sRets[i]) &&
               std::holds_alternative<CBufferDesc>(tRets[i])) {
      cex["src_ret_" + std::to_string(i)] = fmtBufDescHex(std::get<CBufferDesc>(sRets[i]), ctx);
      cex["tgt_ret_" + std::to_string(i)] = fmtBufDescHex(std::get<CBufferDesc>(tRets[i]), ctx);
    }
  }
  return cex;
}

} // namespace

ConcreteRefutation tryConcretePrecheck(Operation *srcFunc, Operation *tgtFunc, unsigned srcUnroll,
                                       unsigned tgtUnroll, bool checkMemory, bool cexFull) {
  auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  auto srcFI = dyn_cast<FunctionOpInterface>(srcFunc);
  auto tgtFI = dyn_cast<FunctionOpInterface>(tgtFunc);
  if (!srcFI || !tgtFI || srcFI.isExternal() || tgtFI.isExternal())
    return {};
  auto argTys = srcFI.getArgumentTypes();
  auto tgtArgTys = tgtFI.getArgumentTypes();
  auto srcResTys = srcFI.getResultTypes();
  auto tgtResTys = tgtFI.getResultTypes();
  if (argTys.size() != tgtArgTys.size() || srcResTys.size() != tgtResTys.size())
    return {};
  for (unsigned i = 0; i < argTys.size(); ++i)
    if (!typesStructurallyCompatible(argTys[i], tgtArgTys[i]))
      return {};
  for (unsigned i = 0; i < srcResTys.size(); ++i)
    if (!typesStructurallyCompatible(srcResTys[i], tgtResTys[i]))
      return {};

  // Conservatively bail out if arg hint attributes constrain valid inputs.
  for (unsigned i = 0; i < argTys.size(); ++i) {
    if (!isSupportedEvalType(argTys[i]))
      return {};
    for (DictionaryAttr d : {srcFI.getArgAttrDict(i), tgtFI.getArgAttrDict(i)}) {
      if (d && (d.contains("tt.divisibility") || d.contains("tt.contiguity") ||
                d.contains("tt.constancy")))
        return {};
    }
  }

  for (unsigned probe = 0; probe < 4; ++probe) {
    std::vector<CVal> args;
    args.reserve(argTys.size());
    for (unsigned i = 0; i < argTys.size(); ++i) {
      if (auto tdTy = dyn_cast<triton::TensorDescType>(argTys[i])) {
        CTensorDesc td;
        auto bsh = tdTy.getShape();
        td.blockShape.assign(bsh.begin(), bsh.end());
        td.elemTy = tdTy.getSignlessBlockType().getElementType();
        td.base = CElem{false, 0x10000ULL + static_cast<uint64_t>(i) * 0x10000ULL +
                                   static_cast<uint64_t>(probe) * 0x1000ULL};
        uint64_t stride = 1;
        td.shape.resize(bsh.size());
        td.strides.resize(bsh.size());
        for (int d = static_cast<int>(bsh.size()) - 1; d >= 0; --d) {
          uint64_t dimSz = static_cast<uint64_t>(bsh[d]) + probe;
          td.shape[d] = CElem{false, dimSz};
          td.strides[d] = CElem{false, stride};
          stride *= std::max<uint64_t>(dimSz, 1);
        }
        td.padNaN = (probe == 2);
        args.push_back(std::move(td));
        continue;
      }
      auto sh = getShapeVec(argTys[i]);
      Type ety = getElemType(argTys[i]);
      size_t n = numelFromShape(sh);
      CTensor tv{sh, ety, {}};
      tv.elems.reserve(n);
      for (size_t k = 0; k < n; ++k)
        tv.elems.push_back(CElem{false, seedBitsForType(ety, probe, i, k)});
      args.push_back(std::move(tv));
    }

    EvalState sSt, tSt;
    sSt.maxUnroll = srcUnroll;
    tSt.maxUnroll = tgtUnroll;
    std::vector<CVal> sRets, tRets;
    if (!ConcreteExec(sSt).execFunc(srcFunc, args, sRets) ||
        !ConcreteExec(tSt).execFunc(tgtFunc, args, tRets))
      return {};
    if (sSt.approxHit || tSt.approxHit)
      return {};
    if (sSt.boundHit || tSt.boundHit || sSt.ub)
      continue;

    MLIRContext *mctx = srcFunc->getContext();
    if (tSt.ub)
      return {true, "Source is more defined than target (target triggered UB)",
              buildCexMap(mctx, args, sRets, tRets, cexFull, false), elapsed()};
    for (uint64_t a : tSt.readAddrs)
      if (!sSt.readAddrs.count(a))
        return {true, "Source is more defined than target (target triggered UB)",
                buildCexMap(mctx, args, sRets, tRets, cexFull, false), elapsed()};
    for (uint64_t a : tSt.writeAddrs)
      if (!sSt.writeAddrs.count(a))
        return {true, "Source is more defined than target (target triggered UB)",
                buildCexMap(mctx, args, sRets, tRets, cexFull, false), elapsed()};

    bool anyPoisonViol = false;
    bool anyValViol = false;
    Type i32Ty = IntegerType::get(mctx, 32);
    Type i64Ty = IntegerType::get(mctx, 64);
    auto cmpElem = [&](const CElem &se, const CElem &te, Type ty) {
      if (!se.poison && te.poison)
        anyPoisonViol = true;
      else if (!elemRefines(se, te, ty))
        anyValViol = true;
    };
    for (size_t i = 0; i < sRets.size() && i < tRets.size(); ++i) {
      if (sRets[i].index() != tRets[i].index())
        return {};
      if (std::holds_alternative<CTensor>(sRets[i])) {
        const auto &sr = std::get<CTensor>(sRets[i]);
        const auto &tr = std::get<CTensor>(tRets[i]);
        if (sr.elems.size() != tr.elems.size())
          return {true, "Return element count mismatch",
                  buildCexMap(mctx, args, sRets, tRets, cexFull, false), elapsed()};
        for (size_t k = 0; k < sr.elems.size(); ++k)
          cmpElem(sr.elems[k], tr.elems[k], sr.elemTy);
      } else if (std::holds_alternative<CTensorDesc>(sRets[i])) {
        const auto &sd = std::get<CTensorDesc>(sRets[i]);
        const auto &td = std::get<CTensorDesc>(tRets[i]);
        if (sd.blockShape != td.blockShape || sd.shape.size() != td.shape.size() ||
            sd.strides.size() != td.strides.size() || sd.elemTy != td.elemTy)
          return {true, "Tensor descriptor return metadata mismatch",
                  buildCexMap(mctx, args, sRets, tRets, cexFull, false), elapsed()};
        cmpElem(sd.base, td.base, i64Ty);
        for (size_t d = 0; d < sd.shape.size(); ++d)
          cmpElem(sd.shape[d], td.shape[d], i32Ty);
        for (size_t d = 0; d < sd.strides.size(); ++d)
          cmpElem(sd.strides[d], td.strides[d], i64Ty);
        if (!sd.padPoison) {
          if (td.padPoison)
            anyPoisonViol = true;
          else if (sd.padNaN != td.padNaN)
            anyValViol = true;
        }
      } else if (std::holds_alternative<CBufferDesc>(sRets[i])) {
        const auto &sb = std::get<CBufferDesc>(sRets[i]);
        const auto &tb = std::get<CBufferDesc>(tRets[i]);
        cmpElem(sb.base, tb.base, i64Ty);
        cmpElem(sb.numRecords, tb.numRecords, i32Ty);
      } else if (!std::holds_alternative<CToken>(sRets[i])) {
        return {};
      }
    }
    if (anyPoisonViol)
      return {true, "Target is more poisonous than source",
              buildCexMap(mctx, args, sRets, tRets, cexFull, true), elapsed()};
    if (anyValViol)
      return {true, "Value mismatch", buildCexMap(mctx, args, sRets, tRets, cexFull, true),
              elapsed()};

    if (checkMemory) {
      std::set<uint64_t> allW = sSt.writeAddrs;
      allW.insert(tSt.writeAddrs.begin(), tSt.writeAddrs.end());
      for (uint64_t a : allW) {
        auto si = sSt.mem.find(a);
        auto ti = tSt.mem.find(a);
        bool sp = (si != sSt.mem.end()) ? si->second.first : false;
        uint8_t sb = (si != sSt.mem.end()) ? si->second.second : EvalState::initByte(a);
        bool tp = (ti != tSt.mem.end()) ? ti->second.first : false;
        uint8_t tb = (ti != tSt.mem.end()) ? ti->second.second : EvalState::initByte(a);
        if (!sp && (tp || sb != tb)) {
          auto cex = buildCexMap(mctx, args, sRets, tRets, cexFull, false);
          std::ostringstream oss;
          oss << "#x" << std::hex << a;
          cex["mem_probe_addr"] = oss.str();
          return {true, "Mismatch in global memory", std::move(cex), elapsed()};
        }
      }
    }
    if (sSt.volEvents != tSt.volEvents)
      return {true, "Volatile memory access mismatch",
              buildCexMap(mctx, args, sRets, tRets, cexFull, false), elapsed()};
  }
  return {};
}

} // namespace veriton
