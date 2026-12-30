#include "EvalDetail.h"

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <iomanip>
#include <set>
#include <sstream>

using namespace mlir;

namespace veriton {

std::string fmtEvalElem(const CElem &e, Type ty, EvalFormat fmt) {
  if (e.poison)
    return "poison";
  unsigned bw = mlirScalarBitWidth(ty);
  uint64_t v = maskU(e.bits, bw);
  std::ostringstream oss;
  if (fmt == EvalFormat::SmtHex) {
    if (bw % 4 == 0) {
      oss << "#x" << std::hex << std::setw(static_cast<int>(bw / 4)) << std::setfill('0') << v;
    } else {
      oss << "#b";
      for (int b = static_cast<int>(bw) - 1; b >= 0; --b)
        oss << (((v >> b) & 1ULL) ? '1' : '0');
    }
    return oss.str();
  }
  if (isa<FloatType>(ty)) {
    llvm::APFloat f = toAPF(e.bits, ty);
    llvm::SmallVector<char, 32> s;
    f.toString(s);
    oss << std::string(s.data(), s.size()) << " (0x" << std::hex << e.bits << ")";
  } else {
    oss << "0x" << std::hex << v;
  }
  return oss.str();
}

std::string fmtCVal(const CVal &v, MLIRContext *ctx, bool full, EvalFormat fmt) {
  if (std::holds_alternative<CTensor>(v)) {
    const auto &tv = std::get<CTensor>(v);
    if (tv.elems.size() == 1)
      return fmtEvalElem(tv.elems[0], tv.elemTy, fmt);
    std::string s = "[";
    size_t lim = full ? tv.elems.size() : std::min<size_t>(tv.elems.size(), 8);
    for (size_t k = 0; k < lim; ++k) {
      if (k)
        s += ", ";
      s += fmtEvalElem(tv.elems[k], tv.elemTy, fmt);
    }
    if (tv.elems.size() > lim)
      s += ", ...";
    return s + "]";
  }
  Type i32Ty = IntegerType::get(ctx, 32);
  Type i64Ty = IntegerType::get(ctx, 64);
  if (std::holds_alternative<CTensorDesc>(v)) {
    const auto &td = std::get<CTensorDesc>(v);
    std::string s = "{base=" + fmtEvalElem(td.base, i64Ty, fmt) + ", shape=[";
    for (size_t d = 0; d < td.shape.size(); ++d) {
      if (d)
        s += ", ";
      s += fmtEvalElem(td.shape[d], i32Ty, fmt);
    }
    s += "], strides=[";
    for (size_t d = 0; d < td.strides.size(); ++d) {
      if (d)
        s += ", ";
      s += fmtEvalElem(td.strides[d], i64Ty, fmt);
    }
    s += "], pad=";
    s += td.padNaN ? "nan}" : "zero}";
    return s;
  }
  if (std::holds_alternative<CBufferDesc>(v)) {
    const auto &bd = std::get<CBufferDesc>(v);
    return "{base=" + fmtEvalElem(bd.base, i64Ty, fmt) +
           ", num_records=" + fmtEvalElem(bd.numRecords, i32Ty, fmt) + "}";
  }
  return "";
}

bool hasAnyPoison(const CVal &v) {
  if (std::holds_alternative<CTensor>(v)) {
    for (const auto &e : std::get<CTensor>(v).elems)
      if (e.poison)
        return true;
  } else if (std::holds_alternative<CTensorDesc>(v)) {
    const auto &td = std::get<CTensorDesc>(v);
    if (td.base.poison)
      return true;
    for (const auto &e : td.shape)
      if (e.poison)
        return true;
    for (const auto &e : td.strides)
      if (e.poison)
        return true;
  } else if (std::holds_alternative<CBufferDesc>(v)) {
    const auto &bd = std::get<CBufferDesc>(v);
    return bd.base.poison || bd.numRecords.poison;
  } else if (std::holds_alternative<CMemDesc>(v)) {
    return std::get<CMemDesc>(v).poison;
  }
  return false;
}

CTensorDesc makeDefaultTensorDesc(Type tdType, uint64_t baseAddr, uint64_t dimScale,
                                  uint64_t dimBias, bool padNaN) {
  auto tdTy = cast<triton::TensorDescType>(tdType);
  auto bsh = tdTy.getShape();
  CTensorDesc td;
  td.blockShape.assign(bsh.begin(), bsh.end());
  td.elemTy = tdTy.getSignlessBlockType().getElementType();
  td.base = CElem{false, baseAddr};
  td.shape.resize(bsh.size());
  td.strides.resize(bsh.size());
  uint64_t stride = 1;
  for (int d = static_cast<int>(bsh.size()) - 1; d >= 0; --d) {
    uint64_t dimSz = static_cast<uint64_t>(bsh[d]) * dimScale + dimBias;
    td.shape[d] = CElem{false, dimSz};
    td.strides[d] = CElem{false, stride};
    stride *= std::max<uint64_t>(dimSz, 1);
  }
  td.padNaN = padNaN;
  return td;
}

void applyConcreteConfig(EvalState &st, const ConcreteRunConfig &cfg, unsigned unroll) {
  st.maxUnroll = unroll;
  for (int d = 0; d < 3; ++d) {
    st.progId[d] = cfg.progId[d];
    st.numProgs[d] = cfg.numProgs[d];
  }
  for (const auto &[base, bytes] : cfg.memInits)
    for (size_t k = 0; k < bytes.size(); ++k)
      st.mem[base + k] = {false, bytes[k]};
}

bool buildConcreteArgs(Operation *fn, const std::map<unsigned, std::string> &argMap,
                       std::vector<CVal> &args, std::string &errOut, bool &isUnsupported) {
  isUnsupported = false;
  args.clear();
  auto fi = cast<FunctionOpInterface>(fn);
  for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
    Type ty = fi.getArgumentTypes()[i];
    if (!isSupportedEvalType(ty)) {
      isUnsupported = true;
      errOut = "unsupported arg type";
      return false;
    }
    if (isa<triton::TensorDescType>(ty)) {
      if (argMap.count(i)) {
        errOut = "cannot pin non-tensor argument --arg=" + std::to_string(i);
        return false;
      }
      args.push_back(
          makeDefaultTensorDesc(ty, 0x10000ULL + static_cast<uint64_t>(i) * 0x10000ULL, 2, 0));
      continue;
    }
    if (argMap.count(i)) {
      auto parsed = parseArgTensor(argMap.at(i), ty, &errOut);
      if (!parsed)
        return false;
      args.push_back(std::move(*parsed));
      continue;
    }
    auto sh = getShapeVec(ty);
    Type ety = getElemType(ty);
    size_t n = numelFromShape(sh);
    std::vector<CElem> elems(n, {false, 0});
    DictionaryAttr argAttrs = fi.getArgAttrDict(i);
    auto contVec =
        argAttrs ? parseHintIntVec(argAttrs.get("tt.contiguity")) : llvm::SmallVector<int64_t, 4>{};
    bool hasCont = false;
    for (int64_t c : contVec)
      if (c > 1)
        hasCont = true;
    if (hasCont && !sh.empty() && isa<IntegerType, IndexType, triton::PointerType>(ety)) {
      unsigned bw = mlirScalarBitWidth(ety);
      unsigned ptrStride =
          isa<triton::PointerType>(ety)
              ? mlirScalarByteWidth(cast<triton::PointerType>(ety).getPointeeType())
              : 1;
      auto strides = computeRowMajorStrides(sh);
      for (size_t f = 0; f < n; ++f) {
        uint64_t v = 0;
        for (size_t d = 0; d < sh.size(); ++d) {
          int64_t cont = (d < contVec.size() && contVec[d] > 1) ? contVec[d] : 1;
          if (cont > 1) {
            int64_t cd = static_cast<int64_t>((f / strides[d]) % static_cast<size_t>(sh[d]));
            v += static_cast<uint64_t>(cd % cont) * ptrStride;
          }
        }
        elems[f] = {false, maskU(v, bw)};
      }
    }
    args.push_back(CTensor{sh, ety, std::move(elems)});
  }
  return true;
}

static ConcreteDiff checkConcreteOOB(const EvalState &sSt, const EvalState &tSt) {
  for (uint64_t a : tSt.readAddrs) {
    if (!sSt.readAddrs.count(a)) {
      std::string msg;
      llvm::raw_string_ostream os(msg);
      os << "tgt read addr 0x" << llvm::format_hex_no_prefix(a, 1) << " never read by src";
      return {ConcreteDiffKind::OOBReadUB, std::move(msg), a};
    }
  }
  for (uint64_t a : tSt.writeAddrs) {
    if (!sSt.writeAddrs.count(a)) {
      std::string msg;
      llvm::raw_string_ostream os(msg);
      os << "tgt wrote addr 0x" << llvm::format_hex_no_prefix(a, 1) << " never written by src";
      return {ConcreteDiffKind::OOBWriteUB, std::move(msg), a};
    }
  }
  return {};
}

ConcreteDiff compareConcreteRuns(MLIRContext *ctx, const EvalState &sSt, const EvalState &tSt,
                                 const std::vector<CVal> &sRets, const std::vector<CVal> &tRets,
                                 bool checkMemory, bool checkOOBBeforeReturns) {
  if (tSt.ub)
    return {ConcreteDiffKind::TargetUB, tSt.ubReason, 0};

  if (checkOOBBeforeReturns) {
    if (auto oob = checkConcreteOOB(sSt, tSt); oob.kind != ConcreteDiffKind::Equal)
      return oob;
  }

  if (sRets.size() != tRets.size())
    return {ConcreteDiffKind::Error, "return count mismatch", 0};

  Type i32Ty = IntegerType::get(ctx, 32);
  Type i64Ty = IntegerType::get(ctx, 64);
  bool anyPoisonViol = false;
  std::string firstValDetail;

  auto checkElem = [&](const CElem &se, const CElem &te, Type ty, const std::string &detail) {
    if (!se.poison && te.poison) {
      anyPoisonViol = true;
      if (firstValDetail.empty())
        firstValDetail = detail;
    } else if (!elemRefines(se, te, ty)) {
      if (firstValDetail.empty())
        firstValDetail = detail;
    }
  };

  for (size_t i = 0; i < sRets.size(); ++i) {
    if (sRets[i].index() != tRets[i].index())
      return {ConcreteDiffKind::Error, "ret[" + std::to_string(i) + "] value kind mismatch", 0};
    if (std::holds_alternative<CTensor>(sRets[i])) {
      const auto &sr = std::get<CTensor>(sRets[i]);
      const auto &tr = std::get<CTensor>(tRets[i]);
      if (sr.elems.size() != tr.elems.size())
        return {ConcreteDiffKind::ReturnVal,
                "ret[" + std::to_string(i) + "] size mismatch: src=" +
                    std::to_string(sr.elems.size()) + " != tgt=" + std::to_string(tr.elems.size()),
                0};
      for (size_t k = 0; k < sr.elems.size(); ++k) {
        if (!elemRefines(sr.elems[k], tr.elems[k], sr.elemTy)) {
          std::string det = "ret[" + std::to_string(i) + "][" + std::to_string(k) +
                            "]: src=" + fmtEvalElem(sr.elems[k], sr.elemTy) +
                            " != tgt=" + fmtEvalElem(tr.elems[k], tr.elemTy);
          checkElem(sr.elems[k], tr.elems[k], sr.elemTy, det);
        }
      }
    } else if (std::holds_alternative<CTensorDesc>(sRets[i])) {
      const auto &sd = std::get<CTensorDesc>(sRets[i]);
      const auto &td = std::get<CTensorDesc>(tRets[i]);
      if (sd.blockShape != td.blockShape || sd.shape.size() != td.shape.size() ||
          sd.strides.size() != td.strides.size() || sd.elemTy != td.elemTy)
        return {ConcreteDiffKind::ReturnVal,
                "ret[" + std::to_string(i) + "] descriptor metadata mismatch", 0};
      checkElem(sd.base, td.base, i64Ty, "ret[" + std::to_string(i) + "].base mismatch");
      for (size_t d = 0; d < sd.shape.size(); ++d)
        checkElem(sd.shape[d], td.shape[d], i32Ty,
                  "ret[" + std::to_string(i) + "].shape[" + std::to_string(d) + "] mismatch");
      for (size_t d = 0; d < sd.strides.size(); ++d)
        checkElem(sd.strides[d], td.strides[d], i64Ty,
                  "ret[" + std::to_string(i) + "].strides[" + std::to_string(d) + "] mismatch");
      if (sd.padNaN != td.padNaN && firstValDetail.empty())
        firstValDetail = "ret[" + std::to_string(i) + "].pad mismatch";
    } else if (std::holds_alternative<CBufferDesc>(sRets[i])) {
      const auto &sb = std::get<CBufferDesc>(sRets[i]);
      const auto &tb = std::get<CBufferDesc>(tRets[i]);
      std::string det = "ret[" + std::to_string(i) + "] buffer descriptor mismatch";
      checkElem(sb.base, tb.base, i64Ty, det);
      checkElem(sb.numRecords, tb.numRecords, i32Ty, det);
    } else if (!std::holds_alternative<CToken>(sRets[i])) {
      return {ConcreteDiffKind::Unsupported, "unsupported non-tensor return kind", 0};
    }
  }

  if (anyPoisonViol)
    return {ConcreteDiffKind::ReturnPoison, std::move(firstValDetail), 0};
  if (!firstValDetail.empty())
    return {ConcreteDiffKind::ReturnVal, std::move(firstValDetail), 0};

  if (!checkOOBBeforeReturns) {
    if (auto oob = checkConcreteOOB(sSt, tSt); oob.kind != ConcreteDiffKind::Equal)
      return oob;
  }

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
        std::string msg;
        llvm::raw_string_ostream os(msg);
        os << "addr=0x" << llvm::format_hex_no_prefix(a, 1) << " src=0x"
           << llvm::format_hex_no_prefix(sb, 2)
           << " != tgt=" << (tp ? std::string("poison") : ("0x" + llvm::utohexstr(tb)));
        return {ConcreteDiffKind::GlobalMem, std::move(msg), a};
      }
    }
  }
  if (sSt.volEvents != tSt.volEvents) {
    return {ConcreteDiffKind::Volatile,
            "src events=" + std::to_string(sSt.volEvents.size()) +
                " != tgt events=" + std::to_string(tSt.volEvents.size()),
            0};
  }
  return {};
}

ConcreteAxisInfoOutcome runConcreteAxisInfoCheck(ModuleOp mod, llvm::StringRef funcFilter,
                                                 const ConcreteRunConfig &cfg) {
  std::string hintErr;
  if (!validateModuleAxisHints(mod, hintErr))
    return {2, "EVAL_UNSUPPORTED: " + hintErr, false};

  auto calledPrivate = collectCalledPrivateFuncs(mod);
  llvm::SmallVector<Operation *, 8> targets;
  for (Operation &op : mod.getBody()->getOperations()) {
    auto fi = dyn_cast<FunctionOpInterface>(op);
    if (!fi || fi.isExternal())
      continue;
    if (!funcFilter.empty()) {
      if (fi.getName() != funcFilter)
        continue;
    } else if (fi.isPrivate() && calledPrivate.contains(&op)) {
      continue;
    }
    targets.push_back(&op);
  }
  if (targets.empty()) {
    if (!funcFilter.empty())
      return {2, "EVAL_ERROR: No matching defined functions found", true};
    return {0, "AXISINFO_CONCRETE_OK", false};
  }

  std::string idxErr;
  if (!validateArgIndices(targets, cfg.argMap, idxErr))
    return {2, "EVAL_ERROR: " + idxErr, true};

  ScopedArgAttrGuard argGuard(mod);
  triton::ModuleAxisInfoAnalysis axisAnalysis(mod);
  argGuard.restore();

  bool sawSrcUB = false;
  std::string firstSrcUbMsg;
  for (Operation *fn : targets) {
    std::vector<CVal> args;
    std::string argErr;
    bool isUnsup = false;
    if (!buildConcreteArgs(fn, cfg.argMap, args, argErr, isUnsup))
      return {2, std::string(isUnsup ? "EVAL_UNSUPPORTED: " : "EVAL_ERROR: ") + argErr, !isUnsup};

    EvalState st;
    applyConcreteConfig(st, cfg, cfg.maxUnroll);
    const auto *savedAttrs = argGuard.origAttrs(fn);
    for (unsigned i = 0; savedAttrs && i < args.size() && i < savedAttrs->size(); ++i)
      if (std::holds_alternative<CTensor>(args[i]))
        checkConcreteArgHintsUB(std::get<CTensor>(args[i]), (*savedAttrs)[i], st, "entry");

    std::vector<CVal> rets;
    std::vector<std::pair<Value, CVal>> rec;
    if (!st.ub && !ConcreteExec(st).execFunc(fn, args, rets, &rec))
      return {2, "EVAL_UNSUPPORTED: " + st.err, false};
    if (st.boundHit)
      return {2, "EVAL_BOUND_HIT: loop/recursion unroll bound reached", false};
    if (st.approxHit)
      return {2, "EVAL_APPROX: unmodeled approximation encountered", false};
    if (st.ub) {
      sawSrcUB = true;
      if (firstSrcUbMsg.empty())
        firstSrcUbMsg = "DISAGREE_SRC_UB: " + st.ubReason;
      continue;
    }

    for (auto &[val, cv] : rec) {
      if (!std::holds_alternative<CTensor>(cv))
        continue;
      const auto &tv = std::get<CTensor>(cv);
      bool isIntOrPtr = isa<IntegerType, IndexType, triton::PointerType>(tv.elemTy);
      bool isFloat = isa<FloatType>(tv.elemTy);
      if ((!isIntOrPtr && !isFloat) || tv.elems.empty())
        continue;
      auto *ai = axisAnalysis.getAxisInfo(val);
      if (!ai || ai->getRank() == 0)
        continue;
      unsigned bw = mlirScalarBitWidth(tv.elemTy);
      unsigned ptrStride =
          isa<triton::PointerType>(tv.elemTy)
              ? mlirScalarByteWidth(cast<triton::PointerType>(tv.elemTy).getPointeeType())
              : 1;
      auto sh = tv.shape;
      if (sh.empty())
        sh.push_back(1);
      if (static_cast<int>(sh.size()) != ai->getRank())
        continue;
      auto strides = computeRowMajorStrides(sh);
      if (isIntOrPtr) {
        if (auto cval = ai->getConstantValue()) {
          uint64_t exp = maskU(cval->zextOrTrunc(bw).getZExtValue(), bw);
          for (size_t i = 0; i < tv.elems.size(); ++i)
            if (!tv.elems[i].poison && maskU(tv.elems[i].bits, bw) != exp)
              return {1,
                      "CONFIRMED_AXISINFO: constantValue mismatch at [" + std::to_string(i) + "]",
                      false};
        }
      }
      for (size_t d = 0; d < sh.size(); ++d) {
        int64_t cont = std::max<int64_t>(1, ai->getContiguity(d));
        int64_t div = ai->getDivisibility(d);
        int64_t cons = std::max<int64_t>(1, ai->getConstancy(d));
        int64_t dimSz = sh[d];
        if (isIntOrPtr && (cont > 1 || div > 1)) {
          for (size_t baseF = 0; baseF < tv.elems.size(); ++baseF) {
            int64_t baseCd =
                static_cast<int64_t>((baseF / strides[d]) % static_cast<size_t>(dimSz));
            if ((baseCd % cont) != 0)
              continue;
            int64_t groupLen = std::min<int64_t>(cont, dimSz - baseCd);
            bool hasDef = false;
            uint64_t firstBase = 0;
            for (int64_t k = 0; k < groupLen; ++k) {
              size_t f = baseF + static_cast<size_t>(k) * strides[d];
              if (tv.elems[f].poison)
                continue;
              uint64_t impliedBase =
                  maskU(tv.elems[f].bits - static_cast<uint64_t>(k) * ptrStride, bw);
              if (cont > 1) {
                if (hasDef && impliedBase != firstBase) {
                  uint64_t exp = maskU(firstBase + static_cast<uint64_t>(k) * ptrStride, bw);
                  std::string msg;
                  llvm::raw_string_ostream os(msg);
                  os << "CONFIRMED_AXISINFO: contiguity=" << cont << " violated at [" << f
                     << "]: got 0x" << llvm::format_hex_no_prefix(maskU(tv.elems[f].bits, bw), 1)
                     << " != expected 0x" << llvm::format_hex_no_prefix(exp, 1);
                  return {1, std::move(msg), false};
                }
                if (!hasDef) {
                  firstBase = impliedBase;
                  hasDef = true;
                }
              }
              if (div > 1 && !isConcreteDivisibleBy(impliedBase, bw, static_cast<uint64_t>(div),
                                                    isa<triton::PointerType>(tv.elemTy))) {
                std::string msg;
                llvm::raw_string_ostream os(msg);
                os << "CONFIRMED_AXISINFO: divisibility=" << div << " violated at [" << f
                   << "]: base=0x" << llvm::format_hex_no_prefix(impliedBase, 1);
                return {1, std::move(msg), false};
              }
            }
          }
        }
        if (cons > 1) {
          bool broadcastDimUniform = false;
          if (Operation *defOp = val.getDefiningOp()) {
            if (isa<triton::SplatOp>(defOp)) {
              broadcastDimUniform = true;
            } else if (auto bc = dyn_cast<triton::BroadcastOp>(defOp)) {
              auto srcShape = getShapeVec(bc.getSrc().getType());
              if (d < srcShape.size() && srcShape[d] == 1)
                broadcastDimUniform = true;
            }
          }
          for (size_t baseF = 0; baseF < tv.elems.size(); ++baseF) {
            int64_t baseCd =
                static_cast<int64_t>((baseF / strides[d]) % static_cast<size_t>(dimSz));
            if ((baseCd % cons) != 0)
              continue;
            int64_t groupLen = std::min<int64_t>(cons, dimSz - baseCd);
            if (groupLen <= 1)
              continue;
            if (isFloat && !broadcastDimUniform) {
              for (int64_t k = 0; k < groupLen; ++k) {
                size_t f = baseF + static_cast<size_t>(k) * strides[d];
                if (!tv.elems[f].poison && tv.elems[f].anyZero)
                  return {2, "EVAL_APPROX: unmodeled approximation encountered", false};
              }
            }
            bool hasDef = false;
            uint64_t firstBits = 0;
            for (int64_t k = 0; k < groupLen; ++k) {
              size_t f = baseF + static_cast<size_t>(k) * strides[d];
              if (tv.elems[f].poison)
                continue;
              uint64_t curBits = maskU(tv.elems[f].bits, bw);
              if (hasDef && curBits != firstBits)
                return {1,
                        "CONFIRMED_AXISINFO: constancy=" + std::to_string(cons) + " violated at [" +
                            std::to_string(f) + "]",
                        false};
              if (!hasDef) {
                firstBits = curBits;
                hasDef = true;
              }
            }
          }
        }
      }
    }
  }
  if (sawSrcUB)
    return {3, firstSrcUbMsg, false};
  return {0, "AXISINFO_CONCRETE_OK", false};
}

} // namespace veriton
