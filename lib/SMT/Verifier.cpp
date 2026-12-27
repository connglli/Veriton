#include "veriton/Verifier.h"
#include "SemanticsDetail.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/raw_ostream.h"

#include <bit>
#include <chrono>
#include <limits>
#include <unordered_set>

using namespace mlir;

namespace veriton {

namespace {

static Z3Expr fpEqual(const Z3Expr &a, const Z3Expr &b) {
  // In SMT-LIB FloatingPoint theory, structural `=` equates all NaNs, distinguishes
  // +0.0 from -0.0, and avoids introducing fp.to_ieee_bv UF conversions.
  return a.eq(b);
}

static Z3Expr fpValueRefines(Z3Ctx &ctx, const Elem &src, const Elem &tgt) {
  Z3Expr exactEq = src.val.eq(tgt.val);
  if (!src.anyZero && !tgt.anyZero)
    return exactEq;
  Z3Expr srcAZ = elemAnyZero(ctx, src);
  Z3Expr tgtAZ = elemAnyZero(ctx, tgt);
  Z3Expr zeroAnyOk = srcAZ.land(src.val.fpIsZero()).land(tgt.val.fpIsZero());
  Z3Expr tgtExactOk = exactEq.land(tgtAZ.land(tgt.val.fpIsZero()).lnot());
  return zeroAnyOk.lor(tgtExactOk);
}

static Z3Expr elemValRefines(Z3Ctx &ctx, const Elem &src, const Elem &tgt, Type ty) {
  return isa<FloatType>(ty) ? fpValueRefines(ctx, src, tgt) : src.val.eq(tgt.val);
}

// Exact unsigned divisibility check: val % divK == 0.
// Uses low-bit extraction for powers of two to avoid bit-blasting a BV divider.
static Z3Expr isDivisibleBy(Z3Ctx &ctx, const Z3Expr &val, uint64_t divK) {
  if (divK <= 1)
    return ctx.boolVal(true);
  unsigned bw = val.bvSize();
  if ((divK & (divK - 1)) == 0) {
    unsigned tz = static_cast<unsigned>(std::countr_zero(divK));
    if (tz >= bw)
      return val.eq(ctx.bvVal(0, bw));
    return val.extract(tz - 1, 0).eq(ctx.bvVal(0, tz));
  }
  if (bw < 64 && divK >= (1ULL << bw))
    return val.eq(ctx.bvVal(0, bw));
  return val.bvurem(ctx.bvVal(divK, bw)).eq(ctx.bvVal(0, bw));
}

static llvm::SmallVector<int64_t, 4> parseHintDimVec(Attribute attr) {
  llvm::SmallVector<int64_t, 4> out;
  if (auto ia = dyn_cast_or_null<IntegerAttr>(attr)) {
    out.push_back(ia.getInt());
  } else if (auto da = dyn_cast_or_null<DenseElementsAttr>(attr)) {
    for (const llvm::APInt &v : da.getValues<llvm::APInt>())
      out.push_back(v.getSExtValue());
  } else if (auto ia32 = dyn_cast_or_null<DenseI32ArrayAttr>(attr)) {
    for (int32_t v : ia32.asArrayRef())
      out.push_back(v);
  }
  return out;
}

static void collectArgHintConstraints(Z3Ctx &ctx, const TensorVal &tv,
                                      DictionaryAttr attrs, bool isTargetUB,
                                      bool skipScalarDiv,
                                      std::vector<Z3Expr> &outConds) {
  if (!attrs || tv.elems.empty())
    return;
  auto contVec = parseHintDimVec(attrs.get("tt.contiguity"));
  auto divVec = parseHintDimVec(attrs.get("tt.divisibility"));
  auto consVec = parseHintDimVec(attrs.get("tt.constancy"));
  if (contVec.empty() && divVec.empty() && consVec.empty())
    return;

  llvm::SmallVector<int64_t, 4> shape = tv.shape;
  if (shape.empty())
    shape.push_back(1);
  size_t rank = shape.size();
  llvm::SmallVector<size_t, 4> strides(rank, 1);
  for (int d = static_cast<int>(rank) - 2; d >= 0; --d)
    strides[d] = strides[d + 1] * static_cast<size_t>(shape[d + 1]);

  bool isIntOrPtr = isa<IntegerType, IndexType, triton::PointerType>(tv.elemType);
  unsigned bw = isIntOrPtr ? tv.elems[0].val.bvSize() : 0;
  unsigned ptrStride = 1;
  if (auto pt = dyn_cast<triton::PointerType>(tv.elemType))
    ptrStride = mlirScalarByteWidth(pt.getPointeeType());

  for (size_t d = 0; d < rank; ++d) {
    int64_t cont = (d < contVec.size()) ? contVec[d] : 1;
    int64_t div = (d < divVec.size()) ? divVec[d] : 1;
    int64_t cons = (d < consVec.size()) ? consVec[d] : 1;
    int64_t dimSz = shape[d];
    for (size_t f = 0; f < tv.numel(); ++f) {
      int64_t cd = static_cast<int64_t>((f / strides[d]) % static_cast<size_t>(dimSz));
      if (isIntOrPtr && cont > 1 && (cd % cont) != 0) {
        int64_t baseCd = cd - (cd % cont);
        size_t baseF = f - static_cast<size_t>(cd - baseCd) * strides[d];
        uint64_t delta = static_cast<uint64_t>(cd - baseCd) * ptrStride;
        Z3Expr expected = tv.elems[baseF].val.bvadd(ctx.bvVal(delta, bw));
        if (!isTargetUB) {
          outConds.push_back(tv.elems[f].np.eq(tv.elems[baseF].np));
          outConds.push_back(tv.elems[f].val.eq(expected));
        } else {
          outConds.push_back(
              tv.elems[baseF].np.land(tv.elems[f].np).land(tv.elems[f].val.ne(expected)));
        }
      }
      if (isIntOrPtr && div > 1 && (cd % cont) == 0 && !(skipScalarDiv && tv.numel() == 1)) {
        Z3Expr ok = isDivisibleBy(ctx, tv.elems[f].val, static_cast<uint64_t>(div));
        if (!isTargetUB)
          outConds.push_back(ok);
        else
          outConds.push_back(tv.elems[f].np.land(ok.lnot()));
      }
      if (cons > 1 && (cd % cons) != 0) {
        int64_t baseCd = cd - (cd % cons);
        size_t baseF = f - static_cast<size_t>(cd - baseCd) * strides[d];
        Z3Expr valEq = isa<FloatType>(tv.elemType)
                           ? fpEqual(tv.elems[f].val, tv.elems[baseF].val)
                           : tv.elems[f].val.eq(tv.elems[baseF].val);
        if (!isTargetUB) {
          outConds.push_back(tv.elems[f].np.eq(tv.elems[baseF].np));
          outConds.push_back(valEq);
          if (tv.elems[f].rawBits && tv.elems[baseF].rawBits)
            outConds.push_back(tv.elems[f].rawBits->eq(*tv.elems[baseF].rawBits));
        } else {
          outConds.push_back(tv.elems[baseF].np.land(tv.elems[f].np).land(valEq.lnot()));
        }
      }
    }
  }
}

static std::optional<SymVal> makeSymbolicArg(
    Z3Ctx &ctx, unsigned idx, Type ty, DictionaryAttr argAttrs,
    bool allowPoisonInput, unsigned ptrBits, bool trackFPRawBits,
    std::vector<Z3Expr> &preconds, std::string &errOut) {
  if (auto tdTy = dyn_cast<triton::TensorDescType>(ty)) {
    Type ety = tdTy.getSignlessBlockType().getElementType();
    if (!mlirScalarToZ3Sort(ctx, ety, ptrBits)) {
      errOut = "Unsupported tensor descriptor element type";
      return std::nullopt;
    }
    std::string pfx = "arg" + std::to_string(idx);
    TensorDescVal td;
    Z3Expr baseNp = allowPoisonInput ? ctx.constVar(pfx + "_base_np", ctx.boolSort())
                                     : ctx.boolVal(true);
    td.base = Elem{ctx.constVar(pfx + "_base", ctx.bvSort(ptrBits)), baseNp};
    auto bsh = tdTy.getShape();
    td.blockShape.assign(bsh.begin(), bsh.end());
    td.elemType = ety;
    td.shape.reserve(bsh.size());
    td.strides.reserve(bsh.size());
    for (size_t d = 0; d < bsh.size(); ++d) {
      std::string ds = std::to_string(d);
      Z3Expr sNp = allowPoisonInput ? ctx.constVar(pfx + "_sh" + ds + "_np", ctx.boolSort())
                                    : ctx.boolVal(true);
      Z3Expr stNp = allowPoisonInput ? ctx.constVar(pfx + "_st" + ds + "_np", ctx.boolSort())
                                     : ctx.boolVal(true);
      td.shape.push_back(Elem{ctx.constVar(pfx + "_sh" + ds, ctx.bvSort(32)), sNp});
      td.strides.push_back(Elem{ctx.constVar(pfx + "_st" + ds, ctx.bvSort(64)), stNp});
    }
    td.padNaN = ctx.constVar(pfx + "_pad_nan", ctx.boolSort());
    return SymVal{std::move(td)};
  }
  if (!isa<IntegerType, IndexType, FloatType, triton::PointerType, RankedTensorType>(ty)) {
    errOut = "Unsupported function argument type";
    return std::nullopt;
  }
  llvm::SmallVector<int64_t, 4> shape;
  Type ety = ty;
  size_t numel = 1;
  if (auto st = dyn_cast<ShapedType>(ty)) {
    for (int64_t d : st.getShape()) {
      shape.push_back(d);
      numel *= static_cast<size_t>(d);
    }
    ety = st.getElementType();
  }
  auto sortOpt = mlirScalarToZ3Sort(ctx, ety, ptrBits);
  if (!sortOpt) {
    errOut = "Unsupported function argument type";
    return std::nullopt;
  }
  bool isCompactPtr = isa<triton::PointerType>(ety) && ptrBits < 64;
  unsigned bakedDivBits = 0;
  if (isCompactPtr && argAttrs && numel == 1) {
    if (auto divAttr = argAttrs.getAs<IntegerAttr>("tt.divisibility")) {
      int64_t divK = divAttr.getInt();
      if (divK > 1) {
        uint64_t u = static_cast<uint64_t>(divK);
        if ((u & (u - 1)) == 0) {
          unsigned tz = static_cast<unsigned>(std::countr_zero(u));
          if (tz < ptrBits - 2)
            bakedDivBits = tz;
        }
      }
    }
  }
  TensorVal tv{shape, ety, {}};
  tv.elems.reserve(numel);
  for (size_t k = 0; k < numel; ++k) {
    std::string nm = (numel == 1) ? ("arg" + std::to_string(idx))
                                  : ("arg" + std::to_string(idx) + "_" + std::to_string(k));
    Z3Expr np = allowPoisonInput ? ctx.constVar(nm + "_np", ctx.boolSort()) : ctx.boolVal(true);
    if (sortOpt->isFP()) {
      if (trackFPRawBits) {
        unsigned bw = mlirScalarBitWidth(ety);
        Z3Expr rawBV = ctx.constVar(nm + "_bits", ctx.bvSort(bw));
        Z3Expr v = ctx.fpFromBV(rawBV, *sortOpt);
        tv.elems.push_back(Elem{v, np, rawBV, std::nullopt});
      } else {
        Z3Expr v = ctx.constVar(nm, *sortOpt);
        tv.elems.push_back(Elem{v, np});
      }
    } else if (isCompactPtr) {
      // Pin top 2 bits to 0b01 so p in [2^(K-2), 2^(K-1)) never wraps under addptr.
      Z3Expr freeBits = ctx.constVar(nm, ctx.bvSort(ptrBits - 2 - bakedDivBits));
      Z3Expr v = ctx.bvVal(1, 2).concat(freeBits);
      if (bakedDivBits > 0)
        v = v.concat(ctx.bvVal(0, bakedDivBits));
      tv.elems.push_back(Elem{v, np});
    } else {
      Z3Expr v = ctx.constVar(nm, *sortOpt);
      tv.elems.push_back(Elem{v, np});
    }
  }

  // Honor tt.divisibility / tt.contiguity / tt.constancy arg attributes
  collectArgHintConstraints(ctx, tv, argAttrs, /*isTargetUB=*/false,
                            /*skipScalarDiv=*/bakedDivBits > 0, preconds);
  return SymVal{std::move(tv)};
}

static std::string fmtElem(const Z3Model &m, const Elem &e,
                           bool preserveNaNBits = false) {
  if (m.eval(e.np).isFalse())
    return "poison";
  if (preserveNaNBits && e.rawBits && m.eval(e.val.fpIsNaN()).isTrue())
    return m.eval(*e.rawBits).str();
  return m.eval(e.val).str();
}

static std::map<std::string, std::string> extractCex(
    Z3Ctx &ctx,
    const Z3Model &m,
    const std::vector<SymVal> &symArgs,
    const std::vector<SymVal> &srcRets,
    const std::vector<SymVal> &tgtRets,
    bool fullTensors = false,
    bool includeMismatchLane = false) {
  std::map<std::string, std::string> cex;
  auto fmtTV = [&](const TensorVal &tv, bool preserveNaNBits) {
    if (tv.numel() == 1)
      return fmtElem(m, tv.elems[0], preserveNaNBits);
    std::string s = "[";
    size_t lim = fullTensors ? tv.numel() : std::min<size_t>(tv.numel(), 8);
    for (size_t k = 0; k < lim; ++k) {
      if (k) s += ", ";
      s += fmtElem(m, tv.elems[k], preserveNaNBits);
    }
    if (tv.numel() > lim)
      s += ", ...";
    return s + "]";
  };
  auto fmtTD = [&](const TensorDescVal &td) {
    std::string s = "{base=" + fmtElem(m, td.base) + ", shape=[";
    for (size_t d = 0; d < td.shape.size(); ++d) {
      if (d) s += ", ";
      s += fmtElem(m, td.shape[d]);
    }
    s += "], strides=[";
    for (size_t d = 0; d < td.strides.size(); ++d) {
      if (d) s += ", ";
      s += fmtElem(m, td.strides[d]);
    }
    s += "], pad=";
    s += m.eval(td.padNaN).isTrue() ? "nan}" : "zero}";
    return s;
  };
  auto fmtBD = [&](const BufferDescVal &bd) {
    return "{base=" + fmtElem(m, bd.base) +
           ", num_records=" + fmtElem(m, bd.numRecords) + "}";
  };
  for (size_t i = 0; i < symArgs.size(); ++i) {
    if (std::holds_alternative<TensorVal>(symArgs[i])) {
      cex["%arg" + std::to_string(i)] = fmtTV(std::get<TensorVal>(symArgs[i]), /*preserveNaNBits=*/true);
    } else if (std::holds_alternative<TensorDescVal>(symArgs[i])) {
      cex["%arg" + std::to_string(i)] = fmtTD(std::get<TensorDescVal>(symArgs[i]));
    } else if (std::holds_alternative<BufferDescVal>(symArgs[i])) {
      cex["%arg" + std::to_string(i)] = fmtBD(std::get<BufferDescVal>(symArgs[i]));
    }
  }
  for (size_t i = 0; i < srcRets.size() && i < tgtRets.size(); ++i) {
    if (std::holds_alternative<TensorDescVal>(srcRets[i]) &&
        std::holds_alternative<TensorDescVal>(tgtRets[i])) {
      cex["src_ret_" + std::to_string(i)] = fmtTD(std::get<TensorDescVal>(srcRets[i]));
      cex["tgt_ret_" + std::to_string(i)] = fmtTD(std::get<TensorDescVal>(tgtRets[i]));
      continue;
    }
    if (std::holds_alternative<BufferDescVal>(srcRets[i]) &&
        std::holds_alternative<BufferDescVal>(tgtRets[i])) {
      cex["src_ret_" + std::to_string(i)] = fmtBD(std::get<BufferDescVal>(srcRets[i]));
      cex["tgt_ret_" + std::to_string(i)] = fmtBD(std::get<BufferDescVal>(tgtRets[i]));
      continue;
    }
    if (std::holds_alternative<TensorVal>(srcRets[i]) &&
        std::holds_alternative<TensorVal>(tgtRets[i])) {
      const auto &sr = std::get<TensorVal>(srcRets[i]);
      const auto &tr = std::get<TensorVal>(tgtRets[i]);
      cex["src_ret_" + std::to_string(i)] = fmtTV(sr, false);
      cex["tgt_ret_" + std::to_string(i)] = fmtTV(tr, false);
      // Report exact first mismatching tensor coordinate when multi-lane.
      if (includeMismatchLane && sr.numel() > 1 && sr.numel() == tr.numel() &&
          !cex.count("mismatch_lane")) {
        for (size_t k = 0; k < sr.numel(); ++k) {
          bool sDef = m.eval(sr.elems[k].np).isTrue();
          bool tDef = m.eval(tr.elems[k].np).isTrue();
          bool laneViol = sDef && (!tDef || m.eval(elemValRefines(ctx, sr.elems[k], tr.elems[k], sr.elemType)).isFalse());
          if (laneViol) {
            std::string sv = fmtElem(m, sr.elems[k]);
            std::string tv = fmtElem(m, tr.elems[k]);
            llvm::SmallVector<int64_t, 4> coords;
            coordsFromFlat(k, sr.shape, coords);
            std::string coordStr = "ret_" + std::to_string(i) + "[";
            for (size_t d = 0; d < coords.size(); ++d) {
              if (d) coordStr += ", ";
              coordStr += std::to_string(coords[d]);
            }
            coordStr += "] (src=" + sv + ", tgt=" + tv + ")";
            cex["mismatch_lane"] = std::move(coordStr);
            break;
          }
        }
      }
    }
  }
  return cex;
}

static void collectUsedGridPreconds(llvm::ArrayRef<Operation *> funcs,
                                    SharedEnv &shared,
                                    std::vector<Z3Expr> &preconds) {
  bool axisUsed[3] = {false, false, false};
  for (Operation *fn : funcs) {
    if (!fn)
      continue;
    fn->walk([&](Operation *op) {
      if (auto pid = dyn_cast<triton::GetProgramIdOp>(op))
        axisUsed[static_cast<unsigned>(pid.getAxis())] = true;
      else if (auto np = dyn_cast<triton::GetNumProgramsOp>(op))
        axisUsed[static_cast<unsigned>(np.getAxis())] = true;
    });
  }
  Z3Ctx &ctx = shared.ctx;
  Z3Expr z = ctx.bvVal(0, 32);
  for (int i = 0; i < 3; ++i) {
    if (!axisUsed[i])
      continue;
    preconds.push_back(shared.numProgs[i].bvsgt(z));
    preconds.push_back(shared.progId[i].bvsge(z).land(shared.progId[i].bvslt(shared.numProgs[i])));
  }
}

struct RetPairKey {
  Z3_ast sv, snp, saz, tv, tnp, taz;
  bool operator==(const RetPairKey &) const = default;
};

struct RetPairKeyHash {
  size_t operator()(const RetPairKey &k) const {
    auto mix = [](size_t h, const void *p) {
      return h ^ (std::hash<const void *>{}(p) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    };
    size_t h = std::hash<const void *>{}(k.sv);
    h = mix(h, k.snp);
    h = mix(h, k.saz);
    h = mix(h, k.tv);
    h = mix(h, k.tnp);
    h = mix(h, k.taz);
    return h;
  }
};

} // namespace

VerifyResult verifyFunctions(Operation *srcFunc, Operation *tgtFunc,
                             const VerifyOptions &opts) {
  auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  auto srcFI = dyn_cast<FunctionOpInterface>(srcFunc);
  auto tgtFI = dyn_cast<FunctionOpInterface>(tgtFunc);
  if (!srcFI || !tgtFI)
    return {VerifyStatus::Error, "Operations are not FunctionOpInterface", {}, elapsed()};

  auto srcArgTys = srcFI.getArgumentTypes();
  auto tgtArgTys = tgtFI.getArgumentTypes();
  auto srcResTys = srcFI.getResultTypes();
  auto tgtResTys = tgtFI.getResultTypes();
  if (srcArgTys.size() != tgtArgTys.size())
    return {VerifyStatus::Error, "Argument count mismatch", {}, elapsed()};
  if (srcResTys.size() != tgtResTys.size())
    return {VerifyStatus::Error, "Return count mismatch", {}, elapsed()};
  for (unsigned i = 0; i < srcArgTys.size(); ++i) {
    if (!typesStructurallyCompatible(srcArgTys[i], tgtArgTys[i]))
      return {VerifyStatus::Error,
              "Argument " + std::to_string(i) + " type mismatch", {}, elapsed()};
  }
  for (unsigned i = 0; i < srcResTys.size(); ++i) {
    if (!typesStructurallyCompatible(srcResTys[i], tgtResTys[i]))
      return {VerifyStatus::Error,
              "Return " + std::to_string(i) + " type mismatch", {}, elapsed()};
  }

  Z3Ctx ctx;
  unsigned srcUnroll = opts.srcUnroll ? opts.srcUnroll : opts.maxUnroll;
  unsigned tgtUnroll = opts.tgtUnroll ? opts.tgtUnroll : opts.maxUnroll;
  GlobalMemConfig memCfg = analyzeGlobalMem(
      {srcFunc, tgtFunc}, opts.allowPoisonInput, std::max(srcUnroll, tgtUnroll));
  SharedEnv shared(ctx, memCfg);
  std::vector<Z3Expr> preconds;
  collectUsedGridPreconds({srcFunc, tgtFunc}, shared, preconds);

  std::vector<SymVal> symArgs;
  std::string errMsg;
  for (unsigned i = 0; i < srcArgTys.size(); ++i) {
    auto v = makeSymbolicArg(ctx, i, srcArgTys[i], srcFI.getArgAttrDict(i),
                             opts.allowPoisonInput, shared.mem.ptrBits,
                             shared.mem.trackFPRawBits, preconds, errMsg);
    if (!v)
      return {VerifyStatus::Error, errMsg, {}, elapsed()};
    symArgs.push_back(std::move(*v));
  }

  SymState srcSt(shared, srcUnroll, "src");
  SymState tgtSt(shared, tgtUnroll, "tgt");
  // Strengthening tt.divisibility/tt.contiguity/tt.constancy on @tgt adds a stricter
  // precondition (UB when violated).
  for (unsigned i = 0; i < tgtArgTys.size(); ++i) {
    DictionaryAttr tgtAttrs = tgtFI.getArgAttrDict(i);
    if (!tgtAttrs || !std::holds_alternative<TensorVal>(symArgs[i]))
      continue;
    std::vector<Z3Expr> hintUBs;
    collectArgHintConstraints(ctx, std::get<TensorVal>(symArgs[i]), tgtAttrs,
                              /*isTargetUB=*/true, /*skipScalarDiv=*/false, hintUBs);
    for (const auto &u : hintUBs)
      tgtSt.addUB(u);
  }
  std::vector<SymVal> srcRets, tgtRets;
  if (!SymbolicExecutor(srcSt).execFunction(srcFunc, symArgs, srcRets))
    return {VerifyStatus::Error, "src: " + srcSt.errorMsg, {}, elapsed()};
  if (!SymbolicExecutor(tgtSt).execFunction(tgtFunc, symArgs, tgtRets))
    return {VerifyStatus::Error, "tgt: " + tgtSt.errorMsg, {}, elapsed()};

  if (!srcSt.approxs.empty() || !tgtSt.approxs.empty()) {
    std::string msg = "Approximations used:";
    for (const auto &a : srcSt.approxs) msg += " " + a;
    for (const auto &a : tgtSt.approxs) msg += " " + a;
    return {VerifyStatus::Unknown, msg, {}, elapsed()};
  }

  // Syntactic fast-path: build return and memory queries before allocating Z3Solver
  // so syntactically identical transformations finish with zero solver calls.
  bool needUBCheck = !tgtSt.ub.isFalse() && tgtSt.ub.raw() != srcSt.ub.raw();

  std::vector<Z3Expr> viols;
  std::vector<Z3Expr> poisonViols;
  if (!srcRets.empty()) {
    std::unordered_set<RetPairKey, RetPairKeyHash> seenPairs;
    auto addScalarRef = [&](const Elem &se, const Elem &te, Type ty) {
      Z3Expr pViol = se.np.land(te.np.lnot());
      Z3Expr vViol = se.np.land(te.np).land(elemValRefines(ctx, se, te, ty).lnot());
      poisonViols.push_back(pViol);
      viols.push_back(pViol.lor(vViol));
    };
    for (size_t i = 0; i < srcRets.size(); ++i) {
      if (srcRets[i].index() != tgtRets[i].index())
        return {VerifyStatus::Error, "Return value kind mismatch", {}, elapsed()};
      if (std::holds_alternative<TensorVal>(srcRets[i])) {
        const auto &sr = std::get<TensorVal>(srcRets[i]);
        const auto &tr = std::get<TensorVal>(tgtRets[i]);
        if (sr.numel() != tr.numel())
          return {VerifyStatus::Incorrect, "Return element count mismatch", {}, elapsed()};
        if (sr.numel() > 1)
          seenPairs.clear();
        for (size_t k = 0; k < sr.numel(); ++k) {
          const Elem &se = sr.elems[k];
          const Elem &te = tr.elems[k];
          if (sr.numel() > 1) {
            RetPairKey pk{se.val.raw(), se.np.raw(), se.anyZero ? se.anyZero->raw() : nullptr,
                          te.val.raw(), te.np.raw(), te.anyZero ? te.anyZero->raw() : nullptr};
            if (!seenPairs.insert(pk).second)
              continue;
          }
          addScalarRef(se, te, sr.elemType);
        }
      } else if (std::holds_alternative<TensorDescVal>(srcRets[i])) {
        const auto &sd = std::get<TensorDescVal>(srcRets[i]);
        const auto &td = std::get<TensorDescVal>(tgtRets[i]);
        if (sd.blockShape != td.blockShape || sd.shape.size() != td.shape.size() ||
            sd.strides.size() != td.strides.size() || sd.elemType != td.elemType)
          return {VerifyStatus::Incorrect, "Tensor descriptor return metadata mismatch", {}, elapsed()};
        Type i32Ty = IntegerType::get(srcFunc->getContext(), 32);
        Type i64Ty = IntegerType::get(srcFunc->getContext(), 64);
        addScalarRef(sd.base, td.base, i64Ty);
        for (size_t d = 0; d < sd.shape.size(); ++d)
          addScalarRef(sd.shape[d], td.shape[d], i32Ty);
        for (size_t d = 0; d < sd.strides.size(); ++d)
          addScalarRef(sd.strides[d], td.strides[d], i64Ty);
        viols.push_back(sd.padNaN.ne(td.padNaN));
      } else if (std::holds_alternative<BufferDescVal>(srcRets[i])) {
        const auto &sb = std::get<BufferDescVal>(srcRets[i]);
        const auto &tb = std::get<BufferDescVal>(tgtRets[i]);
        Type i32Ty = IntegerType::get(srcFunc->getContext(), 32);
        Type i64Ty = IntegerType::get(srcFunc->getContext(), 64);
        addScalarRef(sb.base, tb.base, i64Ty);
        addScalarRef(sb.numRecords, tb.numRecords, i32Ty);
      } else if (std::holds_alternative<AsyncTokenVal>(srcRets[i])) {
        continue;
      } else {
        return {VerifyStatus::Error, "Unsupported non-tensor return value kind", {}, elapsed()};
      }
    }
  }
  Z3Expr anyRetViol = ctx.mkOr(viols);
  bool needRetCheck = !anyRetViol.isFalse();

  MemoryRefinementQuery mq;
  bool needMemCheck = false;
  if (opts.checkMemory && !srcSt.mem.identicalGlobalTo(tgtSt.mem)) {
    mq = srcSt.mem.buildGlobalRefinementMismatch(tgtSt.mem);
    needMemCheck = mq.hasWrites && !mq.mismatchCond.isFalse();
  }

  Z3Expr volMismatch = srcSt.mem.buildVolatileMismatch(tgtSt.mem);
  bool needVolCheck = !volMismatch.isFalse();

  SMTStats stats;
  stats.memGranularity = memCfg.granularity;
  stats.ptrBits = memCfg.ptrBits;
  std::vector<std::pair<std::string, std::string>> smtQueries;
  auto finish = [&](VerifyStatus st, std::string why,
                    std::map<std::string, std::string> cex = {}) -> VerifyResult {
    return VerifyResult{st, std::move(why), std::move(cex), elapsed(),
                        std::move(stats), std::move(smtQueries)};
  };

  if (!needUBCheck && !needRetCheck && !needMemCheck && !needVolCheck) {
    stats.syntacticFastPath = true;
    return finish(VerifyStatus::Correct, "Transformation seems to be correct!");
  }

  // Reuse one scope-0 Z3Solver across checks via reset() so Z3 runs full
  // non-incremental tactics without rebuilding tactic objects or pushing scopes.
  Z3Solver solver(ctx, opts.timeoutMs);
  bool solverDirty = false;
  auto prepareSolver = [&](unsigned timeoutMs) {
    if (solverDirty)
      solver.reset();
    solver.setTimeout(timeoutMs);
    for (const auto &p : preconds)
      if (!p.isTrue())
        solver.add(p);
    if (!srcSt.hitUnrollBound.isFalse())
      solver.add(srcSt.hitUnrollBound.lnot());
    if (!tgtSt.hitUnrollBound.isFalse())
      solver.add(tgtSt.hitUnrollBound.lnot());
    if (!srcSt.ub.isFalse())
      solver.add(srcSt.ub.lnot());
    solverDirty = true;
  };
  auto runCheck = [&](const char *label, Z3Solver &s) -> Z3_lbool {
    ++stats.solverChecks;
    if (opts.dumpSMT)
      smtQueries.emplace_back(label, s.toSMTLIB2());
    Z3_lbool r = s.check();
    if (opts.smtStats)
      stats.z3Stats = s.statsString();
    return r;
  };

  // Check 1: Target UB
  if (needUBCheck) {
    prepareSolver(opts.timeoutMs);
    solver.add(tgtSt.ub);
    Z3_lbool rUB = runCheck("target_ub", solver);
    if (rUB == Z3_L_TRUE) {
      auto cex = extractCex(ctx, solver.model(), symArgs, srcRets, tgtRets, opts.cexFull, false);
      return finish(VerifyStatus::Incorrect, "Source is more defined than target (target triggered UB)", std::move(cex));
    }
    if (rUB == Z3_L_UNDEF)
      return finish(VerifyStatus::Unknown, "Solver unknown on UB: " + solver.reasonUnknown());
  }

  // Check 2: Return values (with sound-for-UNSAT uninterpreted FP fast path before
  // exact IEEE-754 bit-blasting; if a value mismatch is found and poison mismatch is
  // syntactically possible, briefly probe poison first to match Alive2 priority).
  if (needRetCheck) {
    bool provenByUF = false;
    {
      FPAbstractor fpAbs(ctx);
      Z3Expr absRetViol = fpAbs.abstractExpr(anyRetViol);
      if (fpAbs.abstractedAny) {
        Z3Expr simpViol = absRetViol.simplify();
        if (simpViol.isFalse()) {
          provenByUF = true;
          ++stats.ufFastPathHits;
        } else {
          Z3Solver ufSolver(ctx, std::min<unsigned>(opts.timeoutMs, 80));
          for (const auto &p : preconds)
            if (!p.isTrue())
              ufSolver.add(fpAbs.abstractExpr(p));
          if (!srcSt.hitUnrollBound.isFalse())
            ufSolver.add(fpAbs.abstractExpr(srcSt.hitUnrollBound.lnot()));
          if (!tgtSt.hitUnrollBound.isFalse())
            ufSolver.add(fpAbs.abstractExpr(tgtSt.hitUnrollBound.lnot()));
          if (!srcSt.ub.isFalse())
            ufSolver.add(fpAbs.abstractExpr(srcSt.ub.lnot()));
          ufSolver.add(simpViol);
          if (runCheck("return_uf_fastpath", ufSolver) == Z3_L_FALSE) {
            provenByUF = true;
            ++stats.ufFastPathHits;
          }
        }
      }
    }
    if (!provenByUF) {
      Z3_lbool rVal = Z3_L_UNDEF;
      // Fast single-lane probe for large multi-lane tensors: if lane 0 already
      // violates refinement, avoid bit-blasting all N lanes just to find SAT.
      if (viols.size() > 16) {
        for (const auto &v : viols) {
          if (!v.isFalse()) {
            prepareSolver(std::min<unsigned>(opts.timeoutMs, 200));
            solver.add(v);
            if (runCheck("return_lane0_probe", solver) == Z3_L_TRUE)
              rVal = Z3_L_TRUE;
            break;
          }
        }
      }
      if (rVal != Z3_L_TRUE) {
        prepareSolver(opts.timeoutMs);
        solver.add(anyRetViol);
        rVal = runCheck("return_values", solver);
      }
      if (rVal == Z3_L_TRUE) {
        Z3Model m = solver.model();
        auto cex = extractCex(ctx, m, symArgs, srcRets, tgtRets, opts.cexFull, true);
        bool isPoison = false;
        auto checkElemPoison = [&](const Elem &se, const Elem &te) {
          if (m.eval(se.np).isTrue() && m.eval(te.np).isFalse())
            isPoison = true;
        };
        for (size_t i = 0; i < srcRets.size(); ++i) {
          if (std::holds_alternative<TensorVal>(srcRets[i])) {
            const auto &sr = std::get<TensorVal>(srcRets[i]);
            const auto &tr = std::get<TensorVal>(tgtRets[i]);
            for (size_t k = 0; k < sr.numel(); ++k)
              checkElemPoison(sr.elems[k], tr.elems[k]);
          } else if (std::holds_alternative<TensorDescVal>(srcRets[i])) {
            const auto &sd = std::get<TensorDescVal>(srcRets[i]);
            const auto &td = std::get<TensorDescVal>(tgtRets[i]);
            checkElemPoison(sd.base, td.base);
            for (size_t d = 0; d < sd.shape.size(); ++d)
              checkElemPoison(sd.shape[d], td.shape[d]);
            for (size_t d = 0; d < sd.strides.size(); ++d)
              checkElemPoison(sd.strides[d], td.strides[d]);
          } else if (std::holds_alternative<BufferDescVal>(srcRets[i])) {
            const auto &sb = std::get<BufferDescVal>(srcRets[i]);
            const auto &tb = std::get<BufferDescVal>(tgtRets[i]);
            checkElemPoison(sb.base, tb.base);
            checkElemPoison(sb.numRecords, tb.numRecords);
          }
        }
        if (!isPoison) {
          Z3Expr anyPoison = ctx.mkOr(poisonViols);
          if (!anyPoison.isFalse()) {
            prepareSolver(std::min<unsigned>(opts.timeoutMs, 500));
            solver.add(anyPoison);
            if (runCheck("return_poison_probe", solver) == Z3_L_TRUE) {
              cex = extractCex(ctx, solver.model(), symArgs, srcRets, tgtRets, opts.cexFull, true);
              isPoison = true;
            }
          }
        }
        return finish(VerifyStatus::Incorrect,
                      isPoison ? "Target is more poisonous than source" : "Value mismatch",
                      std::move(cex));
      }
      if (rVal == Z3_L_UNDEF)
        return finish(VerifyStatus::Unknown, "Solver unknown on return values: " + solver.reasonUnknown());
    }
  }

  // Check 3: Global memory
  if (needMemCheck) {
    prepareSolver(opts.timeoutMs);
    solver.add(mq.mismatchCond);
    Z3_lbool rMem = runCheck("global_memory", solver);
    if (rMem == Z3_L_TRUE) {
      Z3Model m = solver.model();
      auto cex = extractCex(ctx, m, symArgs, srcRets, tgtRets, opts.cexFull, false);
      cex["mem_probe_addr"] = m.eval(mq.probeAddr).str();
      cex["src_mem_byte"] = m.eval(mq.srcByte).str();
      cex["tgt_mem_byte"] = m.eval(mq.tgtByte).str();
      cex["tgt_mem_np"] = m.eval(mq.tgtNp).str();
      return finish(VerifyStatus::Incorrect, "Mismatch in global memory", std::move(cex));
    }
    if (rMem == Z3_L_UNDEF)
      return finish(VerifyStatus::Unknown, "Solver unknown on memory: " + solver.reasonUnknown());
  }

  // Check 4: Volatile memory access trace
  if (needVolCheck) {
    prepareSolver(opts.timeoutMs);
    solver.add(volMismatch);
    Z3_lbool rVol = runCheck("volatile_trace", solver);
    if (rVol == Z3_L_TRUE) {
      auto cex = extractCex(ctx, solver.model(), symArgs, srcRets, tgtRets, opts.cexFull, false);
      return finish(VerifyStatus::Incorrect, "Volatile memory access mismatch", std::move(cex));
    }
    if (rVol == Z3_L_UNDEF)
      return finish(VerifyStatus::Unknown, "Solver unknown on volatile accesses: " + solver.reasonUnknown());
  }

  return finish(VerifyStatus::Correct, "Transformation seems to be correct!");
}

//===----------------------------------------------------------------------===//
// Direct Triton ModuleAxisInfoAnalysis Soundness Verification in Z3
//===----------------------------------------------------------------------===//

AxisInfoCheckResult verifyAxisInfoSoundness(ModuleOp mod, const VerifyOptions &opts) {
  auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  // Snapshot original arg attributes before ModuleAxisInfoAnalysis mutates callee
  // arg attributes in place (otherwise unsound interprocedural hints would be
  // assumed as preconditions!).
  llvm::DenseMap<Operation *, std::vector<DictionaryAttr>> origArgAttrs;
  for (Operation &topOp : mod.getBody()->getOperations()) {
    auto fi = dyn_cast<FunctionOpInterface>(topOp);
    if (!fi || fi.isExternal())
      continue;
    std::vector<DictionaryAttr> attrs;
    attrs.reserve(fi.getNumArguments());
    for (unsigned i = 0; i < fi.getNumArguments(); ++i)
      attrs.push_back(fi.getArgAttrDict(i));
    origArgAttrs[&topOp] = std::move(attrs);
  }

  struct RestoreArgAttrs {
    llvm::DenseMap<Operation *, std::vector<DictionaryAttr>> &saved;
    ~RestoreArgAttrs() {
      for (auto &[op, attrs] : saved) {
        if (auto fi = dyn_cast<FunctionOpInterface>(op))
          for (unsigned i = 0; i < attrs.size() && i < fi.getNumArguments(); ++i)
            fi.setArgAttrs(i, attrs[i]);
      }
    }
  } restoreGuard{origArgAttrs};

  triton::ModuleAxisInfoAnalysis axisAnalysis(mod);
  unsigned checked = 0;

  for (Operation &topOp : mod.getBody()->getOperations()) {
    auto fi = dyn_cast<FunctionOpInterface>(topOp);
    if (!fi || fi.isExternal())
      continue;

    Z3Ctx ctx;
    GlobalMemConfig memCfg;
    memCfg.allowPoisonInput = opts.allowPoisonInput;
    SharedEnv shared(ctx, memCfg);
    std::vector<Z3Expr> preconds;
    collectUsedGridPreconds({&topOp}, shared, preconds);
    std::vector<SymVal> symArgs;
    std::string errMsg;
    const auto &savedAttrs = origArgAttrs[&topOp];
    for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
      DictionaryAttr aa = (i < savedAttrs.size()) ? savedAttrs[i] : DictionaryAttr();
      auto v = makeSymbolicArg(ctx, i, fi.getArgumentTypes()[i], aa,
                               opts.allowPoisonInput, shared.mem.ptrBits,
                               shared.mem.trackFPRawBits, preconds, errMsg);
      if (!v)
        return {VerifyStatus::Error, errMsg, "", {}, checked, elapsed()};
      symArgs.push_back(std::move(*v));
    }

    SymState st(shared, opts.maxUnroll, "ai");
    std::vector<SymVal> rets;
    std::vector<RecordedVal> recorded;
    if (!SymbolicExecutor(st).execFunction(&topOp, symArgs, rets, &recorded))
      return {VerifyStatus::Error, st.errorMsg, "", {}, checked, elapsed()};
    if (!st.approxs.empty()) {
      std::string msg = "Approximations used:";
      for (const auto &a : st.approxs) msg += " " + a;
      return {VerifyStatus::Unknown, msg, "", {}, checked, elapsed()};
    }

    Z3Solver solver(ctx, opts.timeoutMs);
    for (const auto &p : preconds)
      solver.add(p);
    solver.add(st.hitUnrollBound.lnot());
    solver.add(st.ub.lnot());

    // Verify every recorded integer / pointer SSA value against AxisInfo
    for (const RecordedVal &rv : recorded) {
      Value val = rv.val;
      if (!std::holds_alternative<TensorVal>(rv.sym))
        continue;
      const auto &tv = std::get<TensorVal>(rv.sym);
      if (!isa<IntegerType, IndexType, triton::PointerType>(tv.elemType))
        continue;
      if (rv.reachCond.isFalse())
        continue;
      auto *ai = axisAnalysis.getAxisInfo(val);
      if (!ai || ai->getRank() == 0)
        continue;

      unsigned bw = mlirScalarBitWidth(tv.elemType);
      // Skip pointer byte-stride subtlety for contiguity unless pointee is known
      unsigned ptrStride = 1;
      if (auto pt = dyn_cast<triton::PointerType>(tv.elemType))
        ptrStride = mlirScalarByteWidth(pt.getPointeeType());

      llvm::SmallVector<int64_t, 4> shape = tv.shape;
      if (shape.empty())
        shape.push_back(1);
      if (static_cast<int>(shape.size()) != ai->getRank())
        continue;

      std::vector<Z3Expr> viols;

      // 1. Check constantValue
      if (auto cv = ai->getConstantValue()) {
        Z3Expr expVal = apIntToBV(ctx, cv->zextOrTrunc(bw));
        for (size_t i = 0; i < tv.numel(); ++i)
          viols.push_back(tv.elems[i].np.land(tv.elems[i].val.ne(expVal)));
      }

      // Compute strides for coordinate indexing
      size_t rank = shape.size();
      llvm::SmallVector<size_t, 4> strides(rank, 1);
      for (int d = static_cast<int>(rank) - 2; d >= 0; --d)
        strides[d] = strides[d + 1] * static_cast<size_t>(shape[d + 1]);

      // 2. Check contiguity, divisibility, and constancy per dimension
      for (size_t d = 0; d < rank; ++d) {
        int64_t cont = ai->getContiguity(d);
        int64_t div = ai->getDivisibility(d);
        int64_t cons = ai->getConstancy(d);
        int64_t dimSz = shape[d];

        // Iterate over all base coordinates along non-d dimensions
        for (size_t f = 0; f < tv.numel(); ++f) {
          int64_t cd = static_cast<int64_t>((f / strides[d]) % static_cast<size_t>(dimSz));

          // Contiguity: within group [g*cont .. (g+1)*cont - 1], elem[cd] == elem[g*cont] + (cd - g*cont)*ptrStride
          if (cont > 1 && (cd % cont) != 0) {
            int64_t baseCd = cd - (cd % cont);
            size_t baseF = f - static_cast<size_t>(cd - baseCd) * strides[d];
            uint64_t delta = static_cast<uint64_t>(cd - baseCd) * ptrStride;
            Z3Expr expected = tv.elems[baseF].val.bvadd(ctx.bvVal(delta, bw));
            viols.push_back(tv.elems[baseF].np.land(tv.elems[f].np).land(tv.elems[f].val.ne(expected)));
          }

          // Divisibility: at group start (cd % cont == 0), elem % div == 0.
          // Note: Triton's AxisInfo tracks pointer divisibility in BYTES (not elements).
          if (div > 1 && (cd % cont) == 0) {
            uint64_t modVal = static_cast<uint64_t>(div);
            viols.push_back(tv.elems[f].np.land(isDivisibleBy(ctx, tv.elems[f].val, modVal).lnot()));
          }

          // Constancy: within group [g*cons .. (g+1)*cons - 1], elem[cd] == elem[g*cons]
          if (cons > 1 && (cd % cons) != 0) {
            int64_t baseCd = cd - (cd % cons);
            size_t baseF = f - static_cast<size_t>(cd - baseCd) * strides[d];
            viols.push_back(tv.elems[baseF].np.land(tv.elems[f].np).land(tv.elems[f].val.ne(tv.elems[baseF].val)));
          }
        }
      }

      if (viols.empty())
        continue;
      ++checked;

      solver.push();
      solver.add(rv.reachCond.land(ctx.mkOr(viols)));
      Z3_lbool res = solver.check();
      if (res == Z3_L_TRUE) {
        Z3Model m = solver.model();
        auto cex = extractCex(ctx, m, symArgs, {}, {}, opts.cexFull, false);
        std::string opStr, aiStr;
        {
          llvm::raw_string_ostream os(opStr);
          if (Operation *def = val.getDefiningOp())
            def->print(os);
          else
            val.print(os);
        }
        {
          llvm::raw_string_ostream os(aiStr);
          ai->print(os);
        }
        cex["claimed_axis_info"] = aiStr;
        // Print concrete tensor value
        std::string tvStr = "[";
        size_t lim = opts.cexFull ? tv.numel() : std::min<size_t>(tv.numel(), 16);
        for (size_t k = 0; k < lim; ++k) {
          if (k) tvStr += ", ";
          tvStr += fmtElem(m, tv.elems[k]);
        }
        if (tv.numel() > lim) tvStr += ", ...";
        tvStr += "]";
        cex["concrete_value"] = tvStr;
        return {VerifyStatus::Incorrect,
                "Unsound AxisInfo claimed: " + aiStr,
                opStr, std::move(cex), checked, elapsed()};
      }
      if (res == Z3_L_UNDEF) {
        std::string opStr;
        llvm::raw_string_ostream os(opStr);
        if (Operation *def = val.getDefiningOp())
          def->print(os);
        else
          val.print(os);
        return {VerifyStatus::Unknown,
                "Solver unknown on AxisInfo: " + solver.reasonUnknown(),
                opStr, {}, checked, elapsed()};
      }
      solver.pop();
    }
  }

  return {VerifyStatus::Correct, "All checked AxisInfo facts are sound!", "", {}, checked, elapsed()};
}

//===----------------------------------------------------------------------===//
// Symbolic Single-Function Execution in Z3 (veriton-exec, akin to alive-exec)
//===----------------------------------------------------------------------===//

namespace {

static std::optional<Z3Expr> parsePinnedScalar(Z3Ctx &ctx, const std::string &raw, Type ety) {
  auto sortOpt = mlirScalarToZ3Sort(ctx, ety);
  if (!sortOpt)
    return std::nullopt;
  std::string s = raw;
  size_t a = s.find_first_not_of(" \t");
  size_t b = s.find_last_not_of(" \t");
  if (a == std::string::npos)
    return std::nullopt;
  s = s.substr(a, b - a + 1);
  if (sortOpt->isBV()) {
    unsigned bw = sortOpt->bvSize();
    uint64_t val = 0;
    if (s.rfind("#x", 0) == 0 || s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) {
      if (!parseU64(llvm::StringRef(s).substr(2), val, 16))
        return std::nullopt;
    } else if (s.rfind("#b", 0) == 0 || s.rfind("0b", 0) == 0) {
      if (!parseU64(llvm::StringRef(s).substr(2), val, 2))
        return std::nullopt;
    } else {
      int64_t sval = 0;
      if (parseI64(s, sval, 0))
        val = static_cast<uint64_t>(sval);
      else if (!parseU64(s, val, 0))
        return std::nullopt;
    }
    return ctx.bvVal(val, bw);
  }
  if (sortOpt->isFP()) {
    if (s == "nan" || s == "NaN") return ctx.fpNaN(*sortOpt);
    if (s == "+inf" || s == "inf") return ctx.fpFromDouble(std::numeric_limits<double>::infinity(), *sortOpt);
    if (s == "-inf") return ctx.fpFromDouble(-std::numeric_limits<double>::infinity(), *sortOpt);
    if (s == "-0.0" || s == "-0") return ctx.fpZero(*sortOpt, true);
    if (s == "0.0" || s == "+0.0" || s == "0") return ctx.fpZero(*sortOpt, false);
    if (s.rfind("#x", 0) == 0 || s.rfind("0x", 0) == 0) {
      uint64_t bits = 0;
      if (!parseU64(llvm::StringRef(s).substr(2), bits, 16))
        return std::nullopt;
      return ctx.fpFromBV(ctx.bvVal(bits, mlirScalarBitWidth(ety)), *sortOpt);
    }
    double dv = 0.0;
    if (!parseDouble(s, dv))
      return std::nullopt;
    return ctx.fpFromDouble(dv, *sortOpt);
  }
  return std::nullopt;
}

static std::map<std::string, std::string> extractSingleExecModel(
    const Z3Model &m,
    const std::vector<SymVal> &symArgs,
    const std::vector<SymVal> &rets) {
  std::map<std::string, std::string> out;
  auto fmtTV = [&](const TensorVal &tv, bool preserveNaNBits) {
    if (tv.numel() == 1) return fmtElem(m, tv.elems[0], preserveNaNBits);
    std::string s = "[";
    size_t lim = std::min<size_t>(tv.numel(), 8);
    for (size_t k = 0; k < lim; ++k) {
      if (k) s += ", ";
      s += fmtElem(m, tv.elems[k], preserveNaNBits);
    }
    if (tv.numel() > lim) s += ", ...";
    return s + "]";
  };
  for (size_t i = 0; i < symArgs.size(); ++i)
    if (std::holds_alternative<TensorVal>(symArgs[i]))
      out["%arg" + std::to_string(i)] = fmtTV(std::get<TensorVal>(symArgs[i]), /*preserveNaNBits=*/true);
  for (size_t i = 0; i < rets.size(); ++i)
    if (std::holds_alternative<TensorVal>(rets[i]))
      out["ret_" + std::to_string(i)] = fmtTV(std::get<TensorVal>(rets[i]), /*preserveNaNBits=*/false);
  return out;
}

} // namespace

ExecResult executeFunction(Operation *funcOp, const ExecOptions &opts) {
  auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  ExecResult res;
  auto fi = dyn_cast<FunctionOpInterface>(funcOp);
  if (!fi || fi.isExternal()) {
    res.outcome = ExecOutcome::Error;
    res.reason = "Operation is not a defined FunctionOpInterface";
    res.elapsedSec = elapsed();
    return res;
  }

  auto argTys = fi.getArgumentTypes();
  bool hasPinnedPtrArg = false;
  for (unsigned i = 0; i < argTys.size(); ++i)
    if (opts.pinnedArgs.count(i) && isa<triton::PointerType>(getElemType(argTys[i])))
      hasPinnedPtrArg = true;

  Z3Ctx ctx;
  GlobalMemConfig memCfg = analyzeGlobalMem({funcOp}, opts.allowPoisonInput, opts.maxUnroll, hasPinnedPtrArg);
  SharedEnv shared(ctx, memCfg);
  std::vector<Z3Expr> preconds;
  collectUsedGridPreconds({funcOp}, shared, preconds);

  std::vector<SymVal> symArgs;
  std::string errMsg;
  for (unsigned i = 0; i < argTys.size(); ++i) {
    auto v = makeSymbolicArg(ctx, i, argTys[i], fi.getArgAttrDict(i),
                             opts.allowPoisonInput, shared.mem.ptrBits,
                             shared.mem.trackFPRawBits, preconds, errMsg);
    if (!v) {
      res.outcome = ExecOutcome::Error;
      res.reason = errMsg;
      res.elapsedSec = elapsed();
      return res;
    }
    if (opts.pinnedArgs.count(i) && std::holds_alternative<TensorVal>(*v)) {
      const auto &tv = std::get<TensorVal>(*v);
      const std::string &raw = opts.pinnedArgs.at(i);
      if (raw == "poison") {
        for (const auto &e : tv.elems)
          preconds.push_back(e.np.lnot());
      } else {
        auto lit = parsePinnedScalar(ctx, raw, tv.elemType);
        if (!lit) {
          res.outcome = ExecOutcome::Error;
          res.reason = "Failed to parse --arg=" + std::to_string(i) + "=" + raw;
          res.elapsedSec = elapsed();
          return res;
        }
        for (const auto &e : tv.elems) {
          preconds.push_back(e.np);
          preconds.push_back(isa<FloatType>(tv.elemType) ? fpEqual(e.val, *lit) : e.val.eq(*lit));
        }
      }
    }
    symArgs.push_back(std::move(*v));
  }

  SymState st(shared, opts.maxUnroll, "exec");
  std::vector<SymVal> rets;
  if (!SymbolicExecutor(st).execFunction(funcOp, symArgs, rets)) {
    res.outcome = ExecOutcome::Error;
    res.reason = st.errorMsg;
    res.elapsedSec = elapsed();
    return res;
  }

  if (!st.approxs.empty()) {
    res.outcome = ExecOutcome::Unknown;
    res.reason = "Approximations used:";
    for (const auto &a : st.approxs) res.reason += " " + a;
    res.elapsedSec = elapsed();
    return res;
  }

  Z3Solver solver(ctx, opts.timeoutMs);
  for (const auto &p : preconds)
    solver.add(p);
  solver.add(st.hitUnrollBound.lnot());

  // 1. Check whether any defined (non-UB) execution exists
  if (!st.ub.isTrue()) {
    solver.push();
    solver.add(st.ub.lnot());
    Z3_lbool rDef = solver.check();
    if (rDef == Z3_L_TRUE) {
      res.definedReachable = true;
      res.definedExample = extractSingleExecModel(solver.model(), symArgs, rets);
    }
    solver.pop();
    if (rDef == Z3_L_UNDEF) {
      res.outcome = ExecOutcome::Unknown;
      res.reason = "Solver unknown on definedness: " + solver.reasonUnknown();
      res.elapsedSec = elapsed();
      return res;
    }
  }

  // 2. Check whether UB is reachable
  if (!st.ub.isFalse()) {
    solver.push();
    solver.add(st.ub);
    Z3_lbool rUB = solver.check();
    if (rUB == Z3_L_TRUE) {
      res.ubReachable = true;
      res.ubCounterexample = extractSingleExecModel(solver.model(), symArgs, rets);
    }
    solver.pop();
    if (rUB == Z3_L_UNDEF) {
      res.outcome = ExecOutcome::Unknown;
      res.reason = "Solver unknown on UB check: " + solver.reasonUnknown();
      res.elapsedSec = elapsed();
      return res;
    }
  }

  // 3. Check whether any defined execution can return poison
  if (res.definedReachable && !rets.empty()) {
    std::vector<Z3Expr> poisonConds;
    for (const auto &rv : rets) {
      if (std::holds_alternative<TensorVal>(rv)) {
        for (const auto &e : std::get<TensorVal>(rv).elems)
          poisonConds.push_back(e.np.lnot());
      }
    }
    Z3Expr anyPoison = ctx.mkOr(poisonConds);
    if (!anyPoison.isFalse()) {
      solver.push();
      solver.add(st.ub.lnot());
      solver.add(anyPoison);
      Z3_lbool rP = solver.check();
      if (rP == Z3_L_TRUE) {
        res.poisonReturnReachable = true;
        res.poisonCounterexample = extractSingleExecModel(solver.model(), symArgs, rets);
      }
      solver.pop();
      if (rP == Z3_L_UNDEF) {
        res.outcome = ExecOutcome::Unknown;
        res.reason = "Solver unknown on poison check: " + solver.reasonUnknown();
        res.elapsedSec = elapsed();
        return res;
      }
    }
  }

  if (!res.definedReachable && res.ubReachable) {
    res.outcome = ExecOutcome::AlwaysUB;
    res.reason = "Function unconditionally triggers UB (within unroll bound)";
  } else if (!res.definedReachable && !res.ubReachable) {
    res.outcome = ExecOutcome::Unknown;
    res.reason = "No terminating path within --unroll=" + std::to_string(opts.maxUnroll);
  } else if (res.ubReachable) {
    res.outcome = ExecOutcome::UBReachable;
    res.reason = "Defined executions exist, but UB is reachable on some inputs";
  } else {
    res.outcome = ExecOutcome::DefinedAndUBFree;
    res.reason = "Function is UB-free (within unroll bound)";
  }
  res.elapsedSec = elapsed();
  return res;
}

} // namespace veriton
