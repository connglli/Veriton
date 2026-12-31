#pragma once

#include "FP8E4M3FN.h"
#include "veriton/Semantics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallString.h"

#include <bit>
#include <cassert>
#include <optional>
#include <unordered_map>
#include <vector>

namespace veriton {

//===----------------------------------------------------------------------===//
// Exact AST-Key Helpers for Uniform/Duplicate Tensor Lane CSE
//===----------------------------------------------------------------------===//

struct ElemKey {
  Z3_ast val;
  Z3_ast np;
  Z3_ast rawBits;
  Z3_ast anyZero;
  bool operator==(const ElemKey &o) const = default;
};

inline ElemKey makeElemKey(const Elem &e) {
  return ElemKey{e.val.raw(), e.np.raw(), e.rawBits ? e.rawBits->raw() : nullptr,
                 e.anyZero ? e.anyZero->raw() : nullptr};
}

inline size_t hashCombinePtr(size_t h, const void *p) {
  size_t k = std::hash<const void *>{}(p);
  return h ^ (k + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
}

struct ElemKeyHash {
  size_t operator()(const ElemKey &k) const {
    size_t h = std::hash<const void *>{}(k.val);
    h = hashCombinePtr(h, k.np);
    h = hashCombinePtr(h, k.rawBits);
    h = hashCombinePtr(h, k.anyZero);
    return h;
  }
};

struct ElemPairKey {
  ElemKey a, b;
  bool operator==(const ElemPairKey &o) const = default;
};

struct ElemPairKeyHash {
  size_t operator()(const ElemPairKey &k) const {
    ElemKeyHash eh;
    size_t h = eh(k.a);
    size_t h2 = eh(k.b);
    return h ^ (h2 + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
  }
};

struct ElemTripleKey {
  ElemKey a, b, c;
  bool operator==(const ElemTripleKey &o) const = default;
};

struct ElemTripleKeyHash {
  size_t operator()(const ElemTripleKey &k) const {
    ElemKeyHash eh;
    size_t h = eh(k.a);
    h ^= eh(k.b) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= eh(k.c) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct AstVecHash {
  size_t operator()(const std::vector<Z3_ast> &v) const {
    size_t h = v.size();
    for (Z3_ast a : v)
      h = hashCombinePtr(h, a);
    return h;
  }
};

template <typename Key, typename KeyHash, typename KeyFn, typename EvalFn>
std::vector<Elem> mapIndexedElems(size_t n, KeyFn &&makeKey, EvalFn &&evalAt) {
  std::vector<Elem> out;
  out.reserve(n);
  if (n == 0)
    return out;
  if (n == 1) {
    out.push_back(evalAt(0));
    return out;
  }
  Key prevK = makeKey(0);
  out.push_back(evalAt(0));
  std::unordered_map<Key, Elem, KeyHash> cache;
  for (size_t i = 1; i < n; ++i) {
    Key k = makeKey(i);
    if (k == prevK) {
      out.push_back(out.back());
      continue;
    }
    if (n > 2) {
      if (cache.empty())
        cache.emplace(prevK, out.back());
      if (auto it = cache.find(k); it != cache.end()) {
        out.push_back(it->second);
        prevK = k;
        continue;
      }
      Elem r = evalAt(i);
      cache.emplace(k, r);
      out.push_back(std::move(r));
    } else {
      out.push_back(evalAt(i));
    }
    prevK = k;
  }
  return out;
}

template <typename Fn> std::vector<Elem> mapUnaryElems(const std::vector<Elem> &in, Fn &&fn) {
  return mapIndexedElems<ElemKey, ElemKeyHash>(
      in.size(), [&](size_t i) { return makeElemKey(in[i]); }, [&](size_t i) { return fn(in[i]); });
}

template <typename Fn>
std::vector<Elem> mapBinaryElems(const std::vector<Elem> &a, const std::vector<Elem> &b, Fn &&fn) {
  return mapIndexedElems<ElemPairKey, ElemPairKeyHash>(
      a.size(), [&](size_t i) { return ElemPairKey{makeElemKey(a[i]), makeElemKey(b[i])}; },
      [&](size_t i) { return fn(a[i], b[i]); });
}

template <typename Fn>
std::vector<Elem> mapTernaryElems(const std::vector<Elem> &a, const std::vector<Elem> &b,
                                  const std::vector<Elem> &c, bool scalarA, Fn &&fn) {
  auto getA = [&](size_t i) -> const Elem & { return scalarA ? a[0] : a[i]; };
  return mapIndexedElems<ElemTripleKey, ElemTripleKeyHash>(
      b.size(),
      [&](size_t i) {
        return ElemTripleKey{makeElemKey(getA(i)), makeElemKey(b[i]), makeElemKey(c[i])};
      },
      [&](size_t i) { return fn(getA(i), b[i], c[i]); });
}

//===----------------------------------------------------------------------===//
// Scalar Encoding Helpers
//===----------------------------------------------------------------------===//

inline Z3Expr apIntToBV(Z3Ctx &ctx, const llvm::APInt &ap) {
  unsigned bw = ap.getBitWidth();
  if (bw <= 64)
    return ctx.bvVal(ap.getZExtValue(), bw);
  llvm::SmallString<64> dec;
  ap.toStringUnsigned(dec, 10);
  return ctx.bvValStr(std::string(dec), bw);
}

inline Z3Expr apFloatToFP(Z3Ctx &ctx, const llvm::APFloat &apf, mlir::Type ty) {
  if (isFP8E4M3FN(ty))
    return apIntToBV(ctx, apf.bitcastToAPInt());
  auto sortOpt = mlirScalarToZ3Sort(ctx, ty);
  assert(sortOpt && sortOpt->isFP());
  return ctx.fpFromBV(apIntToBV(ctx, apf.bitcastToAPInt()), *sortOpt);
}

inline Z3Expr bvSDivSafe(Z3Ctx &ctx, const Z3Expr &a, const Z3Expr &b) {
  unsigned bw = a.bvSize();
  Z3Expr zero = ctx.bvVal(0, bw);
  Z3Expr intMin = apIntToBV(ctx, llvm::APInt::getSignedMinValue(bw));
  Z3Expr negOne = apIntToBV(ctx, llvm::APInt::getAllOnes(bw));
  return b.ne(zero).land(a.eq(intMin).land(b.eq(negOne)).lnot());
}

inline bool hasAnyZero(const Elem &e) { return e.anyZero && !e.anyZero->isFalse(); }

inline void decodeRoundingMode(Z3Ctx &ctx, std::optional<mlir::arith::RoundingMode> rmode,
                               Z3Expr &rmOut, FP8OverflowMode &ovOut) {
  rmOut = ctx.rne();
  ovOut = FP8OverflowMode::NaN;
  if (!rmode)
    return;
  switch (*rmode) {
  case mlir::arith::RoundingMode::toward_zero:
    rmOut = ctx.rtz();
    ovOut = FP8OverflowMode::SatBoth;
    break;
  case mlir::arith::RoundingMode::downward:
    rmOut = ctx.rtn();
    ovOut = FP8OverflowMode::SatPosOnly;
    break;
  case mlir::arith::RoundingMode::upward:
    rmOut = ctx.rtp();
    ovOut = FP8OverflowMode::SatNegOnly;
    break;
  case mlir::arith::RoundingMode::to_nearest_away:
    rmOut = ctx.rna();
    break;
  default:
    break;
  }
}

inline Z3Expr fpMinMaxExpr(Z3Ctx &ctx, const Z3Expr &a, const Z3Expr &b, bool isMin, bool propNaN) {
  if (a.raw() == b.raw())
    return a;
  Z3Sort s = a.sort();
  Z3Expr zRes = isMin ? a.fpIsZero().land(b.fpIsZero()).land(a.fpIsNeg().lor(b.fpIsNeg()))
                      : a.fpIsZero().land(b.fpIsZero()).land(a.fpIsPos().lor(b.fpIsPos()));
  Z3Expr cmp = isMin ? a.fpLt(b) : a.fpGt(b);
  Z3Expr ord = ctx.ite(zRes, ctx.fpZero(s, isMin), ctx.ite(cmp, a, b));
  if (propNaN)
    return ctx.ite(a.fpIsNaN().lor(b.fpIsNaN()), ctx.fpNaN(s), ord);
  return ctx.ite(a.fpIsNaN(), b, ctx.ite(b.fpIsNaN(), a, ord));
}

inline Z3Expr castFPToSort(Z3Ctx &ctx, const Elem &e, mlir::Type semTy, const Z3Sort &dstSort) {
  if (isFP8E4M3FN(semTy)) {
    Z3Expr bv = e.val.sort().isBV() ? e.val : elemToBV(ctx, e);
    return fp8E4M3FNToSort(ctx, ctx.rne(), bv, dstSort);
  }
  Z3Expr fpVal = e.val;
  if (fpVal.sort().isBV()) {
    auto srcSort = mlirScalarToZ3Sort(ctx, semTy);
    fpVal = ctx.fpFromBV(fpVal, *srcSort);
  }
  return (fpVal.sort() == dstSort) ? fpVal : ctx.fpToFP(ctx.rne(), fpVal, dstSort);
}

inline Z3Expr widenIntBV(const Z3Expr &v, unsigned dstBW, bool isUnsigned) {
  if (v.bvSize() < dstBW)
    return isUnsigned ? v.zext(dstBW - v.bvSize()) : v.sext(dstBW - v.bvSize());
  return v;
}

inline void eraseBlockVals(llvm::DenseMap<mlir::Value, SymVal> &env, mlir::Block &blk) {
  for (mlir::BlockArgument arg : blk.getArguments())
    env.erase(arg);
  blk.walk([&](mlir::Operation *op) {
    for (mlir::Value res : op->getResults())
      env.erase(res);
  });
}

inline void eraseRegionVals(llvm::DenseMap<mlir::Value, SymVal> &env, mlir::Region &reg) {
  for (mlir::Block &blk : reg)
    eraseBlockVals(env, blk);
}

inline Z3Expr isDivisibleBy(Z3Ctx &ctx, const Z3Expr &val, uint64_t divK, bool isUnsigned = false) {
  if (divK <= 1)
    return ctx.boolVal(true);
  unsigned bw = val.bvSize();
  if ((divK & (divK - 1)) == 0) {
    unsigned tz = static_cast<unsigned>(std::countr_zero(divK));
    if (tz >= bw)
      return val.eq(ctx.bvVal(0, bw));
    return val.extract(tz - 1, 0).eq(ctx.bvVal(0, tz));
  }
  if (isUnsigned) {
    if (bw < 64 && divK >= (1ULL << bw))
      return val.eq(ctx.bvVal(0, bw));
    return val.bvurem(ctx.bvVal(divK, bw)).eq(ctx.bvVal(0, bw));
  }
  if (bw <= 64 && divK >= (1ULL << (bw - 1)))
    return val.eq(ctx.bvVal(0, bw));
  return val.bvsrem(ctx.bvVal(divK, bw)).eq(ctx.bvVal(0, bw));
}

inline void collectArgHintConstraints(Z3Ctx &ctx, const TensorVal &tv, mlir::DictionaryAttr attrs,
                                      bool isTargetUB, bool skipScalarDiv,
                                      std::vector<Z3Expr> &outConds,
                                      bool *nszSignObsOut = nullptr) {
  if (!attrs || tv.elems.empty())
    return;
  auto contVec = parseHintIntVec(attrs.get("tt.contiguity"));
  auto divVec = parseHintIntVec(attrs.get("tt.divisibility"));
  auto consVec = parseHintIntVec(attrs.get("tt.constancy"));
  if (contVec.empty() && divVec.empty() && consVec.empty())
    return;

  llvm::SmallVector<int64_t, 4> shape = tv.shape;
  if (shape.empty())
    shape.push_back(1);
  size_t rank = shape.size();
  auto strides = computeRowMajorStrides(shape);

  bool isIntOrPtr =
      mlir::isa<mlir::IntegerType, mlir::IndexType, mlir::triton::PointerType>(tv.elemType);
  unsigned bw = isIntOrPtr ? tv.elems[0].val.bvSize() : 0;
  unsigned ptrStride = 1;
  if (auto pt = mlir::dyn_cast<mlir::triton::PointerType>(tv.elemType))
    ptrStride = mlirScalarByteWidth(pt.getPointeeType());

  for (size_t d = 0; d < rank; ++d) {
    int64_t cont = (d < contVec.size() && contVec[d] > 0) ? contVec[d] : 1;
    int64_t div = (d < divVec.size()) ? divVec[d] : 1;
    int64_t cons = (d < consVec.size() && consVec[d] > 0) ? consVec[d] : 1;
    int64_t dimSz = shape[d];
    for (size_t f = 0; f < tv.numel(); ++f) {
      int64_t cd = static_cast<int64_t>((f / strides[d]) % static_cast<size_t>(dimSz));
      if (isIntOrPtr && cont > 1 && (cd % cont) != 0) {
        int64_t baseCd = cd - (cd % cont);
        size_t baseF = f - static_cast<size_t>(cd - baseCd) * strides[d];
        uint64_t delta = static_cast<uint64_t>(cd - baseCd) * ptrStride;
        Z3Expr expected = tv.elems[baseF].val.bvadd(ctx.bvVal(delta, bw));
        Z3Expr npSame = tv.elems[f].np.eq(tv.elems[baseF].np);
        Z3Expr valOk = tv.elems[f].val.eq(expected);
        if (!isTargetUB) {
          outConds.push_back(npSame);
          outConds.push_back(tv.elems[baseF].np.implies(valOk));
        } else {
          outConds.push_back(npSame.lnot().lor(tv.elems[baseF].np.land(valOk.lnot())));
        }
      }
      if (isIntOrPtr && div > 1 && (cd % cont) == 0 && !(skipScalarDiv && tv.numel() == 1)) {
        Z3Expr ok = isDivisibleBy(ctx, tv.elems[f].val, static_cast<uint64_t>(div),
                                  mlir::isa<mlir::triton::PointerType>(tv.elemType));
        if (!isTargetUB)
          outConds.push_back(tv.elems[f].np.implies(ok));
        else
          outConds.push_back(tv.elems[f].np.land(ok.lnot()));
      }
      if (cons > 1 && (cd % cons) != 0) {
        int64_t baseCd = cd - (cd % cons);
        size_t baseF = f - static_cast<size_t>(cd - baseCd) * strides[d];
        if (isTargetUB && nszSignObsOut && mlir::isa<mlir::FloatType>(tv.elemType)) {
          auto mayBeZeroNsz = [](const Elem &e) {
            return hasAnyZero(e) && !e.anyZero->simplify().isFalse();
          };
          if (mayBeZeroNsz(tv.elems[f]) || mayBeZeroNsz(tv.elems[baseF]))
            *nszSignObsOut = true;
        }
        Z3Expr npSame = tv.elems[f].np.eq(tv.elems[baseF].np);
        Z3Expr valEq =
            isFP8E4M3FN(tv.elemType)
                ? tv.elems[f].val.eq(tv.elems[baseF].val)
                : (mlir::isa<mlir::FloatType>(tv.elemType)
                       ? ((tv.elems[f].rawBits || tv.elems[baseF].rawBits)
                              ? elemToBV(ctx, tv.elems[f]).eq(elemToBV(ctx, tv.elems[baseF]))
                              : tv.elems[f].val.eq(tv.elems[baseF].val))
                       : tv.elems[f].val.eq(tv.elems[baseF].val));
        if (!isTargetUB) {
          outConds.push_back(npSame);
          outConds.push_back(tv.elems[baseF].np.implies(valEq));
        } else {
          outConds.push_back(npSame.lnot().lor(tv.elems[baseF].np.land(valEq.lnot())));
        }
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// Per-Op Execution Context & Dialect Handlers
//===----------------------------------------------------------------------===//

struct ExecContext {
  SymbolicExecutor &exec;
  SymState &st;
  llvm::DenseMap<mlir::Value, SymVal> &env;
  const Z3Expr &pathCond;
  std::vector<RecordedVal> *recorded;

  Z3Ctx &ctx() const { return st.ctx(); }

  void setVal(mlir::Value v, SymVal val) const {
    env[v] = val;
    if (recorded)
      recorded->push_back(RecordedVal{v, std::move(val), pathCond});
  }

  void setRes(mlir::Operation &op, unsigned idx, SymVal val) const {
    setVal(op.getResult(idx), std::move(val));
  }

  bool execBlock(mlir::Block &blk, llvm::DenseMap<mlir::Value, SymVal> &subEnv, const Z3Expr &pc,
                 std::vector<SymVal> &yielded, std::vector<RecordedVal> *rec) const {
    return exec.execBlockOps(blk, subEnv, pc, yielded, rec);
  }

  std::optional<SymVal> iteSymVal(const Z3Expr &c, const SymVal &a, const SymVal &b) const {
    return exec.iteSymVal(c, a, b);
  }

  void addApprox(llvm::StringRef tag) const {
    if (!pathCond.isFalse())
      st.addApprox(tag);
  }

  bool execRegionCFG(mlir::Region &region, mlir::Block *entry,
                     llvm::DenseMap<mlir::Value, SymVal> initEnv, const Z3Expr &pc,
                     std::vector<SymVal> &outRets) const {
    if (!regionUsesCFG(region))
      return exec.execBlockOps(*entry, initEnv, pc, outRets, recorded);
    return exec.execCFG(entry, std::move(initEnv), pc, outRets, recorded);
  }

  template <typename... Exprs>
  void checkFMFValues(mlir::arith::FastMathFlags fmf, Z3Expr &np, const Exprs &...vals) const {
    if (mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nnan))
      ((np = np.land(vals.fpIsNaN().lnot())), ...);
    if (mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::ninf))
      ((np = np.land(vals.fpIsInf().lnot())), ...);
  }

  template <typename... Exprs>
  void checkFMF(mlir::Operation &op, mlir::arith::FastMathFlags fmf, Z3Expr &np,
                const Exprs &...vals) const {
    if (hasApproxFastMathFlags(fmf))
      addApprox("fastmath(" + op.getName().getStringRef().str() + ")");
    checkFMFValues(fmf, np, vals...);
  }

  template <typename Fn>
  bool runIntBinOp(mlir::Operation &op, Fn &&fn, bool nsw = false, bool nuw = false,
                   bool divPoisonUB = false, bool signedDivUB = false) const {
    Z3Ctx &c = ctx();
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    const auto &b = std::get<TensorVal>(env[op.getOperand(1)]);
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      Z3Expr ubC = c.boolVal(false);
      Z3Expr npC = c.boolVal(true);
      Z3Expr v = fn(ea.val, eb.val, nsw, nuw, npC, ubC);
      if (divPoisonUB)
        ubC = ubC.lor(eb.np.lnot());
      if (signedDivUB) {
        Z3Expr neg1 = c.bvVal(0, eb.val.bvSize()).bvnot();
        ubC = ubC.lor(ea.np.lnot().land(eb.val.eq(neg1)));
      }
      if (!ubC.isFalse())
        st.addUB(pathCond.land(ubC));
      return Elem{v, ea.np.land(eb.np).land(npC)};
    });
    setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }

  enum class FPBinKind { AddSub, Mul, Div, Rem };

  template <typename Fn>
  bool runFPBinOp(mlir::Operation &op, mlir::arith::FastMathFlags fmf, Fn &&fn,
                  FPBinKind kind = FPBinKind::AddSub) const {
    Z3Ctx &c = ctx();
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    const auto &b = std::get<TensorVal>(env[op.getOperand(1)]);
    bool hasNsz = mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nsz);
    if (kind == FPBinKind::Div && hasNsz)
      addApprox("fastmath_nsz_sign_observable");
    auto computeAZ = [&](const Elem &ea, const Elem &eb,
                         const Z3Expr &resIsZero) -> std::optional<Z3Expr> {
      bool aHasAZ = ea.anyZero && !ea.anyZero->isFalse();
      bool bHasAZ = eb.anyZero && !eb.anyZero->isFalse();
      if (kind == FPBinKind::Div && bHasAZ)
        addApprox("fastmath_nsz_sign_observable");
      if ((kind == FPBinKind::AddSub || kind == FPBinKind::Rem) && !hasNsz && (aHasAZ || bHasAZ))
        addApprox("fastmath_nsz_sign_observable");
      if (hasNsz)
        return resIsZero;
      if (kind == FPBinKind::Mul && (aHasAZ || bHasAZ))
        return resIsZero.land(elemAnyZero(c, ea).lor(elemAnyZero(c, eb)));
      if (kind == FPBinKind::Div && aHasAZ)
        return resIsZero.land(*ea.anyZero);
      return std::nullopt;
    };
    if (isFP8E4M3FN(a.elemType)) {
      Z3Sort f32 = c.fpSort(8, 24);
      auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
        Z3Expr fa = fp8E4M3FNToSort(c, c.rne(), ea.val, f32);
        Z3Expr fb = fp8E4M3FNToSort(c, c.rne(), eb.val, f32);
        Z3Expr rf32 = fn(fa, fb);
        Z3Expr r8 = fpToFP8E4M3FN(c, c.rne(), rf32);
        Z3Expr np = ea.np.land(eb.np);
        checkFMF(op, fmf, np, fa, fb, fp8E4M3FNToF16(c, r8));
        return Elem{r8, np, std::nullopt, computeAZ(ea, eb, fp8E4M3FNIsZero(c, r8))};
      });
      setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
      return true;
    }
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      Z3Expr r = fn(ea.val, eb.val);
      Z3Expr np = ea.np.land(eb.np);
      checkFMF(op, fmf, np, ea.val, eb.val, r);
      return Elem{r, np, std::nullopt, computeAZ(ea, eb, r.fpIsZero())};
    });
    setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }

  template <typename Fn>
  bool runFPMinMaxOp(mlir::Operation &op, mlir::arith::FastMathFlags fmf, bool isMin,
                     Fn &&fn) const {
    Z3Ctx &c = ctx();
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    const auto &b = std::get<TensorVal>(env[op.getOperand(1)]);
    bool hasNsz = mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nsz);
    // Per MLIR ArithOps.td and LLVM/Alive2 semantics for minnum/maxnum/minimum/maximum,
    // fastmath<nsz> only makes the result sign nondeterministic when both operands are
    // zero and can have opposite signs; same-sign zeros or single-zero inputs retain
    // their operand's zero sign (and any incoming anyZero).
    auto calcMinMaxAZ = [&](const Elem &ea, const Elem &eb, const Z3Expr &aZ, const Z3Expr &bZ,
                            const Z3Expr &aNeg, const Z3Expr &bNeg,
                            const Z3Expr &rZ) -> std::optional<Z3Expr> {
      if (!hasNsz && !ea.anyZero && !eb.anyZero)
        return std::nullopt;
      Z3Expr azA = elemAnyZero(c, ea);
      Z3Expr azB = elemAnyZero(c, eb);
      Z3Expr bothZ = aZ.land(bZ);
      Z3Expr aCanPos = azA.lor(aNeg.lnot());
      Z3Expr aCanNeg = azA.lor(aNeg);
      Z3Expr bCanPos = azB.lor(bNeg.lnot());
      Z3Expr bCanNeg = azB.lor(bNeg);
      Z3Expr bothAZ = hasNsz ? aCanPos.lor(bCanPos).land(aCanNeg.lor(bCanNeg))
                             : (isMin ? aCanPos.land(bCanPos).land(aCanNeg.lor(bCanNeg))
                                      : aCanPos.lor(bCanPos).land(aCanNeg.land(bCanNeg)));
      return rZ.land(c.ite(bothZ, bothAZ, c.ite(aZ, azA, azB)));
    };
    if (isFP8E4M3FN(a.elemType)) {
      auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
        Z3Expr x = fp8E4M3FNToF16(c, ea.val);
        Z3Expr y = fp8E4M3FNToF16(c, eb.val);
        Z3Expr r16 = fn(x, y);
        Z3Expr r8 = fpToFP8E4M3FN(c, c.rne(), r16);
        Z3Expr np = ea.np.land(eb.np);
        checkFMF(op, fmf, np, x, y, r16);
        auto az = calcMinMaxAZ(ea, eb, fp8E4M3FNIsZero(c, ea.val), fp8E4M3FNIsZero(c, eb.val),
                               fp8E4M3FNIsNeg(c, ea.val), fp8E4M3FNIsNeg(c, eb.val),
                               fp8E4M3FNIsZero(c, r8));
        return Elem{r8, np, std::nullopt, std::move(az)};
      });
      setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
      return true;
    }
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      const Z3Expr &x = ea.val;
      const Z3Expr &y = eb.val;
      Z3Expr r = fn(x, y);
      Z3Expr np = ea.np.land(eb.np);
      checkFMF(op, fmf, np, x, y, r);
      auto az =
          calcMinMaxAZ(ea, eb, x.fpIsZero(), y.fpIsZero(), x.fpIsNeg(), y.fpIsNeg(), r.fpIsZero());
      return Elem{r, np, std::nullopt, std::move(az)};
    });
    setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

inline void noteAnyZeroApprox(ExecContext &ec, llvm::ArrayRef<Elem> elems) {
  for (const auto &e : elems) {
    if (hasAnyZero(e)) {
      ec.addApprox("fastmath_nsz_sign_observable");
      return;
    }
  }
}

inline Z3Expr evalMaskLane(ExecContext &ec, const TensorVal *maskT, size_t i) {
  Z3Ctx &ctx = ec.ctx();
  if (!maskT)
    return ctx.boolVal(true);
  ec.st.addUB(ec.pathCond.land(maskT->elems[i].np.lnot()));
  return maskT->elems[i].val.eq(ctx.bvVal(1, 1));
}

inline Z3Expr evalMaskedPtrLane(ExecContext &ec, const Elem &ep, const TensorVal *maskT, size_t i,
                                Z3Expr &mOut) {
  mOut = evalMaskLane(ec, maskT, i);
  Z3Expr active = ec.pathCond.land(mOut);
  ec.st.addUB(active.land(ep.np.lnot()));
  return active;
}

inline bool bitcastOpToSMT(mlir::Operation &op, ExecContext &ec) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  mlir::Type rty = op.getResult(0).getType();
  mlir::Type dstEt = getElemType(rty);
  auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt, ec.st.mem.ptrBits());
  if (!dstSortOpt) {
    ec.st.errorMsg = "Unsupported bitcast destination type";
    return false;
  }
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    if (hasAnyZero(e))
      ec.addApprox("fastmath_nsz_sign_observable");
    Z3Expr bv = elemToBV(ctx, e);
    if (dstSortOpt->isFP())
      return Elem{ctx.fpFromBV(bv, *dstSortOpt), e.np, bv, std::nullopt};
    return Elem{bv, e.np};
  });
  ec.setRes(op, 0, TensorVal{getShapeVec(rty), dstEt, std::move(elems)});
  return true;
}

inline bool fpConvertToSMT(mlir::Operation &op, ExecContext &ec, mlir::arith::FastMathFlags fmf,
                           const Z3Expr &rm, FP8OverflowMode ovMode) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  mlir::Type dstEt = getElemType(op.getResult(0).getType());
  auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt);
  if (!dstSortOpt || (!dstSortOpt->isFP() && !isFP8E4M3FN(dstEt))) {
    ec.st.errorMsg = "Unsupported FP cast target type";
    return false;
  }
  bool srcIsE4 = isFP8E4M3FN(a.elemType);
  bool dstIsE4 = isFP8E4M3FN(dstEt);
  bool hasNsz = mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nsz);
  bool checkFmf = (fmf != mlir::arith::FastMathFlags::none);
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Expr srcFP = srcIsE4 ? fp8E4M3FNToF16(ctx, e.val) : e.val;
    Z3Expr r;
    Z3Expr resFP;
    if (srcIsE4 && dstIsE4) {
      r = e.val;
      resFP = srcFP;
    } else if (dstIsE4) {
      r = fpToFP8E4M3FN(ctx, rm, srcFP, ovMode);
      resFP = checkFmf ? fp8E4M3FNToF16(ctx, r) : Z3Expr();
    } else if (srcIsE4) {
      r = fp8E4M3FNToSort(ctx, rm, e.val, *dstSortOpt);
      resFP = r;
    } else {
      r = ctx.fpToFP(rm, e.val, *dstSortOpt);
      resFP = r;
    }
    Z3Expr np = e.np;
    if (checkFmf)
      ec.checkFMF(op, fmf, np, srcFP, resFP);
    Z3Expr resIsZero = dstIsE4 ? fp8E4M3FNIsZero(ctx, r) : resFP.fpIsZero();
    std::optional<Z3Expr> az =
        hasNsz ? std::optional<Z3Expr>(resIsZero)
               : (e.anyZero ? std::optional<Z3Expr>(resIsZero.land(*e.anyZero)) : std::nullopt);
    return Elem{r, np, std::nullopt, az};
  });
  ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
  return true;
}

inline bool fpSqrtToSMT(mlir::Operation &op, ExecContext &ec, mlir::arith::FastMathFlags fmf) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  bool hasNsz = mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nsz);
  bool checkFmf = (fmf != mlir::arith::FastMathFlags::none);
  bool isE4 = isFP8E4M3FN(a.elemType);
  Z3Sort f32 = ctx.fpSort(8, 24);
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Expr fv = isE4 ? fp8E4M3FNToSort(ctx, ctx.rne(), e.val, f32) : e.val;
    Z3Expr rf = ctx.fpSqrt(ctx.rne(), fv);
    Z3Expr r = isE4 ? fpToFP8E4M3FN(ctx, ctx.rne(), rf) : rf;
    Z3Expr np = e.np;
    if (checkFmf)
      ec.checkFMF(op, fmf, np, fv, isE4 ? fp8E4M3FNToF16(ctx, r) : rf);
    Z3Expr resIsZero = isE4 ? fp8E4M3FNIsZero(ctx, r) : rf.fpIsZero();
    std::optional<Z3Expr> az =
        hasNsz ? std::optional<Z3Expr>(resIsZero)
               : (e.anyZero ? std::optional<Z3Expr>(resIsZero.land(*e.anyZero)) : std::nullopt);
    return Elem{r, np, std::nullopt, az};
  });
  ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
  return true;
}

} // namespace veriton
