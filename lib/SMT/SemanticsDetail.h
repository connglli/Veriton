#pragma once

#include "FP8E4M3FN.h"
#include "veriton/Semantics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallString.h"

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

template <typename Fn> std::vector<Elem> mapUnaryElems(const std::vector<Elem> &in, Fn &&fn) {
  size_t n = in.size();
  std::vector<Elem> out;
  out.reserve(n);
  if (n == 0)
    return out;
  if (n == 1) {
    out.push_back(fn(in[0]));
    return out;
  }
  ElemKey prevK = makeElemKey(in[0]);
  out.push_back(fn(in[0]));
  std::unordered_map<ElemKey, Elem, ElemKeyHash> cache;
  for (size_t i = 1; i < n; ++i) {
    ElemKey k = makeElemKey(in[i]);
    if (k == prevK) {
      out.push_back(out.back());
      continue;
    }
    if (n > 2) {
      if (cache.empty())
        cache.emplace(prevK, out.back());
      auto it = cache.find(k);
      if (it != cache.end()) {
        out.push_back(it->second);
        prevK = k;
        continue;
      }
      Elem r = fn(in[i]);
      cache.emplace(k, r);
      out.push_back(std::move(r));
      prevK = k;
    } else {
      out.push_back(fn(in[i]));
      prevK = k;
    }
  }
  return out;
}

template <typename Fn>
std::vector<Elem> mapBinaryElems(const std::vector<Elem> &a, const std::vector<Elem> &b, Fn &&fn) {
  size_t n = a.size();
  std::vector<Elem> out;
  out.reserve(n);
  if (n == 0)
    return out;
  if (n == 1) {
    out.push_back(fn(a[0], b[0]));
    return out;
  }
  ElemPairKey prevK{makeElemKey(a[0]), makeElemKey(b[0])};
  out.push_back(fn(a[0], b[0]));
  std::unordered_map<ElemPairKey, Elem, ElemPairKeyHash> cache;
  for (size_t i = 1; i < n; ++i) {
    ElemPairKey k{makeElemKey(a[i]), makeElemKey(b[i])};
    if (k == prevK) {
      out.push_back(out.back());
      continue;
    }
    if (n > 2) {
      if (cache.empty())
        cache.emplace(prevK, out.back());
      auto it = cache.find(k);
      if (it != cache.end()) {
        out.push_back(it->second);
        prevK = k;
        continue;
      }
      Elem r = fn(a[i], b[i]);
      cache.emplace(k, r);
      out.push_back(std::move(r));
      prevK = k;
    } else {
      out.push_back(fn(a[i], b[i]));
      prevK = k;
    }
  }
  return out;
}

template <typename Fn>
std::vector<Elem> mapTernaryElems(const std::vector<Elem> &a, const std::vector<Elem> &b,
                                  const std::vector<Elem> &c, bool scalarA, Fn &&fn) {
  size_t n = b.size();
  std::vector<Elem> out;
  out.reserve(n);
  if (n == 0)
    return out;
  auto getA = [&](size_t i) -> const Elem & { return scalarA ? a[0] : a[i]; };
  if (n == 1) {
    out.push_back(fn(getA(0), b[0], c[0]));
    return out;
  }
  ElemTripleKey prevK{makeElemKey(getA(0)), makeElemKey(b[0]), makeElemKey(c[0])};
  out.push_back(fn(getA(0), b[0], c[0]));
  std::unordered_map<ElemTripleKey, Elem, ElemTripleKeyHash> cache;
  for (size_t i = 1; i < n; ++i) {
    ElemTripleKey k{makeElemKey(getA(i)), makeElemKey(b[i]), makeElemKey(c[i])};
    if (k == prevK) {
      out.push_back(out.back());
      continue;
    }
    if (n > 2) {
      if (cache.empty())
        cache.emplace(prevK, out.back());
      auto it = cache.find(k);
      if (it != cache.end()) {
        out.push_back(it->second);
        prevK = k;
        continue;
      }
      Elem r = fn(getA(i), b[i], c[i]);
      cache.emplace(k, r);
      out.push_back(std::move(r));
      prevK = k;
    } else {
      out.push_back(fn(getA(i), b[i], c[i]));
      prevK = k;
    }
  }
  return out;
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

  bool execStructuredCF(mlir::Operation &op) const {
    return exec.execStructuredControlFlow(op, env, pathCond, recorded);
  }

  bool execRegionCFG(mlir::Region &region, mlir::Block *entry,
                     llvm::DenseMap<mlir::Value, SymVal> initEnv, const Z3Expr &pc,
                     std::vector<SymVal> &outRets) const {
    if (region.hasOneBlock())
      return exec.execBlockOps(*entry, initEnv, pc, outRets, recorded);
    return exec.execCFG(region, entry, std::move(initEnv), pc, outRets, recorded);
  }

  void checkFMF1(mlir::Operation &op, mlir::arith::FastMathFlags fmf, const Z3Expr &ea,
                 const Z3Expr &res, Z3Expr &np) const {
    if (mlir::arith::bitEnumContainsAny(
            fmf, mlir::arith::FastMathFlags::reassoc | mlir::arith::FastMathFlags::arcp |
                     mlir::arith::FastMathFlags::contract | mlir::arith::FastMathFlags::afn)) {
      st.addApprox("fastmath(" + op.getName().getStringRef().str() + ")");
    }
    if (mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nnan))
      np = np.land(ea.fpIsNaN().lnot()).land(res.fpIsNaN().lnot());
    if (mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::ninf))
      np = np.land(ea.fpIsInf().lnot()).land(res.fpIsInf().lnot());
  }

  void checkFMF2(mlir::Operation &op, mlir::arith::FastMathFlags fmf, const Z3Expr &ea,
                 const Z3Expr &eb, const Z3Expr &res, Z3Expr &np) const {
    if (mlir::arith::bitEnumContainsAny(
            fmf, mlir::arith::FastMathFlags::reassoc | mlir::arith::FastMathFlags::arcp |
                     mlir::arith::FastMathFlags::contract | mlir::arith::FastMathFlags::afn)) {
      st.addApprox("fastmath(" + op.getName().getStringRef().str() + ")");
    }
    if (mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nnan))
      np = np.land(ea.fpIsNaN().lnot()).land(eb.fpIsNaN().lnot()).land(res.fpIsNaN().lnot());
    if (mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::ninf))
      np = np.land(ea.fpIsInf().lnot()).land(eb.fpIsInf().lnot()).land(res.fpIsInf().lnot());
  }

  void checkFMF3(mlir::Operation &op, mlir::arith::FastMathFlags fmf, const Z3Expr &ea,
                 const Z3Expr &eb, const Z3Expr &ec, const Z3Expr &res, Z3Expr &np) const {
    checkFMF2(op, fmf, ea, eb, res, np);
    if (mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nnan))
      np = np.land(ec.fpIsNaN().lnot());
    if (mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::ninf))
      np = np.land(ec.fpIsInf().lnot());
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
      st.addApprox("fastmath_nsz_sign_observable");
    auto computeAZ = [&](const Elem &ea, const Elem &eb,
                         const Z3Expr &resIsZero) -> std::optional<Z3Expr> {
      bool aHasAZ = ea.anyZero && !ea.anyZero->isFalse();
      bool bHasAZ = eb.anyZero && !eb.anyZero->isFalse();
      if (kind == FPBinKind::Div && bHasAZ)
        st.addApprox("fastmath_nsz_sign_observable");
      if ((kind == FPBinKind::AddSub || kind == FPBinKind::Rem) && !hasNsz && (aHasAZ || bHasAZ))
        st.addApprox("fastmath_nsz_sign_observable");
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
        checkFMF2(op, fmf, fa, fb, fp8E4M3FNToF16(c, r8), np);
        return Elem{r8, np, std::nullopt, computeAZ(ea, eb, fp8E4M3FNIsZero(c, r8))};
      });
      setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
      return true;
    }
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      Z3Expr r = fn(ea.val, eb.val);
      Z3Expr np = ea.np.land(eb.np);
      checkFMF2(op, fmf, ea.val, eb.val, r, np);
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
        checkFMF2(op, fmf, x, y, r16, np);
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
      checkFMF2(op, fmf, x, y, r, np);
      auto az =
          calcMinMaxAZ(ea, eb, x.fpIsZero(), y.fpIsZero(), x.fpIsNeg(), y.fpIsNeg(), r.fpIsZero());
      return Elem{r, np, std::nullopt, std::move(az)};
    });
    setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

} // namespace veriton
