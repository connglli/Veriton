#pragma once

#include "veriton/Eval.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"

#include <bit>
#include <cmath>
#include <optional>
#include <vector>

namespace veriton {

inline uint64_t maskU(uint64_t v, unsigned bw) { return maskBits(v, bw); }

inline int64_t toS(uint64_t v, unsigned bw) { return sextBits(v, bw); }

inline bool isConcreteDivisibleBy(uint64_t bits, unsigned bw, uint64_t divK, bool isUnsigned) {
  if (divK <= 1)
    return true;
  uint64_t u = maskU(bits, bw);
  if ((divK & (divK - 1)) == 0) {
    unsigned tz = static_cast<unsigned>(std::countr_zero(divK));
    if (tz >= bw)
      return u == 0;
    return (u & ((1ULL << tz) - 1)) == 0;
  }
  if (isUnsigned) {
    if (bw < 64 && divK >= (1ULL << bw))
      return u == 0;
    return (u % divK) == 0;
  }
  if (bw <= 64 && divK >= (1ULL << (bw - 1)))
    return u == 0;
  return (toS(u, bw) % static_cast<int64_t>(divK)) == 0;
}

inline llvm::APFloat::roundingMode
toAPFloatRoundingMode(std::optional<mlir::arith::RoundingMode> rmode) {
  if (!rmode)
    return llvm::APFloat::rmNearestTiesToEven;
  switch (*rmode) {
  case mlir::arith::RoundingMode::toward_zero:
    return llvm::APFloat::rmTowardZero;
  case mlir::arith::RoundingMode::downward:
    return llvm::APFloat::rmTowardNegative;
  case mlir::arith::RoundingMode::upward:
    return llvm::APFloat::rmTowardPositive;
  case mlir::arith::RoundingMode::to_nearest_away:
    return llvm::APFloat::rmNearestTiesToAway;
  default:
    return llvm::APFloat::rmNearestTiesToEven;
  }
}

inline const llvm::fltSemantics &fpSem(mlir::Type ty) {
  const llvm::fltSemantics *sem = getMLIRFloatSemantics(ty);
  return sem ? *sem : llvm::APFloat::IEEEsingle();
}

inline llvm::APFloat toAPF(uint64_t bits, mlir::Type ty) {
  return llvm::APFloat(fpSem(ty), llvm::APInt(mlirScalarBitWidth(ty), bits));
}

inline uint64_t fromAPF(const llvm::APFloat &f) { return f.bitcastToAPInt().getZExtValue(); }

inline uint64_t fromAPFCanon(const llvm::APFloat &f) {
  if (f.isNaN())
    return llvm::APFloat::getNaN(f.getSemantics()).bitcastToAPInt().getZExtValue();
  return fromAPF(f);
}

inline bool fmfViol(mlir::arith::FastMathFlags fmf, const llvm::APFloat &f) {
  if (mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nnan) && f.isNaN())
    return true;
  if (mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::ninf) && f.isInfinity())
    return true;
  return false;
}

inline bool hasApproxFMF(mlir::arith::FastMathFlags fmf) { return hasApproxFastMathFlags(fmf); }

std::optional<std::vector<int64_t>> resolveMD(const CMemDesc &md);

struct EvalContext {
  ConcreteExec &exec;
  EvalState &st;
  llvm::DenseMap<mlir::Value, CVal> &env;
  std::vector<std::pair<mlir::Value, CVal>> *rec;

  void setVal(mlir::Value v, CVal val) const {
    env[v] = val;
    if (rec)
      rec->emplace_back(v, std::move(val));
  }

  void setR(mlir::Operation &op, unsigned idx, CVal val) const {
    setVal(op.getResult(idx), std::move(val));
  }

  bool execBlock(mlir::Block &blk, llvm::DenseMap<mlir::Value, CVal> &subEnv,
                 std::vector<CVal> &yielded, std::vector<std::pair<mlir::Value, CVal>> *r) const {
    return exec.execBlock(blk, subEnv, yielded, r);
  }

  bool execStructuredCF(mlir::Operation &op) const {
    return exec.execStructuredControlFlow(op, env, rec);
  }

  bool execRegion(mlir::Region &reg, llvm::DenseMap<mlir::Value, CVal> initEnv,
                  std::vector<CVal> &rets) const {
    return exec.execRegion(reg, std::move(initEnv), rets, rec);
  }

  enum class DivUBKind { None, Unsigned, Signed };

  template <typename Fn> bool runIntUnary(mlir::Operation &op, Fn &&fn) const {
    const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
    unsigned bw = mlirScalarBitWidth(a.elemTy);
    CTensor out{a.shape, a.elemTy, {}};
    out.elems.reserve(a.elems.size());
    for (const auto &e : a.elems)
      out.elems.push_back(e.poison ? CElem{true, 0} : fn(maskU(e.bits, bw), bw));
    setR(op, 0, std::move(out));
    return true;
  }

  template <typename Fn>
  bool runIntBin(mlir::Operation &op, Fn &&fn, DivUBKind divUB = DivUBKind::None) const {
    const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
    const auto &b = std::get<CTensor>(env[op.getOperand(1)]);
    unsigned bw = mlirScalarBitWidth(a.elemTy);
    CTensor out{a.shape, a.elemTy, {}};
    out.elems.reserve(a.elems.size());
    for (size_t i = 0; i < a.elems.size(); ++i) {
      if (divUB != DivUBKind::None) {
        if (b.elems[i].poison) {
          st.setUB("division by poison");
          return true;
        }
        uint64_t bv = maskU(b.elems[i].bits, bw);
        if (bv == 0) {
          st.setUB("division by zero");
          return true;
        }
        if (divUB == DivUBKind::Signed && a.elems[i].poison && bv == maskU(~0ULL, bw)) {
          st.setUB("signed division of poison by -1");
          return true;
        }
      }
      if (a.elems[i].poison || b.elems[i].poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      uint64_t av = maskU(a.elems[i].bits, bw);
      uint64_t bv = maskU(b.elems[i].bits, bw);
      if (divUB == DivUBKind::Signed && llvm::APInt(bw, av).isMinSignedValue() &&
          bv == maskU(~0ULL, bw)) {
        st.setUB("signed division UB");
        return true;
      }
      CElem r = fn(av, bv, bw);
      if (st.ub)
        return true;
      out.elems.push_back(r);
    }
    setR(op, 0, std::move(out));
    return true;
  }

  enum class FPBinKind { AddSub, Mul, Div, Rem };

  template <typename Fn>
  bool runFPBin(mlir::Operation &op, mlir::arith::FastMathFlags fmf, Fn &&fn,
                FPBinKind kind = FPBinKind::AddSub) const {
    if (hasApproxFMF(fmf))
      st.approxHit = true;
    const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
    const auto &b = std::get<CTensor>(env[op.getOperand(1)]);
    bool hasNsz = mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nsz);
    if (kind == FPBinKind::Div && hasNsz)
      st.approxHit = true;
    CTensor out{a.shape, a.elemTy, {}};
    out.elems.reserve(a.elems.size());
    for (size_t i = 0; i < a.elems.size(); ++i) {
      if (a.elems[i].poison || b.elems[i].poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      bool aAZ = a.elems[i].anyZero, bAZ = b.elems[i].anyZero;
      if (kind == FPBinKind::Div && bAZ)
        st.approxHit = true;
      if ((kind == FPBinKind::AddSub || kind == FPBinKind::Rem) && !hasNsz && (aAZ || bAZ))
        st.approxHit = true;
      llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
      llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
      llvm::APFloat fr = fn(fa, fb);
      if (fmfViol(fmf, fa) || fmfViol(fmf, fb) || fmfViol(fmf, fr)) {
        out.elems.push_back({true, 0});
        continue;
      }
      bool az = hasNsz ? fr.isZero()
                       : (fr.isZero() && ((kind == FPBinKind::Mul && (aAZ || bAZ)) ||
                                          (kind == FPBinKind::Div && aAZ)));
      out.elems.push_back({false, fromAPFCanon(fr), az});
    }
    setR(op, 0, std::move(out));
    return true;
  }

  template <typename Fn>
  bool runFPMinMax(mlir::Operation &op, mlir::arith::FastMathFlags fmf, bool isMin, Fn &&fn) const {
    if (hasApproxFMF(fmf))
      st.approxHit = true;
    const auto &a = std::get<CTensor>(env[op.getOperand(0)]);
    const auto &b = std::get<CTensor>(env[op.getOperand(1)]);
    bool hasNsz = mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nsz);
    CTensor out{a.shape, a.elemTy, {}};
    out.elems.reserve(a.elems.size());
    for (size_t i = 0; i < a.elems.size(); ++i) {
      if (a.elems[i].poison || b.elems[i].poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
      llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
      llvm::APFloat fr = fn(fa, fb);
      if (fmfViol(fmf, fa) || fmfViol(fmf, fb) || fmfViol(fmf, fr)) {
        out.elems.push_back({true, 0});
        continue;
      }
      // Per MLIR ArithOps.td and LLVM/Alive2 semantics for minnum/maxnum/minimum/maximum,
      // fastmath<nsz> only makes the result sign nondeterministic when both operands are
      // zero and can have opposite signs; same-sign or single-zero inputs retain their sign.
      bool az = false;
      if (fr.isZero()) {
        bool aZ = fa.isZero(), bZ = fb.isZero();
        bool azA = a.elems[i].anyZero, azB = b.elems[i].anyZero;
        if (aZ && bZ) {
          bool aCanPos = azA || !fa.isNegative(), aCanNeg = azA || fa.isNegative();
          bool bCanPos = azB || !fb.isNegative(), bCanNeg = azB || fb.isNegative();
          if (hasNsz)
            az = (aCanPos || bCanPos) && (aCanNeg || bCanNeg);
          else if (isMin)
            az = (aCanPos && bCanPos) && (aCanNeg || bCanNeg);
          else
            az = (aCanPos || bCanPos) && (aCanNeg && bCanNeg);
        } else if (aZ) {
          az = azA;
        } else if (bZ) {
          az = azB;
        }
      }
      out.elems.push_back({false, fromAPFCanon(fr), az});
    }
    setR(op, 0, std::move(out));
    return true;
  }
};

inline bool evalBitcastLike(mlir::Operation &op, EvalContext &ec) {
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  mlir::Type rty = op.getResult(0).getType(), dstEt = getElemType(rty);
  unsigned dbw = mlirScalarBitWidth(dstEt);
  CTensor out{getShapeVec(rty), dstEt, {}};
  out.elems.reserve(a.elems.size());
  for (const auto &e : a.elems) {
    if (e.anyZero)
      ec.st.approxHit = true;
    out.elems.push_back(e.poison ? CElem{true, 0} : CElem{false, maskU(e.bits, dbw)});
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

inline bool evalFPConvert(mlir::Operation &op, EvalContext &ec, mlir::arith::FastMathFlags fmf,
                          llvm::APFloat::roundingMode rm) {
  if (hasApproxFMF(fmf))
    ec.st.approxHit = true;
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  mlir::Type dstEt = getElemType(op.getResult(0).getType());
  bool hasNsz = mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nsz);
  CTensor out{a.shape, dstEt, {}};
  out.elems.reserve(a.elems.size());
  for (const auto &e : a.elems) {
    if (e.poison) {
      out.elems.push_back({true, 0});
      continue;
    }
    llvm::APFloat orig = toAPF(e.bits, a.elemTy), f = orig;
    bool loses = false;
    f.convert(fpSem(dstEt), rm, &loses);
    out.elems.push_back((fmfViol(fmf, orig) || fmfViol(fmf, f))
                            ? CElem{true, 0}
                            : CElem{false, fromAPFCanon(f), (hasNsz || e.anyZero) && f.isZero()});
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

inline bool evalFPSqrt(mlir::Operation &op, EvalContext &ec, mlir::arith::FastMathFlags fmf) {
  if (hasApproxFMF(fmf))
    ec.st.approxHit = true;
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  mlir::Type dstEt = getElemType(op.getResult(0).getType());
  bool hasNsz = mlir::arith::bitEnumContainsAny(fmf, mlir::arith::FastMathFlags::nsz);
  CTensor out{a.shape, dstEt, {}};
  out.elems.reserve(a.elems.size());
  for (const auto &e : a.elems) {
    if (e.poison) {
      out.elems.push_back({true, 0});
      continue;
    }
    llvm::APFloat orig = toAPF(e.bits, a.elemTy), fr(0.0);
    if (mlir::isa<mlir::Float32Type>(dstEt) && mlir::isa<mlir::Float32Type>(a.elemTy)) {
      fr = llvm::APFloat(std::sqrt(orig.convertToFloat()));
    } else {
      llvm::APFloat fa = orig;
      bool loses = false;
      fa.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &loses);
      fr = llvm::APFloat(std::sqrt(fa.convertToDouble()));
      fr.convert(fpSem(dstEt), llvm::APFloat::rmNearestTiesToEven, &loses);
    }
    if (fmfViol(fmf, orig) || fmfViol(fmf, fr))
      out.elems.push_back({true, 0});
    else
      out.elems.push_back({false, fromAPFCanon(fr), (hasNsz || e.anyZero) && fr.isZero()});
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

} // namespace veriton
