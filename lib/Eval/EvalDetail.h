#pragma once

#include "veriton/Eval.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"

#include <optional>
#include <vector>

namespace veriton {

inline uint64_t maskU(uint64_t v, unsigned bw) {
  return (bw >= 64) ? v : (v & ((1ULL << bw) - 1ULL));
}

inline int64_t toS(uint64_t v, unsigned bw) {
  v = maskU(v, bw);
  if (bw >= 64)
    return static_cast<int64_t>(v);
  uint64_t sb = 1ULL << (bw - 1);
  return (v & sb) ? static_cast<int64_t>(v | (~0ULL << bw)) : static_cast<int64_t>(v);
}

inline const llvm::fltSemantics &fpSem(mlir::Type ty) {
  if (mlir::isa<mlir::Float16Type>(ty))
    return llvm::APFloat::IEEEhalf();
  if (mlir::isa<mlir::BFloat16Type>(ty))
    return llvm::APFloat::BFloat();
  if (mlir::isa<mlir::Float32Type>(ty))
    return llvm::APFloat::IEEEsingle();
  if (mlir::isa<mlir::Float64Type>(ty))
    return llvm::APFloat::IEEEdouble();
  if (mlir::isa<mlir::Float8E5M2Type>(ty))
    return llvm::APFloat::Float8E5M2();
  if (mlir::isa<mlir::Float8E4M3FNType>(ty))
    return llvm::APFloat::Float8E4M3FN();
  return llvm::APFloat::IEEEsingle();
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

inline bool hasApproxFMF(mlir::arith::FastMathFlags fmf) {
  return mlir::arith::bitEnumContainsAny(
      fmf, mlir::arith::FastMathFlags::reassoc | mlir::arith::FastMathFlags::arcp |
               mlir::arith::FastMathFlags::contract | mlir::arith::FastMathFlags::afn);
}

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
      CElem r = fn(maskU(a.elems[i].bits, bw), maskU(b.elems[i].bits, bw), bw);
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

} // namespace veriton
