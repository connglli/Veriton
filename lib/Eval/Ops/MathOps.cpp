#include "../EvalRegistry.h"

#include "mlir/Dialect/Math/IR/Math.h"

#include <cmath>

using namespace mlir;

namespace veriton {

namespace {

static bool evalFPRound(Operation &op, EvalContext &ec, arith::FastMathFlags fmf,
                        llvm::APFloat::roundingMode rm) {
  if (hasApproxFMF(fmf))
    ec.st.approxHit = true;
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
  CTensor out{a.shape, a.elemTy, {}};
  for (const auto &e : a.elems) {
    if (e.poison) {
      out.elems.push_back({true, 0});
      continue;
    }
    llvm::APFloat orig = toAPF(e.bits, a.elemTy), f = orig;
    f.roundToIntegral(rm);
    if (fmfViol(fmf, orig) || fmfViol(fmf, f))
      out.elems.push_back({true, 0});
    else
      out.elems.push_back({false, fromAPFCanon(f), (hasNsz || e.anyZero) && f.isZero()});
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

static bool evalUnaryDoubleMath(Operation &op, EvalContext &ec, double (*fn)(double),
                                arith::FastMathFlags fmf = arith::FastMathFlags::none) {
  if (hasApproxFMF(fmf))
    ec.st.approxHit = true;
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
  if (hasNsz && isa<math::RsqrtOp>(op))
    ec.st.approxHit = true;
  CTensor out{a.shape, dstEt, {}};
  for (const auto &e : a.elems) {
    if (e.poison) {
      out.elems.push_back({true, 0});
      continue;
    }
    if (e.anyZero)
      ec.st.approxHit = true;
    llvm::APFloat orig = toAPF(e.bits, a.elemTy), fa = orig;
    bool loses = false;
    fa.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &loses);
    llvm::APFloat fr(fn(fa.convertToDouble()));
    fr.convert(fpSem(dstEt), llvm::APFloat::rmNearestTiesToEven, &loses);
    if (fmfViol(fmf, orig) || fmfViol(fmf, fr))
      out.elems.push_back({true, 0});
    else
      out.elems.push_back({false, fromAPFCanon(fr), hasNsz && fr.isZero()});
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

} // namespace

template <> struct OpEval<math::AbsIOp> {
  static bool eval(math::AbsIOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getOperand()]);
    unsigned bw = mlirScalarBitWidth(a.elemTy);
    CTensor out{a.shape, a.elemTy, {}};
    for (const auto &e : a.elems) {
      if (e.poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      int64_t s = toS(e.bits, bw);
      uint64_t u = maskU(e.bits, bw);
      out.elems.push_back({false, maskU(s < 0 ? (0ULL - u) : u, bw)});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<math::AbsFOp> {
  static bool eval(math::AbsFOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getOperand()]);
    auto fmf = o.getFastmath();
    if (hasApproxFMF(fmf))
      ec.st.approxHit = true;
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    CTensor out{a.shape, a.elemTy, {}};
    for (const auto &e : a.elems) {
      if (e.poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      llvm::APFloat fa = toAPF(e.bits, a.elemTy), fr = llvm::abs(fa);
      out.elems.push_back((fmfViol(fmf, fa) || fmfViol(fmf, fr))
                              ? CElem{true, 0}
                              : CElem{false, fromAPF(fr), hasNsz && fr.isZero()});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<math::FmaOp> {
  static bool eval(math::FmaOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getA()]);
    const auto &b = std::get<CTensor>(ec.env[o.getB()]);
    const auto &c = std::get<CTensor>(ec.env[o.getC()]);
    auto fmf = o.getFastmath();
    if (hasApproxFMF(fmf))
      ec.st.approxHit = true;
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    auto rm = llvm::APFloat::rmNearestTiesToEven;
    if (auto rmode = o.getRoundingmode()) {
      switch (*rmode) {
      case arith::RoundingMode::toward_zero:
        rm = llvm::APFloat::rmTowardZero;
        break;
      case arith::RoundingMode::downward:
        rm = llvm::APFloat::rmTowardNegative;
        break;
      case arith::RoundingMode::upward:
        rm = llvm::APFloat::rmTowardPositive;
        break;
      case arith::RoundingMode::to_nearest_away:
        rm = llvm::APFloat::rmNearestTiesToAway;
        break;
      default:
        rm = llvm::APFloat::rmNearestTiesToEven;
        break;
      }
    }
    CTensor out{a.shape, a.elemTy, {}};
    for (size_t i = 0; i < a.elems.size(); ++i) {
      if (a.elems[i].poison || b.elems[i].poison || c.elems[i].poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      if (!hasNsz && (a.elems[i].anyZero || b.elems[i].anyZero || c.elems[i].anyZero))
        ec.st.approxHit = true;
      llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
      llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
      llvm::APFloat fc = toAPF(c.elems[i].bits, a.elemTy);
      llvm::APFloat fr = fa;
      fr.fusedMultiplyAdd(fb, fc, rm);
      if (fmfViol(fmf, fa) || fmfViol(fmf, fb) || fmfViol(fmf, fc) || fmfViol(fmf, fr))
        out.elems.push_back({true, 0});
      else
        out.elems.push_back({false, fromAPFCanon(fr), hasNsz && fr.isZero()});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<math::SqrtOp> {
  static bool eval(math::SqrtOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getOperand()]);
    Type dstEt = getElemType(o.getType());
    auto fmf = o.getFastmath();
    if (hasApproxFMF(fmf))
      ec.st.approxHit = true;
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    CTensor out{a.shape, dstEt, {}};
    for (const auto &e : a.elems) {
      if (e.poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      llvm::APFloat orig = toAPF(e.bits, a.elemTy), fr(0.0);
      if (isa<Float32Type>(dstEt) && isa<Float32Type>(a.elemTy)) {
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
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<math::FloorOp> {
  static bool eval(math::FloorOp o, EvalContext &ec) {
    return evalFPRound(*o, ec, o.getFastmath(), llvm::APFloat::rmTowardNegative);
  }
};
template <> struct OpEval<math::CeilOp> {
  static bool eval(math::CeilOp o, EvalContext &ec) {
    return evalFPRound(*o, ec, o.getFastmath(), llvm::APFloat::rmTowardPositive);
  }
};
template <> struct OpEval<math::TruncOp> {
  static bool eval(math::TruncOp o, EvalContext &ec) {
    return evalFPRound(*o, ec, o.getFastmath(), llvm::APFloat::rmTowardZero);
  }
};
template <> struct OpEval<math::RoundOp> {
  static bool eval(math::RoundOp o, EvalContext &ec) {
    return evalFPRound(*o, ec, o.getFastmath(), llvm::APFloat::rmNearestTiesToAway);
  }
};
template <> struct OpEval<math::RoundEvenOp> {
  static bool eval(math::RoundEvenOp o, EvalContext &ec) {
    return evalFPRound(*o, ec, o.getFastmath(), llvm::APFloat::rmNearestTiesToEven);
  }
};

template <> struct OpEval<math::CopySignOp> {
  static bool eval(math::CopySignOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getLhs()]);
    const auto &b = std::get<CTensor>(ec.env[o.getRhs()]);
    auto fmf = o.getFastmath();
    if (hasApproxFMF(fmf))
      ec.st.approxHit = true;
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    CTensor out{a.shape, a.elemTy, {}};
    for (size_t i = 0; i < a.elems.size(); ++i) {
      if (hasNsz || b.elems[i].anyZero)
        ec.st.approxHit = true;
      if (a.elems[i].poison || b.elems[i].poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy), fb = toAPF(b.elems[i].bits, a.elemTy),
                    fr = fa;
      fr.copySign(fb);
      if (fmfViol(fmf, fa) || fmfViol(fmf, fb) || fmfViol(fmf, fr))
        out.elems.push_back({true, 0});
      else
        out.elems.push_back({false, fromAPF(fr), hasNsz && fr.isZero()});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<math::CtPopOp> {
  static bool eval(math::CtPopOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getOperand()]);
    unsigned bw = mlirScalarBitWidth(a.elemTy);
    CTensor out{a.shape, a.elemTy, {}};
    for (const auto &e : a.elems)
      out.elems.push_back(e.poison ? CElem{true, 0}
                                   : CElem{false, maskU(llvm::APInt(bw, e.bits).popcount(), bw)});
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<math::CountLeadingZerosOp> {
  static bool eval(math::CountLeadingZerosOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getOperand()]);
    unsigned bw = mlirScalarBitWidth(a.elemTy);
    CTensor out{a.shape, a.elemTy, {}};
    for (const auto &e : a.elems)
      out.elems.push_back(e.poison
                              ? CElem{true, 0}
                              : CElem{false, maskU(llvm::APInt(bw, e.bits).countl_zero(), bw)});
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<math::CountTrailingZerosOp> {
  static bool eval(math::CountTrailingZerosOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getOperand()]);
    unsigned bw = mlirScalarBitWidth(a.elemTy);
    CTensor out{a.shape, a.elemTy, {}};
    for (const auto &e : a.elems)
      out.elems.push_back(e.poison
                              ? CElem{true, 0}
                              : CElem{false, maskU(llvm::APInt(bw, e.bits).countr_zero(), bw)});
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<math::ExpOp> {
  static bool eval(math::ExpOp o, EvalContext &ec) {
    return evalUnaryDoubleMath(*o, ec, std::exp, o.getFastmath());
  }
};
template <> struct OpEval<math::Exp2Op> {
  static bool eval(math::Exp2Op o, EvalContext &ec) {
    return evalUnaryDoubleMath(*o, ec, std::exp2, o.getFastmath());
  }
};
template <> struct OpEval<math::LogOp> {
  static bool eval(math::LogOp o, EvalContext &ec) {
    return evalUnaryDoubleMath(*o, ec, std::log, o.getFastmath());
  }
};
template <> struct OpEval<math::Log2Op> {
  static bool eval(math::Log2Op o, EvalContext &ec) {
    return evalUnaryDoubleMath(*o, ec, std::log2, o.getFastmath());
  }
};
template <> struct OpEval<math::SinOp> {
  static bool eval(math::SinOp o, EvalContext &ec) {
    return evalUnaryDoubleMath(*o, ec, std::sin, o.getFastmath());
  }
};
template <> struct OpEval<math::CosOp> {
  static bool eval(math::CosOp o, EvalContext &ec) {
    return evalUnaryDoubleMath(*o, ec, std::cos, o.getFastmath());
  }
};
template <> struct OpEval<math::RsqrtOp> {
  static bool eval(math::RsqrtOp o, EvalContext &ec) {
    return evalUnaryDoubleMath(
        *o, ec, [](double d) { return 1.0 / std::sqrt(d); }, o.getFastmath());
  }
};
template <> struct OpEval<math::ErfOp> {
  static bool eval(math::ErfOp o, EvalContext &ec) {
    return evalUnaryDoubleMath(*o, ec, std::erf, o.getFastmath());
  }
};
template <> struct OpEval<math::TanhOp> {
  static bool eval(math::TanhOp o, EvalContext &ec) {
    return evalUnaryDoubleMath(*o, ec, std::tanh, o.getFastmath());
  }
};

void registerMathEvalOps(EvalOpRegistry &reg) {
  reg.add<math::AbsIOp>();
  reg.add<math::AbsFOp>();
  reg.add<math::FmaOp>();
  reg.add<math::SqrtOp>();
  reg.add<math::FloorOp>();
  reg.add<math::CeilOp>();
  reg.add<math::TruncOp>();
  reg.add<math::RoundOp>();
  reg.add<math::RoundEvenOp>();
  reg.add<math::CopySignOp>();
  reg.add<math::CtPopOp>();
  reg.add<math::CountLeadingZerosOp>();
  reg.add<math::CountTrailingZerosOp>();
  reg.add<math::ExpOp>();
  reg.add<math::Exp2Op>();
  reg.add<math::LogOp>();
  reg.add<math::Log2Op>();
  reg.add<math::SinOp>();
  reg.add<math::CosOp>();
  reg.add<math::RsqrtOp>();
  reg.add<math::ErfOp>();
  reg.add<math::TanhOp>();
}

} // namespace veriton
