#include "../OpRegistry.h"

#include "mlir/Dialect/Math/IR/Math.h"

using namespace mlir;

namespace veriton {

namespace {

static bool fpRoundToSMT(Operation &op, ExecContext &ec, arith::FastMathFlags fmf,
                         const Z3Expr &rm) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
  bool isE4 = isFP8E4M3FN(a.elemType);
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Expr fv = isE4 ? fp8E4M3FNToF16(ctx, e.val) : e.val;
    Z3Expr rf = ctx.fpRoundToIntegral(rm, fv);
    Z3Expr r = isE4 ? fpToFP8E4M3FN(ctx, ctx.rne(), rf) : rf;
    Z3Expr np = e.np;
    ec.checkFMF1(op, fmf, fv, rf, np);
    std::optional<Z3Expr> az =
        hasNsz ? std::optional<Z3Expr>(rf.fpIsZero())
               : (e.anyZero ? std::optional<Z3Expr>(rf.fpIsZero().land(*e.anyZero)) : std::nullopt);
    return Elem{r, np, std::nullopt, az};
  });
  ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
  return true;
}

static bool unaryMathUFToSMT(Operation &op, ExecContext &ec, arith::FastMathFlags fmf) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  auto sIn = mlirScalarToZ3Sort(ctx, a.elemType);
  auto sOut = mlirScalarToZ3Sort(ctx, dstEt);
  if (!sIn || !sOut) {
    ec.st.errorMsg = "Unsupported math unary sort";
    return false;
  }
  bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
  if (hasNsz && isa<math::RsqrtOp>(op))
    ec.st.approxs.push_back("fastmath_nsz_sign_observable");
  bool inE4 = isFP8E4M3FN(a.elemType);
  bool outE4 = isFP8E4M3FN(dstEt);
  auto uf = ec.st.shared().getUF(op.getName().getStringRef().str(), {*sIn}, *sOut);
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    if (e.anyZero && !e.anyZero->isFalse())
      ec.st.approxs.push_back("fastmath_nsz_sign_observable");
    Z3Expr arg = inE4 ? ctx.ite(fp8E4M3FNIsNaN(ctx, e.val), ctx.bvVal(0x7F, 8), e.val) : e.val;
    Z3Expr r = ctx.mkApp(uf, {arg});
    if (outE4)
      r = ctx.ite(fp8E4M3FNIsNaN(ctx, r), ctx.bvVal(0x7F, 8), r);
    Z3Expr np = e.np;
    Z3Expr inFP = inE4 ? fp8E4M3FNToF16(ctx, arg) : arg;
    Z3Expr outFP = outE4 ? fp8E4M3FNToF16(ctx, r) : r;
    ec.checkFMF1(op, fmf, inFP, outFP, np);
    std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(outFP.fpIsZero()) : std::nullopt;
    return Elem{r, np, std::nullopt, az};
  });
  ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
  return true;
}

} // namespace

template <> struct OpSMT<math::AbsIOp> {
  static bool toSMT(math::AbsIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getOperand()]);
    unsigned bw = mlirScalarBitWidth(a.elemType);
    Z3Expr z = ctx.bvVal(0, bw);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      return Elem{ctx.ite(e.val.bvslt(z), e.val.bvneg(), e.val), e.np};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<math::AbsFOp> {
  static bool toSMT(math::AbsFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getOperand()]);
    auto fmf = o.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    if (isFP8E4M3FN(a.elemType)) {
      auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
        Z3Expr r = e.val.bvand(ctx.bvVal(0x7F, 8));
        Z3Expr np = e.np;
        ec.checkFMF1(*o, fmf, fp8E4M3FNToF16(ctx, e.val), fp8E4M3FNToF16(ctx, r), np);
        std::optional<Z3Expr> az =
            hasNsz ? std::optional<Z3Expr>(fp8E4M3FNIsZero(ctx, r)) : std::nullopt;
        return Elem{r, np, std::nullopt, az};
      });
      ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
      return true;
    }
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr r = e.val.fpAbs();
      Z3Expr np = e.np;
      ec.checkFMF1(*o, fmf, e.val, r, np);
      std::optional<Z3Expr> rb;
      if (e.rawBits) {
        unsigned bw = e.rawBits->bvSize();
        rb = ctx.bvVal(0, 1).concat(e.rawBits->extract(bw - 2, 0));
      }
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
      return Elem{r, np, rb, az};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<math::FmaOp> {
  static bool toSMT(math::FmaOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getA()]);
    const auto &b = std::get<TensorVal>(ec.env[o.getB()]);
    const auto &c = std::get<TensorVal>(ec.env[o.getC()]);
    auto fmf = o.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    Z3Expr rm = ctx.rne();
    bool isE4 = isFP8E4M3FN(a.elemType);
    Z3Sort f32 = ctx.fpSort(8, 24);
    FP8OverflowMode ovMode = FP8OverflowMode::NaN;
    if (auto rmode = o.getRoundingmode()) {
      switch (*rmode) {
      case arith::RoundingMode::toward_zero:
        rm = ctx.rtz();
        ovMode = FP8OverflowMode::SatBoth;
        break;
      case arith::RoundingMode::downward:
        rm = ctx.rtn();
        ovMode = FP8OverflowMode::SatPosOnly;
        break;
      case arith::RoundingMode::upward:
        rm = ctx.rtp();
        ovMode = FP8OverflowMode::SatNegOnly;
        break;
      case arith::RoundingMode::to_nearest_away:
        rm = ctx.rna();
        break;
      default:
        rm = ctx.rne();
        break;
      }
    }
    auto elems = mapTernaryElems(
        a.elems, b.elems, c.elems, false, [&](const Elem &ea, const Elem &eb, const Elem &ecv) {
          Z3Expr fa = isE4 ? fp8E4M3FNToSort(ctx, ctx.rne(), ea.val, f32) : ea.val;
          Z3Expr fb = isE4 ? fp8E4M3FNToSort(ctx, ctx.rne(), eb.val, f32) : eb.val;
          Z3Expr fc = isE4 ? fp8E4M3FNToSort(ctx, ctx.rne(), ecv.val, f32) : ecv.val;
          Z3Expr rf = ctx.fpFMA(rm, fa, fb, fc);
          Z3Expr r = isE4 ? fpToFP8E4M3FN(ctx, rm, rf, ovMode) : rf;
          Z3Expr resFP = isE4 ? fp8E4M3FNToF16(ctx, r) : rf;
          Z3Expr np = ea.np.land(eb.np).land(ecv.np);
          ec.checkFMF3(*o, fmf, fa, fb, fc, resFP, np);
          if (!hasNsz &&
              ((ea.anyZero && !ea.anyZero->isFalse()) || (eb.anyZero && !eb.anyZero->isFalse()) ||
               (ecv.anyZero && !ecv.anyZero->isFalse())))
            ec.st.approxs.push_back("fastmath_nsz_sign_observable");
          std::optional<Z3Expr> az =
              hasNsz ? std::optional<Z3Expr>(resFP.fpIsZero()) : std::nullopt;
          return Elem{r, np, std::nullopt, az};
        });
    ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<math::SqrtOp> {
  static bool toSMT(math::SqrtOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getOperand()]);
    auto fmf = o.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    bool isE4 = isFP8E4M3FN(a.elemType);
    Z3Sort f32 = ctx.fpSort(8, 24);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr fv = isE4 ? fp8E4M3FNToSort(ctx, ctx.rne(), e.val, f32) : e.val;
      Z3Expr rf = ctx.fpSqrt(ctx.rne(), fv);
      Z3Expr r = isE4 ? fpToFP8E4M3FN(ctx, ctx.rne(), rf) : rf;
      Z3Expr resFP = isE4 ? fp8E4M3FNToF16(ctx, r) : rf;
      Z3Expr np = e.np;
      ec.checkFMF1(*o, fmf, fv, resFP, np);
      std::optional<Z3Expr> az =
          hasNsz ? std::optional<Z3Expr>(resFP.fpIsZero())
                 : (e.anyZero ? std::optional<Z3Expr>(resFP.fpIsZero().land(*e.anyZero))
                              : std::nullopt);
      return Elem{r, np, std::nullopt, az};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<math::FloorOp> {
  static bool toSMT(math::FloorOp o, ExecContext &ec) {
    return fpRoundToSMT(*o, ec, o.getFastmath(), ec.ctx().rtn());
  }
};
template <> struct OpSMT<math::CeilOp> {
  static bool toSMT(math::CeilOp o, ExecContext &ec) {
    return fpRoundToSMT(*o, ec, o.getFastmath(), ec.ctx().rtp());
  }
};
template <> struct OpSMT<math::TruncOp> {
  static bool toSMT(math::TruncOp o, ExecContext &ec) {
    return fpRoundToSMT(*o, ec, o.getFastmath(), ec.ctx().rtz());
  }
};
template <> struct OpSMT<math::RoundOp> {
  static bool toSMT(math::RoundOp o, ExecContext &ec) {
    return fpRoundToSMT(*o, ec, o.getFastmath(), ec.ctx().rna());
  }
};
template <> struct OpSMT<math::RoundEvenOp> {
  static bool toSMT(math::RoundEvenOp o, ExecContext &ec) {
    return fpRoundToSMT(*o, ec, o.getFastmath(), ec.ctx().rne());
  }
};

template <> struct OpSMT<math::CopySignOp> {
  static bool toSMT(math::CopySignOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getLhs()]);
    const auto &b = std::get<TensorVal>(ec.env[o.getRhs()]);
    auto fmf = o.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    if (isFP8E4M3FN(a.elemType)) {
      auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
        if (hasNsz || (eb.anyZero && !eb.anyZero->isFalse()))
          ec.st.approxs.push_back("fastmath_nsz_sign_observable");
        Z3Expr r = eb.val.extract(7, 7).concat(ea.val.extract(6, 0));
        Z3Expr np = ea.np.land(eb.np);
        ec.checkFMF2(*o, fmf, fp8E4M3FNToF16(ctx, ea.val), fp8E4M3FNToF16(ctx, eb.val),
                     fp8E4M3FNToF16(ctx, r), np);
        std::optional<Z3Expr> az =
            hasNsz ? std::optional<Z3Expr>(fp8E4M3FNIsZero(ctx, r)) : std::nullopt;
        return Elem{r, np, std::nullopt, az};
      });
      ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
      return true;
    }
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      if (hasNsz || (eb.anyZero && !eb.anyZero->isFalse()))
        ec.st.approxs.push_back("fastmath_nsz_sign_observable");
      Z3Expr bNeg = eb.rawBits
                        ? eb.rawBits->extract(eb.rawBits->bvSize() - 1, eb.rawBits->bvSize() - 1)
                              .eq(ctx.bvVal(1, 1))
                        : eb.val.fpIsNeg();
      Z3Expr r = ctx.ite(bNeg, ea.val.fpAbs().fpNeg(), ea.val.fpAbs());
      Z3Expr np = ea.np.land(eb.np);
      ec.checkFMF2(*o, fmf, ea.val, eb.val, r, np);
      std::optional<Z3Expr> rb;
      if (ea.rawBits || eb.rawBits) {
        Z3Expr ba = elemToBV(ctx, ea), bb = elemToBV(ctx, eb);
        unsigned bw = ba.bvSize();
        rb = bb.extract(bw - 1, bw - 1).concat(ba.extract(bw - 2, 0));
      }
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
      return Elem{r, np, rb, az};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<math::CtPopOp> {
  static bool toSMT(math::CtPopOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getOperand()]);
    unsigned bw = mlirScalarBitWidth(a.elemType);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr v = ctx.bvVal(0, bw);
      for (unsigned k = 0; k < bw; ++k)
        v = v.bvadd(e.val.extract(k, k).zext(bw - 1));
      return Elem{v, e.np};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<math::CountLeadingZerosOp> {
  static bool toSMT(math::CountLeadingZerosOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getOperand()]);
    unsigned bw = mlirScalarBitWidth(a.elemType);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr v = ctx.bvVal(bw, bw);
      for (unsigned k = 0; k < bw; ++k)
        v = ctx.ite(e.val.extract(k, k).eq(ctx.bvVal(1, 1)), ctx.bvVal(bw - 1 - k, bw), v);
      return Elem{v, e.np};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<math::CountTrailingZerosOp> {
  static bool toSMT(math::CountTrailingZerosOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getOperand()]);
    unsigned bw = mlirScalarBitWidth(a.elemType);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr v = ctx.bvVal(bw, bw);
      for (int k = static_cast<int>(bw) - 1; k >= 0; --k)
        v = ctx.ite(e.val.extract(k, k).eq(ctx.bvVal(1, 1)), ctx.bvVal(k, bw), v);
      return Elem{v, e.np};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

#define DEFINE_UNARY_MATH_UF_SMT(OpType)                                                           \
  template <> struct OpSMT<OpType> {                                                               \
    static bool toSMT(OpType o, ExecContext &ec) {                                                 \
      return unaryMathUFToSMT(*o, ec, o.getFastmath());                                            \
    }                                                                                              \
  };
DEFINE_UNARY_MATH_UF_SMT(math::ExpOp)
DEFINE_UNARY_MATH_UF_SMT(math::Exp2Op)
DEFINE_UNARY_MATH_UF_SMT(math::LogOp)
DEFINE_UNARY_MATH_UF_SMT(math::Log2Op)
DEFINE_UNARY_MATH_UF_SMT(math::SinOp)
DEFINE_UNARY_MATH_UF_SMT(math::CosOp)
DEFINE_UNARY_MATH_UF_SMT(math::RsqrtOp)
DEFINE_UNARY_MATH_UF_SMT(math::ErfOp)
DEFINE_UNARY_MATH_UF_SMT(math::TanhOp)
#undef DEFINE_UNARY_MATH_UF_SMT

void registerMathSMTOps(SMTOpRegistry &reg) {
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
