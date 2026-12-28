#include "../OpRegistry.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include <cmath>

using namespace mlir;

namespace veriton {

namespace {

static bool intWidthCastToSMT(Operation &op, ExecContext &ec, bool isUnsigned, bool nneg = false,
                              bool truncNsw = false, bool truncNuw = false) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  unsigned dstBW = mlirScalarBitWidth(dstEt);
  unsigned srcBW = mlirScalarBitWidth(a.elemType);
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Expr v = e.val;
    Z3Expr np = e.np;
    if (nneg)
      np = np.land(e.val.bvsge(ctx.bvVal(0, srcBW)));
    if (dstBW > srcBW) {
      v = isUnsigned ? v.zext(dstBW - srcBW) : v.sext(dstBW - srcBW);
    } else if (dstBW < srcBW) {
      v = v.extract(dstBW - 1, 0);
      if (truncNuw)
        np = np.land(v.zext(srcBW - dstBW).eq(e.val));
      if (truncNsw)
        np = np.land(v.sext(srcBW - dstBW).eq(e.val));
    }
    return Elem{v, np};
  });
  ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
  return true;
}

static bool fpWidthCastToSMT(Operation &op, ExecContext &ec, arith::FastMathFlags fmf,
                             std::optional<arith::RoundingMode> rmode = std::nullopt) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt);
  if (!dstSortOpt || (!dstSortOpt->isFP() && !isFP8E4M3FN(dstEt))) {
    ec.st.errorMsg = "Unsupported FP cast target type";
    return false;
  }
  Z3Expr rm = ctx.rne();
  FP8OverflowMode ovMode = FP8OverflowMode::NaN;
  if (rmode) {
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
  bool srcIsE4 = isFP8E4M3FN(a.elemType);
  bool dstIsE4 = isFP8E4M3FN(dstEt);
  bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Expr srcFP = srcIsE4 ? fp8E4M3FNToF16(ctx, e.val) : e.val;
    Z3Expr r;
    Z3Expr resFP;
    if (srcIsE4 && dstIsE4) {
      r = e.val;
      resFP = srcFP;
    } else if (dstIsE4) {
      r = fpToFP8E4M3FN(ctx, rm, srcFP, ovMode);
      resFP = fp8E4M3FNToF16(ctx, r);
    } else if (srcIsE4) {
      r = fp8E4M3FNToSort(ctx, rm, e.val, *dstSortOpt);
      resFP = r;
    } else {
      r = ctx.fpToFP(rm, e.val, *dstSortOpt);
      resFP = r;
    }
    Z3Expr np = e.np;
    ec.checkFMF1(op, fmf, srcFP, resFP, np);
    std::optional<Z3Expr> az =
        hasNsz
            ? std::optional<Z3Expr>(resFP.fpIsZero())
            : (e.anyZero ? std::optional<Z3Expr>(resFP.fpIsZero().land(*e.anyZero)) : std::nullopt);
    return Elem{r, np, std::nullopt, az};
  });
  ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
  return true;
}

static bool intToFPToSMT(Operation &op, ExecContext &ec, bool isSigned, bool nneg = false) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt);
  if (!dstSortOpt || (!dstSortOpt->isFP() && !isFP8E4M3FN(dstEt))) {
    ec.st.errorMsg = "Unsupported int-to-fp target type";
    return false;
  }
  unsigned srcBW = mlirScalarBitWidth(a.elemType);
  bool dstIsE4 = isFP8E4M3FN(dstEt);
  Z3Sort convSort = dstIsE4 ? ctx.fpSort(8, 24) : *dstSortOpt;
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Expr np = e.np;
    if (nneg)
      np = np.land(e.val.bvsge(ctx.bvVal(0, srcBW)));
    Z3Expr fv = isSigned ? ctx.bvToFPSigned(ctx.rne(), e.val, convSort)
                         : ctx.bvToFPUnsigned(ctx.rne(), e.val, convSort);
    return Elem{dstIsE4 ? fpToFP8E4M3FN(ctx, ctx.rne(), fv) : fv, np};
  });
  ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
  return true;
}

static bool fpToIntToSMT(Operation &op, ExecContext &ec, bool isSigned) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  unsigned dstBW = mlirScalarBitWidth(dstEt);
  bool srcIsE4 = isFP8E4M3FN(a.elemType);
  unsigned maxExp = (srcIsE4 || isa<Float16Type, Float8E5M2Type>(a.elemType)) ? 15u
                    : isa<BFloat16Type, Float32Type>(a.elemType)              ? 127u
                                                                              : 1023u;
  unsigned sigBits = srcIsE4                           ? 11u
                     : isa<Float8E5M2Type>(a.elemType) ? 3u
                     : isa<BFloat16Type>(a.elemType)   ? 8u
                     : isa<Float16Type>(a.elemType)    ? 11u
                     : isa<Float32Type>(a.elemType)    ? 24u
                                                       : 53u;
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Expr fv = srcIsE4 ? fp8E4M3FNToF16(ctx, e.val) : e.val;
    Z3Sort s = fv.sort();
    Z3Expr v = isSigned ? ctx.fpToSBV(ctx.rtz(), fv, dstBW) : ctx.fpToUBV(ctx.rtz(), fv, dstBW);
    Z3Expr inRng = fv.fpIsNaN().lnot().land(fv.fpIsInf().lnot());
    if (isSigned) {
      unsigned expBits = dstBW - 1;
      if (expBits <= maxExp) {
        double p = std::ldexp(1.0, static_cast<int>(expBits));
        Z3Expr loOk = (expBits < sigBits) ? fv.fpGt(ctx.fpFromDouble(-p - 1.0, s))
                                          : fv.fpGeq(ctx.fpFromDouble(-p, s));
        inRng = inRng.land(loOk).land(fv.fpLt(ctx.fpFromDouble(p, s)));
      }
    } else {
      inRng = inRng.land(fv.fpGt(ctx.fpFromDouble(-1.0, s)));
      if (dstBW <= maxExp) {
        double p = std::ldexp(1.0, static_cast<int>(dstBW));
        inRng = inRng.land(fv.fpLt(ctx.fpFromDouble(p, s)));
      }
    }
    return Elem{v, e.np.land(inRng)};
  });
  ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
  return true;
}

} // namespace

template <> struct OpSMT<arith::ExtUIOp> {
  static bool toSMT(arith::ExtUIOp o, ExecContext &ec) {
    return intWidthCastToSMT(*o, ec, /*isUnsigned=*/true, o.getNonNeg());
  }
};

template <> struct OpSMT<arith::ExtSIOp> {
  static bool toSMT(arith::ExtSIOp o, ExecContext &ec) {
    return intWidthCastToSMT(*o, ec, /*isUnsigned=*/false);
  }
};

template <> struct OpSMT<arith::TruncIOp> {
  static bool toSMT(arith::TruncIOp o, ExecContext &ec) {
    auto fl = o.getOverflowFlags();
    return intWidthCastToSMT(*o, ec, /*isUnsigned=*/false, false,
                             arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
                             arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
  }
};

template <> struct OpSMT<arith::IndexCastOp> {
  static bool toSMT(arith::IndexCastOp o, ExecContext &ec) {
    return intWidthCastToSMT(*o, ec, /*isUnsigned=*/false);
  }
};

template <> struct OpSMT<arith::IndexCastUIOp> {
  static bool toSMT(arith::IndexCastUIOp o, ExecContext &ec) {
    return intWidthCastToSMT(*o, ec, /*isUnsigned=*/true);
  }
};

template <> struct OpSMT<arith::BitcastOp> {
  static bool toSMT(arith::BitcastOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getIn()]);
    Type rty = o.getType();
    Type dstEt = getElemType(rty);
    auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt, ec.st.mem.ptrBits());
    if (!dstSortOpt) {
      ec.st.errorMsg = "Unsupported bitcast destination type";
      return false;
    }
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      if (e.anyZero && !e.anyZero->isFalse())
        ec.st.approxs.push_back("fastmath_nsz_sign_observable");
      Z3Expr bv = elemToBV(ctx, e);
      if (dstSortOpt->isFP())
        return Elem{ctx.fpFromBV(bv, *dstSortOpt), e.np, bv, std::nullopt};
      return Elem{bv, e.np};
    });
    ec.setRes(*o, 0, TensorVal{getShapeVec(rty), dstEt, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<arith::ExtFOp> {
  static bool toSMT(arith::ExtFOp o, ExecContext &ec) {
    return fpWidthCastToSMT(*o, ec, o.getFastmath().value_or(arith::FastMathFlags::none));
  }
};

template <> struct OpSMT<arith::TruncFOp> {
  static bool toSMT(arith::TruncFOp o, ExecContext &ec) {
    return fpWidthCastToSMT(*o, ec, o.getFastmath().value_or(arith::FastMathFlags::none),
                            o.getRoundingmode());
  }
};

template <> struct OpSMT<arith::SIToFPOp> {
  static bool toSMT(arith::SIToFPOp o, ExecContext &ec) {
    return intToFPToSMT(*o, ec, /*isSigned=*/true);
  }
};

template <> struct OpSMT<arith::UIToFPOp> {
  static bool toSMT(arith::UIToFPOp o, ExecContext &ec) {
    return intToFPToSMT(*o, ec, /*isSigned=*/false, o.getNonNeg());
  }
};

template <> struct OpSMT<arith::FPToSIOp> {
  static bool toSMT(arith::FPToSIOp o, ExecContext &ec) {
    return fpToIntToSMT(*o, ec, /*isSigned=*/true);
  }
};

template <> struct OpSMT<arith::FPToUIOp> {
  static bool toSMT(arith::FPToUIOp o, ExecContext &ec) {
    return fpToIntToSMT(*o, ec, /*isSigned=*/false);
  }
};

void registerArithCastSMTOps(SMTOpRegistry &reg) {
  reg.add<arith::ExtUIOp>();
  reg.add<arith::ExtSIOp>();
  reg.add<arith::TruncIOp>();
  reg.add<arith::IndexCastOp>();
  reg.add<arith::IndexCastUIOp>();
  reg.add<arith::BitcastOp>();
  reg.add<arith::ExtFOp>();
  reg.add<arith::TruncFOp>();
  reg.add<arith::SIToFPOp>();
  reg.add<arith::UIToFPOp>();
  reg.add<arith::FPToSIOp>();
  reg.add<arith::FPToUIOp>();
}

} // namespace veriton
