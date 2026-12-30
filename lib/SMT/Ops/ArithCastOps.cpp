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
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Expr fv = srcIsE4 ? fp8E4M3FNToF16(ctx, e.val) : e.val;
    Z3Sort s = fv.sort();
    unsigned maxExp = (1u << (s.fpEBits() - 1)) - 1u;
    unsigned sigBits = s.fpSBits();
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
  static bool toSMT(arith::BitcastOp o, ExecContext &ec) { return bitcastOpToSMT(*o, ec); }
};

template <> struct OpSMT<arith::ExtFOp> {
  static bool toSMT(arith::ExtFOp o, ExecContext &ec) {
    return fpConvertToSMT(*o, ec, o.getFastmath().value_or(arith::FastMathFlags::none),
                          ec.ctx().rne(), FP8OverflowMode::NaN);
  }
};

template <> struct OpSMT<arith::TruncFOp> {
  static bool toSMT(arith::TruncFOp o, ExecContext &ec) {
    Z3Expr rm;
    FP8OverflowMode ovMode;
    decodeRoundingMode(ec.ctx(), o.getRoundingmode(), rm, ovMode);
    return fpConvertToSMT(*o, ec, o.getFastmath().value_or(arith::FastMathFlags::none), rm, ovMode);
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
