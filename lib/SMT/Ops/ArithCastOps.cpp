#include "../OpRegistry.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include <cmath>

using namespace mlir;

namespace veriton {

namespace {

static bool intWidthCastToSMT(Operation &op, ExecContext &ec, bool isUnsigned,
                              bool nneg = false, bool truncNsw = false,
                              bool truncNuw = false) {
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
      if (truncNuw) np = np.land(v.zext(srcBW - dstBW).eq(e.val));
      if (truncNsw) np = np.land(v.sext(srcBW - dstBW).eq(e.val));
    }
    return Elem{v, np};
  });
  ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
  return true;
}

static bool fpWidthCastToSMT(Operation &op, ExecContext &ec, arith::FastMathFlags fmf) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt);
  if (!dstSortOpt || !dstSortOpt->isFP()) {
    ec.st.errorMsg = "Unsupported FP cast target type";
    return false;
  }
  bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Expr r = ctx.fpToFP(ctx.rne(), e.val, *dstSortOpt);
    Z3Expr np = e.np;
    ec.checkFMF1(op, fmf, e.val, r, np);
    std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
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
  if (!dstSortOpt || !dstSortOpt->isFP()) {
    ec.st.errorMsg = "Unsupported int-to-fp target type";
    return false;
  }
  unsigned srcBW = mlirScalarBitWidth(a.elemType);
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Expr np = e.np;
    if (nneg)
      np = np.land(e.val.bvsge(ctx.bvVal(0, srcBW)));
    return Elem{isSigned ? ctx.bvToFPSigned(ctx.rne(), e.val, *dstSortOpt)
                         : ctx.bvToFPUnsigned(ctx.rne(), e.val, *dstSortOpt),
                np};
  });
  ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
  return true;
}

static bool fpToIntToSMT(Operation &op, ExecContext &ec, bool isSigned) {
  Z3Ctx &ctx = ec.ctx();
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  unsigned dstBW = mlirScalarBitWidth(dstEt);
  unsigned maxExp = isa<Float16Type, Float8E5M2Type>(a.elemType) ? 15u
                  : isa<BFloat16Type, Float32Type>(a.elemType) ? 127u
                  : 1023u;
  unsigned sigBits = isa<Float8E5M2Type>(a.elemType) ? 3u
                   : isa<BFloat16Type>(a.elemType) ? 8u
                   : isa<Float16Type>(a.elemType) ? 11u
                   : isa<Float32Type>(a.elemType) ? 24u
                   : 53u;
  auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
    Z3Sort s = e.val.sort();
    Z3Expr v = isSigned ? ctx.fpToSBV(ctx.rtz(), e.val, dstBW)
                        : ctx.fpToUBV(ctx.rtz(), e.val, dstBW);
    Z3Expr inRng = e.val.fpIsNaN().lnot().land(e.val.fpIsInf().lnot());
    if (isSigned) {
      unsigned expBits = dstBW - 1;
      if (expBits <= maxExp) {
        double p = std::ldexp(1.0, static_cast<int>(expBits));
        Z3Expr loOk = (expBits < sigBits)
                          ? e.val.fpGt(ctx.fpFromDouble(-p - 1.0, s))
                          : e.val.fpGeq(ctx.fpFromDouble(-p, s));
        inRng = inRng.land(loOk).land(e.val.fpLt(ctx.fpFromDouble(p, s)));
      }
    } else {
      inRng = inRng.land(e.val.fpGt(ctx.fpFromDouble(-1.0, s)));
      if (dstBW <= maxExp) {
        double p = std::ldexp(1.0, static_cast<int>(dstBW));
        inRng = inRng.land(e.val.fpLt(ctx.fpFromDouble(p, s)));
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
    return fpWidthCastToSMT(*o, ec, o.getFastmath().value_or(arith::FastMathFlags::none));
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
