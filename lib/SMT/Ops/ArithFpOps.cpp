#include "../OpRegistry.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;

namespace veriton {

namespace {

static Z3Expr evalCmpF(Z3Ctx &ctx, arith::CmpFPredicate pred, const Z3Expr &a, const Z3Expr &b) {
  Z3Expr nan = a.fpIsNaN().lor(b.fpIsNaN());
  switch (pred) {
  case arith::CmpFPredicate::AlwaysFalse:
    return ctx.boolVal(false);
  case arith::CmpFPredicate::AlwaysTrue:
    return ctx.boolVal(true);
  case arith::CmpFPredicate::ORD:
    return nan.lnot();
  case arith::CmpFPredicate::UNO:
    return nan;
  case arith::CmpFPredicate::OEQ:
    return a.fpEq(b);
  case arith::CmpFPredicate::OGT:
    return a.fpGt(b);
  case arith::CmpFPredicate::OGE:
    return a.fpGeq(b);
  case arith::CmpFPredicate::OLT:
    return a.fpLt(b);
  case arith::CmpFPredicate::OLE:
    return a.fpLeq(b);
  case arith::CmpFPredicate::ONE:
    return nan.lnot().land(a.fpEq(b).lnot());
  case arith::CmpFPredicate::UEQ:
    return nan.lor(a.fpEq(b));
  case arith::CmpFPredicate::UGT:
    return nan.lor(a.fpGt(b));
  case arith::CmpFPredicate::UGE:
    return nan.lor(a.fpGeq(b));
  case arith::CmpFPredicate::ULT:
    return nan.lor(a.fpLt(b));
  case arith::CmpFPredicate::ULE:
    return nan.lor(a.fpLeq(b));
  case arith::CmpFPredicate::UNE:
    return nan.lor(a.fpEq(b).lnot());
  }
  llvm_unreachable("unhandled CmpFPredicate");
}

} // namespace

template <> struct OpSMT<arith::AddFOp> {
  static bool toSMT(arith::AddFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runFPBinOp(*o, o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) {
      return ctx.fpAdd(ctx.rne(), x, y);
    });
  }
};

template <> struct OpSMT<arith::SubFOp> {
  static bool toSMT(arith::SubFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runFPBinOp(*o, o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) {
      return ctx.fpSub(ctx.rne(), x, y);
    });
  }
};

template <> struct OpSMT<arith::MulFOp> {
  static bool toSMT(arith::MulFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runFPBinOp(
        *o, o.getFastmath(),
        [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpMul(ctx.rne(), x, y); },
        ExecContext::FPBinKind::Mul);
  }
};

template <> struct OpSMT<arith::DivFOp> {
  static bool toSMT(arith::DivFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runFPBinOp(
        *o, o.getFastmath(),
        [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpDiv(ctx.rne(), x, y); },
        ExecContext::FPBinKind::Div);
  }
};

template <> struct OpSMT<arith::RemFOp> {
  static bool toSMT(arith::RemFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runFPBinOp(
        *o, o.getFastmath(),
        [&](const Z3Expr &a, const Z3Expr &b) {
          Z3Sort s = a.sort();
          Z3Expr rhs = b.fpAbs();
          Z3Expr rem = a.fpAbs().fpRem(rhs);
          Z3Expr adj = ctx.ite(rem.fpIsNeg(), ctx.fpAdd(ctx.rne(), rem, rhs), rem);
          Z3Expr aBV = a.fpToIEEEBV();
          Z3Expr adjBV = adj.fpToIEEEBV();
          unsigned bw = aBV.bvSize();
          Z3Expr signedRes =
              ctx.fpFromBV(aBV.extract(bw - 1, bw - 1).concat(adjBV.extract(bw - 2, 0)), s);
          Z3Expr invalid = a.fpIsNaN().lor(b.fpIsNaN()).lor(a.fpIsInf()).lor(b.fpIsZero());
          return ctx.ite(invalid, ctx.fpNaN(s), ctx.ite(b.fpIsInf(), a, signedRes));
        },
        ExecContext::FPBinKind::Rem);
  }
};

template <> struct OpSMT<arith::MinimumFOp> {
  static bool toSMT(arith::MinimumFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runFPMinMaxOp(
        *o, o.getFastmath(), /*isMin=*/true, [&](const Z3Expr &x, const Z3Expr &y) {
          Z3Sort s = x.sort();
          Z3Expr isNan = x.fpIsNaN().lor(y.fpIsNaN());
          Z3Expr negZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsNeg().lor(y.fpIsNeg()));
          return ctx.ite(isNan, ctx.fpNaN(s),
                         ctx.ite(negZ, ctx.fpZero(s, true), ctx.ite(x.fpLt(y), x, y)));
        });
  }
};

template <> struct OpSMT<arith::MaximumFOp> {
  static bool toSMT(arith::MaximumFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runFPMinMaxOp(
        *o, o.getFastmath(), /*isMin=*/false, [&](const Z3Expr &x, const Z3Expr &y) {
          Z3Sort s = x.sort();
          Z3Expr isNan = x.fpIsNaN().lor(y.fpIsNaN());
          Z3Expr posZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsPos().lor(y.fpIsPos()));
          return ctx.ite(isNan, ctx.fpNaN(s),
                         ctx.ite(posZ, ctx.fpZero(s, false), ctx.ite(x.fpGt(y), x, y)));
        });
  }
};

template <> struct OpSMT<arith::MinNumFOp> {
  static bool toSMT(arith::MinNumFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runFPMinMaxOp(
        *o, o.getFastmath(), /*isMin=*/true, [&](const Z3Expr &x, const Z3Expr &y) {
          Z3Sort s = x.sort();
          Z3Expr negZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsNeg().lor(y.fpIsNeg()));
          return ctx.ite(x.fpIsNaN(), y,
                         ctx.ite(y.fpIsNaN(), x,
                                 ctx.ite(negZ, ctx.fpZero(s, true), ctx.ite(x.fpLt(y), x, y))));
        });
  }
};

template <> struct OpSMT<arith::MaxNumFOp> {
  static bool toSMT(arith::MaxNumFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runFPMinMaxOp(
        *o, o.getFastmath(), /*isMin=*/false, [&](const Z3Expr &x, const Z3Expr &y) {
          Z3Sort s = x.sort();
          Z3Expr posZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsPos().lor(y.fpIsPos()));
          return ctx.ite(x.fpIsNaN(), y,
                         ctx.ite(y.fpIsNaN(), x,
                                 ctx.ite(posZ, ctx.fpZero(s, false), ctx.ite(x.fpGt(y), x, y))));
        });
  }
};

template <> struct OpSMT<arith::NegFOp> {
  static bool toSMT(arith::NegFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getOperand()]);
    auto fmf = o.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    if (isFP8E4M3FN(a.elemType)) {
      auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
        Z3Expr r = e.val.bvxor(ctx.bvVal(0x80, 8));
        Z3Expr np = e.np;
        ec.checkFMF1(*o, fmf, fp8E4M3FNToF16(ctx, e.val), fp8E4M3FNToF16(ctx, r), np);
        std::optional<Z3Expr> az =
            hasNsz ? std::optional<Z3Expr>(fp8E4M3FNIsZero(ctx, r)) : e.anyZero;
        return Elem{r, np, std::nullopt, az};
      });
      ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
      return true;
    }
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr r = e.val.fpNeg();
      Z3Expr np = e.np;
      ec.checkFMF1(*o, fmf, e.val, r, np);
      std::optional<Z3Expr> rb;
      if (e.rawBits || ec.st.shared().mem.trackFPRawBits) {
        Z3Expr srcBV = elemToBV(ctx, e);
        unsigned bw = srcBV.bvSize();
        Z3Expr sbit = srcBV.extract(bw - 1, bw - 1).bvxor(ctx.bvVal(1, 1));
        rb = sbit.concat(srcBV.extract(bw - 2, 0));
      }
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : e.anyZero;
      return Elem{r, np, rb, az};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<arith::CmpFOp> {
  static bool toSMT(arith::CmpFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getLhs()]);
    const auto &b = std::get<TensorVal>(ec.env[o.getRhs()]);
    Type ety = getElemType(o.getType());
    auto fmf = o.getFastmath();
    bool isE4 = isFP8E4M3FN(a.elemType);
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      Z3Expr fa = isE4 ? fp8E4M3FNToF16(ctx, ea.val) : ea.val;
      Z3Expr fb = isE4 ? fp8E4M3FNToF16(ctx, eb.val) : eb.val;
      Z3Expr c = evalCmpF(ctx, o.getPredicate(), fa, fb);
      Z3Expr np = ea.np.land(eb.np);
      if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nnan))
        np = np.land(fa.fpIsNaN().lnot()).land(fb.fpIsNaN().lnot());
      if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::ninf))
        np = np.land(fa.fpIsInf().lnot()).land(fb.fpIsInf().lnot());
      return Elem{ctx.ite(c, ctx.bvVal(1, 1), ctx.bvVal(0, 1)), np};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, ety, std::move(elems)});
    return true;
  }
};

void registerArithFpSMTOps(SMTOpRegistry &reg) {
  reg.add<arith::AddFOp>();
  reg.add<arith::SubFOp>();
  reg.add<arith::MulFOp>();
  reg.add<arith::DivFOp>();
  reg.add<arith::RemFOp>();
  reg.add<arith::MinimumFOp>();
  reg.add<arith::MaximumFOp>();
  reg.add<arith::MinNumFOp>();
  reg.add<arith::MaxNumFOp>();
  reg.add<arith::NegFOp>();
  reg.add<arith::CmpFOp>();
}

} // namespace veriton
