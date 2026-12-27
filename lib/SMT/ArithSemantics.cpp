#include "SemanticsDetail.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cmath>

using namespace mlir;

namespace veriton {

namespace {

static Z3Expr evalCmpI(arith::CmpIPredicate pred, const Z3Expr &a, const Z3Expr &b) {
  switch (pred) {
  case arith::CmpIPredicate::eq: return a.eq(b);
  case arith::CmpIPredicate::ne: return a.ne(b);
  case arith::CmpIPredicate::slt: return a.bvslt(b);
  case arith::CmpIPredicate::sle: return a.bvsle(b);
  case arith::CmpIPredicate::sgt: return a.bvsgt(b);
  case arith::CmpIPredicate::sge: return a.bvsge(b);
  case arith::CmpIPredicate::ult: return a.bvult(b);
  case arith::CmpIPredicate::ule: return a.bvule(b);
  case arith::CmpIPredicate::ugt: return a.bvugt(b);
  case arith::CmpIPredicate::uge: return a.bvuge(b);
  }
  llvm_unreachable("unhandled CmpIPredicate");
}

static Z3Expr evalCmpF(Z3Ctx &ctx, arith::CmpFPredicate pred, const Z3Expr &a, const Z3Expr &b) {
  Z3Expr nan = a.fpIsNaN().lor(b.fpIsNaN());
  switch (pred) {
  case arith::CmpFPredicate::AlwaysFalse: return ctx.boolVal(false);
  case arith::CmpFPredicate::AlwaysTrue: return ctx.boolVal(true);
  case arith::CmpFPredicate::ORD: return nan.lnot();
  case arith::CmpFPredicate::UNO: return nan;
  case arith::CmpFPredicate::OEQ: return a.fpEq(b);
  case arith::CmpFPredicate::OGT: return a.fpGt(b);
  case arith::CmpFPredicate::OGE: return a.fpGeq(b);
  case arith::CmpFPredicate::OLT: return a.fpLt(b);
  case arith::CmpFPredicate::OLE: return a.fpLeq(b);
  case arith::CmpFPredicate::ONE: return nan.lnot().land(a.fpEq(b).lnot());
  case arith::CmpFPredicate::UEQ: return nan.lor(a.fpEq(b));
  case arith::CmpFPredicate::UGT: return nan.lor(a.fpGt(b));
  case arith::CmpFPredicate::UGE: return nan.lor(a.fpGeq(b));
  case arith::CmpFPredicate::ULT: return nan.lor(a.fpLt(b));
  case arith::CmpFPredicate::ULE: return nan.lor(a.fpLeq(b));
  case arith::CmpFPredicate::UNE: return nan.lor(a.fpEq(b).lnot());
  }
  llvm_unreachable("unhandled CmpFPredicate");
}

} // namespace

std::optional<bool> execArithOrUBOp(Operation &op, ExecContext &ec) {
  Z3Ctx &ctx = ec.ctx();

  return llvm::TypeSwitch<Operation *, std::optional<bool>>(&op)
      .Case<arith::ConstantOp>([&](auto cst) -> bool {
        Type rty = cst.getType();
        Type ety = getElemType(rty);
        auto shape = getShapeVec(rty);
        if (!mlirScalarToZ3Sort(ctx, ety)) {
          ec.st.errorMsg = "Unsupported constant scalar type";
          return false;
        }
        TensorVal tv{shape, ety, {}};
        Attribute val = cst.getValue();
        if (auto ia = dyn_cast<IntegerAttr>(val)) {
          tv.elems.push_back(Elem{apIntToBV(ctx, ia.getValue()), ctx.boolVal(true)});
        } else if (auto fa = dyn_cast<FloatAttr>(val)) {
          std::optional<Z3Expr> rb;
          if (ec.st.shared().mem.trackFPRawBits)
            rb = apIntToBV(ctx, fa.getValue().bitcastToAPInt());
          tv.elems.push_back(Elem{apFloatToFP(ctx, fa.getValue(), ety), ctx.boolVal(true), std::move(rb), std::nullopt});
        } else if (auto dea = dyn_cast<DenseElementsAttr>(val)) {
          size_t n = numelFromShape(shape);
          tv.elems.reserve(n);
          if (dea.isSplat()) {
            Elem e{defaultScalarVal(ctx, ety), ctx.boolVal(true)};
            if (isa<IntegerType, IndexType>(ety)) {
              e.val = apIntToBV(ctx, dea.getSplatValue<llvm::APInt>());
            } else if (isa<FloatType>(ety)) {
              llvm::APFloat apf = dea.getSplatValue<llvm::APFloat>();
              e.val = apFloatToFP(ctx, apf, ety);
              if (ec.st.shared().mem.trackFPRawBits)
                e.rawBits = apIntToBV(ctx, apf.bitcastToAPInt());
            }
            tv.elems.assign(n, e);
          } else if (isa<IntegerType, IndexType>(ety)) {
            for (const llvm::APInt &ap : dea.getValues<llvm::APInt>())
              tv.elems.push_back(Elem{apIntToBV(ctx, ap), ctx.boolVal(true)});
          } else if (isa<FloatType>(ety)) {
            for (const llvm::APFloat &apf : dea.getValues<llvm::APFloat>()) {
              std::optional<Z3Expr> rb;
              if (ec.st.shared().mem.trackFPRawBits)
                rb = apIntToBV(ctx, apf.bitcastToAPInt());
              tv.elems.push_back(Elem{apFloatToFP(ctx, apf, ety), ctx.boolVal(true), std::move(rb), std::nullopt});
            }
          } else {
            ec.st.errorMsg = "Unsupported DenseElementsAttr element type";
            return false;
          }
        } else {
          ec.st.errorMsg = "Unsupported arith.constant attribute";
          return false;
        }
        ec.setRes(op, 0, std::move(tv));
        return true;
      })
      .Case<ub::PoisonOp>([&](auto p) -> bool {
        Type rty = p.getType();
        Type ety = getElemType(rty);
        auto shape = getShapeVec(rty);
        unsigned pbw = ec.st.mem.ptrBits();
        if (!mlirScalarToZ3Sort(ctx, ety, pbw)) {
          ec.st.errorMsg = "Unsupported ub.poison type";
          return false;
        }
        TensorVal tv{shape, ety,
                     std::vector<Elem>(numelFromShape(shape),
                                       Elem{defaultScalarVal(ctx, ety, pbw), ctx.boolVal(false)})};
        ec.setRes(op, 0, std::move(tv));
        return true;
      })
      .Case<arith::AddIOp>([&](auto o) {
        auto fl = o.getOverflowFlags();
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
          if (nsw) np = np.land(x.bvaddNoOverflow(y, true)).land(x.bvaddNoUnderflow(y));
          if (nuw) np = np.land(x.bvaddNoOverflow(y, false));
          return x.bvadd(y);
        }, arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
           arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
      })
      .Case<arith::SubIOp>([&](auto o) {
        auto fl = o.getOverflowFlags();
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
          if (nsw) np = np.land(x.bvsubNoOverflow(y)).land(x.bvsubNoUnderflow(y, true));
          if (nuw) np = np.land(x.bvsubNoUnderflow(y, false));
          return x.bvsub(y);
        }, arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
           arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
      })
      .Case<arith::MulIOp>([&](auto o) {
        auto fl = o.getOverflowFlags();
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
          if (nsw) np = np.land(x.bvmulNoOverflow(y, true)).land(x.bvmulNoUnderflow(y));
          if (nuw) np = np.land(x.bvmulNoOverflow(y, false));
          return x.bvmul(y);
        }, arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
           arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
      })
      .Case<arith::DivSIOp>([&](auto o) {
        bool exact = o.getIsExact();
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &ub) {
          ub = bvSDivSafe(ctx, x, y).lnot();
          if (exact) np = x.bvsrem(y).eq(ctx.bvVal(0, x.bvSize()));
          return x.bvsdiv(y);
        }, false, false, /*divPoisonUB=*/true);
      })
      .Case<arith::RemSIOp>([&](auto) {
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
          ub = bvSDivSafe(ctx, x, y).lnot();
          return x.bvsrem(y);
        }, false, false, /*divPoisonUB=*/true);
      })
      .Case<arith::DivUIOp>([&](auto o) {
        bool exact = o.getIsExact();
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &ub) {
          ub = y.eq(ctx.bvVal(0, y.bvSize()));
          if (exact) np = x.bvurem(y).eq(ctx.bvVal(0, x.bvSize()));
          return x.bvudiv(y);
        }, false, false, /*divPoisonUB=*/true);
      })
      .Case<arith::RemUIOp>([&](auto) {
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
          ub = y.eq(ctx.bvVal(0, y.bvSize()));
          return x.bvurem(y);
        }, false, false, /*divPoisonUB=*/true);
      })
      .Case<arith::CeilDivUIOp>([&](auto) {
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
          unsigned bw = x.bvSize();
          ub = y.eq(ctx.bvVal(0, bw));
          Z3Expr q = x.bvudiv(y), r = x.bvurem(y);
          return ctx.ite(r.ne(ctx.bvVal(0, bw)), q.bvadd(ctx.bvVal(1, bw)), q);
        }, false, false, /*divPoisonUB=*/true);
      })
      .Case<arith::CeilDivSIOp>([&](auto) {
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
          unsigned bw = x.bvSize();
          Z3Expr zero = ctx.bvVal(0, bw);
          ub = bvSDivSafe(ctx, x, y).lnot();
          Z3Expr q = x.bvsdiv(y), r = x.bvsrem(y);
          Z3Expr sameSign = x.bvsgt(zero).land(y.bvsgt(zero)).lor(x.bvslt(zero).land(y.bvslt(zero)));
          return ctx.ite(r.ne(zero).land(sameSign), q.bvadd(ctx.bvVal(1, bw)), q);
        }, false, false, /*divPoisonUB=*/true);
      })
      .Case<arith::FloorDivSIOp>([&](auto) {
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
          unsigned bw = x.bvSize();
          Z3Expr zero = ctx.bvVal(0, bw);
          ub = bvSDivSafe(ctx, x, y).lnot();
          Z3Expr q = x.bvsdiv(y), r = x.bvsrem(y);
          Z3Expr diffSign = x.bvsgt(zero).land(y.bvslt(zero)).lor(x.bvslt(zero).land(y.bvsgt(zero)));
          return ctx.ite(r.ne(zero).land(diffSign), q.bvsub(ctx.bvVal(1, bw)), q);
        }, false, false, /*divPoisonUB=*/true);
      })
      .Case<arith::AndIOp>([&](auto) {
        return ec.runIntBinOp(op, [](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return x.bvand(y); });
      })
      .Case<arith::OrIOp>([&](auto) {
        return ec.runIntBinOp(op, [](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return x.bvor(y); });
      })
      .Case<arith::XOrIOp>([&](auto) {
        return ec.runIntBinOp(op, [](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return x.bvxor(y); });
      })
      .Case<arith::ShLIOp>([&](auto o) {
        auto fl = o.getOverflowFlags();
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
          unsigned bw = x.bvSize();
          Z3Expr r = x.bvshl(y);
          np = y.bvult(ctx.bvVal(bw, bw));
          if (nsw) np = np.land(r.bvashr(y).eq(x));
          if (nuw) np = np.land(r.bvlshr(y).eq(x));
          return r;
        }, arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
           arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
      })
      .Case<arith::ShRSIOp>([&](auto o) {
        bool exact = o.getIsExact();
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &) {
          unsigned bw = x.bvSize();
          Z3Expr r = x.bvashr(y);
          np = y.bvult(ctx.bvVal(bw, bw));
          if (exact) np = np.land(r.bvshl(y).eq(x));
          return r;
        });
      })
      .Case<arith::ShRUIOp>([&](auto o) {
        bool exact = o.getIsExact();
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &) {
          unsigned bw = x.bvSize();
          Z3Expr r = x.bvlshr(y);
          np = y.bvult(ctx.bvVal(bw, bw));
          if (exact) np = np.land(r.bvshl(y).eq(x));
          return r;
        });
      })
      .Case<arith::MinSIOp>([&](auto) {
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return ctx.ite(x.bvslt(y), x, y); });
      })
      .Case<arith::MaxSIOp>([&](auto) {
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return ctx.ite(x.bvsgt(y), x, y); });
      })
      .Case<arith::MinUIOp>([&](auto) {
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return ctx.ite(x.bvult(y), x, y); });
      })
      .Case<arith::MaxUIOp>([&](auto) {
        return ec.runIntBinOp(op, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return ctx.ite(x.bvugt(y), x, y); });
      })
      .Case<arith::AddFOp>([&](auto o) {
        return ec.runFPBinOp(op, o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpAdd(ctx.rne(), x, y); });
      })
      .Case<arith::SubFOp>([&](auto o) {
        return ec.runFPBinOp(op, o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpSub(ctx.rne(), x, y); });
      })
      .Case<arith::MulFOp>([&](auto o) {
        return ec.runFPBinOp(op, o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpMul(ctx.rne(), x, y); });
      })
      .Case<arith::DivFOp>([&](auto o) {
        return ec.runFPBinOp(op, o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpDiv(ctx.rne(), x, y); });
      })
      .Case<arith::RemFOp>([&](auto o) {
        return ec.runFPBinOp(op, o.getFastmath(), [&](const Z3Expr &a, const Z3Expr &b) {
          Z3Sort s = a.sort();
          Z3Expr rhs = b.fpAbs();
          Z3Expr rem = a.fpAbs().fpRem(rhs);
          Z3Expr adj = ctx.ite(rem.fpIsNeg(), ctx.fpAdd(ctx.rne(), rem, rhs), rem);
          Z3Expr aBV = a.fpToIEEEBV();
          Z3Expr adjBV = adj.fpToIEEEBV();
          unsigned bw = aBV.bvSize();
          Z3Expr signedRes = ctx.fpFromBV(
              aBV.extract(bw - 1, bw - 1).concat(adjBV.extract(bw - 2, 0)), s);
          Z3Expr invalid = a.fpIsNaN().lor(b.fpIsNaN()).lor(a.fpIsInf()).lor(b.fpIsZero());
          return ctx.ite(invalid, ctx.fpNaN(s), ctx.ite(b.fpIsInf(), a, signedRes));
        });
      })
      .Case<arith::MinimumFOp>([&](auto o) {
        return ec.runFPMinMaxOp(op, o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) {
          Z3Sort s = x.sort();
          Z3Expr isNan = x.fpIsNaN().lor(y.fpIsNaN());
          Z3Expr negZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsNeg().lor(y.fpIsNeg()));
          return ctx.ite(isNan, ctx.fpNaN(s), ctx.ite(negZ, ctx.fpZero(s, true), ctx.ite(x.fpLt(y), x, y)));
        });
      })
      .Case<arith::MaximumFOp>([&](auto o) {
        return ec.runFPMinMaxOp(op, o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) {
          Z3Sort s = x.sort();
          Z3Expr isNan = x.fpIsNaN().lor(y.fpIsNaN());
          Z3Expr posZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsPos().lor(y.fpIsPos()));
          return ctx.ite(isNan, ctx.fpNaN(s), ctx.ite(posZ, ctx.fpZero(s, false), ctx.ite(x.fpGt(y), x, y)));
        });
      })
      .Case<arith::MinNumFOp>([&](auto o) {
        return ec.runFPMinMaxOp(op, o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) {
          Z3Sort s = x.sort();
          Z3Expr negZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsNeg().lor(y.fpIsNeg()));
          return ctx.ite(x.fpIsNaN(), y,
                         ctx.ite(y.fpIsNaN(), x,
                                 ctx.ite(negZ, ctx.fpZero(s, true), ctx.ite(x.fpLt(y), x, y))));
        });
      })
      .Case<arith::MaxNumFOp>([&](auto o) {
        return ec.runFPMinMaxOp(op, o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) {
          Z3Sort s = x.sort();
          Z3Expr posZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsPos().lor(y.fpIsPos()));
          return ctx.ite(x.fpIsNaN(), y,
                         ctx.ite(y.fpIsNaN(), x,
                                 ctx.ite(posZ, ctx.fpZero(s, false), ctx.ite(x.fpGt(y), x, y))));
        });
      })
      .Case<arith::NegFOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getOperand()]);
        auto fmf = o.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          Z3Expr r = e.val.fpNeg();
          Z3Expr np = e.np;
          ec.checkFMF1(op, fmf, e.val, r, np);
          std::optional<Z3Expr> rb;
          if (e.rawBits) {
            unsigned bw = e.rawBits->bvSize();
            Z3Expr sbit = e.rawBits->extract(bw - 1, bw - 1).bvxor(ctx.bvVal(1, 1));
            rb = sbit.concat(e.rawBits->extract(bw - 2, 0));
          }
          std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : e.anyZero;
          return Elem{r, np, rb, az};
        });
        ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
        return true;
      })
      .Case<arith::CmpIOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getLhs()]);
        const auto &b = std::get<TensorVal>(ec.env[o.getRhs()]);
        Type ety = getElemType(o.getType());
        auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
          Z3Expr c = evalCmpI(o.getPredicate(), ea.val, eb.val);
          return Elem{ctx.ite(c, ctx.bvVal(1, 1), ctx.bvVal(0, 1)), ea.np.land(eb.np)};
        });
        ec.setRes(op, 0, TensorVal{a.shape, ety, std::move(elems)});
        return true;
      })
      .Case<arith::CmpFOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getLhs()]);
        const auto &b = std::get<TensorVal>(ec.env[o.getRhs()]);
        Type ety = getElemType(o.getType());
        auto fmf = o.getFastmath();
        auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
          Z3Expr c = evalCmpF(ctx, o.getPredicate(), ea.val, eb.val);
          Z3Expr np = ea.np.land(eb.np);
          if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nnan))
            np = np.land(ea.val.fpIsNaN().lnot()).land(eb.val.fpIsNaN().lnot());
          if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::ninf))
            np = np.land(ea.val.fpIsInf().lnot()).land(eb.val.fpIsInf().lnot());
          return Elem{ctx.ite(c, ctx.bvVal(1, 1), ctx.bvVal(0, 1)), np};
        });
        ec.setRes(op, 0, TensorVal{a.shape, ety, std::move(elems)});
        return true;
      })
      .Case<arith::SelectOp>([&](auto o) {
        const auto &c = std::get<TensorVal>(ec.env[o.getCondition()]);
        const auto &t = std::get<TensorVal>(ec.env[o.getTrueValue()]);
        const auto &f = std::get<TensorVal>(ec.env[o.getFalseValue()]);
        auto elems = mapTernaryElems(c.elems, t.elems, f.elems, c.numel() == 1,
                                     [&](const Elem &ecv, const Elem &et, const Elem &ef) {
          Z3Expr cb = ecv.val.eq(ctx.bvVal(1, 1));
          Elem chosen = iteElem(ctx, cb, et, ef);
          chosen.np = ecv.np.land(chosen.np);
          return chosen;
        });
        ec.setRes(op, 0, TensorVal{t.shape, t.elemType, std::move(elems)});
        return true;
      })
      .Case<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
            arith::IndexCastOp, arith::IndexCastUIOp>([&](Operation *) {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        unsigned dstBW = mlirScalarBitWidth(dstEt);
        unsigned srcBW = mlirScalarBitWidth(a.elemType);
        bool isUnsigned = isa<arith::ExtUIOp, arith::IndexCastUIOp>(op);
        bool nneg = isa<arith::ExtUIOp>(op) && cast<arith::ExtUIOp>(op).getNonNeg();
        bool truncNsw = false, truncNuw = false;
        if (auto to = dyn_cast<arith::TruncIOp>(op)) {
          auto fl = to.getOverflowFlags();
          truncNsw = arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw);
          truncNuw = arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw);
        }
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
      })
      .Case<arith::BitcastOp>([&](auto) -> bool {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        Type rty = op.getResult(0).getType();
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
        ec.setRes(op, 0, TensorVal{getShapeVec(rty), dstEt, std::move(elems)});
        return true;
      })
      .Case<arith::ExtFOp, arith::TruncFOp>([&](Operation *) -> bool {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt);
        if (!dstSortOpt || !dstSortOpt->isFP()) {
          ec.st.errorMsg = "Unsupported FP cast target type";
          return false;
        }
        arith::FastMathFlags fmf = arith::FastMathFlags::none;
        if (auto eo = dyn_cast<arith::ExtFOp>(op))
          fmf = eo.getFastmath().value_or(arith::FastMathFlags::none);
        else if (auto to = dyn_cast<arith::TruncFOp>(op))
          fmf = to.getFastmath().value_or(arith::FastMathFlags::none);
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
      })
      .Case<arith::SIToFPOp, arith::UIToFPOp>([&](Operation *) -> bool {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt);
        if (!dstSortOpt || !dstSortOpt->isFP()) {
          ec.st.errorMsg = "Unsupported int-to-fp target type";
          return false;
        }
        bool isSigned = isa<arith::SIToFPOp>(op);
        bool nneg = isa<arith::UIToFPOp>(op) && cast<arith::UIToFPOp>(op).getNonNeg();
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
      })
      .Case<arith::FPToSIOp, arith::FPToUIOp>([&](Operation *) {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        unsigned dstBW = mlirScalarBitWidth(dstEt);
        bool isSigned = isa<arith::FPToSIOp>(op);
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
      })
      .Default([](Operation *) -> std::optional<bool> { return std::nullopt; });
}

} // namespace veriton
