#include "../OpRegistry.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;

namespace veriton {

namespace {

static Z3Expr evalCmpI(arith::CmpIPredicate pred, const Z3Expr &a, const Z3Expr &b) {
  switch (pred) {
  case arith::CmpIPredicate::eq:
    return a.eq(b);
  case arith::CmpIPredicate::ne:
    return a.ne(b);
  case arith::CmpIPredicate::slt:
    return a.bvslt(b);
  case arith::CmpIPredicate::sle:
    return a.bvsle(b);
  case arith::CmpIPredicate::sgt:
    return a.bvsgt(b);
  case arith::CmpIPredicate::sge:
    return a.bvsge(b);
  case arith::CmpIPredicate::ult:
    return a.bvult(b);
  case arith::CmpIPredicate::ule:
    return a.bvule(b);
  case arith::CmpIPredicate::ugt:
    return a.bvugt(b);
  case arith::CmpIPredicate::uge:
    return a.bvuge(b);
  }
  llvm_unreachable("unhandled CmpIPredicate");
}

} // namespace

template <> struct OpSMT<arith::ConstantOp> {
  static bool toSMT(arith::ConstantOp cst, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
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
      if (ec.st.shared().mem.trackFPRawBits && !isFP8E4M3FN(ety))
        rb = apIntToBV(ctx, fa.getValue().bitcastToAPInt());
      tv.elems.push_back(Elem{apFloatToFP(ctx, fa.getValue(), ety), ctx.boolVal(true),
                              std::move(rb), std::nullopt});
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
          if (ec.st.shared().mem.trackFPRawBits && !isFP8E4M3FN(ety))
            e.rawBits = apIntToBV(ctx, apf.bitcastToAPInt());
        }
        tv.elems.assign(n, e);
      } else if (isa<IntegerType, IndexType>(ety)) {
        for (const llvm::APInt &ap : dea.getValues<llvm::APInt>())
          tv.elems.push_back(Elem{apIntToBV(ctx, ap), ctx.boolVal(true)});
      } else if (isa<FloatType>(ety)) {
        for (const llvm::APFloat &apf : dea.getValues<llvm::APFloat>()) {
          std::optional<Z3Expr> rb;
          if (ec.st.shared().mem.trackFPRawBits && !isFP8E4M3FN(ety))
            rb = apIntToBV(ctx, apf.bitcastToAPInt());
          tv.elems.push_back(
              Elem{apFloatToFP(ctx, apf, ety), ctx.boolVal(true), std::move(rb), std::nullopt});
        }
      } else {
        ec.st.errorMsg = "Unsupported DenseElementsAttr element type";
        return false;
      }
    } else {
      ec.st.errorMsg = "Unsupported arith.constant attribute";
      return false;
    }
    ec.setRes(*cst, 0, std::move(tv));
    return true;
  }
};

template <> struct OpSMT<ub::PoisonOp> {
  static bool toSMT(ub::PoisonOp p, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    Type rty = p.getType();
    if (!isa<IntegerType, IndexType, FloatType, triton::PointerType, RankedTensorType>(rty)) {
      ec.st.errorMsg = "Unsupported ub.poison type";
      return false;
    }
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
    ec.setRes(*p, 0, std::move(tv));
    return true;
  }
};

template <> struct OpSMT<arith::AddIOp> {
  static bool toSMT(arith::AddIOp o, ExecContext &ec) {
    auto fl = o.getOverflowFlags();
    return ec.runIntBinOp(
        *o,
        [](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
          if (nsw)
            np = np.land(x.bvaddNoOverflow(y, true)).land(x.bvaddNoUnderflow(y));
          if (nuw)
            np = np.land(x.bvaddNoOverflow(y, false));
          return x.bvadd(y);
        },
        arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
        arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
  }
};

template <> struct OpSMT<arith::SubIOp> {
  static bool toSMT(arith::SubIOp o, ExecContext &ec) {
    auto fl = o.getOverflowFlags();
    return ec.runIntBinOp(
        *o,
        [](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
          if (nsw)
            np = np.land(x.bvsubNoOverflow(y)).land(x.bvsubNoUnderflow(y, true));
          if (nuw)
            np = np.land(x.bvsubNoUnderflow(y, false));
          return x.bvsub(y);
        },
        arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
        arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
  }
};

template <> struct OpSMT<arith::MulIOp> {
  static bool toSMT(arith::MulIOp o, ExecContext &ec) {
    auto fl = o.getOverflowFlags();
    return ec.runIntBinOp(
        *o,
        [](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
          if (nsw)
            np = np.land(x.bvmulNoOverflow(y, true)).land(x.bvmulNoUnderflow(y));
          if (nuw)
            np = np.land(x.bvmulNoOverflow(y, false));
          return x.bvmul(y);
        },
        arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
        arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
  }
};

template <> struct OpSMT<arith::DivSIOp> {
  static bool toSMT(arith::DivSIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    bool exact = o.getIsExact();
    return ec.runIntBinOp(
        *o,
        [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &ub) {
          ub = bvSDivSafe(ctx, x, y).lnot();
          if (exact)
            np = x.bvsrem(y).eq(ctx.bvVal(0, x.bvSize()));
          return x.bvsdiv(y);
        },
        false, false, /*divPoisonUB=*/true, /*signedDivUB=*/true);
  }
};

template <> struct OpSMT<arith::RemSIOp> {
  static bool toSMT(arith::RemSIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runIntBinOp(
        *o,
        [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
          ub = bvSDivSafe(ctx, x, y).lnot();
          return x.bvsrem(y);
        },
        false, false, /*divPoisonUB=*/true, /*signedDivUB=*/true);
  }
};

template <> struct OpSMT<arith::DivUIOp> {
  static bool toSMT(arith::DivUIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    bool exact = o.getIsExact();
    return ec.runIntBinOp(
        *o,
        [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &ub) {
          ub = y.eq(ctx.bvVal(0, y.bvSize()));
          if (exact)
            np = x.bvurem(y).eq(ctx.bvVal(0, x.bvSize()));
          return x.bvudiv(y);
        },
        false, false, /*divPoisonUB=*/true);
  }
};

template <> struct OpSMT<arith::RemUIOp> {
  static bool toSMT(arith::RemUIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runIntBinOp(
        *o,
        [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
          ub = y.eq(ctx.bvVal(0, y.bvSize()));
          return x.bvurem(y);
        },
        false, false, /*divPoisonUB=*/true);
  }
};

template <> struct OpSMT<arith::CeilDivUIOp> {
  static bool toSMT(arith::CeilDivUIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runIntBinOp(
        *o,
        [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
          unsigned bw = x.bvSize();
          ub = y.eq(ctx.bvVal(0, bw));
          Z3Expr q = x.bvudiv(y), r = x.bvurem(y);
          return ctx.ite(r.ne(ctx.bvVal(0, bw)), q.bvadd(ctx.bvVal(1, bw)), q);
        },
        false, false, /*divPoisonUB=*/true);
  }
};

template <> struct OpSMT<arith::CeilDivSIOp> {
  static bool toSMT(arith::CeilDivSIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runIntBinOp(
        *o,
        [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
          unsigned bw = x.bvSize();
          Z3Expr zero = ctx.bvVal(0, bw);
          ub = bvSDivSafe(ctx, x, y).lnot();
          Z3Expr q = x.bvsdiv(y), r = x.bvsrem(y);
          Z3Expr sameSign =
              x.bvsgt(zero).land(y.bvsgt(zero)).lor(x.bvslt(zero).land(y.bvslt(zero)));
          return ctx.ite(r.ne(zero).land(sameSign), q.bvadd(ctx.bvVal(1, bw)), q);
        },
        false, false, /*divPoisonUB=*/true, /*signedDivUB=*/true);
  }
};

template <> struct OpSMT<arith::FloorDivSIOp> {
  static bool toSMT(arith::FloorDivSIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runIntBinOp(
        *o,
        [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
          unsigned bw = x.bvSize();
          Z3Expr zero = ctx.bvVal(0, bw);
          ub = bvSDivSafe(ctx, x, y).lnot();
          Z3Expr q = x.bvsdiv(y), r = x.bvsrem(y);
          Z3Expr diffSign =
              x.bvsgt(zero).land(y.bvslt(zero)).lor(x.bvslt(zero).land(y.bvsgt(zero)));
          return ctx.ite(r.ne(zero).land(diffSign), q.bvsub(ctx.bvVal(1, bw)), q);
        },
        false, false, /*divPoisonUB=*/true, /*signedDivUB=*/true);
  }
};

template <> struct OpSMT<arith::AndIOp> {
  static bool toSMT(arith::AndIOp o, ExecContext &ec) {
    return ec.runIntBinOp(*o, [](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) {
      return x.bvand(y);
    });
  }
};

template <> struct OpSMT<arith::OrIOp> {
  static bool toSMT(arith::OrIOp o, ExecContext &ec) {
    return ec.runIntBinOp(*o, [](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) {
      return x.bvor(y);
    });
  }
};

template <> struct OpSMT<arith::XOrIOp> {
  static bool toSMT(arith::XOrIOp o, ExecContext &ec) {
    return ec.runIntBinOp(*o, [](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) {
      return x.bvxor(y);
    });
  }
};

template <> struct OpSMT<arith::ShLIOp> {
  static bool toSMT(arith::ShLIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    auto fl = o.getOverflowFlags();
    return ec.runIntBinOp(
        *o,
        [&](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
          unsigned bw = x.bvSize();
          Z3Expr r = x.bvshl(y);
          np = y.bvult(ctx.bvVal(bw, bw));
          if (nsw)
            np = np.land(r.bvashr(y).eq(x));
          if (nuw)
            np = np.land(r.bvlshr(y).eq(x));
          return r;
        },
        arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
        arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
  }
};

template <> struct OpSMT<arith::ShRSIOp> {
  static bool toSMT(arith::ShRSIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    bool exact = o.getIsExact();
    return ec.runIntBinOp(*o,
                          [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &) {
                            unsigned bw = x.bvSize();
                            Z3Expr r = x.bvashr(y);
                            np = y.bvult(ctx.bvVal(bw, bw));
                            if (exact)
                              np = np.land(r.bvshl(y).eq(x));
                            return r;
                          });
  }
};

template <> struct OpSMT<arith::ShRUIOp> {
  static bool toSMT(arith::ShRUIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    bool exact = o.getIsExact();
    return ec.runIntBinOp(*o,
                          [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &) {
                            unsigned bw = x.bvSize();
                            Z3Expr r = x.bvlshr(y);
                            np = y.bvult(ctx.bvVal(bw, bw));
                            if (exact)
                              np = np.land(r.bvshl(y).eq(x));
                            return r;
                          });
  }
};

template <> struct OpSMT<arith::MinSIOp> {
  static bool toSMT(arith::MinSIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runIntBinOp(*o, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &,
                                  Z3Expr &) { return ctx.ite(x.bvslt(y), x, y); });
  }
};

template <> struct OpSMT<arith::MaxSIOp> {
  static bool toSMT(arith::MaxSIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runIntBinOp(*o, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &,
                                  Z3Expr &) { return ctx.ite(x.bvsgt(y), x, y); });
  }
};

template <> struct OpSMT<arith::MinUIOp> {
  static bool toSMT(arith::MinUIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runIntBinOp(*o, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &,
                                  Z3Expr &) { return ctx.ite(x.bvult(y), x, y); });
  }
};

template <> struct OpSMT<arith::MaxUIOp> {
  static bool toSMT(arith::MaxUIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runIntBinOp(*o, [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &,
                                  Z3Expr &) { return ctx.ite(x.bvugt(y), x, y); });
  }
};

template <> struct OpSMT<arith::CmpIOp> {
  static bool toSMT(arith::CmpIOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getLhs()]);
    const auto &b = std::get<TensorVal>(ec.env[o.getRhs()]);
    Type ety = getElemType(o.getType());
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      Z3Expr c = evalCmpI(o.getPredicate(), ea.val, eb.val);
      return Elem{ctx.ite(c, ctx.bvVal(1, 1), ctx.bvVal(0, 1)), ea.np.land(eb.np)};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, ety, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<arith::SelectOp> {
  static bool toSMT(arith::SelectOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    if (!std::holds_alternative<TensorVal>(ec.env[o.getTrueValue()]) ||
        !std::holds_alternative<TensorVal>(ec.env[o.getFalseValue()])) {
      ec.st.errorMsg = "Unsupported arith.select on non-tensor value";
      return false;
    }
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
    ec.setRes(*o, 0, TensorVal{t.shape, t.elemType, std::move(elems)});
    return true;
  }
};

void registerArithIntSMTOps(SMTOpRegistry &reg) {
  reg.add<arith::ConstantOp>();
  reg.add<ub::PoisonOp>();
  reg.add<arith::AddIOp>();
  reg.add<arith::SubIOp>();
  reg.add<arith::MulIOp>();
  reg.add<arith::DivSIOp>();
  reg.add<arith::RemSIOp>();
  reg.add<arith::DivUIOp>();
  reg.add<arith::RemUIOp>();
  reg.add<arith::CeilDivUIOp>();
  reg.add<arith::CeilDivSIOp>();
  reg.add<arith::FloorDivSIOp>();
  reg.add<arith::AndIOp>();
  reg.add<arith::OrIOp>();
  reg.add<arith::XOrIOp>();
  reg.add<arith::ShLIOp>();
  reg.add<arith::ShRSIOp>();
  reg.add<arith::ShRUIOp>();
  reg.add<arith::MinSIOp>();
  reg.add<arith::MaxSIOp>();
  reg.add<arith::MinUIOp>();
  reg.add<arith::MaxUIOp>();
  reg.add<arith::CmpIOp>();
  reg.add<arith::SelectOp>();
}

} // namespace veriton
