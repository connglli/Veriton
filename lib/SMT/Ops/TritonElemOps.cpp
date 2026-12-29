#include "../OpRegistry.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;

namespace veriton {

template <> struct OpSMT<triton::AnnotateOp> {
  static bool toSMT(triton::AnnotateOp o, ExecContext &ec) {
    ec.setRes(*o, 0, ec.env[o.getSrc()]);
    return true;
  }
};

template <> struct OpSMT<triton::ClMulOp> {
  static bool toSMT(triton::ClMulOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runIntBinOp(*o,
                          [&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) {
                            unsigned bw = x.bvSize();
                            Z3Expr zero = ctx.bvVal(0, bw);
                            Z3Expr acc = zero;
                            for (unsigned k = 0; k < bw; ++k) {
                              Z3Expr bit = y.extract(k, k).eq(ctx.bvVal(1, 1));
                              Z3Expr shifted = (k == 0) ? x : x.bvshl(ctx.bvVal(k, bw));
                              acc = acc.bvxor(ctx.ite(bit, shifted, zero));
                            }
                            return acc;
                          });
  }
};

template <> struct OpSMT<triton::MulhiUIOp> {
  static bool toSMT(triton::MulhiUIOp o, ExecContext &ec) {
    return ec.runIntBinOp(*o, [](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) {
      unsigned bw = x.bvSize();
      return x.zext(bw).bvmul(y.zext(bw)).extract(2 * bw - 1, bw);
    });
  }
};

template <> struct OpSMT<triton::PreciseDivFOp> {
  static bool toSMT(triton::PreciseDivFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    return ec.runFPBinOp(
        *o, arith::FastMathFlags::none,
        [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpDiv(ctx.rne(), x, y); },
        ExecContext::FPBinKind::Div);
  }
};

template <> struct OpSMT<triton::PreciseSqrtOp> {
  static bool toSMT(triton::PreciseSqrtOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getX()]);
    bool isE4 = isFP8E4M3FN(a.elemType);
    Z3Sort f32 = ctx.fpSort(8, 24);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      if (isE4) {
        Z3Expr fv = fp8E4M3FNToSort(ctx, ctx.rne(), e.val, f32);
        Z3Expr r = fpToFP8E4M3FN(ctx, ctx.rne(), ctx.fpSqrt(ctx.rne(), fv));
        std::optional<Z3Expr> az =
            e.anyZero ? std::optional<Z3Expr>(fp8E4M3FNIsZero(ctx, r).land(*e.anyZero))
                      : std::nullopt;
        return Elem{r, e.np, std::nullopt, az};
      }
      Z3Expr r = ctx.fpSqrt(ctx.rne(), e.val);
      std::optional<Z3Expr> az =
          e.anyZero ? std::optional<Z3Expr>(r.fpIsZero().land(*e.anyZero)) : std::nullopt;
      return Elem{r, e.np, std::nullopt, az};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<triton::BitcastOp> {
  static bool toSMT(triton::BitcastOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o->getOperand(0)]);
    Type rty = o.getType();
    Type dstEt = getElemType(rty);
    auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt, ec.st.mem.ptrBits());
    if (!dstSortOpt) {
      ec.st.errorMsg = "Unsupported bitcast destination type";
      return false;
    }
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      if (e.anyZero && !e.anyZero->isFalse())
        ec.st.addApprox("fastmath_nsz_sign_observable");
      Z3Expr bv = elemToBV(ctx, e);
      if (dstSortOpt->isFP())
        return Elem{ctx.fpFromBV(bv, *dstSortOpt), e.np, bv, std::nullopt};
      return Elem{bv, e.np};
    });
    ec.setRes(*o, 0, TensorVal{getShapeVec(rty), dstEt, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<triton::FpToFpOp> {
  static bool toSMT(triton::FpToFpOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
    Type dstEt = getElemType(o.getType());
    auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt);
    if (!dstSortOpt || (!dstSortOpt->isFP() && !isFP8E4M3FN(dstEt))) {
      ec.st.errorMsg = "Unsupported FP cast target type";
      return false;
    }
    bool isRTZ = (o.getRounding() && *o.getRounding() == triton::RoundingMode::RTZ);
    Z3Expr rm = isRTZ ? ctx.rtz() : ctx.rne();
    FP8OverflowMode ovMode = isRTZ ? FP8OverflowMode::SatBoth : FP8OverflowMode::NaN;
    bool srcIsE4 = isFP8E4M3FN(a.elemType);
    bool dstIsE4 = isFP8E4M3FN(dstEt);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr r;
      Z3Expr rZ;
      if (srcIsE4 && dstIsE4) {
        r = e.val;
        rZ = fp8E4M3FNIsZero(ctx, r);
      } else if (dstIsE4) {
        r = fpToFP8E4M3FN(ctx, rm, e.val, ovMode);
        rZ = fp8E4M3FNIsZero(ctx, r);
      } else if (srcIsE4) {
        r = fp8E4M3FNToSort(ctx, rm, e.val, *dstSortOpt);
        rZ = r.fpIsZero();
      } else {
        r = ctx.fpToFP(rm, e.val, *dstSortOpt);
        rZ = r.fpIsZero();
      }
      std::optional<Z3Expr> az =
          e.anyZero ? std::optional<Z3Expr>(rZ.land(*e.anyZero)) : std::nullopt;
      return Elem{r, e.np, std::nullopt, az};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, dstEt, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<triton::IntToPtrOp> {
  static bool toSMT(triton::IntToPtrOp o, ExecContext &ec) {
    const auto &a = std::get<TensorVal>(ec.env[o->getOperand(0)]);
    Type dstEt = getElemType(o.getType());
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      unsigned bw = e.val.bvSize();
      Z3Expr v = (bw < 64) ? e.val.zext(64 - bw) : (bw > 64 ? e.val.extract(63, 0) : e.val);
      return Elem{v, e.np};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, dstEt, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<triton::PtrToIntOp> {
  static bool toSMT(triton::PtrToIntOp o, ExecContext &ec) {
    const auto &a = std::get<TensorVal>(ec.env[o->getOperand(0)]);
    Type dstEt = getElemType(o.getType());
    unsigned dstBW = mlirScalarBitWidth(dstEt);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr v = (dstBW < 64) ? e.val.extract(dstBW - 1, 0) : e.val;
      return Elem{v, e.np};
    });
    ec.setRes(*o, 0, TensorVal{a.shape, dstEt, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<triton::AddPtrOp> {
  static bool toSMT(triton::AddPtrOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
    const auto &offT = std::get<TensorVal>(ec.env[o.getOffset()]);
    auto ptrTy = cast<triton::PointerType>(ptrT.elemType);
    unsigned elemBytes = mlirScalarByteWidth(ptrTy.getPointeeType());
    unsigned pbw = ec.st.mem.ptrBits();
    auto elems = mapBinaryElems(ptrT.elems, offT.elems, [&](const Elem &ep, const Elem &eo) {
      unsigned obw = eo.val.bvSize();
      Z3Expr oPtr =
          (obw < pbw) ? eo.val.sext(pbw - obw) : (obw > pbw ? eo.val.extract(pbw - 1, 0) : eo.val);
      return Elem{ep.val.bvadd(oPtr.bvmul(ctx.bvVal(elemBytes, pbw))), ep.np.land(eo.np)};
    });
    ec.setRes(*o, 0, TensorVal{ptrT.shape, ptrT.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<triton::ClampFOp> {
  static bool toSMT(triton::ClampFOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &xt = std::get<TensorVal>(ec.env[o.getX()]);
    const auto &lot = std::get<TensorVal>(ec.env[o.getMin()]);
    const auto &hit = std::get<TensorVal>(ec.env[o.getMax()]);
    bool propNan = (o.getPropagateNan() == triton::PropagateNan::ALL);
    bool isE4 = isFP8E4M3FN(xt.elemType);
    auto elems = mapTernaryElems(
        xt.elems, lot.elems, hit.elems, false,
        [&](const Elem &ex, const Elem &elo, const Elem &ehi) {
          if ((ex.anyZero && !ex.anyZero->isFalse()) || (elo.anyZero && !elo.anyZero->isFalse()) ||
              (ehi.anyZero && !ehi.anyZero->isFalse()))
            ec.st.addApprox("fastmath_nsz_sign_observable");
          Z3Expr vx = isE4 ? fp8E4M3FNToF16(ctx, ex.val) : ex.val;
          Z3Expr vlo = isE4 ? fp8E4M3FNToF16(ctx, elo.val) : elo.val;
          Z3Expr vhi = isE4 ? fp8E4M3FNToF16(ctx, ehi.val) : ehi.val;
          Z3Sort s = vx.sort();
          auto fpMax = [&](const Z3Expr &a, const Z3Expr &b) {
            Z3Expr posZ = a.fpIsZero().land(b.fpIsZero()).land(a.fpIsPos().lor(b.fpIsPos()));
            Z3Expr ord = ctx.ite(posZ, ctx.fpZero(s, false), ctx.ite(a.fpGt(b), a, b));
            if (propNan)
              return ctx.ite(a.fpIsNaN().lor(b.fpIsNaN()), ctx.fpNaN(s), ord);
            return ctx.ite(a.fpIsNaN(), b, ctx.ite(b.fpIsNaN(), a, ord));
          };
          auto fpMin = [&](const Z3Expr &a, const Z3Expr &b) {
            Z3Expr negZ = a.fpIsZero().land(b.fpIsZero()).land(a.fpIsNeg().lor(b.fpIsNeg()));
            Z3Expr ord = ctx.ite(negZ, ctx.fpZero(s, true), ctx.ite(a.fpLt(b), a, b));
            if (propNan)
              return ctx.ite(a.fpIsNaN().lor(b.fpIsNaN()), ctx.fpNaN(s), ord);
            return ctx.ite(a.fpIsNaN(), b, ctx.ite(b.fpIsNaN(), a, ord));
          };
          Z3Expr res = fpMin(fpMax(vx, vlo), vhi);
          return Elem{isE4 ? fpToFP8E4M3FN(ctx, ctx.rne(), res) : res,
                      ex.np.land(elo.np).land(ehi.np)};
        });
    ec.setRes(*o, 0, TensorVal{xt.shape, xt.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<triton::MakeRangeOp> {
  static bool toSMT(triton::MakeRangeOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    Type rty = o.getType();
    Type ety = getElemType(rty);
    unsigned bw = mlirScalarBitWidth(ety);
    TensorVal out{getShapeVec(rty), ety, {}};
    int64_t startV = static_cast<int32_t>(o.getStart());
    int64_t endV = static_cast<int32_t>(o.getEnd());
    for (int64_t k = startV; k < endV; ++k)
      out.elems.push_back(Elem{ctx.bvVal(static_cast<uint64_t>(k), bw), ctx.boolVal(true)});
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::GetProgramIdOp> {
  static bool toSMT(triton::GetProgramIdOp o, ExecContext &ec) {
    unsigned ax = static_cast<unsigned>(o.getAxis());
    ec.setRes(
        *o, 0,
        TensorVal{{}, o.getType(), {Elem{ec.st.shared().progId[ax], ec.ctx().boolVal(true)}}});
    return true;
  }
};

template <> struct OpSMT<triton::GetNumProgramsOp> {
  static bool toSMT(triton::GetNumProgramsOp o, ExecContext &ec) {
    unsigned ax = static_cast<unsigned>(o.getAxis());
    ec.setRes(
        *o, 0,
        TensorVal{{}, o.getType(), {Elem{ec.st.shared().numProgs[ax], ec.ctx().boolVal(true)}}});
    return true;
  }
};

template <> struct OpSMT<triton::ExternElementwiseOp> {
  static bool toSMT(triton::ExternElementwiseOp o, ExecContext &ec) {
    if (!o.getPure()) {
      ec.st.errorMsg = "Unsupported impure tt.extern_elementwise";
      return false;
    }
    Z3Ctx &ctx = ec.ctx();
    std::vector<const TensorVal *> srcs;
    std::vector<Z3Sort> dom;
    for (Value v : o.getSrcs()) {
      const auto &tv = std::get<TensorVal>(ec.env[v]);
      srcs.push_back(&tv);
      auto s = mlirScalarToZ3Sort(ctx, tv.elemType);
      if (!s) {
        ec.st.errorMsg = "Unsupported extern_elementwise operand sort";
        return false;
      }
      dom.push_back(*s);
    }
    Type rty = o.getType();
    Type dstEt = getElemType(rty);
    auto rng = mlirScalarToZ3Sort(ctx, dstEt);
    if (!rng) {
      ec.st.errorMsg = "Unsupported extern_elementwise result sort";
      return false;
    }
    std::string libName = o.getLibname().str();
    std::string libPath = o.getLibpath().str();
    std::string symName = o.getSymbol().str();
    std::string ufKey = "extern:" + std::to_string(libName.size()) + ":" + libName + ":" +
                        std::to_string(libPath.size()) + ":" + libPath + ":" +
                        std::to_string(symName.size()) + ":" + symName;
    auto uf = ec.st.shared().getUF(ufKey, dom, *rng);
    auto outShape = getShapeVec(rty);
    size_t n = 0;
    if (!numelFromShapeChecked(outShape, n)) {
      ec.st.errorMsg = "Unsupported tt.extern_elementwise result shape";
      return false;
    }
    for (const auto *tv : srcs) {
      if (tv->numel() != 1 && tv->numel() != n) {
        ec.st.errorMsg = "Unsupported tt.extern_elementwise operand shape mismatch";
        return false;
      }
    }
    TensorVal out{outShape, dstEt, {}};
    out.elems.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      std::vector<Z3Expr> args;
      args.reserve(srcs.size());
      Z3Expr np = ctx.boolVal(true);
      for (const auto *tv : srcs) {
        const Elem &e = (tv->numel() == 1) ? tv->elems[0] : tv->elems[i];
        if (isa<FloatType>(tv->elemType) && e.anyZero && !e.anyZero->isFalse())
          ec.st.addApprox("fastmath_nsz_sign_observable");
        Z3Expr argVal = e.val;
        if (isFP8E4M3FN(tv->elemType))
          argVal = ctx.ite(fp8E4M3FNIsNaN(ctx, argVal), ctx.bvVal(0x7F, 8), argVal);
        args.push_back(argVal);
        np = np.land(e.np);
      }
      Z3Expr res = ctx.mkApp(uf, args);
      if (isFP8E4M3FN(dstEt))
        res = ctx.ite(fp8E4M3FNIsNaN(ctx, res), ctx.bvVal(0x7F, 8), res);
      out.elems.push_back(Elem{res, np});
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::AssertOp> {
  static bool toSMT(triton::AssertOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &ct = std::get<TensorVal>(ec.env[o.getCondition()]);
    for (const auto &e : ct.elems)
      ec.st.addUB(ec.pathCond.land(e.np.lnot().lor(e.val.eq(ctx.bvVal(0, 1)))));
    return true;
  }
};

template <> struct OpSMT<LLVM::AssumeOp> {
  static bool toSMT(LLVM::AssumeOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &ct = std::get<TensorVal>(ec.env[o.getCond()]);
    for (const auto &e : ct.elems)
      ec.st.addUB(ec.pathCond.land(e.np.lnot().lor(e.val.eq(ctx.bvVal(0, 1)))));
    return true;
  }
};

void registerTritonElemSMTOps(SMTOpRegistry &reg) {
  reg.add<triton::AnnotateOp>();
  reg.add<triton::ClMulOp>();
  reg.add<triton::MulhiUIOp>();
  reg.add<triton::PreciseDivFOp>();
  reg.add<triton::PreciseSqrtOp>();
  reg.add<triton::BitcastOp>();
  reg.add<triton::FpToFpOp>();
  reg.add<triton::IntToPtrOp>();
  reg.add<triton::PtrToIntOp>();
  reg.add<triton::AddPtrOp>();
  reg.add<triton::ClampFOp>();
  reg.add<triton::MakeRangeOp>();
  reg.add<triton::GetProgramIdOp>();
  reg.add<triton::GetNumProgramsOp>();
  reg.add<triton::ExternElementwiseOp>();
  reg.add<triton::AssertOp>();
  reg.add<LLVM::AssumeOp>();
}

} // namespace veriton
