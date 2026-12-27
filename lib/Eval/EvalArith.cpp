#include "EvalDetail.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

namespace veriton {

std::optional<bool> execEvalArithOrUBOp(Operation &op, EvalContext &ec) {
  return llvm::TypeSwitch<Operation *, std::optional<bool>>(&op)
      .Case<arith::ConstantOp>([&](auto o) -> bool {
        Type rty = o.getType(), ety = getElemType(rty);
        auto sh = getShapeVec(rty);
        CTensor tv{sh, ety, {}};
        Attribute attr = o.getValue();
        if (auto ia = dyn_cast<IntegerAttr>(attr)) {
          tv.elems.push_back({false, maskU(ia.getValue().getZExtValue(), mlirScalarBitWidth(ety))});
        } else if (auto fa = dyn_cast<FloatAttr>(attr)) {
          tv.elems.push_back({false, fromAPF(fa.getValue())});
        } else if (auto da = dyn_cast<DenseElementsAttr>(attr)) {
          size_t n = numelFromShape(sh);
          if (da.isSplat()) {
            uint64_t b = isa<FloatType>(ety)
                             ? fromAPF(da.getSplatValue<llvm::APFloat>())
                             : maskU(da.getSplatValue<llvm::APInt>().getZExtValue(), mlirScalarBitWidth(ety));
            tv.elems.assign(n, {false, b});
          } else if (isa<FloatType>(ety)) {
            for (const auto &f : da.getValues<llvm::APFloat>())
              tv.elems.push_back({false, fromAPF(f)});
          } else {
            for (const auto &ap : da.getValues<llvm::APInt>())
              tv.elems.push_back({false, maskU(ap.getZExtValue(), mlirScalarBitWidth(ety))});
          }
        } else {
          ec.st.err = "Unsupported constant attr";
          return false;
        }
        ec.setR(op, 0, std::move(tv));
        return true;
      })
      .Case<ub::PoisonOp>([&](auto o) {
        Type rty = o.getType();
        auto sh = getShapeVec(rty);
        ec.setR(op, 0, CTensor{sh, getElemType(rty), std::vector<CElem>(numelFromShape(sh), {true, 0})});
        return true;
      })
      .Case<arith::AddIOp>([&](auto o) {
        bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
        bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
        return ec.runIntBin(op, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          llvm::APInt ax(bw, x), ay(bw, y);
          bool ovS = false, ovU = false;
          llvm::APInt r = ax.sadd_ov(ay, ovS);
          (void)ax.uadd_ov(ay, ovU);
          if ((nsw && ovS) || (nuw && ovU)) return {true, 0};
          return {false, r.getZExtValue()};
        });
      })
      .Case<arith::SubIOp>([&](auto o) {
        bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
        bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
        return ec.runIntBin(op, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          llvm::APInt ax(bw, x), ay(bw, y);
          bool ovS = false, ovU = false;
          llvm::APInt r = ax.ssub_ov(ay, ovS);
          (void)ax.usub_ov(ay, ovU);
          if ((nsw && ovS) || (nuw && ovU)) return {true, 0};
          return {false, r.getZExtValue()};
        });
      })
      .Case<arith::MulIOp>([&](auto o) {
        bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
        bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
        return ec.runIntBin(op, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          llvm::APInt ax(bw, x), ay(bw, y);
          bool ovS = false, ovU = false;
          llvm::APInt r = ax.smul_ov(ay, ovS);
          (void)ax.umul_ov(ay, ovU);
          if ((nsw && ovS) || (nuw && ovU)) return {true, 0};
          return {false, r.getZExtValue()};
        });
      })
      .Case<arith::DivSIOp, arith::RemSIOp, arith::CeilDivSIOp, arith::FloorDivSIOp>([&](Operation *) {
        bool exact = isa<arith::DivSIOp>(op) && cast<arith::DivSIOp>(op).getIsExact();
        return ec.runIntBin(op, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          llvm::APInt ax(bw, x), ay(bw, y);
          if (ay.isZero() || (ax.isMinSignedValue() && ay.isAllOnes())) {
            ec.st.setUB("signed division UB");
            return {true, 0};
          }
          llvm::APInt q = ax.sdiv(ay), r = ax.srem(ay);
          if (isa<arith::DivSIOp>(op)) return {exact && !r.isZero(), q.getZExtValue()};
          if (isa<arith::RemSIOp>(op)) return {false, r.getZExtValue()};
          if (isa<arith::CeilDivSIOp>(op)) {
            if (!r.isZero() && (ax.isNonNegative() == ay.isNonNegative())) q += 1;
            return {false, q.getZExtValue()};
          }
          if (!r.isZero() && (ax.isNonNegative() != ay.isNonNegative())) q -= 1;
          return {false, q.getZExtValue()};
        }, /*divPoisonUB=*/true);
      })
      .Case<arith::DivUIOp, arith::RemUIOp, arith::CeilDivUIOp>([&](Operation *) {
        bool exact = isa<arith::DivUIOp>(op) && cast<arith::DivUIOp>(op).getIsExact();
        return ec.runIntBin(op, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          if (y == 0) {
            ec.st.setUB("unsigned division by zero");
            return {true, 0};
          }
          llvm::APInt ax(bw, x), ay(bw, y);
          if (isa<arith::DivUIOp>(op)) {
            llvm::APInt r = ax.urem(ay);
            return {exact && !r.isZero(), ax.udiv(ay).getZExtValue()};
          }
          if (isa<arith::RemUIOp>(op)) return {false, ax.urem(ay).getZExtValue()};
          llvm::APInt q = ax.udiv(ay), r = ax.urem(ay);
          if (!r.isZero()) q += 1;
          return {false, q.getZExtValue()};
        }, /*divPoisonUB=*/true);
      })
      .Case<arith::AndIOp>([&](auto) {
        return ec.runIntBin(op, [](uint64_t x, uint64_t y, unsigned) { return CElem{false, x & y}; });
      })
      .Case<arith::OrIOp>([&](auto) {
        return ec.runIntBin(op, [](uint64_t x, uint64_t y, unsigned) { return CElem{false, x | y}; });
      })
      .Case<arith::XOrIOp>([&](auto) {
        return ec.runIntBin(op, [](uint64_t x, uint64_t y, unsigned) { return CElem{false, x ^ y}; });
      })
      .Case<arith::ShLIOp>([&](auto o) {
        bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
        bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
        return ec.runIntBin(op, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          if (y >= bw) return {true, 0};
          llvm::APInt ax(bw, x), ay(bw, y), r = ax.shl(ay);
          if ((nsw && r.ashr(ay) != ax) || (nuw && r.lshr(ay) != ax)) return {true, 0};
          return {false, r.getZExtValue()};
        });
      })
      .Case<arith::ShRSIOp>([&](auto o) {
        bool exact = o.getIsExact();
        return ec.runIntBin(op, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          if (y >= bw) return {true, 0};
          llvm::APInt ax(bw, x), r = ax.ashr(y);
          return {exact && r.shl(y) != ax, r.getZExtValue()};
        });
      })
      .Case<arith::ShRUIOp>([&](auto o) {
        bool exact = o.getIsExact();
        return ec.runIntBin(op, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          if (y >= bw) return {true, 0};
          llvm::APInt ax(bw, x), r = ax.lshr(y);
          return {exact && r.shl(y) != ax, r.getZExtValue()};
        });
      })
      .Case<arith::MinSIOp>([&](auto) {
        return ec.runIntBin(op, [](uint64_t x, uint64_t y, unsigned bw) { return CElem{false, toS(x, bw) < toS(y, bw) ? x : y}; });
      })
      .Case<arith::MaxSIOp>([&](auto) {
        return ec.runIntBin(op, [](uint64_t x, uint64_t y, unsigned bw) { return CElem{false, toS(x, bw) > toS(y, bw) ? x : y}; });
      })
      .Case<arith::MinUIOp>([&](auto) {
        return ec.runIntBin(op, [](uint64_t x, uint64_t y, unsigned) { return CElem{false, x < y ? x : y}; });
      })
      .Case<arith::MaxUIOp>([&](auto) {
        return ec.runIntBin(op, [](uint64_t x, uint64_t y, unsigned) { return CElem{false, x > y ? x : y}; });
      })
      .Case<arith::AddFOp>([&](auto o) {
        return ec.runFPBin(op, o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) { a.add(b, llvm::APFloat::rmNearestTiesToEven); return a; });
      })
      .Case<arith::SubFOp>([&](auto o) {
        return ec.runFPBin(op, o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) { a.subtract(b, llvm::APFloat::rmNearestTiesToEven); return a; });
      })
      .Case<arith::MulFOp>([&](auto o) {
        return ec.runFPBin(op, o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) { a.multiply(b, llvm::APFloat::rmNearestTiesToEven); return a; });
      })
      .Case<arith::DivFOp>([&](auto o) {
        return ec.runFPBin(op, o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) { a.divide(b, llvm::APFloat::rmNearestTiesToEven); return a; });
      })
      .Case<arith::RemFOp>([&](auto o) {
        return ec.runFPBin(op, o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) { a.mod(b); return a; });
      })
      .Case<arith::MinimumFOp>([&](auto o) {
        return ec.runFPMinMax(op, o.getFastmath(), [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::minimum(a, b); });
      })
      .Case<arith::MaximumFOp>([&](auto o) {
        return ec.runFPMinMax(op, o.getFastmath(), [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::maximum(a, b); });
      })
      .Case<arith::MinNumFOp>([&](auto o) {
        return ec.runFPMinMax(op, o.getFastmath(), [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::minnum(a, b); });
      })
      .Case<arith::MaxNumFOp>([&](auto o) {
        return ec.runFPMinMax(op, o.getFastmath(), [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::maxnum(a, b); });
      })
      .Case<arith::NegFOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getOperand()]);
        auto fmf = o.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        CTensor out{a.shape, a.elemTy, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat fa = toAPF(e.bits, a.elemTy), fr = -fa;
          if (fmfViol(fmf, fa) || fmfViol(fmf, fr))
            out.elems.push_back({true, 0});
          else
            out.elems.push_back({false, fromAPF(fr), hasNsz ? fr.isZero() : e.anyZero});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<arith::CmpIOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getLhs()]);
        const auto &b = std::get<CTensor>(ec.env[o.getRhs()]);
        unsigned bw = mlirScalarBitWidth(a.elemTy);
        CTensor out{a.shape, getElemType(o.getType()), {}};
        for (size_t i = 0; i < a.elems.size(); ++i) {
          if (a.elems[i].poison || b.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
          uint64_t ua = maskU(a.elems[i].bits, bw), ub = maskU(b.elems[i].bits, bw);
          int64_t sa = toS(ua, bw), sb = toS(ub, bw);
          bool r = false;
          switch (o.getPredicate()) {
          case arith::CmpIPredicate::eq: r = ua == ub; break;
          case arith::CmpIPredicate::ne: r = ua != ub; break;
          case arith::CmpIPredicate::slt: r = sa < sb; break;
          case arith::CmpIPredicate::sle: r = sa <= sb; break;
          case arith::CmpIPredicate::sgt: r = sa > sb; break;
          case arith::CmpIPredicate::sge: r = sa >= sb; break;
          case arith::CmpIPredicate::ult: r = ua < ub; break;
          case arith::CmpIPredicate::ule: r = ua <= ub; break;
          case arith::CmpIPredicate::ugt: r = ua > ub; break;
          case arith::CmpIPredicate::uge: r = ua >= ub; break;
          }
          out.elems.push_back({false, r ? 1ULL : 0ULL});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<arith::CmpFOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getLhs()]);
        const auto &b = std::get<CTensor>(ec.env[o.getRhs()]);
        auto fmf = o.getFastmath();
        CTensor out{a.shape, getElemType(o.getType()), {}};
        for (size_t i = 0; i < a.elems.size(); ++i) {
          if (a.elems[i].poison || b.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
          llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
          if (fmfViol(fmf, fa) || fmfViol(fmf, fb)) { out.elems.push_back({true, 0}); continue; }
          auto cmp = fa.compare(fb);
          bool uno = (cmp == llvm::APFloat::cmpUnordered);
          bool eq = (cmp == llvm::APFloat::cmpEqual);
          bool lt = (cmp == llvm::APFloat::cmpLessThan);
          bool gt = (cmp == llvm::APFloat::cmpGreaterThan);
          bool r = false;
          switch (o.getPredicate()) {
          case arith::CmpFPredicate::AlwaysFalse: r = false; break;
          case arith::CmpFPredicate::AlwaysTrue: r = true; break;
          case arith::CmpFPredicate::ORD: r = !uno; break;
          case arith::CmpFPredicate::UNO: r = uno; break;
          case arith::CmpFPredicate::OEQ: r = eq; break;
          case arith::CmpFPredicate::OGT: r = gt; break;
          case arith::CmpFPredicate::OGE: r = gt || eq; break;
          case arith::CmpFPredicate::OLT: r = lt; break;
          case arith::CmpFPredicate::OLE: r = lt || eq; break;
          case arith::CmpFPredicate::ONE: r = !uno && !eq; break;
          case arith::CmpFPredicate::UEQ: r = uno || eq; break;
          case arith::CmpFPredicate::UGT: r = uno || gt; break;
          case arith::CmpFPredicate::UGE: r = uno || gt || eq; break;
          case arith::CmpFPredicate::ULT: r = uno || lt; break;
          case arith::CmpFPredicate::ULE: r = uno || lt || eq; break;
          case arith::CmpFPredicate::UNE: r = uno || !eq; break;
          }
          out.elems.push_back({false, r ? 1ULL : 0ULL});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<arith::SelectOp>([&](auto o) {
        const auto &c = std::get<CTensor>(ec.env[o.getCondition()]);
        const auto &t = std::get<CTensor>(ec.env[o.getTrueValue()]);
        const auto &f = std::get<CTensor>(ec.env[o.getFalseValue()]);
        CTensor out{t.shape, t.elemTy, {}};
        for (size_t i = 0; i < t.elems.size(); ++i) {
          const CElem &ecv = (c.elems.size() == 1) ? c.elems[0] : c.elems[i];
          out.elems.push_back(ecv.poison ? CElem{true, 0} : ((ecv.bits & 1) ? t.elems[i] : f.elems[i]));
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
            arith::IndexCastOp, arith::IndexCastUIOp>([&](Operation *) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        unsigned sbw = mlirScalarBitWidth(a.elemTy), dbw = mlirScalarBitWidth(dstEt);
        bool isU = isa<arith::ExtUIOp, arith::IndexCastUIOp>(op);
        bool nneg = isa<arith::ExtUIOp>(op) && cast<arith::ExtUIOp>(op).getNonNeg();
        bool truncNsw = false, truncNuw = false;
        if (auto to = dyn_cast<arith::TruncIOp>(op)) {
          auto fl = to.getOverflowFlags();
          truncNsw = arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw);
          truncNuw = arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw);
        }
        CTensor out{a.shape, dstEt, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          uint64_t srcU = maskU(e.bits, sbw);
          if (nneg && toS(srcU, sbw) < 0) { out.elems.push_back({true, 0}); continue; }
          if (dbw < sbw) {
            uint64_t v = maskU(srcU, dbw);
            if (truncNuw && v != srcU) { out.elems.push_back({true, 0}); continue; }
            if (truncNsw && maskU(static_cast<uint64_t>(toS(v, dbw)), sbw) != srcU) { out.elems.push_back({true, 0}); continue; }
            out.elems.push_back({false, v});
          } else {
            uint64_t v = (dbw > sbw) ? (isU ? srcU : maskU(static_cast<uint64_t>(toS(srcU, sbw)), dbw)) : srcU;
            out.elems.push_back({false, v});
          }
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<arith::BitcastOp>([&](auto) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        Type rty = op.getResult(0).getType(), dstEt = getElemType(rty);
        unsigned dbw = mlirScalarBitWidth(dstEt);
        CTensor out{getShapeVec(rty), dstEt, {}};
        for (const auto &e : a.elems)
          out.elems.push_back(e.poison ? CElem{true, 0} : CElem{false, maskU(e.bits, dbw)});
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<arith::ExtFOp, arith::TruncFOp>([&](Operation *) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        arith::FastMathFlags fmf = arith::FastMathFlags::none;
        if (auto eo = dyn_cast<arith::ExtFOp>(op)) fmf = eo.getFastmath().value_or(arith::FastMathFlags::none);
        else if (auto to = dyn_cast<arith::TruncFOp>(op)) fmf = to.getFastmath().value_or(arith::FastMathFlags::none);
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        CTensor out{a.shape, dstEt, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat orig = toAPF(e.bits, a.elemTy), f = orig;
          bool loses = false;
          f.convert(fpSem(dstEt), llvm::APFloat::rmNearestTiesToEven, &loses);
          out.elems.push_back((fmfViol(fmf, orig) || fmfViol(fmf, f))
                                  ? CElem{true, 0}
                                  : CElem{false, fromAPFCanon(f), hasNsz && f.isZero()});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<arith::SIToFPOp, arith::UIToFPOp>([&](Operation *) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        unsigned sbw = mlirScalarBitWidth(a.elemTy);
        bool isS = isa<arith::SIToFPOp>(op);
        bool nneg = isa<arith::UIToFPOp>(op) && cast<arith::UIToFPOp>(op).getNonNeg();
        CTensor out{a.shape, dstEt, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          if (nneg && toS(maskU(e.bits, sbw), sbw) < 0) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat f(fpSem(dstEt));
          f.convertFromAPInt(llvm::APInt(sbw, e.bits), isS, llvm::APFloat::rmNearestTiesToEven);
          out.elems.push_back({false, fromAPF(f)});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<arith::FPToSIOp, arith::FPToUIOp>([&](Operation *) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        unsigned dbw = mlirScalarBitWidth(dstEt);
        bool isS = isa<arith::FPToSIOp>(op);
        CTensor out{a.shape, dstEt, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat f = toAPF(e.bits, a.elemTy);
          if (f.isNaN() || f.isInfinity()) { out.elems.push_back({true, 0}); continue; }
          llvm::APSInt res(dbw, !isS);
          bool isExact = false;
          auto status = f.convertToInteger(res, llvm::APFloat::rmTowardZero, &isExact);
          if (status & llvm::APFloat::opInvalidOp) { out.elems.push_back({true, 0}); continue; }
          out.elems.push_back({false, maskU(res.getZExtValue(), dbw)});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Default([](Operation *) -> std::optional<bool> { return std::nullopt; });
}

} // namespace veriton
