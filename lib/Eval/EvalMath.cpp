#include "EvalDetail.h"

#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cmath>

using namespace mlir;

namespace veriton {

std::optional<bool> execEvalMathOp(Operation &op, EvalContext &ec) {
  return llvm::TypeSwitch<Operation *, std::optional<bool>>(&op)
      .Case<math::AbsIOp>([&](auto) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        unsigned bw = mlirScalarBitWidth(a.elemTy);
        CTensor out{a.shape, a.elemTy, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          int64_t s = toS(e.bits, bw);
          out.elems.push_back({false, maskU(s < 0 ? static_cast<uint64_t>(-s) : e.bits, bw)});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<math::AbsFOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getOperand()]);
        auto fmf = o.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        CTensor out{a.shape, a.elemTy, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat fa = toAPF(e.bits, a.elemTy), fr = llvm::abs(fa);
          out.elems.push_back((fmfViol(fmf, fa) || fmfViol(fmf, fr))
                                  ? CElem{true, 0}
                                  : CElem{false, fromAPF(fr), hasNsz && fr.isZero()});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<math::FmaOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getA()]);
        const auto &b = std::get<CTensor>(ec.env[o.getB()]);
        const auto &c = std::get<CTensor>(ec.env[o.getC()]);
        auto fmf = o.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        auto rm = llvm::APFloat::rmNearestTiesToEven;
        if (auto rmode = o.getRoundingmode()) {
          switch (*rmode) {
          case arith::RoundingMode::toward_zero: rm = llvm::APFloat::rmTowardZero; break;
          case arith::RoundingMode::downward: rm = llvm::APFloat::rmTowardNegative; break;
          case arith::RoundingMode::upward: rm = llvm::APFloat::rmTowardPositive; break;
          case arith::RoundingMode::to_nearest_away: rm = llvm::APFloat::rmNearestTiesToAway; break;
          default: rm = llvm::APFloat::rmNearestTiesToEven; break;
          }
        }
        CTensor out{a.shape, a.elemTy, {}};
        for (size_t i = 0; i < a.elems.size(); ++i) {
          if (a.elems[i].poison || b.elems[i].poison || c.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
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
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<math::FloorOp, math::CeilOp, math::TruncOp, math::RoundOp, math::RoundEvenOp>([&](Operation *) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        arith::FastMathFlags fmf = arith::FastMathFlags::none;
        if (auto fo = dyn_cast<math::FloorOp>(op)) fmf = fo.getFastmath();
        else if (auto co = dyn_cast<math::CeilOp>(op)) fmf = co.getFastmath();
        else if (auto to = dyn_cast<math::TruncOp>(op)) fmf = to.getFastmath();
        else if (auto ro = dyn_cast<math::RoundOp>(op)) fmf = ro.getFastmath();
        else if (auto reo = dyn_cast<math::RoundEvenOp>(op)) fmf = reo.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        auto rm = isa<math::FloorOp>(op) ? llvm::APFloat::rmTowardNegative
                  : isa<math::CeilOp>(op) ? llvm::APFloat::rmTowardPositive
                  : isa<math::TruncOp>(op) ? llvm::APFloat::rmTowardZero
                  : isa<math::RoundOp>(op) ? llvm::APFloat::rmNearestTiesToAway
                  : llvm::APFloat::rmNearestTiesToEven;
        CTensor out{a.shape, a.elemTy, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat orig = toAPF(e.bits, a.elemTy), f = orig;
          f.roundToIntegral(rm);
          if (fmfViol(fmf, orig) || fmfViol(fmf, f))
            out.elems.push_back({true, 0});
          else
            out.elems.push_back({false, fromAPFCanon(f), hasNsz && f.isZero()});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<math::CopySignOp>([&](auto o) {
        const auto &a = std::get<CTensor>(ec.env[o.getLhs()]);
        const auto &b = std::get<CTensor>(ec.env[o.getRhs()]);
        auto fmf = o.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        CTensor out{a.shape, a.elemTy, {}};
        for (size_t i = 0; i < a.elems.size(); ++i) {
          if (a.elems[i].poison || b.elems[i].poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
          llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
          llvm::APFloat fr = fa;
          fr.copySign(fb);
          if (fmfViol(fmf, fa) || fmfViol(fmf, fb) || fmfViol(fmf, fr))
            out.elems.push_back({true, 0});
          else
            out.elems.push_back({false, fromAPF(fr), hasNsz && fr.isZero()});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<math::CountLeadingZerosOp, math::CountTrailingZerosOp, math::CtPopOp>([&](Operation *) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        unsigned bw = mlirScalarBitWidth(a.elemTy);
        CTensor out{a.shape, a.elemTy, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APInt ap(bw, e.bits);
          unsigned r = isa<math::CtPopOp>(op) ? ap.popcount()
                       : isa<math::CountLeadingZerosOp>(op) ? ap.countl_zero()
                       : ap.countr_zero();
          out.elems.push_back({false, maskU(r, bw)});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Case<math::SqrtOp, math::ExpOp, math::Exp2Op, math::LogOp, math::Log2Op,
            math::SinOp, math::CosOp, math::RsqrtOp, math::ErfOp, math::TanhOp>([&](Operation *) {
        const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        arith::FastMathFlags fmf = arith::FastMathFlags::none;
        if (auto so = dyn_cast<math::SqrtOp>(op))
          fmf = so.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        CTensor out{a.shape, dstEt, {}};
        for (const auto &e : a.elems) {
          if (e.poison) { out.elems.push_back({true, 0}); continue; }
          llvm::APFloat orig = toAPF(e.bits, a.elemTy);
          llvm::APFloat fr(0.0);
          if (isa<math::SqrtOp>(op) && isa<Float32Type>(dstEt) && isa<Float32Type>(a.elemTy)) {
            fr = llvm::APFloat(std::sqrt(orig.convertToFloat()));
          } else {
            llvm::APFloat fa = orig;
            bool loses = false;
            fa.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &loses);
            double d = fa.convertToDouble();
            double r = isa<math::SqrtOp>(op) ? std::sqrt(d)
                       : isa<math::ExpOp>(op) ? std::exp(d)
                       : isa<math::Exp2Op>(op) ? std::exp2(d)
                       : isa<math::LogOp>(op) ? std::log(d)
                       : isa<math::Log2Op>(op) ? std::log2(d)
                       : isa<math::SinOp>(op) ? std::sin(d)
                       : isa<math::CosOp>(op) ? std::cos(d)
                       : isa<math::RsqrtOp>(op) ? (1.0 / std::sqrt(d))
                       : isa<math::ErfOp>(op) ? std::erf(d)
                       : std::tanh(d);
            fr = llvm::APFloat(r);
            fr.convert(fpSem(dstEt), llvm::APFloat::rmNearestTiesToEven, &loses);
          }
          if (fmfViol(fmf, orig) || fmfViol(fmf, fr))
            out.elems.push_back({true, 0});
          else
            out.elems.push_back({false, fromAPFCanon(fr), hasNsz && fr.isZero()});
        }
        ec.setR(op, 0, std::move(out));
        return true;
      })
      .Default([](Operation *) -> std::optional<bool> { return std::nullopt; });
}

} // namespace veriton
