#include "SemanticsDetail.h"

#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

namespace veriton {

std::optional<bool> execMathOp(Operation &op, ExecContext &ec) {
  Z3Ctx &ctx = ec.ctx();

  return llvm::TypeSwitch<Operation *, std::optional<bool>>(&op)
      .Case<math::AbsIOp>([&](auto) {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        unsigned bw = mlirScalarBitWidth(a.elemType);
        Z3Expr z = ctx.bvVal(0, bw);
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          return Elem{ctx.ite(e.val.bvslt(z), e.val.bvneg(), e.val), e.np};
        });
        ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
        return true;
      })
      .Case<math::AbsFOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getOperand()]);
        auto fmf = o.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          Z3Expr r = e.val.fpAbs();
          Z3Expr np = e.np;
          ec.checkFMF1(op, fmf, e.val, r, np);
          std::optional<Z3Expr> rb;
          if (e.rawBits) {
            unsigned bw = e.rawBits->bvSize();
            rb = ctx.bvVal(0, 1).concat(e.rawBits->extract(bw - 2, 0));
          }
          std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
          return Elem{r, np, rb, az};
        });
        ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
        return true;
      })
      .Case<math::FmaOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getA()]);
        const auto &b = std::get<TensorVal>(ec.env[o.getB()]);
        const auto &c = std::get<TensorVal>(ec.env[o.getC()]);
        auto fmf = o.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        Z3Expr rm = ctx.rne();
        if (auto rmode = o.getRoundingmode()) {
          switch (*rmode) {
          case arith::RoundingMode::toward_zero: rm = ctx.rtz(); break;
          case arith::RoundingMode::downward: rm = ctx.rtn(); break;
          case arith::RoundingMode::upward: rm = ctx.rtp(); break;
          case arith::RoundingMode::to_nearest_away: rm = ctx.rna(); break;
          default: rm = ctx.rne(); break;
          }
        }
        auto elems = mapTernaryElems(a.elems, b.elems, c.elems, false,
                                     [&](const Elem &ea, const Elem &eb, const Elem &ecv) {
          Z3Expr r = ctx.fpFMA(rm, ea.val, eb.val, ecv.val);
          Z3Expr np = ea.np.land(eb.np).land(ecv.np);
          ec.checkFMF3(op, fmf, ea.val, eb.val, ecv.val, r, np);
          std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
          return Elem{r, np, std::nullopt, az};
        });
        ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
        return true;
      })
      .Case<math::SqrtOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getOperand()]);
        auto fmf = o.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          Z3Expr r = ctx.fpSqrt(ctx.rne(), e.val);
          Z3Expr np = e.np;
          ec.checkFMF1(op, fmf, e.val, r, np);
          std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
          return Elem{r, np, std::nullopt, az};
        });
        ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
        return true;
      })
      .Case<math::FloorOp, math::CeilOp, math::TruncOp, math::RoundOp, math::RoundEvenOp>(
          [&](Operation *) {
            const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
            arith::FastMathFlags fmf = arith::FastMathFlags::none;
            if (auto fo = dyn_cast<math::FloorOp>(op)) fmf = fo.getFastmath();
            else if (auto co = dyn_cast<math::CeilOp>(op)) fmf = co.getFastmath();
            else if (auto to = dyn_cast<math::TruncOp>(op)) fmf = to.getFastmath();
            else if (auto ro = dyn_cast<math::RoundOp>(op)) fmf = ro.getFastmath();
            else if (auto reo = dyn_cast<math::RoundEvenOp>(op)) fmf = reo.getFastmath();
            bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
            Z3Expr rm = isa<math::FloorOp>(op) ? ctx.rtn()
                        : isa<math::CeilOp>(op) ? ctx.rtp()
                        : isa<math::TruncOp>(op) ? ctx.rtz()
                        : isa<math::RoundOp>(op) ? ctx.rna()
                        : ctx.rne();
            auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
              Z3Expr r = ctx.fpRoundToIntegral(rm, e.val);
              Z3Expr np = e.np;
              ec.checkFMF1(op, fmf, e.val, r, np);
              std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
              return Elem{r, np, std::nullopt, az};
            });
            ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
            return true;
          })
      .Case<math::CopySignOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getLhs()]);
        const auto &b = std::get<TensorVal>(ec.env[o.getRhs()]);
        auto fmf = o.getFastmath();
        bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
        auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
          Z3Expr r = ctx.ite(eb.val.fpIsNeg(), ea.val.fpAbs().fpNeg(), ea.val.fpAbs());
          Z3Expr np = ea.np.land(eb.np);
          ec.checkFMF2(op, fmf, ea.val, eb.val, r, np);
          std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
          return Elem{r, np, std::nullopt, az};
        });
        ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
        return true;
      })
      .Case<math::CountLeadingZerosOp, math::CountTrailingZerosOp, math::CtPopOp>([&](Operation *) {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        unsigned bw = mlirScalarBitWidth(a.elemType);
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          Z3Expr v = ctx.bvVal(0, bw);
          if (isa<math::CtPopOp>(op)) {
            for (unsigned k = 0; k < bw; ++k)
              v = v.bvadd(e.val.extract(k, k).zext(bw - 1));
          } else if (isa<math::CountLeadingZerosOp>(op)) {
            v = ctx.bvVal(bw, bw);
            for (unsigned k = 0; k < bw; ++k)
              v = ctx.ite(e.val.extract(k, k).eq(ctx.bvVal(1, 1)), ctx.bvVal(bw - 1 - k, bw), v);
          } else {
            v = ctx.bvVal(bw, bw);
            for (int k = static_cast<int>(bw) - 1; k >= 0; --k)
              v = ctx.ite(e.val.extract(k, k).eq(ctx.bvVal(1, 1)), ctx.bvVal(k, bw), v);
          }
          return Elem{v, e.np};
        });
        ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
        return true;
      })
      .Case<math::ExpOp, math::Exp2Op, math::LogOp, math::Log2Op, math::SinOp,
            math::CosOp, math::RsqrtOp, math::ErfOp, math::TanhOp>([&](Operation *) -> bool {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        auto sIn = mlirScalarToZ3Sort(ctx, a.elemType);
        auto sOut = mlirScalarToZ3Sort(ctx, dstEt);
        if (!sIn || !sOut) {
          ec.st.errorMsg = "Unsupported math unary sort";
          return false;
        }
        auto uf = ec.st.shared().getUF(op.getName().getStringRef().str(), {*sIn}, *sOut);
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          return Elem{ctx.mkApp(uf, {e.val}), e.np};
        });
        ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
        return true;
      })
      .Default([](Operation *) -> std::optional<bool> { return std::nullopt; });
}

} // namespace veriton
