#include "../EvalRegistry.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

using namespace mlir;

namespace veriton {

template <> struct OpEval<arith::ConstantOp> {
  static bool eval(arith::ConstantOp o, EvalContext &ec) {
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
        uint64_t b = isa<FloatType>(ety) ? fromAPF(da.getSplatValue<llvm::APFloat>())
                                         : maskU(da.getSplatValue<llvm::APInt>().getZExtValue(),
                                                 mlirScalarBitWidth(ety));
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
    ec.setR(*o, 0, std::move(tv));
    return true;
  }
};

template <> struct OpEval<ub::PoisonOp> {
  static bool eval(ub::PoisonOp o, EvalContext &ec) {
    Type rty = o.getType();
    if (auto tdTy = dyn_cast<triton::TensorDescType>(rty)) {
      auto blockShape = getShapeVec(tdTy.getBlockType());
      size_t rank = blockShape.size();
      ec.setR(*o, 0,
              CTensorDesc{{true, 0},
                          std::vector<CElem>(rank, {true, 0}),
                          std::vector<CElem>(rank, {true, 0}),
                          blockShape,
                          getElemType(tdTy.getBlockType()),
                          false});
      return true;
    }
    if (auto bdTy = dyn_cast<triton::amdgpu::BufferDescType>(rty)) {
      ec.setR(*o, 0, CBufferDesc{{true, 0}, {true, 0}, bdTy.getElementType()});
      return true;
    }
    if (isa<triton::gpu::AsyncTokenType>(rty)) {
      ec.setR(*o, 0, CToken{});
      return true;
    }
    if (isa<triton::gpu::MemDescType>(rty) || !isSupportedEvalType(rty)) {
      ec.st.err = "Unsupported ub.poison type";
      return false;
    }
    auto sh = getShapeVec(rty);
    ec.setR(*o, 0,
            CTensor{sh, getElemType(rty), std::vector<CElem>(numelFromShape(sh), {true, 0})});
    return true;
  }
};

template <> struct OpEval<arith::AddIOp> {
  static bool eval(arith::AddIOp o, EvalContext &ec) {
    bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
    bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
    return ec.runIntBin(*o, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
      llvm::APInt ax(bw, x), ay(bw, y);
      bool ovS = false, ovU = false;
      llvm::APInt r = ax.sadd_ov(ay, ovS);
      (void)ax.uadd_ov(ay, ovU);
      if ((nsw && ovS) || (nuw && ovU))
        return {true, 0};
      return {false, r.getZExtValue()};
    });
  }
};

template <> struct OpEval<arith::SubIOp> {
  static bool eval(arith::SubIOp o, EvalContext &ec) {
    bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
    bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
    return ec.runIntBin(*o, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
      llvm::APInt ax(bw, x), ay(bw, y);
      bool ovS = false, ovU = false;
      llvm::APInt r = ax.ssub_ov(ay, ovS);
      (void)ax.usub_ov(ay, ovU);
      if ((nsw && ovS) || (nuw && ovU))
        return {true, 0};
      return {false, r.getZExtValue()};
    });
  }
};

template <> struct OpEval<arith::MulIOp> {
  static bool eval(arith::MulIOp o, EvalContext &ec) {
    bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
    bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
    return ec.runIntBin(*o, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
      llvm::APInt ax(bw, x), ay(bw, y);
      bool ovS = false, ovU = false;
      llvm::APInt r = ax.smul_ov(ay, ovS);
      (void)ax.umul_ov(ay, ovU);
      if ((nsw && ovS) || (nuw && ovU))
        return {true, 0};
      return {false, r.getZExtValue()};
    });
  }
};

template <> struct OpEval<arith::DivSIOp> {
  static bool eval(arith::DivSIOp o, EvalContext &ec) {
    bool exact = o.getIsExact();
    return ec.runIntBin(
        *o,
        [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          llvm::APInt ax(bw, x), ay(bw, y);
          if (ay.isZero() || (ax.isMinSignedValue() && ay.isAllOnes())) {
            ec.st.setUB("signed division UB");
            return {true, 0};
          }
          llvm::APInt q = ax.sdiv(ay), r = ax.srem(ay);
          return {exact && !r.isZero(), q.getZExtValue()};
        },
        EvalContext::DivUBKind::Signed);
  }
};

template <> struct OpEval<arith::RemSIOp> {
  static bool eval(arith::RemSIOp o, EvalContext &ec) {
    return ec.runIntBin(
        *o,
        [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          llvm::APInt ax(bw, x), ay(bw, y);
          if (ay.isZero() || (ax.isMinSignedValue() && ay.isAllOnes())) {
            ec.st.setUB("signed division UB");
            return {true, 0};
          }
          return {false, ax.srem(ay).getZExtValue()};
        },
        EvalContext::DivUBKind::Signed);
  }
};

template <> struct OpEval<arith::CeilDivSIOp> {
  static bool eval(arith::CeilDivSIOp o, EvalContext &ec) {
    return ec.runIntBin(
        *o,
        [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          llvm::APInt ax(bw, x), ay(bw, y);
          if (ay.isZero() || (ax.isMinSignedValue() && ay.isAllOnes())) {
            ec.st.setUB("signed division UB");
            return {true, 0};
          }
          llvm::APInt q = ax.sdiv(ay), r = ax.srem(ay);
          if (!r.isZero() && (ax.isNonNegative() == ay.isNonNegative()))
            q += 1;
          return {false, q.getZExtValue()};
        },
        EvalContext::DivUBKind::Signed);
  }
};

template <> struct OpEval<arith::FloorDivSIOp> {
  static bool eval(arith::FloorDivSIOp o, EvalContext &ec) {
    return ec.runIntBin(
        *o,
        [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          llvm::APInt ax(bw, x), ay(bw, y);
          if (ay.isZero() || (ax.isMinSignedValue() && ay.isAllOnes())) {
            ec.st.setUB("signed division UB");
            return {true, 0};
          }
          llvm::APInt q = ax.sdiv(ay), r = ax.srem(ay);
          if (!r.isZero() && (ax.isNonNegative() != ay.isNonNegative()))
            q -= 1;
          return {false, q.getZExtValue()};
        },
        EvalContext::DivUBKind::Signed);
  }
};

template <> struct OpEval<arith::DivUIOp> {
  static bool eval(arith::DivUIOp o, EvalContext &ec) {
    bool exact = o.getIsExact();
    return ec.runIntBin(
        *o,
        [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          if (y == 0) {
            ec.st.setUB("unsigned division by zero");
            return {true, 0};
          }
          llvm::APInt ax(bw, x), ay(bw, y);
          return {exact && !ax.urem(ay).isZero(), ax.udiv(ay).getZExtValue()};
        },
        EvalContext::DivUBKind::Unsigned);
  }
};

template <> struct OpEval<arith::RemUIOp> {
  static bool eval(arith::RemUIOp o, EvalContext &ec) {
    return ec.runIntBin(
        *o,
        [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          if (y == 0) {
            ec.st.setUB("unsigned division by zero");
            return {true, 0};
          }
          return {false, llvm::APInt(bw, x).urem(llvm::APInt(bw, y)).getZExtValue()};
        },
        EvalContext::DivUBKind::Unsigned);
  }
};

template <> struct OpEval<arith::CeilDivUIOp> {
  static bool eval(arith::CeilDivUIOp o, EvalContext &ec) {
    return ec.runIntBin(
        *o,
        [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
          if (y == 0) {
            ec.st.setUB("unsigned division by zero");
            return {true, 0};
          }
          llvm::APInt ax(bw, x), ay(bw, y);
          llvm::APInt q = ax.udiv(ay), r = ax.urem(ay);
          if (!r.isZero())
            q += 1;
          return {false, q.getZExtValue()};
        },
        EvalContext::DivUBKind::Unsigned);
  }
};

template <> struct OpEval<arith::AndIOp> {
  static bool eval(arith::AndIOp o, EvalContext &ec) {
    return ec.runIntBin(*o, [](uint64_t x, uint64_t y, unsigned) { return CElem{false, x & y}; });
  }
};

template <> struct OpEval<arith::OrIOp> {
  static bool eval(arith::OrIOp o, EvalContext &ec) {
    return ec.runIntBin(*o, [](uint64_t x, uint64_t y, unsigned) { return CElem{false, x | y}; });
  }
};

template <> struct OpEval<arith::XOrIOp> {
  static bool eval(arith::XOrIOp o, EvalContext &ec) {
    return ec.runIntBin(*o, [](uint64_t x, uint64_t y, unsigned) { return CElem{false, x ^ y}; });
  }
};

template <> struct OpEval<arith::ShLIOp> {
  static bool eval(arith::ShLIOp o, EvalContext &ec) {
    bool nsw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nsw);
    bool nuw = arith::bitEnumContainsAny(o.getOverflowFlags(), arith::IntegerOverflowFlags::nuw);
    return ec.runIntBin(*o, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
      if (y >= bw)
        return {true, 0};
      llvm::APInt ax(bw, x), ay(bw, y), r = ax.shl(ay);
      if ((nsw && r.ashr(ay) != ax) || (nuw && r.lshr(ay) != ax))
        return {true, 0};
      return {false, r.getZExtValue()};
    });
  }
};

template <> struct OpEval<arith::ShRSIOp> {
  static bool eval(arith::ShRSIOp o, EvalContext &ec) {
    bool exact = o.getIsExact();
    return ec.runIntBin(*o, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
      if (y >= bw)
        return {true, 0};
      llvm::APInt ax(bw, x), r = ax.ashr(y);
      return {exact && r.shl(y) != ax, r.getZExtValue()};
    });
  }
};

template <> struct OpEval<arith::ShRUIOp> {
  static bool eval(arith::ShRUIOp o, EvalContext &ec) {
    bool exact = o.getIsExact();
    return ec.runIntBin(*o, [&](uint64_t x, uint64_t y, unsigned bw) -> CElem {
      if (y >= bw)
        return {true, 0};
      llvm::APInt ax(bw, x), r = ax.lshr(y);
      return {exact && r.shl(y) != ax, r.getZExtValue()};
    });
  }
};

template <> struct OpEval<arith::MinSIOp> {
  static bool eval(arith::MinSIOp o, EvalContext &ec) {
    return ec.runIntBin(*o, [](uint64_t x, uint64_t y, unsigned bw) {
      return CElem{false, toS(x, bw) < toS(y, bw) ? x : y};
    });
  }
};

template <> struct OpEval<arith::MaxSIOp> {
  static bool eval(arith::MaxSIOp o, EvalContext &ec) {
    return ec.runIntBin(*o, [](uint64_t x, uint64_t y, unsigned bw) {
      return CElem{false, toS(x, bw) > toS(y, bw) ? x : y};
    });
  }
};

template <> struct OpEval<arith::MinUIOp> {
  static bool eval(arith::MinUIOp o, EvalContext &ec) {
    return ec.runIntBin(
        *o, [](uint64_t x, uint64_t y, unsigned) { return CElem{false, x < y ? x : y}; });
  }
};

template <> struct OpEval<arith::MaxUIOp> {
  static bool eval(arith::MaxUIOp o, EvalContext &ec) {
    return ec.runIntBin(
        *o, [](uint64_t x, uint64_t y, unsigned) { return CElem{false, x > y ? x : y}; });
  }
};

template <> struct OpEval<arith::CmpIOp> {
  static bool eval(arith::CmpIOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getLhs()]);
    const auto &b = std::get<CTensor>(ec.env[o.getRhs()]);
    unsigned bw = mlirScalarBitWidth(a.elemTy);
    CTensor out{a.shape, getElemType(o.getType()), {}};
    for (size_t i = 0; i < a.elems.size(); ++i) {
      if (a.elems[i].poison || b.elems[i].poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      uint64_t ua = maskU(a.elems[i].bits, bw), ub = maskU(b.elems[i].bits, bw);
      int64_t sa = toS(ua, bw), sb = toS(ub, bw);
      bool r = false;
      switch (o.getPredicate()) {
      case arith::CmpIPredicate::eq:
        r = ua == ub;
        break;
      case arith::CmpIPredicate::ne:
        r = ua != ub;
        break;
      case arith::CmpIPredicate::slt:
        r = sa < sb;
        break;
      case arith::CmpIPredicate::sle:
        r = sa <= sb;
        break;
      case arith::CmpIPredicate::sgt:
        r = sa > sb;
        break;
      case arith::CmpIPredicate::sge:
        r = sa >= sb;
        break;
      case arith::CmpIPredicate::ult:
        r = ua < ub;
        break;
      case arith::CmpIPredicate::ule:
        r = ua <= ub;
        break;
      case arith::CmpIPredicate::ugt:
        r = ua > ub;
        break;
      case arith::CmpIPredicate::uge:
        r = ua >= ub;
        break;
      }
      out.elems.push_back({false, r ? 1ULL : 0ULL});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<arith::SelectOp> {
  static bool eval(arith::SelectOp o, EvalContext &ec) {
    if (!std::holds_alternative<CTensor>(ec.env[o.getTrueValue()]) ||
        !std::holds_alternative<CTensor>(ec.env[o.getFalseValue()])) {
      ec.st.err = "Unsupported arith.select on non-tensor value";
      return false;
    }
    const auto &c = std::get<CTensor>(ec.env[o.getCondition()]);
    const auto &t = std::get<CTensor>(ec.env[o.getTrueValue()]);
    const auto &f = std::get<CTensor>(ec.env[o.getFalseValue()]);
    CTensor out{t.shape, t.elemTy, {}};
    for (size_t i = 0; i < t.elems.size(); ++i) {
      const CElem &ecv = (c.elems.size() == 1) ? c.elems[0] : c.elems[i];
      out.elems.push_back(ecv.poison ? CElem{true, 0} : ((ecv.bits & 1) ? t.elems[i] : f.elems[i]));
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

void registerArithIntEvalOps(EvalOpRegistry &reg) {
  reg.add<arith::ConstantOp>();
  reg.add<ub::PoisonOp>();
  reg.add<arith::AddIOp>();
  reg.add<arith::SubIOp>();
  reg.add<arith::MulIOp>();
  reg.add<arith::DivSIOp>();
  reg.add<arith::RemSIOp>();
  reg.add<arith::CeilDivSIOp>();
  reg.add<arith::FloorDivSIOp>();
  reg.add<arith::DivUIOp>();
  reg.add<arith::RemUIOp>();
  reg.add<arith::CeilDivUIOp>();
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
