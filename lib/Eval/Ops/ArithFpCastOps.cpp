#include "../EvalRegistry.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/APSInt.h"

using namespace mlir;

namespace veriton {

namespace {

static bool evalIntWidthCast(Operation &op, EvalContext &ec, bool isU, bool nneg = false,
                             bool truncNsw = false, bool truncNuw = false) {
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  unsigned sbw = mlirScalarBitWidth(a.elemTy), dbw = mlirScalarBitWidth(dstEt);
  CTensor out{a.shape, dstEt, {}};
  for (const auto &e : a.elems) {
    if (e.poison) {
      out.elems.push_back({true, 0});
      continue;
    }
    uint64_t srcU = maskU(e.bits, sbw);
    if (nneg && toS(srcU, sbw) < 0) {
      out.elems.push_back({true, 0});
      continue;
    }
    if (dbw < sbw) {
      uint64_t v = maskU(srcU, dbw);
      if (truncNuw && v != srcU) {
        out.elems.push_back({true, 0});
        continue;
      }
      if (truncNsw && maskU(static_cast<uint64_t>(toS(v, dbw)), sbw) != srcU) {
        out.elems.push_back({true, 0});
        continue;
      }
      out.elems.push_back({false, v});
    } else {
      uint64_t v =
          (dbw > sbw) ? (isU ? srcU : maskU(static_cast<uint64_t>(toS(srcU, sbw)), dbw)) : srcU;
      out.elems.push_back({false, v});
    }
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

static bool evalFPWidthCast(Operation &op, EvalContext &ec, arith::FastMathFlags fmf,
                            std::optional<arith::RoundingMode> rmode = std::nullopt) {
  if (hasApproxFMF(fmf))
    ec.st.approxHit = true;
  auto rm = llvm::APFloat::rmNearestTiesToEven;
  if (rmode) {
    switch (*rmode) {
    case arith::RoundingMode::toward_zero:
      rm = llvm::APFloat::rmTowardZero;
      break;
    case arith::RoundingMode::downward:
      rm = llvm::APFloat::rmTowardNegative;
      break;
    case arith::RoundingMode::upward:
      rm = llvm::APFloat::rmTowardPositive;
      break;
    case arith::RoundingMode::to_nearest_away:
      rm = llvm::APFloat::rmNearestTiesToAway;
      break;
    default:
      rm = llvm::APFloat::rmNearestTiesToEven;
      break;
    }
  }
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
  CTensor out{a.shape, dstEt, {}};
  for (const auto &e : a.elems) {
    if (e.poison) {
      out.elems.push_back({true, 0});
      continue;
    }
    llvm::APFloat orig = toAPF(e.bits, a.elemTy), f = orig;
    bool loses = false;
    f.convert(fpSem(dstEt), rm, &loses);
    out.elems.push_back((fmfViol(fmf, orig) || fmfViol(fmf, f))
                            ? CElem{true, 0}
                            : CElem{false, fromAPFCanon(f), (hasNsz || e.anyZero) && f.isZero()});
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

static bool evalIntToFP(Operation &op, EvalContext &ec, bool isS, bool nneg = false) {
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  unsigned sbw = mlirScalarBitWidth(a.elemTy);
  CTensor out{a.shape, dstEt, {}};
  for (const auto &e : a.elems) {
    if (e.poison) {
      out.elems.push_back({true, 0});
      continue;
    }
    if (nneg && toS(maskU(e.bits, sbw), sbw) < 0) {
      out.elems.push_back({true, 0});
      continue;
    }
    llvm::APFloat f(fpSem(dstEt));
    f.convertFromAPInt(llvm::APInt(sbw, e.bits), isS, llvm::APFloat::rmNearestTiesToEven);
    out.elems.push_back({false, fromAPFCanon(f)});
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

static bool evalFPToInt(Operation &op, EvalContext &ec, bool isS) {
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  Type dstEt = getElemType(op.getResult(0).getType());
  unsigned dbw = mlirScalarBitWidth(dstEt);
  CTensor out{a.shape, dstEt, {}};
  for (const auto &e : a.elems) {
    if (e.poison) {
      out.elems.push_back({true, 0});
      continue;
    }
    llvm::APFloat f = toAPF(e.bits, a.elemTy);
    if (f.isNaN() || f.isInfinity()) {
      out.elems.push_back({true, 0});
      continue;
    }
    llvm::APSInt res(dbw, !isS);
    bool isExact = false;
    auto status = f.convertToInteger(res, llvm::APFloat::rmTowardZero, &isExact);
    if (status & llvm::APFloat::opInvalidOp) {
      out.elems.push_back({true, 0});
      continue;
    }
    out.elems.push_back({false, maskU(res.getZExtValue(), dbw)});
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

} // namespace

template <> struct OpEval<arith::AddFOp> {
  static bool eval(arith::AddFOp o, EvalContext &ec) {
    return ec.runFPBin(*o, o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) {
      a.add(b, llvm::APFloat::rmNearestTiesToEven);
      return a;
    });
  }
};
template <> struct OpEval<arith::SubFOp> {
  static bool eval(arith::SubFOp o, EvalContext &ec) {
    return ec.runFPBin(*o, o.getFastmath(), [](llvm::APFloat a, const llvm::APFloat &b) {
      a.subtract(b, llvm::APFloat::rmNearestTiesToEven);
      return a;
    });
  }
};
template <> struct OpEval<arith::MulFOp> {
  static bool eval(arith::MulFOp o, EvalContext &ec) {
    return ec.runFPBin(
        *o, o.getFastmath(),
        [](llvm::APFloat a, const llvm::APFloat &b) {
          a.multiply(b, llvm::APFloat::rmNearestTiesToEven);
          return a;
        },
        EvalContext::FPBinKind::Mul);
  }
};
template <> struct OpEval<arith::DivFOp> {
  static bool eval(arith::DivFOp o, EvalContext &ec) {
    return ec.runFPBin(
        *o, o.getFastmath(),
        [](llvm::APFloat a, const llvm::APFloat &b) {
          a.divide(b, llvm::APFloat::rmNearestTiesToEven);
          return a;
        },
        EvalContext::FPBinKind::Div);
  }
};
template <> struct OpEval<arith::RemFOp> {
  static bool eval(arith::RemFOp o, EvalContext &ec) {
    return ec.runFPBin(
        *o, o.getFastmath(),
        [](llvm::APFloat a, const llvm::APFloat &b) {
          a.mod(b);
          return a;
        },
        EvalContext::FPBinKind::Rem);
  }
};
template <> struct OpEval<arith::MinimumFOp> {
  static bool eval(arith::MinimumFOp o, EvalContext &ec) {
    return ec.runFPMinMax(
        *o, o.getFastmath(), /*isMin=*/true,
        [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::minimum(a, b); });
  }
};
template <> struct OpEval<arith::MaximumFOp> {
  static bool eval(arith::MaximumFOp o, EvalContext &ec) {
    return ec.runFPMinMax(
        *o, o.getFastmath(), /*isMin=*/false,
        [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::maximum(a, b); });
  }
};
template <> struct OpEval<arith::MinNumFOp> {
  static bool eval(arith::MinNumFOp o, EvalContext &ec) {
    return ec.runFPMinMax(
        *o, o.getFastmath(), /*isMin=*/true,
        [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::minimumnum(a, b); });
  }
};
template <> struct OpEval<arith::MaxNumFOp> {
  static bool eval(arith::MaxNumFOp o, EvalContext &ec) {
    return ec.runFPMinMax(
        *o, o.getFastmath(), /*isMin=*/false,
        [](const llvm::APFloat &a, const llvm::APFloat &b) { return llvm::maximumnum(a, b); });
  }
};

template <> struct OpEval<arith::NegFOp> {
  static bool eval(arith::NegFOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getOperand()]);
    auto fmf = o.getFastmath();
    if (hasApproxFMF(fmf))
      ec.st.approxHit = true;
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    CTensor out{a.shape, a.elemTy, {}};
    for (const auto &e : a.elems) {
      if (e.poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      llvm::APFloat fa = toAPF(e.bits, a.elemTy), fr = -fa;
      if (fmfViol(fmf, fa) || fmfViol(fmf, fr))
        out.elems.push_back({true, 0});
      else
        out.elems.push_back({false, fromAPF(fr), hasNsz ? fr.isZero() : e.anyZero});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<arith::CmpFOp> {
  static bool eval(arith::CmpFOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getLhs()]);
    const auto &b = std::get<CTensor>(ec.env[o.getRhs()]);
    auto fmf = o.getFastmath();
    if (hasApproxFMF(fmf))
      ec.st.approxHit = true;
    CTensor out{a.shape, getElemType(o.getType()), {}};
    for (size_t i = 0; i < a.elems.size(); ++i) {
      if (a.elems[i].poison || b.elems[i].poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      llvm::APFloat fa = toAPF(a.elems[i].bits, a.elemTy);
      llvm::APFloat fb = toAPF(b.elems[i].bits, a.elemTy);
      if (fmfViol(fmf, fa) || fmfViol(fmf, fb)) {
        out.elems.push_back({true, 0});
        continue;
      }
      auto cmp = fa.compare(fb);
      bool uno = (cmp == llvm::APFloat::cmpUnordered);
      bool eq = (cmp == llvm::APFloat::cmpEqual);
      bool lt = (cmp == llvm::APFloat::cmpLessThan);
      bool gt = (cmp == llvm::APFloat::cmpGreaterThan);
      bool r = false;
      switch (o.getPredicate()) {
      case arith::CmpFPredicate::AlwaysFalse:
        r = false;
        break;
      case arith::CmpFPredicate::AlwaysTrue:
        r = true;
        break;
      case arith::CmpFPredicate::ORD:
        r = !uno;
        break;
      case arith::CmpFPredicate::UNO:
        r = uno;
        break;
      case arith::CmpFPredicate::OEQ:
        r = eq;
        break;
      case arith::CmpFPredicate::OGT:
        r = gt;
        break;
      case arith::CmpFPredicate::OGE:
        r = gt || eq;
        break;
      case arith::CmpFPredicate::OLT:
        r = lt;
        break;
      case arith::CmpFPredicate::OLE:
        r = lt || eq;
        break;
      case arith::CmpFPredicate::ONE:
        r = !uno && !eq;
        break;
      case arith::CmpFPredicate::UEQ:
        r = uno || eq;
        break;
      case arith::CmpFPredicate::UGT:
        r = uno || gt;
        break;
      case arith::CmpFPredicate::UGE:
        r = uno || gt || eq;
        break;
      case arith::CmpFPredicate::ULT:
        r = uno || lt;
        break;
      case arith::CmpFPredicate::ULE:
        r = uno || lt || eq;
        break;
      case arith::CmpFPredicate::UNE:
        r = uno || !eq;
        break;
      }
      out.elems.push_back({false, r ? 1ULL : 0ULL});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<arith::ExtUIOp> {
  static bool eval(arith::ExtUIOp o, EvalContext &ec) {
    return evalIntWidthCast(*o, ec, true, o.getNonNeg());
  }
};
template <> struct OpEval<arith::ExtSIOp> {
  static bool eval(arith::ExtSIOp o, EvalContext &ec) { return evalIntWidthCast(*o, ec, false); }
};
template <> struct OpEval<arith::TruncIOp> {
  static bool eval(arith::TruncIOp o, EvalContext &ec) {
    auto fl = o.getOverflowFlags();
    return evalIntWidthCast(*o, ec, false, false,
                            arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
                            arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
  }
};
template <> struct OpEval<arith::IndexCastOp> {
  static bool eval(arith::IndexCastOp o, EvalContext &ec) {
    return evalIntWidthCast(*o, ec, false);
  }
};
template <> struct OpEval<arith::IndexCastUIOp> {
  static bool eval(arith::IndexCastUIOp o, EvalContext &ec) {
    return evalIntWidthCast(*o, ec, true);
  }
};

template <> struct OpEval<arith::BitcastOp> {
  static bool eval(arith::BitcastOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getIn()]);
    Type rty = o.getType(), dstEt = getElemType(rty);
    unsigned dbw = mlirScalarBitWidth(dstEt);
    CTensor out{getShapeVec(rty), dstEt, {}};
    for (const auto &e : a.elems) {
      if (e.anyZero)
        ec.st.approxHit = true;
      out.elems.push_back(e.poison ? CElem{true, 0} : CElem{false, maskU(e.bits, dbw)});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<arith::ExtFOp> {
  static bool eval(arith::ExtFOp o, EvalContext &ec) {
    return evalFPWidthCast(*o, ec, o.getFastmath().value_or(arith::FastMathFlags::none));
  }
};
template <> struct OpEval<arith::TruncFOp> {
  static bool eval(arith::TruncFOp o, EvalContext &ec) {
    return evalFPWidthCast(*o, ec, o.getFastmath().value_or(arith::FastMathFlags::none),
                           o.getRoundingmode());
  }
};
template <> struct OpEval<arith::SIToFPOp> {
  static bool eval(arith::SIToFPOp o, EvalContext &ec) { return evalIntToFP(*o, ec, true); }
};
template <> struct OpEval<arith::UIToFPOp> {
  static bool eval(arith::UIToFPOp o, EvalContext &ec) {
    return evalIntToFP(*o, ec, false, o.getNonNeg());
  }
};
template <> struct OpEval<arith::FPToSIOp> {
  static bool eval(arith::FPToSIOp o, EvalContext &ec) { return evalFPToInt(*o, ec, true); }
};
template <> struct OpEval<arith::FPToUIOp> {
  static bool eval(arith::FPToUIOp o, EvalContext &ec) { return evalFPToInt(*o, ec, false); }
};

void registerArithFpCastEvalOps(EvalOpRegistry &reg) {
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
