#include "../EvalRegistry.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <cmath>

using namespace mlir;

namespace veriton {

template <> struct OpEval<triton::AnnotateOp> {
  static bool eval(triton::AnnotateOp o, EvalContext &ec) {
    ec.setR(*o, 0, ec.env[o.getSrc()]);
    return true;
  }
};

template <> struct OpEval<triton::ClMulOp> {
  static bool eval(triton::ClMulOp o, EvalContext &ec) {
    return ec.runIntBin(*o, [](uint64_t x, uint64_t y, unsigned bw) {
      uint64_t acc = 0;
      for (unsigned k = 0; k < bw; ++k)
        if ((y >> k) & 1ULL)
          acc ^= (x << k);
      return CElem{false, maskU(acc, bw)};
    });
  }
};

template <> struct OpEval<triton::MulhiUIOp> {
  static bool eval(triton::MulhiUIOp o, EvalContext &ec) {
    return ec.runIntBin(*o, [](uint64_t x, uint64_t y, unsigned bw) {
      llvm::APInt p = llvm::APInt(bw, x).zext(2 * bw) * llvm::APInt(bw, y).zext(2 * bw);
      return CElem{false, p.extractBits(bw, bw).getZExtValue()};
    });
  }
};

template <> struct OpEval<triton::PreciseDivFOp> {
  static bool eval(triton::PreciseDivFOp o, EvalContext &ec) {
    return ec.runFPBin(
        *o, arith::FastMathFlags::none,
        [](llvm::APFloat a, const llvm::APFloat &b) {
          a.divide(b, llvm::APFloat::rmNearestTiesToEven);
          return a;
        },
        EvalContext::FPBinKind::Div);
  }
};

template <> struct OpEval<triton::PreciseSqrtOp> {
  static bool eval(triton::PreciseSqrtOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getX()]);
    Type dstEt = getElemType(o.getType());
    CTensor out{a.shape, dstEt, {}};
    for (const auto &e : a.elems) {
      if (e.poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      llvm::APFloat orig = toAPF(e.bits, a.elemTy), fr(0.0);
      if (isa<Float32Type>(dstEt) && isa<Float32Type>(a.elemTy)) {
        fr = llvm::APFloat(std::sqrt(orig.convertToFloat()));
      } else {
        llvm::APFloat fa = orig;
        bool loses = false;
        fa.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &loses);
        fr = llvm::APFloat(std::sqrt(fa.convertToDouble()));
        fr.convert(fpSem(dstEt), llvm::APFloat::rmNearestTiesToEven, &loses);
      }
      out.elems.push_back({false, fromAPFCanon(fr), e.anyZero && fr.isZero()});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

static bool evalBitcastLike(Operation &op, EvalContext &ec) {
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  Type rty = op.getResult(0).getType(), dstEt = getElemType(rty);
  unsigned dbw = mlirScalarBitWidth(dstEt);
  CTensor out{getShapeVec(rty), dstEt, {}};
  for (const auto &e : a.elems) {
    if (e.anyZero)
      ec.st.approxHit = true;
    out.elems.push_back(e.poison ? CElem{true, 0} : CElem{false, maskU(e.bits, dbw)});
  }
  ec.setR(op, 0, std::move(out));
  return true;
}

template <> struct OpEval<triton::BitcastOp> {
  static bool eval(triton::BitcastOp o, EvalContext &ec) { return evalBitcastLike(*o, ec); }
};
template <> struct OpEval<triton::IntToPtrOp> {
  static bool eval(triton::IntToPtrOp o, EvalContext &ec) { return evalBitcastLike(*o, ec); }
};
template <> struct OpEval<triton::PtrToIntOp> {
  static bool eval(triton::PtrToIntOp o, EvalContext &ec) { return evalBitcastLike(*o, ec); }
};

template <> struct OpEval<triton::FpToFpOp> {
  static bool eval(triton::FpToFpOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
    Type dstEt = getElemType(o.getType());
    auto rm = (o.getRounding() && *o.getRounding() == triton::RoundingMode::RTZ)
                  ? llvm::APFloat::rmTowardZero
                  : llvm::APFloat::rmNearestTiesToEven;
    CTensor out{a.shape, dstEt, {}};
    for (const auto &e : a.elems) {
      if (e.poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      llvm::APFloat f = toAPF(e.bits, a.elemTy);
      bool loses = false;
      f.convert(fpSem(dstEt), rm, &loses);
      out.elems.push_back({false, fromAPFCanon(f), e.anyZero && f.isZero()});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::ClampFOp> {
  static bool eval(triton::ClampFOp o, EvalContext &ec) {
    const auto &xt = std::get<CTensor>(ec.env[o.getX()]);
    const auto &lot = std::get<CTensor>(ec.env[o.getMin()]);
    const auto &hit = std::get<CTensor>(ec.env[o.getMax()]);
    bool propNan = (o.getPropagateNan() == triton::PropagateNan::ALL);
    CTensor out{xt.shape, xt.elemTy, {}};
    for (size_t i = 0; i < xt.elems.size(); ++i) {
      if (xt.elems[i].anyZero || lot.elems[i].anyZero || hit.elems[i].anyZero)
        ec.st.approxHit = true;
      if (xt.elems[i].poison || lot.elems[i].poison || hit.elems[i].poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      llvm::APFloat x = toAPF(xt.elems[i].bits, xt.elemTy);
      llvm::APFloat lo = toAPF(lot.elems[i].bits, xt.elemTy);
      llvm::APFloat hi = toAPF(hit.elems[i].bits, xt.elemTy);
      llvm::APFloat res = propNan ? llvm::minimum(llvm::maximum(x, lo), hi)
                                  : llvm::minimumnum(llvm::maximumnum(x, lo), hi);
      out.elems.push_back({false, fromAPFCanon(res)});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::AddPtrOp> {
  static bool eval(triton::AddPtrOp o, EvalContext &ec) {
    const auto &pt = std::get<CTensor>(ec.env[o.getPtr()]);
    const auto &ot = std::get<CTensor>(ec.env[o.getOffset()]);
    unsigned eb = mlirScalarByteWidth(cast<triton::PointerType>(pt.elemTy).getPointeeType());
    unsigned obw = mlirScalarBitWidth(ot.elemTy);
    CTensor out{pt.shape, pt.elemTy, {}};
    for (size_t i = 0; i < pt.elems.size(); ++i) {
      if (pt.elems[i].poison || ot.elems[i].poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      uint64_t addr = pt.elems[i].bits + static_cast<uint64_t>(toS(ot.elems[i].bits, obw)) * eb;
      out.elems.push_back({false, addr});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::MakeRangeOp> {
  static bool eval(triton::MakeRangeOp o, EvalContext &ec) {
    Type rty = o.getType(), ety = getElemType(rty);
    unsigned bw = mlirScalarBitWidth(ety);
    CTensor out{getShapeVec(rty), ety, {}};
    for (int64_t k = static_cast<int32_t>(o.getStart()); k < static_cast<int32_t>(o.getEnd()); ++k)
      out.elems.push_back({false, maskU(static_cast<uint64_t>(k), bw)});
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::SplatOp> {
  static bool eval(triton::SplatOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
    auto sh = getShapeVec(o.getType());
    ec.setR(*o, 0, CTensor{sh, a.elemTy, std::vector<CElem>(numelFromShape(sh), a.elems[0])});
    return true;
  }
};

template <> struct OpEval<triton::UnsplatOp> {
  static bool eval(triton::UnsplatOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
    ec.setR(*o, 0, CTensor{{}, a.elemTy, {a.elems[0]}});
    return true;
  }
};

template <> struct OpEval<triton::ExpandDimsOp> {
  static bool eval(triton::ExpandDimsOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
    ec.setR(*o, 0, CTensor{getShapeVec(o.getType()), a.elemTy, a.elems});
    return true;
  }
};

template <> struct OpEval<triton::BroadcastOp> {
  static bool eval(triton::BroadcastOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
    auto dsh = getShapeVec(o.getType());
    CTensor out{dsh, a.elemTy, {}};
    llvm::SmallVector<int64_t, 4> dc, sc(a.shape.size());
    for (size_t df = 0; df < numelFromShape(dsh); ++df) {
      coordsFromFlat(df, dsh, dc);
      for (size_t d = 0; d < a.shape.size(); ++d)
        sc[d] = (a.shape[d] == 1) ? 0 : dc[d];
      out.elems.push_back(a.elems[flatFromCoords(sc, a.shape)]);
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::ReshapeOp> {
  static bool eval(triton::ReshapeOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
    if (auto ar = o->getAttrOfType<BoolAttr>("allow_reorder"); ar && ar.getValue())
      ec.st.approxHit = true;
    ec.setR(*o, 0, CTensor{getShapeVec(o.getType()), a.elemTy, a.elems});
    return true;
  }
};

template <> struct OpEval<triton::TransOp> {
  static bool eval(triton::TransOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
    auto ord = o.getOrder();
    auto dsh = getShapeVec(o.getType());
    CTensor out{dsh, a.elemTy, {}};
    llvm::SmallVector<int64_t, 4> dc, sc(ord.size());
    for (size_t df = 0; df < numelFromShape(dsh); ++df) {
      coordsFromFlat(df, dsh, dc);
      for (size_t od = 0; od < ord.size(); ++od)
        sc[ord[od]] = dc[od];
      out.elems.push_back(a.elems[flatFromCoords(sc, a.shape)]);
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::JoinOp> {
  static bool eval(triton::JoinOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getLhs()]);
    const auto &b = std::get<CTensor>(ec.env[o.getRhs()]);
    CTensor out{getShapeVec(o.getType()), a.elemTy, {}};
    for (size_t i = 0; i < a.elems.size(); ++i) {
      out.elems.push_back(a.elems[i]);
      out.elems.push_back(b.elems[i]);
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::SplitOp> {
  static bool eval(triton::SplitOp o, EvalContext &ec) {
    const auto &a = std::get<CTensor>(ec.env[o.getSrc()]);
    CTensor r0{getShapeVec(o.getOutLHS().getType()), a.elemTy, {}};
    CTensor r1{getShapeVec(o.getOutRHS().getType()), a.elemTy, {}};
    for (size_t i = 0; i < a.elems.size() / 2; ++i) {
      r0.elems.push_back(a.elems[2 * i]);
      r1.elems.push_back(a.elems[2 * i + 1]);
    }
    ec.setR(*o, 0, std::move(r0));
    ec.setR(*o, 1, std::move(r1));
    return true;
  }
};

template <> struct OpEval<triton::GatherOp> {
  static bool eval(triton::GatherOp o, EvalContext &ec) {
    const auto &src = std::get<CTensor>(ec.env[o.getSrc()]);
    const auto &idx = std::get<CTensor>(ec.env[o.getIndices()]);
    int32_t ax = o.getAxis();
    if (ax < 0 || static_cast<size_t>(ax) >= src.shape.size() || src.shape[ax] <= 0) {
      ec.st.err = "Unsupported tt.gather axis";
      return false;
    }
    auto dsh = getShapeVec(o.getType());
    int64_t axLen = src.shape[ax];
    unsigned ibw = mlirScalarBitWidth(idx.elemTy);
    CTensor out{dsh, src.elemTy, {}};
    llvm::SmallVector<int64_t, 4> dc;
    for (size_t df = 0; df < numelFromShape(dsh); ++df) {
      coordsFromFlat(df, dsh, dc);
      if (idx.elems[df].poison) {
        out.elems.push_back({true, 0});
        continue;
      }
      int64_t k = (ibw < 32) ? static_cast<int64_t>(maskU(idx.elems[df].bits, ibw))
                             : toS(idx.elems[df].bits, ibw);
      if (k < 0 || k >= axLen) {
        out.elems.push_back({true, 0});
        continue;
      }
      dc[ax] = k;
      out.elems.push_back(src.elems[flatFromCoords(dc, src.shape)]);
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::HistogramOp> {
  static bool eval(triton::HistogramOp o, EvalContext &ec) {
    const auto &src = std::get<CTensor>(ec.env[o.getSrc()]);
    const CTensor *mask = o.getMask() ? &std::get<CTensor>(ec.env[o.getMask()]) : nullptr;
    auto dsh = getShapeVec(o.getType());
    if (dsh.size() != 1 || dsh[0] <= 0) {
      ec.st.err = "tt.histogram requires a 1D static result tensor";
      return false;
    }
    if (mask && mask->elems.size() != src.elems.size()) {
      ec.st.err = "tt.histogram mask size mismatch";
      return false;
    }
    Type ety = getElemType(o.getType());
    unsigned bw = mlirScalarBitWidth(ety), sbw = mlirScalarBitWidth(src.elemTy);
    int64_t nbins = dsh[0];
    std::vector<uint64_t> counts(static_cast<size_t>(nbins), 0);
    bool anyPoison = false;
    for (size_t i = 0; i < src.elems.size(); ++i) {
      if (mask && mask->elems[i].poison) {
        anyPoison = true;
        continue;
      }
      if (mask && (mask->elems[i].bits & 1) == 0)
        continue;
      if (src.elems[i].poison) {
        anyPoison = true;
        continue;
      }
      uint64_t v = maskU(src.elems[i].bits, sbw);
      if (v < static_cast<uint64_t>(nbins))
        counts[v] = maskU(counts[v] + 1, bw);
    }
    CTensor out{dsh, ety, {}};
    for (int64_t b = 0; b < nbins; ++b)
      out.elems.push_back({anyPoison, counts[static_cast<size_t>(b)]});
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::GetProgramIdOp> {
  static bool eval(triton::GetProgramIdOp o, EvalContext &ec) {
    ec.setR(*o, 0,
            CTensor{{}, o.getType(), {{false, ec.st.progId[static_cast<unsigned>(o.getAxis())]}}});
    return true;
  }
};

template <> struct OpEval<triton::GetNumProgramsOp> {
  static bool eval(triton::GetNumProgramsOp o, EvalContext &ec) {
    ec.setR(
        *o, 0,
        CTensor{{}, o.getType(), {{false, ec.st.numProgs[static_cast<unsigned>(o.getAxis())]}}});
    return true;
  }
};

template <> struct OpEval<triton::ExternElementwiseOp> {
  static bool eval(triton::ExternElementwiseOp o, EvalContext &ec) {
    if (!o.getPure()) {
      ec.st.err = "Unsupported impure tt.extern_elementwise";
      return false;
    }
    Type rty = o.getType(), dstEt = getElemType(rty);
    unsigned dbw = mlirScalarBitWidth(dstEt);
    auto outShape = getShapeVec(rty);
    size_t n = 0;
    if (!numelFromShapeChecked(outShape, n)) {
      ec.st.err = "Unsupported tt.extern_elementwise result shape";
      return false;
    }
    for (Value v : o.getSrcs()) {
      const auto &tv = std::get<CTensor>(ec.env[v]);
      if (tv.elems.size() != 1 && tv.elems.size() != n) {
        ec.st.err = "Unsupported tt.extern_elementwise operand shape mismatch";
        return false;
      }
    }
    uint64_t symSeed = 0x123456789ABCDEF0ULL;
    auto mixStr = [&](llvm::StringRef s) {
      symSeed = (symSeed * 1099511628211ULL) ^ static_cast<uint64_t>(s.size());
      for (char ch : s)
        symSeed = (symSeed * 1099511628211ULL) ^ static_cast<uint8_t>(ch);
      symSeed = (symSeed * 1099511628211ULL) ^ 0xFFULL;
    };
    mixStr(o.getLibname());
    mixStr(o.getLibpath());
    mixStr(o.getSymbol());
    CTensor out{outShape, dstEt, {}};
    out.elems.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      uint64_t h = symSeed;
      bool p = false;
      for (Value v : o.getSrcs()) {
        const auto &tv = std::get<CTensor>(ec.env[v]);
        const CElem &e = (tv.elems.size() == 1) ? tv.elems[0] : tv.elems[i];
        if (e.poison)
          p = true;
        uint64_t b = e.bits;
        if (isa<FloatType>(tv.elemTy)) {
          if (e.anyZero)
            ec.st.approxHit = true;
          b = fromAPFCanon(toAPF(b, tv.elemTy));
        }
        h = (h * 1315423911ULL) ^ b;
      }
      uint64_t res = maskU(h, dbw);
      if (isa<FloatType>(dstEt))
        res = fromAPFCanon(toAPF(res, dstEt));
      out.elems.push_back({p, res});
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::AssertOp> {
  static bool eval(triton::AssertOp o, EvalContext &ec) {
    for (const auto &e : std::get<CTensor>(ec.env[o.getCondition()]).elems)
      if (e.poison || (e.bits & 1) == 0)
        ec.st.setUB("tt.assert false");
    return true;
  }
};

template <> struct OpEval<LLVM::AssumeOp> {
  static bool eval(LLVM::AssumeOp o, EvalContext &ec) {
    CElem c = std::get<CTensor>(ec.env[o.getCond()]).elems[0];
    if (c.poison || (c.bits & 1) == 0)
      ec.st.setUB("llvm.intr.assume false");
    return true;
  }
};

static bool evalCatOp(Operation &op, EvalContext &ec) {
  const auto &a = std::get<CTensor>(ec.env[op.getOperand(0)]);
  const auto &b = std::get<CTensor>(ec.env[op.getOperand(1)]);
  CTensor out{getShapeVec(op.getResult(0).getType()), a.elemTy, a.elems};
  out.elems.insert(out.elems.end(), b.elems.begin(), b.elems.end());
  ec.setR(op, 0, std::move(out));
  return true;
}

void registerTritonElemShapeEvalOps(EvalOpRegistry &reg) {
  reg.add<triton::AnnotateOp>();
  reg.add<triton::ClMulOp>();
  reg.add<triton::MulhiUIOp>();
  reg.add<triton::PreciseDivFOp>();
  reg.add<triton::PreciseSqrtOp>();
  reg.add<triton::BitcastOp>();
  reg.add<triton::IntToPtrOp>();
  reg.add<triton::PtrToIntOp>();
  reg.add<triton::FpToFpOp>();
  reg.add<triton::ClampFOp>();
  reg.add<triton::AddPtrOp>();
  reg.add<triton::MakeRangeOp>();
  reg.add<triton::SplatOp>();
  reg.add<triton::UnsplatOp>();
  reg.add<triton::ExpandDimsOp>();
  reg.add<triton::BroadcastOp>();
  reg.add<triton::ReshapeOp>();
  reg.add<triton::TransOp>();
  reg.add<triton::JoinOp>();
  reg.add<triton::SplitOp>();
  reg.add<triton::GatherOp>();
  reg.add<triton::HistogramOp>();
  reg.add<triton::GetProgramIdOp>();
  reg.add<triton::GetNumProgramsOp>();
  reg.add<triton::ExternElementwiseOp>();
  reg.add<triton::AssertOp>();
  reg.add<LLVM::AssumeOp>();
  reg.addNamed("tt.cat", evalCatOp);
}

} // namespace veriton
