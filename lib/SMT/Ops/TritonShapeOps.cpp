#include "../OpRegistry.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;

namespace veriton {

template <> struct OpSMT<triton::SplatOp> {
  static bool toSMT(triton::SplatOp o, ExecContext &ec) {
    const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
    auto shape = getShapeVec(o.getType());
    ec.setRes(*o, 0,
              TensorVal{shape, a.elemType, std::vector<Elem>(numelFromShape(shape), a.elems[0])});
    return true;
  }
};

template <> struct OpSMT<triton::UnsplatOp> {
  static bool toSMT(triton::UnsplatOp o, ExecContext &ec) {
    const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
    ec.setRes(*o, 0, TensorVal{{}, a.elemType, {a.elems[0]}});
    return true;
  }
};

template <> struct OpSMT<triton::ExpandDimsOp> {
  static bool toSMT(triton::ExpandDimsOp o, ExecContext &ec) {
    const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
    ec.setRes(*o, 0, TensorVal{getShapeVec(o.getType()), a.elemType, a.elems});
    return true;
  }
};

template <> struct OpSMT<triton::BroadcastOp> {
  static bool toSMT(triton::BroadcastOp o, ExecContext &ec) {
    const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
    auto dstShape = getShapeVec(o.getType());
    size_t dstN = numelFromShape(dstShape);
    TensorVal out{dstShape, a.elemType, {}};
    out.elems.reserve(dstN);
    llvm::SmallVector<int64_t, 4> dc, sc;
    for (size_t df = 0; df < dstN; ++df) {
      coordsFromFlat(df, dstShape, dc);
      sc.resize(a.shape.size());
      for (size_t d = 0; d < a.shape.size(); ++d)
        sc[d] = (a.shape[d] == 1) ? 0 : dc[d];
      out.elems.push_back(a.elems[flatFromCoords(sc, a.shape)]);
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::ReshapeOp> {
  static bool toSMT(triton::ReshapeOp o, ExecContext &ec) {
    const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
    if (auto ar = o->getAttrOfType<BoolAttr>("allow_reorder"); ar && ar.getValue())
      ec.st.addApprox("reshape_allow_reorder");
    ec.setRes(*o, 0, TensorVal{getShapeVec(o.getType()), a.elemType, a.elems});
    return true;
  }
};

template <> struct OpSMT<triton::TransOp> {
  static bool toSMT(triton::TransOp o, ExecContext &ec) {
    const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
    auto order = o.getOrder();
    auto dstShape = getShapeVec(o.getType());
    size_t dstN = numelFromShape(dstShape);
    TensorVal out{dstShape, a.elemType, {}};
    out.elems.reserve(dstN);
    llvm::SmallVector<int64_t, 4> dc, sc(order.size());
    for (size_t df = 0; df < dstN; ++df) {
      coordsFromFlat(df, dstShape, dc);
      for (size_t od = 0; od < order.size(); ++od)
        sc[order[od]] = dc[od];
      out.elems.push_back(a.elems[flatFromCoords(sc, a.shape)]);
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::JoinOp> {
  static bool toSMT(triton::JoinOp o, ExecContext &ec) {
    const auto &a = std::get<TensorVal>(ec.env[o.getLhs()]);
    const auto &b = std::get<TensorVal>(ec.env[o.getRhs()]);
    TensorVal out{getShapeVec(o.getType()), a.elemType, {}};
    out.elems.reserve(a.numel() * 2);
    for (size_t i = 0; i < a.numel(); ++i) {
      out.elems.push_back(a.elems[i]);
      out.elems.push_back(b.elems[i]);
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::SplitOp> {
  static bool toSMT(triton::SplitOp o, ExecContext &ec) {
    const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
    TensorVal r0{getShapeVec(o.getOutLHS().getType()), a.elemType, {}};
    TensorVal r1{getShapeVec(o.getOutRHS().getType()), a.elemType, {}};
    for (size_t i = 0; i < a.numel() / 2; ++i) {
      r0.elems.push_back(a.elems[2 * i]);
      r1.elems.push_back(a.elems[2 * i + 1]);
    }
    ec.setRes(*o, 0, std::move(r0));
    ec.setRes(*o, 1, std::move(r1));
    return true;
  }
};

template <> struct OpSMT<triton::GatherOp> {
  static bool toSMT(triton::GatherOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &src = std::get<TensorVal>(ec.env[o.getSrc()]);
    const auto &idx = std::get<TensorVal>(ec.env[o.getIndices()]);
    int32_t axis = o.getAxis();
    if (axis < 0 || static_cast<size_t>(axis) >= src.shape.size() || src.shape[axis] <= 0) {
      ec.st.errorMsg = "Unsupported tt.gather axis";
      return false;
    }
    auto dstShape = getShapeVec(o.getType());
    int64_t axisLen = src.shape[axis];
    TensorVal out{dstShape, src.elemType, {}};
    llvm::SmallVector<int64_t, 4> dc;
    size_t dstN = numelFromShape(dstShape);
    std::unordered_map<std::vector<Z3_ast>, Elem, AstVecHash> gatherCache;
    std::vector<Z3_ast> gKey;
    if (dstN > 1)
      gKey.reserve(static_cast<size_t>(2 + 4 * axisLen));
    for (size_t df = 0; df < dstN; ++df) {
      coordsFromFlat(df, dstShape, dc);
      const Elem &ei = idx.elems[df];
      if (dstN > 1) {
        gKey.clear();
        gKey.push_back(ei.val.raw());
        gKey.push_back(ei.np.raw());
        for (int64_t k = 0; k < axisLen; ++k) {
          dc[axis] = k;
          const Elem &se = src.elems[flatFromCoords(dc, src.shape)];
          gKey.push_back(se.val.raw());
          gKey.push_back(se.np.raw());
          gKey.push_back(se.rawBits ? se.rawBits->raw() : nullptr);
          gKey.push_back(se.anyZero ? se.anyZero->raw() : nullptr);
        }
        if (auto it = gatherCache.find(gKey); it != gatherCache.end()) {
          out.elems.push_back(it->second);
          continue;
        }
      }
      unsigned ibw = ei.val.bvSize();
      unsigned cmpBW = std::max(ibw, 64u);
      // Match Triton's GatherOpToLLVM::convertIndexToI32: sub-32-bit indices are
      // zero-extended (negative indices do not make sense for i1/i8/i16).
      Z3Expr idxW = (ibw < 32) ? ei.val.zext(cmpBW - ibw)
                               : ((ibw < cmpBW) ? ei.val.sext(cmpBW - ibw) : ei.val);
      Z3Expr inRng = idxW.bvsge(ctx.bvVal(0, cmpBW))
                         .land(idxW.bvslt(ctx.bvVal(static_cast<uint64_t>(axisLen), cmpBW)));
      Elem cur{defaultScalarVal(ctx, src.elemType, ec.st.mem.ptrBits()), ctx.boolVal(false)};
      for (int64_t k = axisLen - 1; k >= 0; --k) {
        dc[axis] = k;
        cur = iteElem(ctx, idxW.eq(ctx.bvVal(static_cast<uint64_t>(k), cmpBW)),
                      src.elems[flatFromCoords(dc, src.shape)], cur);
      }
      cur.np = ei.np.land(inRng).land(cur.np);
      if (dstN > 1)
        gatherCache.emplace(gKey, cur);
      out.elems.push_back(std::move(cur));
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::HistogramOp> {
  static bool toSMT(triton::HistogramOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &src = std::get<TensorVal>(ec.env[o.getSrc()]);
    const TensorVal *mask = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
    auto dstShape = getShapeVec(o.getType());
    if (dstShape.size() != 1 || dstShape[0] <= 0) {
      ec.st.errorMsg = "tt.histogram requires a 1D static result tensor";
      return false;
    }
    if (mask && mask->numel() != src.numel()) {
      ec.st.errorMsg = "tt.histogram mask size mismatch";
      return false;
    }
    Type ety = getElemType(o.getType());
    unsigned bw = mlirScalarBitWidth(ety);
    int64_t nbins = dstShape[0];

    struct HistLane {
      Elem src;
      Z3Expr m, mNp;
      uint64_t mult;
    };
    std::vector<HistLane> uniqueLanes;
    std::unordered_map<ElemPairKey, size_t, ElemPairKeyHash> laneIdx;
    Elem trueMaskElem{ctx.bvVal(1, 1), ctx.boolVal(true)};
    for (size_t i = 0; i < src.numel(); ++i) {
      const Elem &me = mask ? mask->elems[i] : trueMaskElem;
      ElemPairKey k{makeElemKey(src.elems[i]), makeElemKey(me)};
      auto [it, ins] = laneIdx.emplace(k, uniqueLanes.size());
      if (ins) {
        Z3Expr m = mask ? me.val.eq(ctx.bvVal(1, 1)) : ctx.boolVal(true);
        uniqueLanes.push_back(HistLane{src.elems[i], m, me.np, 1});
      } else {
        uniqueLanes[it->second].mult += 1;
      }
    }
    TensorVal out{dstShape, ety, {}};
    out.elems.reserve(static_cast<size_t>(nbins));
    Z3Expr sharedNp = ctx.boolVal(true);
    for (const auto &l : uniqueLanes)
      sharedNp = sharedNp.land(l.mNp).land(l.m.implies(l.src.np));
    for (int64_t b = 0; b < nbins; ++b) {
      Z3Expr cnt = ctx.bvVal(0, bw);
      for (const auto &l : uniqueLanes) {
        unsigned sbw = l.src.val.bvSize();
        if (sbw < 64 && static_cast<uint64_t>(b) >= (1ULL << sbw))
          continue;
        Z3Expr hit = l.m.land(l.src.val.eq(ctx.bvVal(static_cast<uint64_t>(b), sbw)));
        cnt = cnt.bvadd(ctx.ite(hit, ctx.bvVal(l.mult, bw), ctx.bvVal(0, bw)));
      }
      out.elems.push_back(Elem{cnt, sharedNp});
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

static bool catOpToSMT(Operation &op, ExecContext &ec) {
  const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
  const auto &b = std::get<TensorVal>(ec.env[op.getOperand(1)]);
  TensorVal out{getShapeVec(op.getResult(0).getType()), a.elemType, a.elems};
  out.elems.insert(out.elems.end(), b.elems.begin(), b.elems.end());
  ec.setRes(op, 0, std::move(out));
  return true;
}

void registerTritonShapeSMTOps(SMTOpRegistry &reg) {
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
  reg.addNamed("tt.cat", catOpToSMT);
}

} // namespace veriton
