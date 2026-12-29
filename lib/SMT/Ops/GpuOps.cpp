#include "../OpRegistry.h"

#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/Gluon/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;

namespace veriton {

namespace {

static bool passThroughLayoutToSMT(Operation &op, ExecContext &ec) {
  if (op.getNumOperands() != 1 || op.getNumResults() != 1) {
    ec.st.errorMsg = "Unsupported conversion cast arity";
    return false;
  }
  Type inTy = op.getOperand(0).getType();
  Type outTy = op.getResult(0).getType();
  bool okTy = false;
  if (isa<triton::gpu::MemDescType>(inTy) && isa<triton::gpu::MemDescType>(outTy))
    okTy = getShapeVec(inTy) == getShapeVec(outTy) && getElemType(inTy) == getElemType(outTy);
  else
    okTy = typesStructurallyCompatible(inTy, outTy);
  if (!okTy) {
    ec.st.errorMsg = "Unsupported non-layout-only conversion cast";
    return false;
  }
  const auto &in = ec.env[op.getOperand(0)];
  if (std::holds_alternative<TensorVal>(in)) {
    const auto &a = std::get<TensorVal>(in);
    ec.setRes(op, 0, TensorVal{getShapeVec(outTy), a.elemType, a.elems});
  } else {
    ec.setRes(op, 0, in);
  }
  return true;
}

} // namespace

template <> struct OpSMT<triton::gpu::ConvertLayoutOp> {
  static bool toSMT(triton::gpu::ConvertLayoutOp o, ExecContext &ec) {
    return passThroughLayoutToSMT(*o, ec);
  }
};

template <> struct OpSMT<UnrealizedConversionCastOp> {
  static bool toSMT(UnrealizedConversionCastOp o, ExecContext &ec) {
    return passThroughLayoutToSMT(*o, ec);
  }
};

template <> struct OpSMT<triton::gpu::LocalAllocOp> {
  static bool toSMT(triton::gpu::LocalAllocOp o, ExecContext &ec) {
    auto mdTy = cast<triton::gpu::MemDescType>(o.getType());
    auto shape = getShapeVec(mdTy);
    Type ety = mdTy.getElementType();
    std::vector<Elem> initElems;
    if (o.getSrc())
      initElems = std::get<TensorVal>(ec.env[o.getSrc()]).elems;
    int bid = ec.st.mem.allocBuffer(shape, ety, std::move(initElems));
    ec.setRes(*o, 0, MemDescVal{bid, shape, shape, ety, {}, {}, {}});
    return true;
  }
};

template <> struct OpSMT<triton::gpu::LocalDeallocOp> {
  static bool toSMT(triton::gpu::LocalDeallocOp o, ExecContext &ec) {
    const auto &md = std::get<MemDescVal>(ec.env[o.getSrc()]);
    if (md.np)
      ec.st.addUB(ec.pathCond.land(md.np->lnot()));
    ec.st.mem.deallocBuffer(md.bufId, ec.pathCond, ec.st.ub, /*checkAsyncHazard=*/true);
    return true;
  }
};

template <> struct OpSMT<triton::gpu::BarrierOp> {
  static bool toSMT(triton::gpu::BarrierOp, ExecContext &) { return true; }
};

template <> struct OpSMT<triton::nvidia_gpu::TMEMWaitOp> {
  static bool toSMT(triton::nvidia_gpu::TMEMWaitOp, ExecContext &) { return true; }
};

template <> struct OpSMT<triton::gpu::LocalLoadOp> {
  static bool toSMT(triton::gpu::LocalLoadOp o, ExecContext &ec) {
    const auto &md = std::get<MemDescVal>(ec.env[o.getSrc()]);
    if (md.np)
      ec.st.addUB(ec.pathCond.land(md.np->lnot()));
    auto idxs = ec.st.mem.resolveViewIndices(md, ec.st.errorMsg);
    if (!idxs)
      return false;
    auto elems = ec.st.mem.readBuffer(md.bufId, *idxs, ec.pathCond, ec.st.ub, &md);
    ec.setRes(*o, 0, TensorVal{getShapeVec(o.getType()), md.elemType, std::move(elems)});
    return true;
  }
};

template <> struct OpSMT<triton::gpu::LocalStoreOp> {
  static bool toSMT(triton::gpu::LocalStoreOp o, ExecContext &ec) {
    const auto &valT = std::get<TensorVal>(ec.env[o.getSrc()]);
    const auto &md = std::get<MemDescVal>(ec.env[o.getDst()]);
    if (md.np)
      ec.st.addUB(ec.pathCond.land(md.np->lnot()));
    auto idxs = ec.st.mem.resolveViewIndices(md, ec.st.errorMsg);
    if (!idxs)
      return false;
    ec.st.mem.writeBuffer(md.bufId, *idxs, valT.elems, ec.pathCond, ec.st.ub, &md);
    return true;
  }
};

template <> struct OpSMT<triton::gpu::MemDescIndexOp> {
  static bool toSMT(triton::gpu::MemDescIndexOp o, ExecContext &ec) {
    const auto &md = std::get<MemDescVal>(ec.env[o.getSrc()]);
    if (!md.perm.empty() || !md.subviewOffsets.empty()) {
      ec.st.errorMsg = "Unsupported ttg.memdesc_index on transposed/subsliced view";
      return false;
    }
    const Elem &ie = std::get<TensorVal>(ec.env[o.getIndex()]).elems[0];
    MemDescVal out = md;
    if (!ie.np.isTrue())
      out.np = md.np ? md.np->land(ie.np) : ie.np;
    out.shape = getShapeVec(o.getType());
    Z3Expr iv = ie.val;
    bool nonWrap = (iv.bvSize() <= 32);
    if (iv.bvSize() < 64)
      iv = iv.zext(64 - iv.bvSize());
    out.prefixIndices.push_back(SymIdx::fromSym(iv, nonWrap));
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::gpu::MemDescSubsliceOp> {
  static bool toSMT(triton::gpu::MemDescSubsliceOp o, ExecContext &ec) {
    const auto &md = std::get<MemDescVal>(ec.env[o.getSrc()]);
    auto offs = o.getOffsets();
    size_t rank = md.shape.size();
    if (offs.size() != rank) {
      ec.st.errorMsg = "memdesc_subslice offset rank mismatch";
      return false;
    }
    MemDescVal out = md;
    out.shape = getShapeVec(o.getType());
    if (out.subviewOffsets.empty())
      out.subviewOffsets.assign(rank, SymIdx::fromConst(0));
    for (size_t od = 0; od < rank; ++od) {
      size_t dstDim = md.perm.empty() ? od : static_cast<size_t>(md.perm[od]);
      if (dstDim >= out.subviewOffsets.size()) {
        ec.st.errorMsg = "memdesc_subslice permutation dimension out of range";
        return false;
      }
      int32_t off = offs[od];
      if (out.subviewOffsets[dstDim].isStatic)
        out.subviewOffsets[dstDim] = SymIdx::fromConst(out.subviewOffsets[dstDim].staticVal + off);
      else
        out.subviewOffsets[dstDim] =
            SymIdx::fromSym(out.subviewOffsets[dstDim].symVal.bvadd(ec.ctx().bvVal(off, 64)));
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::gpu::MemDescTransOp> {
  static bool toSMT(triton::gpu::MemDescTransOp o, ExecContext &ec) {
    const auto &md = std::get<MemDescVal>(ec.env[o.getSrc()]);
    auto order = o.getOrder();
    size_t rank = md.shape.size();
    if (order.size() != rank) {
      ec.st.errorMsg = "memdesc_trans permutation rank mismatch";
      return false;
    }
    MemDescVal out = md;
    out.shape = getShapeVec(o.getType());
    std::vector<int32_t> newPerm(rank);
    for (size_t od = 0; od < rank; ++od) {
      int32_t srcDim = order[od];
      if (srcDim < 0 || static_cast<size_t>(srcDim) >= rank) {
        ec.st.errorMsg = "memdesc_trans permutation index out of range";
        return false;
      }
      newPerm[od] = md.perm.empty() ? srcDim : md.perm[static_cast<size_t>(srcDim)];
    }
    out.perm = std::move(newPerm);
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::gpu::MemDescReshapeOp> {
  static bool toSMT(triton::gpu::MemDescReshapeOp o, ExecContext &ec) {
    const auto &md = std::get<MemDescVal>(ec.env[o.getSrc()]);
    if (!md.perm.empty() || !md.subviewOffsets.empty()) {
      ec.st.errorMsg = "Unsupported ttg.memdesc_reshape on transposed/subsliced view";
      return false;
    }
    MemDescVal out = md;
    auto newShape = getShapeVec(o.getType());
    llvm::SmallVector<int64_t, 4> newBase;
    for (size_t i = 0; i < md.prefixIndices.size() && i < md.baseShape.size(); ++i)
      newBase.push_back(md.baseShape[i]);
    newBase.append(newShape.begin(), newShape.end());
    out.shape = std::move(newShape);
    out.baseShape = std::move(newBase);
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::gpu::AsyncCopyGlobalToLocalOp> {
  static bool toSMT(triton::gpu::AsyncCopyGlobalToLocalOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &ptrT = std::get<TensorVal>(ec.env[o.getSrc()]);
    const auto &md = std::get<MemDescVal>(ec.env[o.getResult()]);
    if (md.np)
      ec.st.addUB(ec.pathCond.land(md.np->lnot()));
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
    const TensorVal *otherT = o.getOther() ? &std::get<TensorVal>(ec.env[o.getOther()]) : nullptr;
    auto idxs = ec.st.mem.resolveViewIndices(md, ec.st.errorMsg);
    if (!idxs)
      return false;
    unsigned nbytes = mlirScalarByteWidth(md.elemType);
    std::vector<Elem> vals;
    vals.reserve(ptrT.numel());
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        ec.st.addUB(ec.pathCond.land(maskT->elems[i].np.lnot()));
        m = maskT->elems[i].val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = ec.pathCond.land(m);
      ec.st.addUB(active.land(ep.np.lnot()));
      Elem loaded = o.getIsVolatile() ? ec.st.loadVolatileBytes(ep.val, nbytes, md.elemType, active)
                                      : ec.st.loadBytes(ep.val, nbytes, md.elemType, active);
      if (maskT) {
        Elem fb = otherT ? otherT->elems[i]
                         : Elem{defaultScalarVal(ctx, md.elemType, ec.st.mem.ptrBits()),
                                ctx.boolVal(true)};
        vals.push_back(iteElem(ctx, m, loaded, fb));
      } else {
        vals.push_back(loaded);
      }
    }
    ec.st.mem.enqueueAsyncCopy(md, std::move(*idxs), std::move(vals), ec.pathCond, ec.st.ub);
    ec.setRes(*o, 0, AsyncTokenVal{});
    return true;
  }
};

template <> struct OpSMT<triton::gpu::AsyncCommitGroupOp> {
  static bool toSMT(triton::gpu::AsyncCommitGroupOp o, ExecContext &ec) {
    if (!ec.pathCond.isFalse())
      ec.st.mem.commitAsyncGroup();
    if (o->getNumResults() > 0)
      ec.setRes(*o, 0, AsyncTokenVal{});
    return true;
  }
};

template <> struct OpSMT<triton::gpu::AsyncWaitOp> {
  static bool toSMT(triton::gpu::AsyncWaitOp o, ExecContext &ec) {
    int32_t num = static_cast<int32_t>(o.getNum());
    if (num < 0) {
      ec.st.errorMsg = "Unsupported negative ttg.async_wait num";
      return false;
    }
    if (!ec.pathCond.isFalse())
      ec.st.mem.waitAsyncGroups(num);
    if (o->getNumResults() > 0)
      ec.setRes(*o, 0, AsyncTokenVal{});
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::TMEMAllocOp> {
  static bool toSMT(triton::nvidia_gpu::TMEMAllocOp o, ExecContext &ec) {
    auto mdTy = cast<triton::gpu::MemDescType>(o.getType());
    auto shape = getShapeVec(mdTy);
    Type ety = mdTy.getElementType();
    std::vector<Elem> initElems;
    if (o.getSrc())
      initElems = std::get<TensorVal>(ec.env[o.getSrc()]).elems;
    int bid = ec.st.mem.allocBuffer(shape, ety, std::move(initElems));
    ec.setVal(o.getResult(), MemDescVal{bid, shape, shape, ety, {}, {}, {}});
    if (o.getToken())
      ec.setVal(o.getToken(), AsyncTokenVal{});
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::TMEMSubSliceOp> {
  static bool toSMT(triton::nvidia_gpu::TMEMSubSliceOp o, ExecContext &ec) {
    const auto &md = std::get<MemDescVal>(ec.env[o.getSrc()]);
    MemDescVal out = md;
    out.shape = getShapeVec(o.getType());
    if (out.subviewOffsets.empty())
      out.subviewOffsets.assign(md.shape.size(), SymIdx::fromConst(0));
    int32_t dim = o.getDim();
    int32_t off = o.getOffset();
    if (dim < 0 || static_cast<size_t>(dim) >= md.shape.size()) {
      ec.st.errorMsg = "tmem_subslice dim out of range";
      return false;
    }
    size_t dstDim = md.perm.empty() ? static_cast<size_t>(dim)
                                    : static_cast<size_t>(md.perm[static_cast<size_t>(dim)]);
    if (dstDim >= out.subviewOffsets.size()) {
      ec.st.errorMsg = "tmem_subslice dim out of range";
      return false;
    }
    if (out.subviewOffsets[dstDim].isStatic)
      out.subviewOffsets[dstDim] = SymIdx::fromConst(out.subviewOffsets[dstDim].staticVal + off);
    else
      out.subviewOffsets[dstDim] =
          SymIdx::fromSym(out.subviewOffsets[dstDim].symVal.bvadd(ec.ctx().bvVal(off, 64)));
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::TMEMLoadOp> {
  static bool toSMT(triton::nvidia_gpu::TMEMLoadOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &md = std::get<MemDescVal>(ec.env[o.getSrc()]);
    if (md.np)
      ec.st.addUB(ec.pathCond.land(md.np->lnot()));
    auto idxs = ec.st.mem.resolveViewIndices(md, ec.st.errorMsg);
    if (!idxs)
      return false;
    auto elems = ec.st.mem.readBuffer(md.bufId, *idxs, ec.pathCond, ec.st.ub, nullptr);
    TensorVal out{getShapeVec(o.getResult().getType()), md.elemType, std::move(elems)};
    if (o.getRed()) {
      int64_t M = out.shape[0], N = out.shape[1];
      bool isMin =
          (o.getRedOp() && *o.getRedOp() == triton::nvidia_gpu::TMEMLoadReduceModifier::MIN);
      bool doAbs = o.getAbs().value_or(false);
      bool propNaN = o.getNaN().value_or(false);
      if (isa<FloatType>(md.elemType) && !doAbs) {
        for (const auto &e : out.elems) {
          if (e.anyZero && !e.anyZero->isFalse()) {
            ec.st.addApprox("fastmath_nsz_sign_observable");
            break;
          }
        }
      }
      TensorVal redOut{getShapeVec(o.getRed().getType()), md.elemType, {}};
      redOut.elems.reserve(static_cast<size_t>(M));
      std::unordered_map<std::vector<Z3_ast>, Elem, AstVecHash> rowCache;
      std::vector<Z3_ast> rowKey;
      if (M > 1)
        rowKey.reserve(static_cast<size_t>(2 * N));
      for (int64_t m = 0; m < M; ++m) {
        if (M > 1) {
          rowKey.clear();
          for (int64_t n = 0; n < N; ++n) {
            const Elem &e = out.elems[static_cast<size_t>(m * N + n)];
            rowKey.push_back(e.val.raw());
            rowKey.push_back(e.np.raw());
          }
          if (auto it = rowCache.find(rowKey); it != rowCache.end()) {
            redOut.elems.push_back(it->second);
            continue;
          }
        }
        bool redIsFP = isa<FloatType>(md.elemType);
        bool redIsE4 = isFP8E4M3FN(md.elemType);
        auto prep = [&](const Elem &e) -> Elem {
          if (redIsFP) {
            Z3Expr fv = redIsE4 ? fp8E4M3FNToF16(ctx, e.val) : e.val;
            return Elem{doAbs ? fv.fpAbs() : fv, e.np};
          }
          if (!doAbs)
            return e;
          Z3Expr z = ctx.bvVal(0, e.val.bvSize());
          return Elem{ctx.ite(e.val.bvslt(z), e.val.bvneg(), e.val), e.np};
        };
        Elem acc = prep(out.elems[static_cast<size_t>(m * N)]);
        for (int64_t n = 1; n < N; ++n) {
          Elem cur = prep(out.elems[static_cast<size_t>(m * N + n)]);
          if (redIsFP) {
            Z3Expr cmp = isMin ? cur.val.fpLt(acc.val) : cur.val.fpGt(acc.val);
            Z3Expr zeroTie = acc.val.fpIsZero().land(cur.val.fpIsZero());
            Z3Expr tieWin = isMin ? cur.val.fpIsNeg() : acc.val.fpIsNeg();
            Z3Expr pickCur = ctx.ite(zeroTie, tieWin, cmp);
            Z3Expr nv = propNaN
                            ? ctx.ite(acc.val.fpIsNaN().lor(cur.val.fpIsNaN()),
                                      ctx.fpNaN(acc.val.sort()), ctx.ite(pickCur, cur.val, acc.val))
                            : ctx.ite(acc.val.fpIsNaN(), cur.val,
                                      ctx.ite(cur.val.fpIsNaN(), acc.val,
                                              ctx.ite(pickCur, cur.val, acc.val)));
            acc = Elem{nv, acc.np.land(cur.np)};
          } else {
            Z3Expr pickCur = isMin ? cur.val.bvslt(acc.val) : cur.val.bvsgt(acc.val);
            acc = Elem{ctx.ite(pickCur, cur.val, acc.val), acc.np.land(cur.np)};
          }
        }
        if (redIsE4)
          acc = Elem{fpToFP8E4M3FN(ctx, ctx.rne(), acc.val), acc.np};
        if (M > 1)
          rowCache.emplace(rowKey, acc);
        redOut.elems.push_back(acc);
      }
      ec.setVal(o.getRed(), std::move(redOut));
    }
    ec.setVal(o.getResult(), std::move(out));
    if (o.getToken())
      ec.setVal(o.getToken(), AsyncTokenVal{});
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::TMEMStoreOp> {
  static bool toSMT(triton::nvidia_gpu::TMEMStoreOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &valT = std::get<TensorVal>(ec.env[o.getSrc()]);
    const auto &md = std::get<MemDescVal>(ec.env[o.getDst()]);
    const Elem &pe = std::get<TensorVal>(ec.env[o.getPred()]).elems[0];
    ec.st.addUB(ec.pathCond.land(pe.np.lnot()));
    Z3Expr active = ec.pathCond.land(pe.val.eq(ctx.bvVal(1, 1)));
    if (md.np)
      ec.st.addUB(active.land(md.np->lnot()));
    auto idxs = ec.st.mem.resolveViewIndices(md, ec.st.errorMsg);
    if (!idxs)
      return false;
    ec.st.mem.writeBuffer(md.bufId, *idxs, valT.elems, active, ec.st.ub, nullptr);
    if (o.getToken())
      ec.setVal(o.getToken(), AsyncTokenVal{});
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::TCGen5MMAOp> {
  static bool toSMT(triton::nvidia_gpu::TCGen5MMAOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &mdA = std::get<MemDescVal>(ec.env[o.getA()]);
    const auto &mdB = std::get<MemDescVal>(ec.env[o.getB()]);
    const auto &mdD = std::get<MemDescVal>(ec.env[o.getD()]);
    const Elem &predE = std::get<TensorVal>(ec.env[o.getPred()]).elems[0];
    const Elem &useDE = std::get<TensorVal>(ec.env[o.getUseD()]).elems[0];
    ec.st.addUB(ec.pathCond.land(predE.np.lnot()));
    Z3Expr active = ec.pathCond.land(predE.val.eq(ctx.bvVal(1, 1)));
    if (mdA.np)
      ec.st.addUB(active.land(mdA.np->lnot()));
    if (mdB.np)
      ec.st.addUB(active.land(mdB.np->lnot()));
    if (mdD.np)
      ec.st.addUB(active.land(mdD.np->lnot()));
    Z3Expr useDBool = useDE.val.eq(ctx.bvVal(1, 1));

    auto idxA = ec.st.mem.resolveViewIndices(mdA, ec.st.errorMsg);
    auto idxB = ec.st.mem.resolveViewIndices(mdB, ec.st.errorMsg);
    auto idxD = ec.st.mem.resolveViewIndices(mdD, ec.st.errorMsg);
    if (!idxA || !idxB || !idxD)
      return false;

    if (o.getTwoCtas())
      ec.st.addApprox("tc_gen5_mma_two_ctas");
    if (o.getMulticast())
      ec.st.addApprox("tc_gen5_mma_multicast");
    if (o.getIsAsync() || !o.getBarriers().empty())
      ec.st.addApprox("tc_gen5_mma_async");

    auto elemsA = ec.st.mem.readBuffer(mdA.bufId, *idxA, active, ec.st.ub, &mdA);
    auto elemsB = ec.st.mem.readBuffer(mdB.bufId, *idxB, active, ec.st.ub, &mdB);
    auto elemsD = ec.st.mem.readBuffer(mdD.bufId, *idxD, active, ec.st.ub, nullptr);

    int64_t M = mdA.shape[0], K = mdA.shape[1], N = mdB.shape[1];
    Type tyA = o.getAElementType();
    Type tyB = o.getBElementType();
    if (!tyA)
      tyA = mdA.elemType;
    if (!tyB)
      tyB = mdB.elemType;
    if (tyA.isF32() || tyB.isF32())
      ec.st.addApprox("tc_gen5_mma_tf32");
    bool isFP = isa<FloatType>(mdD.elemType);
    if (isFP8E4M3FN(mdD.elemType)) {
      ec.st.errorMsg = "Unsupported tc_gen5_mma f8E4M3FN accumulator";
      return false;
    }
    if (isFP) {
      auto checkAZ = [&](const std::vector<Elem> &es) {
        for (const auto &e : es) {
          if (e.anyZero && !e.anyZero->isFalse()) {
            ec.st.addApprox("fastmath_nsz_sign_observable");
            return;
          }
        }
      };
      checkAZ(elemsA);
      checkAZ(elemsB);
      checkAZ(elemsD);
    }
    if (isFP) {
      if (!isa<FloatType>(tyA) || !isa<FloatType>(tyB) || !mlirScalarToZ3Sort(ctx, tyA) ||
          !mlirScalarToZ3Sort(ctx, tyB)) {
        ec.st.errorMsg = "Unsupported tc_gen5_mma FP operand element type";
        return false;
      }
    }
    bool isUnsigned = o.getIsUnsigned();

    bool aUniformRows = true;
    for (int64_t m = 1; m < M && aUniformRows; ++m)
      for (int64_t k = 0; k < K; ++k)
        if (elemsA[m * K + k].val.raw() != elemsA[k].val.raw() ||
            elemsA[m * K + k].np.raw() != elemsA[k].np.raw()) {
          aUniformRows = false;
          break;
        }
    bool bUniformCols = true;
    for (int64_t k = 0; k < K && bUniformCols; ++k)
      for (int64_t n = 1; n < N; ++n)
        if (elemsB[k * N + n].val.raw() != elemsB[k * N].val.raw() ||
            elemsB[k * N + n].np.raw() != elemsB[k * N].np.raw()) {
          bUniformCols = false;
          break;
        }

    if (!(aUniformRows && bUniformCols) && M * N * K > 2048) {
      ec.st.addApprox("tc_gen5_mma_large");
      if (o.getToken())
        ec.setVal(o.getToken(), AsyncTokenVal{});
      return true;
    }

    auto convertFPInput = [&](const Elem &e, Type storageTy, Type semTy,
                              const Z3Sort &dstSort) -> Z3Expr {
      if (isFP8E4M3FN(semTy)) {
        Z3Expr bv = e.val.sort().isBV() ? e.val : elemToBV(ctx, e);
        return fp8E4M3FNToSort(ctx, ctx.rne(), bv, dstSort);
      }
      Z3Expr fpVal = e.val;
      if (fpVal.sort().isBV()) {
        auto srcSort = mlirScalarToZ3Sort(ctx, semTy);
        fpVal = ctx.fpFromBV(fpVal, *srcSort);
      }
      return (fpVal.sort() == dstSort) ? fpVal : ctx.fpToFP(ctx.rne(), fpVal, dstSort);
    };
    auto computeDot = [&](int64_t m, int64_t n) -> Elem {
      if (isFP) {
        Z3Sort s = elemsD[0].val.sort();
        Elem acc{ctx.fpZero(s, false), ctx.boolVal(true)};
        for (int64_t k = 0; k < K; ++k) {
          const Elem &ea = elemsA[static_cast<size_t>(m * K + k)];
          const Elem &eb = elemsB[static_cast<size_t>(k * N + n)];
          Z3Expr va = convertFPInput(ea, mdA.elemType, tyA, s);
          Z3Expr vb = convertFPInput(eb, mdB.elemType, tyB, s);
          Z3Expr prod = ctx.fpMul(ctx.rne(), va, vb);
          acc = (k == 0)
                    ? Elem{prod, ea.np.land(eb.np)}
                    : Elem{ctx.fpAdd(ctx.rne(), acc.val, prod), acc.np.land(ea.np).land(eb.np)};
        }
        return acc;
      }
      unsigned bw = elemsD[0].val.bvSize();
      Elem acc{ctx.bvVal(0, bw), ctx.boolVal(true)};
      for (int64_t k = 0; k < K; ++k) {
        const Elem &ea = elemsA[static_cast<size_t>(m * K + k)];
        const Elem &eb = elemsB[static_cast<size_t>(k * N + n)];
        Z3Expr va = (ea.val.bvSize() < bw) ? (isUnsigned ? ea.val.zext(bw - ea.val.bvSize())
                                                         : ea.val.sext(bw - ea.val.bvSize()))
                                           : ea.val;
        Z3Expr vb = (eb.val.bvSize() < bw) ? (isUnsigned ? eb.val.zext(bw - eb.val.bvSize())
                                                         : eb.val.sext(bw - eb.val.bvSize()))
                                           : eb.val;
        acc = Elem{acc.val.bvadd(va.bvmul(vb)), acc.np.land(ea.np).land(eb.np)};
      }
      return acc;
    };

    std::optional<Elem> sharedProd;
    if (aUniformRows && bUniformCols)
      sharedProd = computeDot(0, 0);

    std::vector<Elem> newElems;
    newElems.reserve(static_cast<size_t>(M * N));
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t n = 0; n < N; ++n) {
        size_t flat = static_cast<size_t>(m * N + n);
        Elem prod = sharedProd ? *sharedProd : computeDot(m, n);
        const Elem &ed = elemsD[flat];
        Elem withD = isFP ? Elem{ctx.fpAdd(ctx.rne(), ed.val, prod.val), ed.np.land(prod.np)}
                          : Elem{ed.val.bvadd(prod.val), ed.np.land(prod.np)};
        Elem chosen = iteElem(ctx, useDBool, withD, prod);
        newElems.push_back(Elem{chosen.val, chosen.np.land(useDE.np)});
      }
    }
    ec.st.mem.writeBuffer(mdD.bufId, *idxD, newElems, active, ec.st.ub, nullptr);
    if (o.getToken())
      ec.setVal(o.getToken(), AsyncTokenVal{});
    return true;
  }
};

void registerGpuSMTOps(SMTOpRegistry &reg) {
  reg.add<triton::gpu::ConvertLayoutOp>();
  reg.add<UnrealizedConversionCastOp>();
  reg.addNamed("gluon.convert_layout", passThroughLayoutToSMT);
  reg.add<triton::gpu::LocalAllocOp>();
  reg.add<triton::gpu::LocalDeallocOp>();
  reg.add<triton::gpu::BarrierOp>();
  reg.add<triton::nvidia_gpu::TMEMWaitOp>();
  reg.add<triton::gpu::LocalLoadOp>();
  reg.add<triton::gpu::LocalStoreOp>();
  reg.add<triton::gpu::MemDescIndexOp>();
  reg.add<triton::gpu::MemDescSubsliceOp>();
  reg.add<triton::gpu::MemDescTransOp>();
  reg.add<triton::gpu::MemDescReshapeOp>();
  reg.add<triton::gpu::AsyncCopyGlobalToLocalOp>();
  reg.add<triton::gpu::AsyncCommitGroupOp>();
  reg.add<triton::gpu::AsyncWaitOp>();
  reg.add<triton::nvidia_gpu::TMEMAllocOp>();
  reg.add<triton::nvidia_gpu::TMEMSubSliceOp>();
  reg.add<triton::nvidia_gpu::TMEMLoadOp>();
  reg.add<triton::nvidia_gpu::TMEMStoreOp>();
  reg.add<triton::nvidia_gpu::TCGen5MMAOp>();
}

} // namespace veriton
