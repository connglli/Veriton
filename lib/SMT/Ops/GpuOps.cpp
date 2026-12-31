#include "../OpRegistry.h"

#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;

namespace veriton {

namespace {

static MemDescVal allocMemDescBuffer(ExecContext &ec, triton::gpu::MemDescType mdTy, Value src) {
  auto shape = getShapeVec(mdTy);
  Type ety = mdTy.getElementType();
  std::vector<Elem> initElems;
  if (src)
    initElems = std::get<TensorVal>(ec.env[src]).elems;
  int bid = ec.st.mem.allocBuffer(shape, ety, std::move(initElems));
  return MemDescVal{bid, shape, shape, ety, {}, {}, {}};
}

static std::optional<std::vector<SymIdx>> resolveMemDesc(ExecContext &ec, const MemDescVal &md,
                                                         const Z3Expr &active) {
  if (md.np)
    ec.st.addUB(active.land(md.np->lnot()));
  return ec.st.mem.resolveViewIndices(md, ec.st.errorMsg);
}

static bool addMemDescSubviewOffset(ExecContext &ec, MemDescVal &out, size_t dim, int32_t off,
                                    const char *errMsg) {
  size_t dstDim = out.perm.empty() ? dim : static_cast<size_t>(out.perm[dim]);
  if (dstDim >= out.subviewOffsets.size()) {
    ec.st.errorMsg = errMsg;
    return false;
  }
  if (out.subviewOffsets[dstDim].isStatic)
    out.subviewOffsets[dstDim] = SymIdx::fromConst(out.subviewOffsets[dstDim].staticVal + off);
  else
    out.subviewOffsets[dstDim] =
        SymIdx::fromSym(out.subviewOffsets[dstDim].symVal.bvadd(ec.ctx().bvVal(off, 64)));
  return true;
}

static bool passThroughLayoutToSMT(Operation &op, ExecContext &ec) {
  if (!isLayoutOnlyConversionCast(op, ec.st.errorMsg))
    return false;
  Type outTy = op.getResult(0).getType();
  const auto &in = ec.env[op.getOperand(0)];
  if (std::holds_alternative<TensorVal>(in)) {
    const auto &a = std::get<TensorVal>(in);
    ec.setRes(op, 0, TensorVal{getShapeVec(outTy), getElemType(outTy), a.elems, a.pendingWgmma});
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
    ec.setRes(*o, 0,
              allocMemDescBuffer(ec, cast<triton::gpu::MemDescType>(o.getType()), o.getSrc()));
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
  static bool toSMT(triton::gpu::BarrierOp o, ExecContext &ec) {
    if (!ec.pathCond.isFalse() &&
        triton::gpu::bitEnumContainsAny(o.getAddrSpace(), triton::gpu::AddrSpace::Local))
      ec.st.mem.releaseCompletedWgmmaSmemReads(ec.pathCond);
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::TMEMWaitOp> {
  static bool toSMT(triton::nvidia_gpu::TMEMWaitOp, ExecContext &) { return true; }
};

template <> struct OpSMT<triton::gpu::LocalLoadOp> {
  static bool toSMT(triton::gpu::LocalLoadOp o, ExecContext &ec) {
    const auto &md = std::get<MemDescVal>(ec.env[o.getSrc()]);
    auto idxs = resolveMemDesc(ec, md, ec.pathCond);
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
    auto idxs = resolveMemDesc(ec, md, ec.pathCond);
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
    bool nonWrap = (ie.val.bvSize() <= 32);
    out.prefixIndices.push_back(SymIdx::fromSym(ie.val.zextOrTrunc(64), nonWrap));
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
      if (!addMemDescSubviewOffset(ec, out, od, offs[od],
                                   "memdesc_subslice permutation dimension out of range"))
        return false;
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
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
    const TensorVal *otherT = o.getOther() ? &std::get<TensorVal>(ec.env[o.getOther()]) : nullptr;
    auto idxs = resolveMemDesc(ec, md, ec.pathCond);
    if (!idxs)
      return false;
    unsigned nbytes = mlirScalarByteWidth(md.elemType);
    std::vector<Elem> vals;
    std::vector<PendingGlobalRange> globalReads;
    vals.reserve(ptrT.numel());
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      Z3Expr m;
      Z3Expr active = evalMaskedPtrLane(ec, ep, maskT, i, m);
      Elem loaded = o.getIsVolatile() ? ec.st.loadVolatileBytes(ep.val, nbytes, md.elemType, active)
                                      : ec.st.loadBytes(ep.val, nbytes, md.elemType, active);
      if (!active.isFalse())
        globalReads.push_back(PendingGlobalRange{ep.val, nbytes, active});
      if (maskT) {
        Elem fb = otherT ? otherT->elems[i]
                         : Elem{defaultScalarVal(ctx, md.elemType, ec.st.mem.ptrBits()),
                                ctx.boolVal(true)};
        vals.push_back(iteElem(ctx, m, loaded, fb));
      } else {
        vals.push_back(loaded);
      }
    }
    ec.st.mem.enqueueAsyncCopy(md, std::move(*idxs), std::move(vals), std::move(globalReads),
                               ec.pathCond, ec.st.ub);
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
    ec.setVal(o.getResult(),
              allocMemDescBuffer(ec, cast<triton::gpu::MemDescType>(o.getType()), o.getSrc()));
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
    if (dim < 0 || static_cast<size_t>(dim) >= md.shape.size() ||
        !addMemDescSubviewOffset(ec, out, static_cast<size_t>(dim), o.getOffset(),
                                 "tmem_subslice dim out of range"))
      return false;
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::TMEMLoadOp> {
  static bool toSMT(triton::nvidia_gpu::TMEMLoadOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &md = std::get<MemDescVal>(ec.env[o.getSrc()]);
    auto idxs = resolveMemDesc(ec, md, ec.pathCond);
    if (!idxs)
      return false;
    auto elems = ec.st.mem.readBuffer(md.bufId, *idxs, ec.pathCond, ec.st.ub, &md);
    TensorVal out{getShapeVec(o.getResult().getType()), md.elemType, std::move(elems)};
    if (o.getRed()) {
      int64_t M = out.shape[0], N = out.shape[1];
      bool isMin =
          (o.getRedOp() && *o.getRedOp() == triton::nvidia_gpu::TMEMLoadReduceModifier::MIN);
      bool doAbs = o.getAbs().value_or(false);
      bool propNaN = o.getNaN().value_or(false);
      if (isa<FloatType>(md.elemType) && !doAbs)
        noteAnyZeroApprox(ec, out.elems);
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
            acc = Elem{fpMinMaxExpr(ctx, acc.val, cur.val, isMin, propNaN), acc.np.land(cur.np)};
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
    Z3Expr active = ec.pathCond.land(pe.np).land(pe.val.eq(ctx.bvVal(1, 1)));
    auto idxs = resolveMemDesc(ec, md, active);
    if (!idxs)
      return false;
    ec.st.mem.writeBuffer(md.bufId, *idxs, valT.elems, active, ec.st.ub, &md);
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
    Z3Expr active = ec.pathCond.land(predE.np).land(predE.val.eq(ctx.bvVal(1, 1)));
    if (active.isFalse()) {
      if (o.getToken())
        ec.setVal(o.getToken(), AsyncTokenVal{});
      return true;
    }
    Z3Expr useDBool = useDE.val.eq(ctx.bvVal(1, 1));

    if (mdA.shape.size() != 2 || mdB.shape.size() != 2 || mdD.shape.size() != 2 ||
        mdA.shape[1] != mdB.shape[0] || mdA.shape[0] != mdD.shape[0] ||
        mdB.shape[1] != mdD.shape[1]) {
      ec.st.errorMsg = "Invalid ttng.tc_gen5_mma dimensions";
      return false;
    }

    auto idxA = resolveMemDesc(ec, mdA, active);
    auto idxB = resolveMemDesc(ec, mdB, active);
    auto idxD = resolveMemDesc(ec, mdD, active);
    if (!idxA || !idxB || !idxD)
      return false;

    bool isAsync = o.getIsAsync() || !o.getBarriers().empty();
    if (!active.isFalse()) {
      if (o.getTwoCtas())
        ec.st.addApprox("tc_gen5_mma_two_ctas");
      if (o.getMulticast())
        ec.st.addApprox("tc_gen5_mma_multicast");
      if (isAsync) {
        if (auto mod = o->getParentOfType<ModuleOp>()) {
          if (auto attr = mod->getAttrOfType<IntegerAttr>("ttg.num-ctas");
              attr && attr.getInt() > 1) {
            ec.st.addApprox("nvidia_async_multi_cta");
            if (o.getToken())
              ec.setVal(o.getToken(), AsyncTokenVal{});
            return true;
          }
        }
      }
    }

    // Both sync and async tc_gen5_mma check TMEM WAR hazards and operand/accumulator aliasing,
    // and pipeline onto prior in-flight tc_gen5_mma writes to D (sync lowers to async + wait).
    ec.st.addUB(ec.st.mem.hasPendingReadFrom(mdD, active, &(*idxD)));
    if (mdA.bufId == mdD.bufId)
      ec.st.addUB(active.land(ec.st.mem.viewsMayOverlap(mdA.bufId, mdA, *idxA, mdD, &(*idxD))));
    if (mdB.bufId == mdD.bufId)
      ec.st.addUB(active.land(ec.st.mem.viewsMayOverlap(mdB.bufId, mdB, *idxB, mdD, &(*idxD))));

    auto elemsA = ec.st.mem.readBuffer(mdA.bufId, *idxA, active, ec.st.ub, &mdA);
    auto elemsB = ec.st.mem.readBuffer(mdB.bufId, *idxB, active, ec.st.ub, &mdB);
    auto elemsD = ec.st.mem.readBufferForPipelinedTcGen5(mdD.bufId, mdD, *idxD, active, ec.st.ub);

    int64_t M = mdA.shape[0], K = mdA.shape[1], N = mdB.shape[1];
    Type tyA = o.getAElementType();
    Type tyB = o.getBElementType();
    if (!tyA)
      tyA = mdA.elemType;
    if (!tyB)
      tyB = mdB.elemType;
    if (!active.isFalse() && (tyA.isF32() || tyB.isF32()))
      ec.st.addApprox("tc_gen5_mma_tf32");
    bool isFP = isa<FloatType>(mdD.elemType);
    if (isFP8E4M3FN(mdD.elemType)) {
      ec.st.errorMsg = "Unsupported tc_gen5_mma f8E4M3FN accumulator";
      return false;
    }
    if (isFP) {
      if (!active.isFalse()) {
        noteAnyZeroApprox(ec, elemsA);
        noteAnyZeroApprox(ec, elemsB);
        if (!useDBool.isFalse() && !useDE.np.isFalse())
          noteAnyZeroApprox(ec, elemsD);
      }
      if (!isa<FloatType>(tyA) || !isa<FloatType>(tyB) || !mlirScalarToZ3Sort(ctx, tyA) ||
          !mlirScalarToZ3Sort(ctx, tyB)) {
        ec.st.errorMsg = "Unsupported tc_gen5_mma FP operand element type";
        return false;
      }
    } else {
      if (!isa<IntegerType>(tyA) || !isa<IntegerType>(tyB) || !isa<IntegerType>(mdD.elemType) ||
          mlirScalarBitWidth(tyA) > mlirScalarBitWidth(mdD.elemType) ||
          mlirScalarBitWidth(tyB) > mlirScalarBitWidth(mdD.elemType)) {
        ec.st.errorMsg = "Unsupported tc_gen5_mma integer operand element type";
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
    bool dUniform = true;
    for (size_t i = 1; i < elemsD.size(); ++i)
      if (!sameElem(elemsD[i], elemsD[0])) {
        dUniform = false;
        break;
      }
    bool canUniformShortcut =
        aUniformRows && bUniformCols && (useDBool.isFalse() || useDE.np.isFalse() || dUniform);

    if (!canUniformShortcut && M * N * K > 2048) {
      if (!active.isFalse())
        ec.st.addApprox("tc_gen5_mma_large");
      if (o.getToken())
        ec.setVal(o.getToken(), AsyncTokenVal{});
      return true;
    }

    // Apply useD at k == 0 so tc_gen5_mma matches tt.dot and warp_group_dot IEEE-754 order.
    auto computeDot = [&](int64_t m, int64_t n, const Elem &initD) -> Elem {
      if (isFP) {
        Z3Sort s = elemsD[0].val.sort();
        Elem acc{ctx.fpZero(s, false), ctx.boolVal(true)};
        for (int64_t k = 0; k < K; ++k) {
          const Elem &ea = elemsA[static_cast<size_t>(m * K + k)];
          const Elem &eb = elemsB[static_cast<size_t>(k * N + n)];
          Z3Expr va = castFPToSort(ctx, ea, tyA, s);
          Z3Expr vb = castFPToSort(ctx, eb, tyB, s);
          Z3Expr prod = ctx.fpMul(ctx.rne(), va, vb);
          Z3Expr prodNp = ea.np.land(eb.np);
          if (k == 0) {
            Elem prodE{prod, prodNp};
            if (useDBool.isFalse()) {
              acc = prodE;
            } else {
              Elem withD{ctx.fpAdd(ctx.rne(), initD.val, prod), initD.np.land(prodNp)};
              acc = useDBool.isTrue() ? withD : iteElem(ctx, useDBool, withD, prodE);
            }
          } else {
            acc = Elem{ctx.fpAdd(ctx.rne(), acc.val, prod), acc.np.land(prodNp)};
          }
        }
        return Elem{acc.val, acc.np.land(useDE.np)};
      }
      unsigned bw = elemsD[0].val.bvSize();
      Elem acc{ctx.bvVal(0, bw), ctx.boolVal(true)};
      for (int64_t k = 0; k < K; ++k) {
        const Elem &ea = elemsA[static_cast<size_t>(m * K + k)];
        const Elem &eb = elemsB[static_cast<size_t>(k * N + n)];
        Z3Expr va = widenIntBV(ea.val, bw, isUnsigned);
        Z3Expr vb = widenIntBV(eb.val, bw, isUnsigned);
        Z3Expr prod = va.bvmul(vb);
        Z3Expr prodNp = ea.np.land(eb.np);
        if (k == 0) {
          Elem prodE{prod, prodNp};
          if (useDBool.isFalse()) {
            acc = prodE;
          } else {
            Elem withD{initD.val.bvadd(prod), initD.np.land(prodNp)};
            acc = useDBool.isTrue() ? withD : iteElem(ctx, useDBool, withD, prodE);
          }
        } else {
          acc = Elem{acc.val.bvadd(prod), acc.np.land(prodNp)};
        }
      }
      return Elem{acc.val, acc.np.land(useDE.np)};
    };

    std::vector<Elem> newElems;
    if (canUniformShortcut) {
      Elem e0 = computeDot(0, 0, elemsD[0]);
      newElems.assign(static_cast<size_t>(M * N), e0);
    } else {
      newElems.reserve(static_cast<size_t>(M * N));
      for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n)
          newElems.push_back(computeDot(m, n, elemsD[static_cast<size_t>(m * N + n)]));
    }
    if (!isAsync) {
      // Sync tc_gen5_mma lowers to async tc_gen5_mma + commit + wait, draining all prior
      // pending tc_gen5_mma ops in FIFO order before writing its own accumulator result.
      ec.st.mem.drainAllTcGen5(active);
      ec.st.mem.applyBufferWrite(mdD.bufId, *idxD, newElems, active);
    } else {
      std::vector<PendingMemRead> smemReads;
      smemReads.push_back(PendingMemRead{mdA.bufId, mdA, std::move(*idxA)});
      smemReads.push_back(PendingMemRead{mdB.bufId, mdB, std::move(*idxB)});
      ec.st.mem.enqueueTcGen5Async(mdD, std::move(*idxD), std::move(newElems), std::move(smemReads),
                                   active);
      auto barriers = o.getBarriers();
      auto bPreds = o.getBarrierPreds();
      if (barriers.size() != bPreds.size()) {
        ec.st.errorMsg = "tc_gen5_mma barriers and barrier_preds count mismatch";
        return false;
      }
      if (!barriers.empty()) {
        std::vector<std::pair<MemDescVal, Z3Expr>> barPairs;
        barPairs.reserve(barriers.size());
        bool multiCtaBar = false;
        for (size_t bi = 0; bi < barriers.size(); ++bi) {
          const auto &barMd = std::get<MemDescVal>(ec.env[barriers[bi]]);
          const Elem &bpE = std::get<TensorVal>(ec.env[bPreds[bi]]).elems[0];
          ec.st.addUB(active.land(bpE.np.lnot()));
          Z3Expr bAct = active.land(bpE.np).land(bpE.val.eq(ctx.bvVal(1, 1)));
          if (numelFromShape(barMd.shape) != 1) {
            if (!bAct.isFalse())
              multiCtaBar = true;
            continue;
          }
          barPairs.emplace_back(barMd, bAct);
        }
        if (multiCtaBar) {
          ec.st.addApprox("mbarrier_multi_cta");
        } else if (!ec.st.mem.commitTcGen5ToBarriers(barPairs, ec.st.ub, ec.st.errorMsg)) {
          return false;
        }
      }
    }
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
