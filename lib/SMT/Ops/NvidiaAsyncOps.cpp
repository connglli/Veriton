#include "../OpRegistry.h"
#include "DescHelpers.h"

#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;

namespace veriton {

namespace {

static std::optional<uint32_t> lookupModuleIntAttr(Operation &op, StringRef name) {
  if (auto mod = op.getParentOfType<ModuleOp>()) {
    if (auto attr = mod->getAttrOfType<IntegerAttr>(name)) {
      int64_t v = attr.getInt();
      if (v > 0 && v <= 65536)
        return static_cast<uint32_t>(v);
    }
  }
  return std::nullopt;
}

static bool checkSingleCTA(Operation &op, ExecContext &ec, const Z3Expr &active) {
  auto nctas = lookupModuleIntAttr(op, "ttg.num-ctas");
  if (nctas && *nctas > 1) {
    if (!active.isFalse())
      ec.st.addApprox("nvidia_async_multi_cta");
    return false;
  }
  return true;
}

static bool checkSingleElementBarrier(Operation &op, const MemDescVal &md, ExecContext &ec,
                                      const Z3Expr &active) {
  if (!checkSingleCTA(op, ec, active))
    return false;
  if (numelFromShape(md.shape) == 1)
    return true;
  if (!active.isFalse())
    ec.st.addApprox("mbarrier_multi_cta");
  return false;
}

static Z3Expr evalOptionalPred(ExecContext &ec, Value predV) {
  if (!predV)
    return ec.pathCond;
  const Elem &pe = std::get<TensorVal>(ec.env[predV]).elems[0];
  ec.st.addUB(ec.pathCond.land(pe.np.lnot()));
  return ec.pathCond.land(pe.np).land(pe.val.eq(ec.ctx().bvVal(1, 1)));
}

static std::optional<std::vector<SymIdx>> resolveMemDescLocal(ExecContext &ec, const MemDescVal &md,
                                                              const Z3Expr &active) {
  if (md.np)
    ec.st.addUB(active.land(md.np->lnot()));
  return ec.st.mem.resolveViewIndices(md, ec.st.errorMsg);
}

static bool isPackedFP4OrFP6Encoding(Attribute enc) {
  auto mma = dyn_cast_if_present<triton::gpu::NVMMASharedEncodingAttr>(enc);
  return mma && (mma.isPaddedFp4() || mma.isPaddedFp6());
}

} // namespace

//===----------------------------------------------------------------------===//
// MBarrier Lifecycle Ops
//===----------------------------------------------------------------------===//

template <> struct OpSMT<triton::nvidia_gpu::InitBarrierOp> {
  static bool toSMT(triton::nvidia_gpu::InitBarrierOp o, ExecContext &ec) {
    const auto &barMd = std::get<MemDescVal>(ec.env[o.getAlloc()]);
    if (!checkSingleElementBarrier(*o, barMd, ec, ec.pathCond))
      return true;
    uint32_t cnt = static_cast<uint32_t>(o.getCount());
    return ec.st.mem.initBarrier(barMd, cnt, ec.pathCond, ec.st.ub, ec.st.errorMsg);
  }
};

template <> struct OpSMT<triton::nvidia_gpu::InvalBarrierOp> {
  static bool toSMT(triton::nvidia_gpu::InvalBarrierOp o, ExecContext &ec) {
    const auto &barMd = std::get<MemDescVal>(ec.env[o.getAlloc()]);
    if (!checkSingleElementBarrier(*o, barMd, ec, ec.pathCond))
      return true;
    return ec.st.mem.invalBarrier(barMd, ec.pathCond, ec.st.ub, ec.st.errorMsg);
  }
};

template <> struct OpSMT<triton::nvidia_gpu::BarrierExpectOp> {
  static bool toSMT(triton::nvidia_gpu::BarrierExpectOp o, ExecContext &ec) {
    const auto &barMd = std::get<MemDescVal>(ec.env[o.getAlloc()]);
    Z3Expr active = evalOptionalPred(ec, o.getPred());
    if (active.isFalse())
      return true;
    if (o.getFromCTA().has_value()) {
      ec.st.addApprox("barrier_expect_cluster");
      return true;
    }
    if (!checkSingleElementBarrier(*o, barMd, ec, active))
      return true;
    uint32_t arriveDec = 1;
    if (o.getPerWarp()) {
      auto nw = lookupModuleIntAttr(*o, "ttg.num-warps");
      if (!nw) {
        ec.st.addApprox("barrier_expect_per_warp");
        return true;
      }
      arriveDec = *nw;
    }
    int32_t sz = o.getSize();
    if (sz < 0) {
      ec.st.errorMsg = "Negative ttng.barrier_expect size";
      return false;
    }
    return ec.st.mem.barrierExpect(barMd, static_cast<uint32_t>(sz), arriveDec, active, ec.st.ub,
                                   ec.st.errorMsg);
  }
};

template <> struct OpSMT<triton::nvidia_gpu::ArriveBarrierOp> {
  static bool toSMT(triton::nvidia_gpu::ArriveBarrierOp o, ExecContext &ec) {
    const auto &barMd = std::get<MemDescVal>(ec.env[o.getAlloc()]);
    Z3Expr active = evalOptionalPred(ec, o.getPred());
    if (active.isFalse())
      return true;
    if (o.getMulticastCTA() != 0 || o.getFromCTA().has_value()) {
      ec.st.addApprox("arrive_barrier_cluster");
      return true;
    }
    if (o.getSem() == triton::MemSemantic::RELAXED) {
      ec.st.addApprox("mbarrier_relaxed_sem");
      return true;
    }
    if (!checkSingleElementBarrier(*o, barMd, ec, active))
      return true;
    uint32_t cnt = static_cast<uint32_t>(o.getCount());
    if (o.getPerWarp()) {
      auto nw = lookupModuleIntAttr(*o, "ttg.num-warps");
      if (!nw) {
        ec.st.addApprox("arrive_barrier_per_warp");
        return true;
      }
      if (cnt % *nw != 0) {
        ec.st.errorMsg = "ttng.arrive_barrier per_warp count not divisible by ttg.num-warps";
        return false;
      }
    }
    return ec.st.mem.arriveBarrier(barMd, cnt, active, ec.st.ub, ec.st.errorMsg);
  }
};

template <> struct OpSMT<triton::nvidia_gpu::WaitBarrierOp> {
  static bool toSMT(triton::nvidia_gpu::WaitBarrierOp o, ExecContext &ec) {
    const auto &barMd = std::get<MemDescVal>(ec.env[o.getAlloc()]);
    Z3Expr active = evalOptionalPred(ec, o.getPred());
    if (active.isFalse())
      return true;
    if (o.getPhaseType() != triton::nvidia_gpu::MBarrierPhaseType::PRIMARY) {
      ec.st.addApprox("wait_barrier_conditional_phase");
      return true;
    }
    if (o.getSem() == triton::MemSemantic::RELAXED) {
      ec.st.addApprox("mbarrier_relaxed_sem");
      return true;
    }
    if (!checkSingleElementBarrier(*o, barMd, ec, active))
      return true;
    const Elem &phaseE = std::get<TensorVal>(ec.env[o.getPhase()]).elems[0];
    ec.st.addUB(active.land(phaseE.np.lnot()));
    return ec.st.mem.waitBarrier(barMd, phaseE.val, active.land(phaseE.np), ec.st.ub,
                                 ec.st.errorMsg);
  }
};

template <> struct OpSMT<triton::nvidia_gpu::AsyncCopyMbarrierArriveOp> {
  static bool toSMT(triton::nvidia_gpu::AsyncCopyMbarrierArriveOp o, ExecContext &ec) {
    if (ec.pathCond.isFalse())
      return true;
    const auto &barMd = std::get<MemDescVal>(ec.env[o.getBarrier()]);
    if (!checkSingleElementBarrier(*o, barMd, ec, ec.pathCond))
      return true;
    // Lowering emits unpredicated cp.async.mbarrier.arrive[.noinc] on every thread in the CTA:
    // default mode has net arrival decrement 0; noIncrement decrements by numWarps *
    // threadsPerWarp.
    uint32_t arriveDec = 0;
    uint32_t peakInc = 0;
    if (o.getNoIncrement()) {
      auto nw = lookupModuleIntAttr(*o, "ttg.num-warps");
      if (!nw) {
        ec.st.addApprox("async_copy_mbarrier_arrive_noinc");
        return true;
      }
      uint32_t tpw = lookupModuleIntAttr(*o, "ttg.threads-per-warp").value_or(32u);
      uint64_t totalThreads = static_cast<uint64_t>(*nw) * static_cast<uint64_t>(tpw);
      // Clamp above the 20-bit mbarrier max count (2^20 - 1) so huge thread counts trigger
      // exact arriveCount < arriveDec underflow UB without 32-bit multiplication wraparound.
      constexpr uint64_t kOverflowArriveDec = (1ULL << 20);
      arriveDec = static_cast<uint32_t>(std::min(totalThreads, kOverflowArriveDec));
    } else {
      auto nw = lookupModuleIntAttr(*o, "ttg.num-warps");
      if (nw) {
        uint32_t tpw = lookupModuleIntAttr(*o, "ttg.threads-per-warp").value_or(32u);
        uint64_t totalThreads = static_cast<uint64_t>(*nw) * static_cast<uint64_t>(tpw);
        peakInc = static_cast<uint32_t>(std::min<uint64_t>(totalThreads, 1ULL << 20));
      } else {
        peakInc = 1u;
      }
    }
    return ec.st.mem.asyncCopyMbarrierArrive(barMd, arriveDec, peakInc, ec.pathCond, ec.st.ub,
                                             ec.st.errorMsg);
  }
};

//===----------------------------------------------------------------------===//
// Hopper TMA Async Transfers & Proxy Fences
//===----------------------------------------------------------------------===//

template <> struct OpSMT<triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp> {
  static bool toSMT(triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    Z3Expr active = evalOptionalPred(ec, o.getPred());
    if (active.isFalse())
      return true;
    if (!checkSingleCTA(*o, ec, active))
      return true;
    if (!o.getOffsets().empty()) {
      ec.st.addApprox("tma_im2col");
      return true;
    }
    if (o.getReportValidity() != triton::ReportValidity::NONE) {
      ec.st.addApprox("tma_report_validity");
      return true;
    }
    if (o.getIsVolatile()) {
      ec.st.addApprox("tma_volatile");
      return true;
    }
    if (o.getMulticast()) {
      ec.st.addApprox("tma_multicast");
      return true;
    }
    if (!std::holds_alternative<TensorDescVal>(ec.env[o.getDesc()])) {
      ec.st.addApprox("tma_non_tiled_desc");
      return true;
    }
    auto dstMdTy = cast<triton::gpu::MemDescType>(o.getResult().getType());
    if (isPackedFP4OrFP6Encoding(dstMdTy.getEncoding())) {
      ec.st.addApprox("tma_packed_fp4_fp6");
      return true;
    }
    const auto &td = std::get<TensorDescVal>(ec.env[o.getDesc()]);
    const auto &dstMd = std::get<MemDescVal>(ec.env[o.getResult()]);
    const auto &barMd = std::get<MemDescVal>(ec.env[o.getBarrier()]);
    if (!checkSingleElementBarrier(*o, barMd, ec, active))
      return true;
    if (!isValidRankReducedDescShape(dstMd.shape, td.blockShape)) {
      ec.st.errorMsg = "Invalid async_tma_copy_global_to_local block shape";
      return false;
    }
    auto dstIdxs = resolveMemDescLocal(ec, dstMd, active);
    if (!dstIdxs)
      return false;
    Type ety = dstMd.elemType;
    unsigned nbytes = mlirScalarByteWidth(ety);
    uint64_t totalBytes64 = static_cast<uint64_t>(numelFromShape(dstMd.shape)) * nbytes;
    if (totalBytes64 > 0xFFFFFFFFULL) {
      ec.st.errorMsg = "async_tma_copy_global_to_local byte size exceeds 32-bit tx-count";
      return false;
    }
    Elem padElem = makeDescPadElem(ec, td, ety);
    std::vector<Elem> vals;
    std::vector<PendingGlobalRange> globalReads;
    vals.reserve(numelFromShape(td.blockShape));
    if (!forEachDescElemActive(
            ec, td, o.getCoord(), td.blockShape, ety, active,
            [&](size_t, const Z3Expr &addr, const Z3Expr &inBounds, const Z3Expr &laneAct) {
              Elem loaded = ec.st.loadBytes(addr, nbytes, ety, laneAct);
              vals.push_back(iteElem(ctx, inBounds, loaded, padElem));
              if (!laneAct.isFalse())
                globalReads.push_back(PendingGlobalRange{addr, nbytes, laneAct});
            }))
      return false;
    return ec.st.mem.enqueueTmaLoad(dstMd, std::move(*dstIdxs), std::move(vals),
                                    std::move(globalReads), static_cast<uint32_t>(totalBytes64),
                                    barMd, active, ec.st.ub, ec.st.errorMsg);
  }
};

template <> struct OpSMT<triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp> {
  static bool toSMT(triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp o, ExecContext &ec) {
    if (ec.pathCond.isFalse())
      return true;
    if (!checkSingleCTA(*o, ec, ec.pathCond))
      return true;
    auto srcMdTy = cast<triton::gpu::MemDescType>(o.getSrc().getType());
    if (isPackedFP4OrFP6Encoding(srcMdTy.getEncoding())) {
      ec.st.addApprox("tma_packed_fp4_fp6");
      return true;
    }
    const auto &td = std::get<TensorDescVal>(ec.env[o.getDesc()]);
    const auto &srcMd = std::get<MemDescVal>(ec.env[o.getSrc()]);
    if (!isValidRankReducedDescShape(srcMd.shape, td.blockShape)) {
      ec.st.errorMsg = "Invalid async_tma_copy_local_to_global block shape";
      return false;
    }
    auto srcIdxs = resolveMemDescLocal(ec, srcMd, ec.pathCond);
    if (!srcIdxs)
      return false;
    auto vals = ec.st.mem.readBuffer(srcMd.bufId, *srcIdxs, ec.pathCond, ec.st.ub, &srcMd);
    Type ety = srcMd.elemType;
    std::vector<PendingGlobalWrite> gwrites;
    gwrites.reserve(vals.size());
    if (!forEachDescElemActive(
            ec, td, o.getCoord(), td.blockShape, ety, ec.pathCond,
            [&](size_t f, const Z3Expr &addr, const Z3Expr &, const Z3Expr &laneAct) {
              if (!laneAct.isFalse()) {
                if (vals[f].anyZero && !vals[f].anyZero->isFalse())
                  ec.st.addApprox("fastmath_nsz_sign_observable");
                gwrites.push_back(PendingGlobalWrite{addr, vals[f], ety, laneAct});
              }
            }))
      return false;
    ec.st.mem.enqueueTmaStore(srcMd, std::move(*srcIdxs), std::move(gwrites), ec.pathCond,
                              ec.st.ub);
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::TMAStoreWaitOp> {
  static bool toSMT(triton::nvidia_gpu::TMAStoreWaitOp o, ExecContext &ec) {
    int32_t pendings = static_cast<int32_t>(o.getPendings());
    if (pendings < 0) {
      ec.st.errorMsg = "Unsupported negative ttng.async_tma_store_wait pendings";
      return false;
    }
    if (!ec.pathCond.isFalse())
      ec.st.mem.waitTmaStores(pendings, o.getReadOnly(), ec.pathCond, ec.st.ub);
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::FenceAsyncSharedOp> {
  static bool toSMT(triton::nvidia_gpu::FenceAsyncSharedOp, ExecContext &) { return true; }
};

template <> struct OpSMT<triton::nvidia_gpu::FenceMBarrierInitReleaseClusterOp> {
  static bool toSMT(triton::nvidia_gpu::FenceMBarrierInitReleaseClusterOp, ExecContext &) {
    return true;
  }
};

//===----------------------------------------------------------------------===//
// Hopper Async WarpGroup MMA & Blackwell Async TCGen5 Commit / Fence
//===----------------------------------------------------------------------===//

template <> struct OpSMT<triton::nvidia_gpu::WarpGroupDotOp> {
  static bool toSMT(triton::nvidia_gpu::WarpGroupDotOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &mdB = std::get<MemDescVal>(ec.env[o.getB()]);
    const auto &cVal = std::get<TensorVal>(ec.env[o.getC()]);

    bool aIsMemDesc = std::holds_alternative<MemDescVal>(ec.env[o.getA()]);
    llvm::SmallVector<int64_t, 4> shapeA;
    Type tyA;
    std::vector<Elem> elemsA;
    std::vector<PendingMemRead> smemReads;

    if (aIsMemDesc) {
      const auto &mdA = std::get<MemDescVal>(ec.env[o.getA()]);
      auto idxA = resolveMemDescLocal(ec, mdA, ec.pathCond);
      if (!idxA)
        return false;
      elemsA = ec.st.mem.readBuffer(mdA.bufId, *idxA, ec.pathCond, ec.st.ub, &mdA);
      shapeA = mdA.shape;
      tyA = mdA.elemType;
      if (o.getIsAsync())
        smemReads.push_back(PendingMemRead{mdA.bufId, mdA, std::move(*idxA)});
    } else {
      const auto &tA = std::get<TensorVal>(ec.env[o.getA()]);
      elemsA = tA.elems;
      shapeA = tA.shape;
      tyA = tA.elemType;
    }

    auto idxB = resolveMemDescLocal(ec, mdB, ec.pathCond);
    if (!idxB)
      return false;
    auto elemsB = ec.st.mem.readBuffer(mdB.bufId, *idxB, ec.pathCond, ec.st.ub, &mdB);
    if (o.getIsAsync())
      smemReads.push_back(PendingMemRead{mdB.bufId, mdB, std::move(*idxB)});

    if (shapeA.size() != 2 || mdB.shape.size() != 2 || cVal.shape.size() != 2 ||
        shapeA[1] != mdB.shape[0] || shapeA[0] != cVal.shape[0] || mdB.shape[1] != cVal.shape[1]) {
      ec.st.errorMsg = "Invalid ttng.warp_group_dot dimensions";
      return false;
    }

    Type tyB = mdB.elemType;
    Type tyC = cVal.elemType;
    if (o.getInputPrecision() != triton::InputPrecision::IEEE && (tyA.isF32() || tyB.isF32()))
      ec.addApprox("wgmma_non_ieee");
    if (o.getMaxNumImpreciseAcc() > 0 && (isFP8E4M3FN(tyA) || isa<Float8E5M2Type>(tyA) ||
                                          isFP8E4M3FN(tyB) || isa<Float8E5M2Type>(tyB)))
      ec.addApprox("wgmma_imprecise_acc");

    int64_t M = shapeA[0], K = shapeA[1], N = mdB.shape[1];
    bool isFP = isa<FloatType>(tyC);
    if (isFP8E4M3FN(tyC)) {
      ec.st.errorMsg = "Unsupported warp_group_dot f8E4M3FN accumulator";
      return false;
    }
    bool hasUseC = static_cast<bool>(o.getUseC());
    Elem useCE{ctx.bvVal(1, 1), ctx.boolVal(true)};
    Z3Expr useCBool = ctx.boolVal(true);
    if (hasUseC) {
      useCE = std::get<TensorVal>(ec.env[o.getUseC()]).elems[0];
      useCBool = useCE.val.eq(ctx.bvVal(1, 1));
    }

    if (isFP) {
      noteAnyZeroApprox(ec, elemsA);
      noteAnyZeroApprox(ec, elemsB);
      if (!useCBool.isFalse() && !useCE.np.isFalse())
        noteAnyZeroApprox(ec, cVal.elems);
      if (!isa<FloatType>(tyA) || !isa<FloatType>(tyB) || !mlirScalarToZ3Sort(ctx, tyA) ||
          !mlirScalarToZ3Sort(ctx, tyB)) {
        ec.st.errorMsg = "Unsupported warp_group_dot FP operand element type";
        return false;
      }
    } else {
      if (!isa<IntegerType>(tyA) || !isa<IntegerType>(tyB) || !isa<IntegerType>(tyC) ||
          mlirScalarBitWidth(tyA) > mlirScalarBitWidth(tyC) ||
          mlirScalarBitWidth(tyB) > mlirScalarBitWidth(tyC)) {
        ec.st.errorMsg = "Unsupported warp_group_dot integer operand element type";
        return false;
      }
    }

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
    bool cUniform = true;
    for (size_t i = 1; i < cVal.elems.size(); ++i)
      if (!sameElem(cVal.elems[i], cVal.elems[0])) {
        cUniform = false;
        break;
      }
    bool canUniformShortcut =
        aUniformRows && bUniformCols && (useCBool.isFalse() || useCE.np.isFalse() || cUniform);

    auto finishWgmmaSyncOrAsync = [&](TensorVal &res) {
      if (o.getIsAsync()) {
        uint32_t wid = ec.st.mem.enqueueWgmma(std::move(smemReads), ec.pathCond);
        if (!ec.pathCond.isFalse())
          res.pendingWgmma.emplace_back(wid, ec.pathCond);
      } else if (!ec.pathCond.isFalse() && ec.st.mem.hasPendingWgmma()) {
        // Synchronous warp_group_dot lowers to wgmma.commit_group + wgmma.wait_group 0,
        // draining all prior async WGMMA groups.
        auto nw = lookupModuleIntAttr(*o, "ttg.num-warps");
        if (!nw)
          ec.st.addApprox("wgmma_sync_no_num_warps");
        else
          ec.st.mem.waitWgmma(0, /*releaseSmemReads=*/(*nw <= 4), ec.pathCond);
      }
    };

    if (!canUniformShortcut && M * N * K > 2048) {
      ec.addApprox("wgmma_large");
      TensorVal dummy{cVal.shape, tyC, cVal.elems};
      finishWgmmaSyncOrAsync(dummy);
      ec.setRes(*o, 0, std::move(dummy));
      return true;
    }

    // Apply useC at k == 0 so absent useC, useC = true, and tt.dot share the exact
    // same left-associated IEEE-754 accumulation tree (((c + p0) + p1) + ...).
    auto computeDot = [&](int64_t m, int64_t n, const Elem &initC) -> Elem {
      if (isFP) {
        Z3Sort s = cVal.elems[0].val.sort();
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
            if (useCBool.isFalse()) {
              acc = prodE;
            } else {
              Elem withC{ctx.fpAdd(ctx.rne(), initC.val, prod), initC.np.land(prodNp)};
              acc = useCBool.isTrue() ? withC : iteElem(ctx, useCBool, withC, prodE);
            }
          } else {
            acc = Elem{ctx.fpAdd(ctx.rne(), acc.val, prod), acc.np.land(prodNp)};
          }
        }
        return hasUseC ? Elem{acc.val, acc.np.land(useCE.np)} : acc;
      }
      unsigned bw = cVal.elems[0].val.bvSize();
      Elem acc{ctx.bvVal(0, bw), ctx.boolVal(true)};
      for (int64_t k = 0; k < K; ++k) {
        const Elem &ea = elemsA[static_cast<size_t>(m * K + k)];
        const Elem &eb = elemsB[static_cast<size_t>(k * N + n)];
        Z3Expr va = widenIntBV(ea.val, bw, /*isUnsigned=*/false);
        Z3Expr vb = widenIntBV(eb.val, bw, /*isUnsigned=*/false);
        Z3Expr prod = va.bvmul(vb);
        Z3Expr prodNp = ea.np.land(eb.np);
        if (k == 0) {
          Elem prodE{prod, prodNp};
          if (useCBool.isFalse()) {
            acc = prodE;
          } else {
            Elem withC{initC.val.bvadd(prod), initC.np.land(prodNp)};
            acc = useCBool.isTrue() ? withC : iteElem(ctx, useCBool, withC, prodE);
          }
        } else {
          acc = Elem{acc.val.bvadd(prod), acc.np.land(prodNp)};
        }
      }
      return hasUseC ? Elem{acc.val, acc.np.land(useCE.np)} : acc;
    };

    TensorVal out{cVal.shape, tyC, {}};
    if (canUniformShortcut) {
      Elem e0 = computeDot(0, 0, cVal.elems[0]);
      out.elems.assign(static_cast<size_t>(M * N), e0);
    } else {
      out.elems.reserve(static_cast<size_t>(M * N));
      for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n)
          out.elems.push_back(computeDot(m, n, cVal.elems[static_cast<size_t>(m * N + n)]));
    }

    finishWgmmaSyncOrAsync(out);
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::WarpGroupDotWaitOp> {
  static bool toSMT(triton::nvidia_gpu::WarpGroupDotWaitOp o, ExecContext &ec) {
    int32_t pendings = static_cast<int32_t>(o.getPendings());
    if (pendings < 0) {
      ec.st.errorMsg = "Unsupported negative ttng.warp_group_dot_wait pendings";
      return false;
    }
    bool releaseSmem = true;
    if (o.getWarpGroupLocal() && !ec.pathCond.isFalse() && ec.st.mem.hasPendingWgmma()) {
      // Per Triton spec, warpGroupLocal only waits for the local warp group;
      // when num_warps > 4, other warp groups may still be reading SMEM inputs
      // until a subsequent CTA-wide ttg.barrier local.
      auto nw = lookupModuleIntAttr(*o, "ttg.num-warps");
      if (!nw) {
        ec.st.addApprox("wgmma_wait_no_num_warps");
        releaseSmem = false;
      } else if (*nw > 4) {
        releaseSmem = false;
      }
    }
    if (!ec.pathCond.isFalse())
      ec.st.mem.waitWgmma(pendings, releaseSmem, ec.pathCond);

    for (size_t i = 0; i < o.getInputs().size(); ++i) {
      SymVal v = ec.env[o.getInputs()[i]];
      if (std::holds_alternative<TensorVal>(v)) {
        auto &tv = std::get<TensorVal>(v);
        std::vector<std::pair<uint32_t, Z3Expr>> stillPending;
        for (const auto &[wid, guard] : tv.pendingWgmma) {
          Z3Expr rem = ec.st.mem.isWgmmaResultPending(wid, guard);
          if (!rem.isFalse())
            stillPending.emplace_back(wid, rem);
        }
        tv.pendingWgmma = std::move(stillPending);
      }
      ec.setRes(*o, i, std::move(v));
    }
    return true;
  }
};

template <> struct OpSMT<triton::nvidia_gpu::TCGen5CommitOp> {
  static bool toSMT(triton::nvidia_gpu::TCGen5CommitOp o, ExecContext &ec) {
    Z3Expr active = evalOptionalPred(ec, o.getPred());
    if (active.isFalse())
      return true;
    if (o.getEarlyARelease()) {
      ec.st.addApprox("tc_gen5_commit_early_a_release");
      return true;
    }
    const auto &barMd = std::get<MemDescVal>(ec.env[o.getBarrier()]);
    if (!checkSingleElementBarrier(*o, barMd, ec, active))
      return true;
    std::pair<MemDescVal, Z3Expr> barPair{barMd, active};
    return ec.st.mem.commitTcGen5ToBarriers(barPair, ec.st.ub, ec.st.errorMsg);
  }
};

template <> struct OpSMT<triton::nvidia_gpu::TCGen5FenceOp> {
  static bool toSMT(triton::nvidia_gpu::TCGen5FenceOp, ExecContext &) { return true; }
};

void registerNvidiaAsyncSMTOps(SMTOpRegistry &reg) {
  reg.add<triton::nvidia_gpu::InitBarrierOp>();
  reg.add<triton::nvidia_gpu::InvalBarrierOp>();
  reg.add<triton::nvidia_gpu::BarrierExpectOp>();
  reg.add<triton::nvidia_gpu::ArriveBarrierOp>();
  reg.add<triton::nvidia_gpu::WaitBarrierOp>();
  reg.add<triton::nvidia_gpu::AsyncCopyMbarrierArriveOp>();
  reg.add<triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp>();
  reg.add<triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp>();
  reg.add<triton::nvidia_gpu::TMAStoreWaitOp>();
  reg.add<triton::nvidia_gpu::FenceAsyncSharedOp>();
  reg.add<triton::nvidia_gpu::FenceMBarrierInitReleaseClusterOp>();
  reg.add<triton::nvidia_gpu::WarpGroupDotOp>();
  reg.add<triton::nvidia_gpu::WarpGroupDotWaitOp>();
  reg.add<triton::nvidia_gpu::TCGen5CommitOp>();
  reg.add<triton::nvidia_gpu::TCGen5FenceOp>();
}

} // namespace veriton
