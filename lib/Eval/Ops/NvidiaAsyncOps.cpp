#include "../EvalRegistry.h"
#include "DescHelpers.h"

#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;

namespace veriton {

namespace {

static std::optional<uint32_t> lookupModuleIntAttrEval(Operation &op, StringRef name) {
  if (auto mod = op.getParentOfType<ModuleOp>()) {
    if (auto attr = mod->getAttrOfType<IntegerAttr>(name)) {
      int64_t v = attr.getInt();
      if (v > 0 && v <= 65536)
        return static_cast<uint32_t>(v);
    }
  }
  return std::nullopt;
}

static bool checkSingleCTAEval(Operation &op, EvalContext &ec) {
  auto nctas = lookupModuleIntAttrEval(op, "ttg.num-ctas");
  if (nctas && *nctas > 1) {
    ec.st.approxHit = true;
    return false;
  }
  return true;
}

static bool evalOptionalPred(EvalContext &ec, Value predV, StringRef tag, bool &activeOut) {
  if (!predV) {
    activeOut = true;
    return true;
  }
  CElem pe = std::get<CTensor>(ec.env[predV]).elems[0];
  if (pe.poison) {
    ec.st.setUB((tag + " poison pred").str());
    activeOut = false;
    return true;
  }
  activeOut = (pe.bits & 1) != 0;
  return true;
}

static bool checkSingleElemBarrierEval(Operation &op, const CMemDesc &md, EvalContext &ec) {
  if (!checkSingleCTAEval(op, ec))
    return false;
  if (numelFromShape(md.shape) == 1)
    return true;
  ec.st.approxHit = true;
  return false;
}

static CElem readSharedElemEval(const CSharedBuf &buf, int64_t k) {
  return (k >= 0 && static_cast<size_t>(k) < buf.elems.size()) ? buf.elems[static_cast<size_t>(k)]
                                                               : CElem{true, 0};
}

static bool isPackedFP4OrFP6EncodingEval(Attribute enc) {
  auto mma = dyn_cast_if_present<triton::gpu::NVMMASharedEncodingAttr>(enc);
  return mma && (mma.isPaddedFp4() || mma.isPaddedFp6());
}

} // namespace

//===----------------------------------------------------------------------===//
// MBarrier Lifecycle Ops
//===----------------------------------------------------------------------===//

template <> struct OpEval<triton::nvidia_gpu::InitBarrierOp> {
  static bool eval(triton::nvidia_gpu::InitBarrierOp o, EvalContext &ec) {
    const auto &barMd = std::get<CMemDesc>(ec.env[o.getAlloc()]);
    if (!checkSingleElemBarrierEval(*o, barMd, ec))
      return true;
    return ec.st.initBarrier(barMd, static_cast<uint32_t>(o.getCount()));
  }
};

template <> struct OpEval<triton::nvidia_gpu::InvalBarrierOp> {
  static bool eval(triton::nvidia_gpu::InvalBarrierOp o, EvalContext &ec) {
    const auto &barMd = std::get<CMemDesc>(ec.env[o.getAlloc()]);
    if (!checkSingleElemBarrierEval(*o, barMd, ec))
      return true;
    return ec.st.invalBarrier(barMd);
  }
};

template <> struct OpEval<triton::nvidia_gpu::BarrierExpectOp> {
  static bool eval(triton::nvidia_gpu::BarrierExpectOp o, EvalContext &ec) {
    bool active = false;
    evalOptionalPred(ec, o.getPred(), "barrier_expect", active);
    if (!active || ec.st.ub)
      return true;
    if (o.getFromCTA().has_value()) {
      ec.st.approxHit = true;
      return true;
    }
    const auto &barMd = std::get<CMemDesc>(ec.env[o.getAlloc()]);
    if (!checkSingleElemBarrierEval(*o, barMd, ec))
      return true;
    uint32_t arriveDec = 1;
    if (o.getPerWarp()) {
      auto nw = lookupModuleIntAttrEval(*o, "ttg.num-warps");
      if (!nw) {
        ec.st.approxHit = true;
        return true;
      }
      arriveDec = *nw;
    }
    int32_t sz = o.getSize();
    if (sz < 0) {
      ec.st.err = "Negative ttng.barrier_expect size";
      return false;
    }
    return ec.st.barrierExpect(barMd, static_cast<uint32_t>(sz), arriveDec);
  }
};

template <> struct OpEval<triton::nvidia_gpu::ArriveBarrierOp> {
  static bool eval(triton::nvidia_gpu::ArriveBarrierOp o, EvalContext &ec) {
    bool active = false;
    evalOptionalPred(ec, o.getPred(), "arrive_barrier", active);
    if (!active || ec.st.ub)
      return true;
    if (o.getMulticastCTA() != 0 || o.getFromCTA().has_value() ||
        o.getSem() == triton::MemSemantic::RELAXED) {
      ec.st.approxHit = true;
      return true;
    }
    const auto &barMd = std::get<CMemDesc>(ec.env[o.getAlloc()]);
    if (!checkSingleElemBarrierEval(*o, barMd, ec))
      return true;
    uint32_t cnt = static_cast<uint32_t>(o.getCount());
    if (o.getPerWarp()) {
      auto nw = lookupModuleIntAttrEval(*o, "ttg.num-warps");
      if (!nw) {
        ec.st.approxHit = true;
        return true;
      }
      if (cnt % *nw != 0) {
        ec.st.err = "ttng.arrive_barrier per_warp count not divisible by ttg.num-warps";
        return false;
      }
    }
    return ec.st.arriveBarrier(barMd, cnt);
  }
};

template <> struct OpEval<triton::nvidia_gpu::WaitBarrierOp> {
  static bool eval(triton::nvidia_gpu::WaitBarrierOp o, EvalContext &ec) {
    bool active = false;
    evalOptionalPred(ec, o.getPred(), "wait_barrier", active);
    if (!active || ec.st.ub)
      return true;
    if (o.getPhaseType() != triton::nvidia_gpu::MBarrierPhaseType::PRIMARY ||
        o.getSem() == triton::MemSemantic::RELAXED) {
      ec.st.approxHit = true;
      return true;
    }
    const auto &barMd = std::get<CMemDesc>(ec.env[o.getAlloc()]);
    if (!checkSingleElemBarrierEval(*o, barMd, ec))
      return true;
    CElem phaseE = std::get<CTensor>(ec.env[o.getPhase()]).elems[0];
    if (phaseE.poison) {
      ec.st.setUB("wait_barrier poison phase");
      return true;
    }
    return ec.st.waitBarrier(barMd, static_cast<uint32_t>(maskU(phaseE.bits, 32)));
  }
};

template <> struct OpEval<triton::nvidia_gpu::AsyncCopyMbarrierArriveOp> {
  static bool eval(triton::nvidia_gpu::AsyncCopyMbarrierArriveOp o, EvalContext &ec) {
    const auto &barMd = std::get<CMemDesc>(ec.env[o.getBarrier()]);
    if (!checkSingleElemBarrierEval(*o, barMd, ec))
      return true;
    uint32_t arriveDec = 0;
    uint32_t peakInc = 0;
    if (o.getNoIncrement()) {
      auto nw = lookupModuleIntAttrEval(*o, "ttg.num-warps");
      if (!nw) {
        ec.st.approxHit = true;
        return true;
      }
      uint32_t tpw = lookupModuleIntAttrEval(*o, "ttg.threads-per-warp").value_or(32u);
      uint64_t totalThreads = static_cast<uint64_t>(*nw) * static_cast<uint64_t>(tpw);
      constexpr uint64_t kOverflowArriveDec = (1ULL << 20);
      arriveDec = static_cast<uint32_t>(std::min(totalThreads, kOverflowArriveDec));
    } else {
      auto nw = lookupModuleIntAttrEval(*o, "ttg.num-warps");
      if (nw) {
        uint32_t tpw = lookupModuleIntAttrEval(*o, "ttg.threads-per-warp").value_or(32u);
        uint64_t totalThreads = static_cast<uint64_t>(*nw) * static_cast<uint64_t>(tpw);
        peakInc = static_cast<uint32_t>(std::min<uint64_t>(totalThreads, 1ULL << 20));
      } else {
        peakInc = 1u;
      }
    }
    return ec.st.asyncCopyMbarrierArrive(barMd, arriveDec, peakInc);
  }
};

//===----------------------------------------------------------------------===//
// Hopper TMA Async Transfers & Proxy Fences
//===----------------------------------------------------------------------===//

template <> struct OpEval<triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp> {
  static bool eval(triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp o, EvalContext &ec) {
    bool active = false;
    evalOptionalPred(ec, o.getPred(), "async_tma_copy_global_to_local", active);
    if (!active || ec.st.ub)
      return true;
    if (!checkSingleCTAEval(*o, ec))
      return true;
    if (!o.getOffsets().empty() || o.getReportValidity() != triton::ReportValidity::NONE ||
        o.getIsVolatile() || o.getMulticast() ||
        !std::holds_alternative<CTensorDesc>(ec.env[o.getDesc()])) {
      ec.st.approxHit = true;
      return true;
    }
    auto dstMdTy = cast<triton::gpu::MemDescType>(o.getResult().getType());
    if (isPackedFP4OrFP6EncodingEval(dstMdTy.getEncoding())) {
      ec.st.approxHit = true;
      return true;
    }
    const auto &td = std::get<CTensorDesc>(ec.env[o.getDesc()]);
    const auto &dstMd = std::get<CMemDesc>(ec.env[o.getResult()]);
    const auto &barMd = std::get<CMemDesc>(ec.env[o.getBarrier()]);
    if (!checkSingleElemBarrierEval(*o, barMd, ec))
      return true;
    if (dstMd.poison) {
      ec.st.setUB("async_tma_copy_global_to_local poison dst memdesc");
      return true;
    }
    auto dstIdxs = resolveMD(dstMd);
    if (!dstIdxs) {
      ec.st.err = "Invalid async_tma_copy_global_to_local memdesc view rank";
      return false;
    }
    Type ety = dstMd.elemTy;
    unsigned nb = mlirScalarByteWidth(ety);
    uint64_t totalBytes64 = static_cast<uint64_t>(numelFromShape(dstMd.shape)) * nb;
    if (totalBytes64 > 0xFFFFFFFFULL) {
      ec.st.err = "async_tma_copy_global_to_local byte size exceeds 32-bit tx-count";
      return false;
    }
    CElem padElem = makeDescPadElem(td, ety);
    std::vector<CElem> vals(numelFromShape(td.blockShape));
    std::vector<CPendingGlobalRange> globalReads;
    if (!forEachDescElem(ec, td, dstMd.shape, o.getCoord(), ety, "async_tma_load",
                         "async_tma_copy_global_to_local", [&](size_t f, bool inB, uint64_t addr) {
                           if (inB) {
                             vals[f] = ec.st.loadBytes(addr, nb, ety);
                             globalReads.push_back(CPendingGlobalRange{addr, nb});
                           } else {
                             vals[f] = padElem;
                           }
                         }))
      return false;
    if (ec.st.ub)
      return true;
    return ec.st.enqueueTmaLoad(dstMd, std::move(*dstIdxs), std::move(vals), std::move(globalReads),
                                static_cast<uint32_t>(totalBytes64), barMd);
  }
};

template <> struct OpEval<triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp> {
  static bool eval(triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp o, EvalContext &ec) {
    if (!checkSingleCTAEval(*o, ec))
      return true;
    auto srcMdTy = cast<triton::gpu::MemDescType>(o.getSrc().getType());
    if (isPackedFP4OrFP6EncodingEval(srcMdTy.getEncoding())) {
      ec.st.approxHit = true;
      return true;
    }
    const auto &td = std::get<CTensorDesc>(ec.env[o.getDesc()]);
    const auto &srcMd = std::get<CMemDesc>(ec.env[o.getSrc()]);
    if (srcMd.poison) {
      ec.st.setUB("async_tma_copy_local_to_global poison src memdesc");
      return true;
    }
    auto srcIdxs = resolveMD(srcMd);
    if (!srcIdxs) {
      ec.st.err = "Invalid async_tma_copy_local_to_global memdesc view rank";
      return false;
    }
    if (!ec.st.smem[srcMd.bufId].alive || ec.st.hasPendingWrite(srcMd.bufId, *srcIdxs) ||
        ec.st.hasActiveMBarrier(srcMd.bufId, *srcIdxs)) {
      ec.st.setUB("async_tma_copy_local_to_global SMEM race, mbarrier clobber, or UAF");
      return true;
    }
    const auto &buf = ec.st.smem[srcMd.bufId];
    std::vector<CElem> vals;
    vals.reserve(srcIdxs->size());
    for (int64_t k : *srcIdxs)
      vals.push_back(readSharedElemEval(buf, k));
    Type ety = srcMd.elemTy;
    std::vector<CPendingGlobalWrite> gwrites;
    if (!forEachDescElem(ec, td, srcMd.shape, o.getCoord(), ety, "async_tma_store",
                         "async_tma_copy_local_to_global", [&](size_t f, bool inB, uint64_t addr) {
                           if (inB) {
                             if (vals[f].anyZero)
                               ec.st.approxHit = true;
                             gwrites.push_back(CPendingGlobalWrite{addr, vals[f], ety});
                           }
                         }))
      return false;
    if (ec.st.ub)
      return true;
    ec.st.enqueueTmaStore(srcMd.bufId, std::move(*srcIdxs), std::move(gwrites));
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::TMAStoreWaitOp> {
  static bool eval(triton::nvidia_gpu::TMAStoreWaitOp o, EvalContext &ec) {
    int32_t pendings = static_cast<int32_t>(o.getPendings());
    if (pendings < 0) {
      ec.st.err = "Unsupported negative ttng.async_tma_store_wait pendings";
      return false;
    }
    ec.st.waitTmaStores(pendings, o.getReadOnly());
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::FenceAsyncSharedOp> {
  static bool eval(triton::nvidia_gpu::FenceAsyncSharedOp, EvalContext &) { return true; }
};

template <> struct OpEval<triton::nvidia_gpu::FenceMBarrierInitReleaseClusterOp> {
  static bool eval(triton::nvidia_gpu::FenceMBarrierInitReleaseClusterOp, EvalContext &) {
    return true;
  }
};

//===----------------------------------------------------------------------===//
// Hopper Async WGMMA & Blackwell Async TCGen5 Commit / Fence
//===----------------------------------------------------------------------===//

template <> struct OpEval<triton::nvidia_gpu::WarpGroupDotOp> {
  static bool eval(triton::nvidia_gpu::WarpGroupDotOp o, EvalContext &ec) {
    const auto &mdB = std::get<CMemDesc>(ec.env[o.getB()]);
    const auto &cVal = std::get<CTensor>(ec.env[o.getC()]);

    bool aIsMemDesc = std::holds_alternative<CMemDesc>(ec.env[o.getA()]);
    llvm::SmallVector<int64_t, 4> shapeA;
    Type tyA;
    std::vector<CElem> elemsA;
    std::vector<CPendingMemRead> smemReads;

    if (aIsMemDesc) {
      const auto &mdA = std::get<CMemDesc>(ec.env[o.getA()]);
      if (mdA.poison) {
        ec.st.setUB("warp_group_dot poison A memdesc");
        return true;
      }
      auto idxA = resolveMD(mdA);
      if (!idxA) {
        ec.st.err = "Invalid warp_group_dot A memdesc view rank";
        return false;
      }
      if (!ec.st.smem[mdA.bufId].alive || ec.st.hasPendingWrite(mdA.bufId, *idxA) ||
          ec.st.hasActiveMBarrier(mdA.bufId, *idxA)) {
        ec.st.setUB("warp_group_dot A race, mbarrier clobber, or UAF");
        return true;
      }
      const auto &bufA = ec.st.smem[mdA.bufId];
      elemsA.reserve(idxA->size());
      for (int64_t k : *idxA)
        elemsA.push_back(readSharedElemEval(bufA, k));
      shapeA = mdA.shape;
      tyA = mdA.elemTy;
      if (o.getIsAsync())
        smemReads.push_back(CPendingMemRead{mdA.bufId, std::move(*idxA)});
    } else {
      const auto &tA = std::get<CTensor>(ec.env[o.getA()]);
      elemsA = tA.elems;
      shapeA = tA.shape;
      tyA = tA.elemTy;
    }

    if (mdB.poison) {
      ec.st.setUB("warp_group_dot poison B memdesc");
      return true;
    }
    auto idxB = resolveMD(mdB);
    if (!idxB) {
      ec.st.err = "Invalid warp_group_dot B memdesc view rank";
      return false;
    }
    if (!ec.st.smem[mdB.bufId].alive || ec.st.hasPendingWrite(mdB.bufId, *idxB) ||
        ec.st.hasActiveMBarrier(mdB.bufId, *idxB)) {
      ec.st.setUB("warp_group_dot B race, mbarrier clobber, or UAF");
      return true;
    }
    const auto &bufB = ec.st.smem[mdB.bufId];
    std::vector<CElem> elemsB;
    elemsB.reserve(idxB->size());
    for (int64_t k : *idxB)
      elemsB.push_back(readSharedElemEval(bufB, k));
    if (o.getIsAsync())
      smemReads.push_back(CPendingMemRead{mdB.bufId, std::move(*idxB)});

    if (shapeA.size() != 2 || mdB.shape.size() != 2 || cVal.shape.size() != 2 ||
        shapeA[1] != mdB.shape[0] || shapeA[0] != cVal.shape[0] || mdB.shape[1] != cVal.shape[1]) {
      ec.st.err = "Invalid ttng.warp_group_dot dimensions";
      return false;
    }

    Type tyB = mdB.elemTy;
    Type tyC = cVal.elemTy;
    if (o.getInputPrecision() != triton::InputPrecision::IEEE && (tyA.isF32() || tyB.isF32()))
      ec.st.approxHit = true;
    if (o.getMaxNumImpreciseAcc() > 0 &&
        (isa<Float8E4M3FNType, Float8E5M2Type>(tyA) || isa<Float8E4M3FNType, Float8E5M2Type>(tyB)))
      ec.st.approxHit = true;

    int64_t M = shapeA[0], K = shapeA[1], N = mdB.shape[1];
    bool isFP = isa<FloatType>(tyC);
    if (isa<Float8E4M3FNType>(tyC)) {
      ec.st.err = "Unsupported warp_group_dot f8E4M3FN accumulator";
      return false;
    }
    if (isFP) {
      if (!isa<FloatType>(tyA) || !isa<FloatType>(tyB) || !isSupportedEvalType(tyA) ||
          !isSupportedEvalType(tyB)) {
        ec.st.err = "Unsupported warp_group_dot FP operand element type";
        return false;
      }
    } else {
      if (!isa<IntegerType>(tyA) || !isa<IntegerType>(tyB) || !isa<IntegerType>(tyC) ||
          mlirScalarBitWidth(tyA) > mlirScalarBitWidth(tyC) ||
          mlirScalarBitWidth(tyB) > mlirScalarBitWidth(tyC)) {
        ec.st.err = "Unsupported warp_group_dot integer operand element type";
        return false;
      }
    }

    bool hasUseC = static_cast<bool>(o.getUseC());
    CElem useCE{false, 1};
    if (hasUseC)
      useCE = std::get<CTensor>(ec.env[o.getUseC()]).elems[0];
    bool useC = !useCE.poison && ((useCE.bits & 1) != 0);

    auto sameCElem = [](const CElem &x, const CElem &y) {
      return x.poison == y.poison && x.bits == y.bits && x.anyZero == y.anyZero;
    };
    bool aUniformRows = true;
    for (int64_t m = 1; m < M && aUniformRows; ++m)
      for (int64_t k = 0; k < K; ++k)
        if (!sameCElem(elemsA[m * K + k], elemsA[k])) {
          aUniformRows = false;
          break;
        }
    bool bUniformCols = true;
    for (int64_t k = 0; k < K && bUniformCols; ++k)
      for (int64_t n = 1; n < N; ++n)
        if (!sameCElem(elemsB[k * N + n], elemsB[k * N])) {
          bUniformCols = false;
          break;
        }
    bool cUniform = true;
    for (size_t i = 1; i < cVal.elems.size(); ++i)
      if (!sameCElem(cVal.elems[i], cVal.elems[0])) {
        cUniform = false;
        break;
      }
    bool canUniformShortcut = aUniformRows && bUniformCols && (!useC || cUniform);

    auto finishWgmmaSyncOrAsync = [&](CTensor &res) {
      if (o.getIsAsync()) {
        res.pendingWgmmaId = ec.st.enqueueWgmma(std::move(smemReads));
      } else if (!ec.st.pendingWgmma.empty()) {
        auto nw = lookupModuleIntAttrEval(*o, "ttg.num-warps");
        if (!nw)
          ec.st.approxHit = true;
        else
          ec.st.waitWgmma(0, /*releaseSmemReads=*/(*nw <= 4));
      }
    };

    if (!canUniformShortcut && M * N * K > 2048) {
      ec.st.approxHit = true;
      CTensor dummy{cVal.shape, tyC, cVal.elems, 0};
      finishWgmmaSyncOrAsync(dummy);
      ec.setR(*o, 0, std::move(dummy));
      return true;
    }

    unsigned abw = mlirScalarBitWidth(tyA), bbw = mlirScalarBitWidth(tyB),
             cbw = mlirScalarBitWidth(tyC);

    // Apply useC at k == 0 so absent useC, useC = true, and tt.dot share the exact
    // same left-associated IEEE-754 accumulation tree (((c + p0) + p1) + ...).
    auto computeDot = [&](int64_t m, int64_t n, const CElem &initC) -> CElem {
      if (isFP) {
        if (useC && initC.anyZero)
          ec.st.approxHit = true;
        llvm::APFloat acc = llvm::APFloat::getZero(fpSem(tyC));
        bool p = (hasUseC && useCE.poison) || (useC && initC.poison);
        for (int64_t k = 0; k < K; ++k) {
          const CElem &ea = elemsA[static_cast<size_t>(m * K + k)];
          const CElem &eb = elemsB[static_cast<size_t>(k * N + n)];
          if (ea.anyZero || eb.anyZero)
            ec.st.approxHit = true;
          if (ea.poison || eb.poison) {
            p = true;
            continue;
          }
          llvm::APFloat fa = toAPF(ea.bits, tyA), fb = toAPF(eb.bits, tyB);
          bool l = false;
          if (tyA != tyC)
            fa.convert(fpSem(tyC), llvm::APFloat::rmNearestTiesToEven, &l);
          if (tyB != tyC)
            fb.convert(fpSem(tyC), llvm::APFloat::rmNearestTiesToEven, &l);
          fa.multiply(fb, llvm::APFloat::rmNearestTiesToEven);
          if (k == 0) {
            if (useC && !initC.poison) {
              acc = toAPF(initC.bits, tyC);
              acc.add(fa, llvm::APFloat::rmNearestTiesToEven);
            } else {
              acc = fa;
            }
          } else {
            acc.add(fa, llvm::APFloat::rmNearestTiesToEven);
          }
        }
        return p ? CElem{true, 0} : CElem{false, fromAPFCanon(acc)};
      }
      uint64_t acc = useC ? initC.bits : 0;
      bool p = (hasUseC && useCE.poison) || (useC && initC.poison);
      for (int64_t k = 0; k < K; ++k) {
        const CElem &ea = elemsA[static_cast<size_t>(m * K + k)];
        const CElem &eb = elemsB[static_cast<size_t>(k * N + n)];
        if (ea.poison || eb.poison) {
          p = true;
          continue;
        }
        uint64_t va = static_cast<uint64_t>(toS(ea.bits, abw));
        uint64_t vb = static_cast<uint64_t>(toS(eb.bits, bbw));
        acc = maskU(acc + va * vb, cbw);
      }
      return p ? CElem{true, 0} : CElem{false, acc};
    };

    CTensor out{cVal.shape, tyC, {}, 0};
    if (canUniformShortcut) {
      CElem e0 = computeDot(0, 0, cVal.elems[0]);
      out.elems.assign(static_cast<size_t>(M * N), e0);
    } else {
      out.elems.reserve(static_cast<size_t>(M * N));
      for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n)
          out.elems.push_back(computeDot(m, n, cVal.elems[static_cast<size_t>(m * N + n)]));
    }

    finishWgmmaSyncOrAsync(out);
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::WarpGroupDotWaitOp> {
  static bool eval(triton::nvidia_gpu::WarpGroupDotWaitOp o, EvalContext &ec) {
    int32_t pendings = static_cast<int32_t>(o.getPendings());
    if (pendings < 0) {
      ec.st.err = "Unsupported negative ttng.warp_group_dot_wait pendings";
      return false;
    }
    bool releaseSmem = true;
    if (o.getWarpGroupLocal() && !ec.st.pendingWgmma.empty()) {
      auto nw = lookupModuleIntAttrEval(*o, "ttg.num-warps");
      if (!nw) {
        ec.st.approxHit = true;
        releaseSmem = false;
      } else if (*nw > 4) {
        releaseSmem = false;
      }
    }
    ec.st.waitWgmma(pendings, releaseSmem);
    for (size_t i = 0; i < o.getInputs().size(); ++i) {
      CVal v = ec.env[o.getInputs()[i]];
      if (std::holds_alternative<CTensor>(v)) {
        auto &tv = std::get<CTensor>(v);
        if (tv.pendingWgmmaId != 0 && !ec.st.isWgmmaResultPending(tv.pendingWgmmaId))
          tv.pendingWgmmaId = 0;
      }
      ec.setR(*o, i, std::move(v));
    }
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::TCGen5CommitOp> {
  static bool eval(triton::nvidia_gpu::TCGen5CommitOp o, EvalContext &ec) {
    bool active = false;
    evalOptionalPred(ec, o.getPred(), "tc_gen5_commit", active);
    if (!active || ec.st.ub)
      return true;
    if (o.getEarlyARelease()) {
      ec.st.approxHit = true;
      return true;
    }
    const auto &barMd = std::get<CMemDesc>(ec.env[o.getBarrier()]);
    if (!checkSingleElemBarrierEval(*o, barMd, ec))
      return true;
    return ec.st.commitTcGen5ToBarriers({barMd});
  }
};

template <> struct OpEval<triton::nvidia_gpu::TCGen5FenceOp> {
  static bool eval(triton::nvidia_gpu::TCGen5FenceOp, EvalContext &) { return true; }
};

void registerNvidiaAsyncEvalOps(EvalOpRegistry &reg) {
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
