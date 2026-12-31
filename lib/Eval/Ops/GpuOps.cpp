#include "../EvalRegistry.h"

#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;

namespace veriton {

namespace {

enum class MDCheck { Ok, UB, Error };

static CMemDesc evalSharedAlloc(EvalContext &ec, triton::gpu::MemDescType mdTy, Value src) {
  auto sh = getShapeVec(mdTy);
  Type ety = mdTy.getElementType();
  int bid = ec.st.nextBuf++;
  ec.st.smem[bid] = CSharedBuf{src ? std::get<CTensor>(ec.env[src]).elems
                                   : std::vector<CElem>(numelFromShape(sh), {true, 0}),
                               true};
  return CMemDesc{bid, sh, sh, ety, {}, {}, {}};
}

static CElem readSharedElem(const CSharedBuf &buf, int64_t k) {
  return (k >= 0 && static_cast<size_t>(k) < buf.elems.size()) ? buf.elems[static_cast<size_t>(k)]
                                                               : CElem{true, 0};
}

static void writeSharedElem(CSharedBuf &buf, int64_t k, const CElem &v) {
  if (k >= 0 && static_cast<size_t>(k) < buf.elems.size())
    buf.elems[static_cast<size_t>(k)] = v;
}

static MDCheck resolveAndCheckMemDesc(EvalContext &ec, const CMemDesc &md, bool checkPending,
                                      StringRef tag, std::vector<int64_t> &idxsOut) {
  if (md.poison) {
    ec.st.setUB((tag + " poison memdesc").str());
    return MDCheck::UB;
  }
  auto idxs = resolveMD(md);
  if (!idxs) {
    ec.st.err = ("Invalid " + tag + " view rank").str();
    return MDCheck::Error;
  }
  if (!ec.st.smem[md.bufId].alive || ec.st.hasActiveMBarrier(md.bufId, *idxs) ||
      (checkPending && ec.st.hasPendingWrite(md.bufId, *idxs))) {
    ec.st.setUB((tag + (checkPending ? " race or UAF" : " UAF")).str());
    return MDCheck::UB;
  }
  idxsOut = std::move(*idxs);
  return MDCheck::Ok;
}

static bool addSubsliceOffset(CMemDesc &out, size_t dim, int32_t off, EvalContext &ec,
                              StringRef errMsg) {
  size_t dstDim = out.perm.empty() ? dim : static_cast<size_t>(out.perm[dim]);
  if (dstDim >= out.offsets.size()) {
    ec.st.err = errMsg.str();
    return false;
  }
  out.offsets[dstDim] += off;
  return true;
}

static CTensor readMemDescTensor(const CSharedBuf &buf, const std::vector<int64_t> &idxs,
                                 Type resTy, Type elemTy) {
  CTensor out{getShapeVec(resTy), elemTy, {}};
  out.elems.reserve(idxs.size());
  for (int64_t k : idxs)
    out.elems.push_back(readSharedElem(buf, k));
  return out;
}

static void writeMemDescElems(CSharedBuf &buf, const std::vector<int64_t> &idxs,
                              const std::vector<CElem> &vals) {
  for (size_t i = 0; i < idxs.size(); ++i)
    writeSharedElem(buf, idxs[i], vals[i]);
}

} // namespace

static bool evalPassThroughLayout(Operation &op, EvalContext &ec) {
  if (!isLayoutOnlyConversionCast(op, ec.st.err))
    return false;
  ec.setR(op, 0, ec.env[op.getOperand(0)]);
  return true;
}

template <> struct OpEval<triton::gpu::ConvertLayoutOp> {
  static bool eval(triton::gpu::ConvertLayoutOp o, EvalContext &ec) {
    return evalPassThroughLayout(*o, ec);
  }
};
template <> struct OpEval<UnrealizedConversionCastOp> {
  static bool eval(UnrealizedConversionCastOp o, EvalContext &ec) {
    return evalPassThroughLayout(*o, ec);
  }
};

template <> struct OpEval<triton::gpu::LocalAllocOp> {
  static bool eval(triton::gpu::LocalAllocOp o, EvalContext &ec) {
    ec.setR(*o, 0, evalSharedAlloc(ec, cast<triton::gpu::MemDescType>(o.getType()), o.getSrc()));
    return true;
  }
};

template <> struct OpEval<triton::gpu::LocalDeallocOp> {
  static bool eval(triton::gpu::LocalDeallocOp o, EvalContext &ec) {
    const auto &md = std::get<CMemDesc>(ec.env[o.getSrc()]);
    if (md.poison) {
      ec.st.setUB("local_dealloc poison memdesc");
      return true;
    }
    if (ec.st.hasPendingWrite(md.bufId) || ec.st.hasPendingRead(md.bufId) ||
        ec.st.hasPendingBarrierOpsForBuf(md.bufId) || ec.st.hasActiveMBarrier(md.bufId) ||
        !ec.st.smem[md.bufId].alive) {
      ec.st.setUB("local_dealloc race, live mbarrier, or double-free");
      return true;
    }
    ec.st.smem[md.bufId].alive = false;
    return true;
  }
};

template <> struct OpEval<triton::gpu::BarrierOp> {
  static bool eval(triton::gpu::BarrierOp o, EvalContext &ec) {
    if (triton::gpu::bitEnumContainsAny(o.getAddrSpace(), triton::gpu::AddrSpace::Local))
      ec.st.releaseCompletedWgmmaSmemReads();
    return true;
  }
};
template <> struct OpEval<triton::nvidia_gpu::TMEMWaitOp> {
  static bool eval(triton::nvidia_gpu::TMEMWaitOp, EvalContext &) { return true; }
};

template <> struct OpEval<triton::gpu::LocalLoadOp> {
  static bool eval(triton::gpu::LocalLoadOp o, EvalContext &ec) {
    const auto &md = std::get<CMemDesc>(ec.env[o.getSrc()]);
    std::vector<int64_t> idxs;
    MDCheck st = resolveAndCheckMemDesc(ec, md, /*checkPending=*/true, "local_load", idxs);
    if (st != MDCheck::Ok)
      return st == MDCheck::UB;
    ec.setR(*o, 0, readMemDescTensor(ec.st.smem[md.bufId], idxs, o.getType(), md.elemTy));
    return true;
  }
};

template <> struct OpEval<triton::gpu::LocalStoreOp> {
  static bool eval(triton::gpu::LocalStoreOp o, EvalContext &ec) {
    const auto &vt = std::get<CTensor>(ec.env[o.getSrc()]);
    const auto &md = std::get<CMemDesc>(ec.env[o.getDst()]);
    std::vector<int64_t> idxs;
    MDCheck st = resolveAndCheckMemDesc(ec, md, /*checkPending=*/true, "local_store", idxs);
    if (st != MDCheck::Ok)
      return st == MDCheck::UB;
    if (ec.st.hasPendingRead(md.bufId, idxs)) {
      ec.st.setUB("local_store WAR race");
      return true;
    }
    writeMemDescElems(ec.st.smem[md.bufId], idxs, vt.elems);
    return true;
  }
};

template <> struct OpEval<triton::gpu::MemDescIndexOp> {
  static bool eval(triton::gpu::MemDescIndexOp o, EvalContext &ec) {
    const auto &md = std::get<CMemDesc>(ec.env[o.getSrc()]);
    if (!md.perm.empty() || !md.offsets.empty()) {
      ec.st.err = "Unsupported ttg.memdesc_index on transposed/subsliced view";
      return false;
    }
    CElem ie = std::get<CTensor>(ec.env[o.getIndex()]).elems[0];
    CMemDesc out = md;
    out.poison = md.poison || ie.poison;
    out.shape = getShapeVec(o.getType());
    out.prefix.push_back(static_cast<int64_t>(ie.bits));
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::gpu::MemDescSubsliceOp> {
  static bool eval(triton::gpu::MemDescSubsliceOp o, EvalContext &ec) {
    const auto &md = std::get<CMemDesc>(ec.env[o.getSrc()]);
    auto offs = o.getOffsets();
    size_t rank = md.shape.size();
    if (offs.size() != rank) {
      ec.st.err = "memdesc_subslice offset rank mismatch";
      return false;
    }
    CMemDesc out = md;
    out.shape = getShapeVec(o.getType());
    if (out.offsets.empty())
      out.offsets.assign(rank, 0);
    for (size_t od = 0; od < rank; ++od) {
      if (!addSubsliceOffset(out, od, offs[od], ec,
                             "memdesc_subslice permutation dimension out of range"))
        return false;
    }
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::gpu::MemDescTransOp> {
  static bool eval(triton::gpu::MemDescTransOp o, EvalContext &ec) {
    const auto &md = std::get<CMemDesc>(ec.env[o.getSrc()]);
    auto order = o.getOrder();
    size_t rank = md.shape.size();
    if (order.size() != rank) {
      ec.st.err = "memdesc_trans permutation rank mismatch";
      return false;
    }
    CMemDesc out = md;
    out.shape = getShapeVec(o.getType());
    std::vector<int32_t> newPerm(rank);
    for (size_t od = 0; od < rank; ++od) {
      int32_t srcDim = order[od];
      if (srcDim < 0 || static_cast<size_t>(srcDim) >= rank) {
        ec.st.err = "memdesc_trans permutation index out of range";
        return false;
      }
      newPerm[od] = md.perm.empty() ? srcDim : md.perm[static_cast<size_t>(srcDim)];
    }
    out.perm = std::move(newPerm);
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::gpu::MemDescReshapeOp> {
  static bool eval(triton::gpu::MemDescReshapeOp o, EvalContext &ec) {
    const auto &md = std::get<CMemDesc>(ec.env[o.getSrc()]);
    if (!md.perm.empty() || !md.offsets.empty()) {
      ec.st.err = "Unsupported ttg.memdesc_reshape on transposed/subsliced view";
      return false;
    }
    CMemDesc out = md;
    auto newShape = getShapeVec(o.getType());
    llvm::SmallVector<int64_t, 4> newBase;
    for (size_t i = 0; i < md.prefix.size() && i < md.baseShape.size(); ++i)
      newBase.push_back(md.baseShape[i]);
    newBase.append(newShape.begin(), newShape.end());
    out.shape = std::move(newShape);
    out.baseShape = std::move(newBase);
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::gpu::AsyncCopyGlobalToLocalOp> {
  static bool eval(triton::gpu::AsyncCopyGlobalToLocalOp o, EvalContext &ec) {
    const auto &pt = std::get<CTensor>(ec.env[o.getSrc()]);
    const auto &md = std::get<CMemDesc>(ec.env[o.getResult()]);
    if (md.poison) {
      ec.st.setUB("async_copy poison memdesc");
      return true;
    }
    if (!ec.st.smem[md.bufId].alive) {
      ec.st.setUB("async_copy UAF");
      return true;
    }
    const CTensor *mt = o.getMask() ? &std::get<CTensor>(ec.env[o.getMask()]) : nullptr;
    const CTensor *ot = o.getOther() ? &std::get<CTensor>(ec.env[o.getOther()]) : nullptr;
    unsigned nb = mlirScalarByteWidth(md.elemTy);
    std::vector<CElem> vals;
    std::vector<CPendingGlobalRange> globalReads;
    for (size_t i = 0; i < pt.elems.size(); ++i) {
      bool m = true;
      if (mt) {
        if (mt->elems[i].poison) {
          ec.st.setUB("async_copy poison mask");
          return true;
        }
        m = (mt->elems[i].bits & 1) != 0;
      }
      if (m) {
        if (pt.elems[i].poison) {
          ec.st.setUB("async_copy poison ptr");
          return true;
        }
        vals.push_back(o.getIsVolatile() ? ec.st.loadVolatileBytes(pt.elems[i].bits, nb, md.elemTy)
                                         : ec.st.loadBytes(pt.elems[i].bits, nb, md.elemTy));
        globalReads.push_back(CPendingGlobalRange{pt.elems[i].bits, nb});
      } else {
        vals.push_back(ot ? ot->elems[i] : CElem{false, 0});
      }
    }
    auto idxs = resolveMD(md);
    if (!idxs) {
      ec.st.err = "Invalid async_copy memdesc view rank";
      return false;
    }
    if (ec.st.hasPendingWrite(md.bufId, *idxs) || ec.st.hasPendingRead(md.bufId, *idxs) ||
        ec.st.hasActiveMBarrier(md.bufId, *idxs)) {
      ec.st.setUB("async_copy WAW/WAR/mbarrier race");
      return true;
    }
    uint32_t opId = ec.st.nextAsyncOpId++;
    ec.st.curAsync.push_back(
        {opId, md.bufId, std::move(*idxs), std::move(vals), std::move(globalReads)});
    ec.setR(*o, 0, CToken{});
    return true;
  }
};

template <> struct OpEval<triton::gpu::AsyncCommitGroupOp> {
  static bool eval(triton::gpu::AsyncCommitGroupOp o, EvalContext &ec) {
    ec.st.pendingAsync.push_back(std::move(ec.st.curAsync));
    ec.st.curAsync.clear();
    if (o->getNumResults() > 0)
      ec.setR(*o, 0, CToken{});
    return true;
  }
};

template <> struct OpEval<triton::gpu::AsyncWaitOp> {
  static bool eval(triton::gpu::AsyncWaitOp o, EvalContext &ec) {
    int32_t num = o.getNum();
    if (num < 0) {
      ec.st.err = "Unsupported negative ttg.async_wait num";
      return false;
    }
    ec.st.waitAsyncGroups(num);
    if (o->getNumResults() > 0)
      ec.setR(*o, 0, CToken{});
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::TMEMAllocOp> {
  static bool eval(triton::nvidia_gpu::TMEMAllocOp o, EvalContext &ec) {
    ec.setVal(o.getResult(),
              evalSharedAlloc(ec, cast<triton::gpu::MemDescType>(o.getType()), o.getSrc()));
    if (o.getToken())
      ec.setVal(o.getToken(), CToken{});
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::TMEMSubSliceOp> {
  static bool eval(triton::nvidia_gpu::TMEMSubSliceOp o, EvalContext &ec) {
    CMemDesc out = std::get<CMemDesc>(ec.env[o.getSrc()]);
    out.shape = getShapeVec(o.getType());
    if (out.offsets.empty())
      out.offsets.assign(out.shape.size(), 0);
    int32_t dim = o.getDim();
    if (dim < 0 || static_cast<size_t>(dim) >= out.shape.size() ||
        !addSubsliceOffset(out, static_cast<size_t>(dim), o.getOffset(), ec,
                           "tmem_subslice dim out of range"))
      return false;
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::TMEMLoadOp> {
  static bool eval(triton::nvidia_gpu::TMEMLoadOp o, EvalContext &ec) {
    const auto &md = std::get<CMemDesc>(ec.env[o.getSrc()]);
    std::vector<int64_t> idxs;
    MDCheck st = resolveAndCheckMemDesc(ec, md, /*checkPending=*/true, "tmem_load", idxs);
    if (st != MDCheck::Ok)
      return st == MDCheck::UB;
    CTensor out = readMemDescTensor(ec.st.smem[md.bufId], idxs, o.getResult().getType(), md.elemTy);
    if (o.getRed()) {
      int64_t M = out.shape[0], N = out.shape[1];
      bool isMin =
          (o.getRedOp() && *o.getRedOp() == triton::nvidia_gpu::TMEMLoadReduceModifier::MIN);
      bool doAbs = o.getAbs().value_or(false);
      bool propNaN = o.getNaN().value_or(false);
      bool redIsFP = isa<FloatType>(md.elemTy);
      if (redIsFP && !doAbs) {
        for (const auto &e : out.elems) {
          if (e.anyZero) {
            ec.st.approxHit = true;
            break;
          }
        }
      }
      unsigned rbw = mlirScalarBitWidth(md.elemTy);
      CTensor redOut{getShapeVec(o.getRed().getType()), md.elemTy, {}};
      for (int64_t m = 0; m < M; ++m) {
        auto prep = [&](CElem e) -> CElem {
          if (e.poison || !doAbs)
            return e;
          if (redIsFP)
            return {false, fromAPF(llvm::abs(toAPF(e.bits, md.elemTy)))};
          int64_t sv = toS(e.bits, rbw);
          uint64_t uv = maskU(e.bits, rbw);
          return {false, maskU(sv < 0 ? (0ULL - uv) : uv, rbw)};
        };
        CElem acc = prep(out.elems[static_cast<size_t>(m * N)]);
        for (int64_t n = 1; n < N; ++n) {
          CElem cur = prep(out.elems[static_cast<size_t>(m * N + n)]);
          if (acc.poison || cur.poison) {
            acc = {true, 0};
            continue;
          }
          if (redIsFP) {
            llvm::APFloat fa = toAPF(acc.bits, md.elemTy), fc = toAPF(cur.bits, md.elemTy);
            llvm::APFloat nr = propNaN
                                   ? (isMin ? llvm::minimum(fa, fc) : llvm::maximum(fa, fc))
                                   : (isMin ? llvm::minimumnum(fa, fc) : llvm::maximumnum(fa, fc));
            acc = {false, fromAPFCanon(nr)};
          } else {
            int64_t sa = toS(acc.bits, rbw), sc = toS(cur.bits, rbw);
            acc = (isMin ? (sc < sa) : (sc > sa)) ? cur : acc;
          }
        }
        redOut.elems.push_back(acc);
      }
      ec.setVal(o.getRed(), std::move(redOut));
    }
    ec.setVal(o.getResult(), std::move(out));
    if (o.getToken())
      ec.setVal(o.getToken(), CToken{});
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::TMEMStoreOp> {
  static bool eval(triton::nvidia_gpu::TMEMStoreOp o, EvalContext &ec) {
    const auto &vt = std::get<CTensor>(ec.env[o.getSrc()]);
    const auto &md = std::get<CMemDesc>(ec.env[o.getDst()]);
    CElem pe = std::get<CTensor>(ec.env[o.getPred()]).elems[0];
    if (pe.poison) {
      ec.st.setUB("tmem_store poison pred");
      return true;
    }
    if (pe.bits & 1) {
      std::vector<int64_t> idxs;
      MDCheck st = resolveAndCheckMemDesc(ec, md, /*checkPending=*/true, "tmem_store", idxs);
      if (st != MDCheck::Ok)
        return st == MDCheck::UB;
      if (ec.st.hasPendingRead(md.bufId, idxs)) {
        ec.st.setUB("tmem_store WAR race");
        return true;
      }
      writeMemDescElems(ec.st.smem[md.bufId], idxs, vt.elems);
    }
    if (o.getToken())
      ec.setVal(o.getToken(), CToken{});
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::TCGen5MMAOp> {
  static bool eval(triton::nvidia_gpu::TCGen5MMAOp o, EvalContext &ec) {
    const auto &mdA = std::get<CMemDesc>(ec.env[o.getA()]);
    const auto &mdB = std::get<CMemDesc>(ec.env[o.getB()]);
    const auto &mdD = std::get<CMemDesc>(ec.env[o.getD()]);
    CElem pe = std::get<CTensor>(ec.env[o.getPred()]).elems[0];
    CElem ue = std::get<CTensor>(ec.env[o.getUseD()]).elems[0];
    if (pe.poison) {
      ec.st.setUB("tc_gen5_mma poison pred");
      return true;
    }
    if (pe.bits & 1) {
      if (mdA.shape.size() != 2 || mdB.shape.size() != 2 || mdD.shape.size() != 2 ||
          mdA.shape[1] != mdB.shape[0] || mdA.shape[0] != mdD.shape[0] ||
          mdB.shape[1] != mdD.shape[1]) {
        ec.st.err = "Invalid ttng.tc_gen5_mma dimensions";
        return false;
      }
      if (mdA.poison || mdB.poison || mdD.poison) {
        ec.st.setUB("tc_gen5_mma poison memdesc");
        return true;
      }
      if (!ec.st.smem[mdA.bufId].alive || !ec.st.smem[mdB.bufId].alive ||
          !ec.st.smem[mdD.bufId].alive) {
        ec.st.setUB("tc_gen5_mma UAF");
        return true;
      }
      auto &bufA = ec.st.smem[mdA.bufId], &bufB = ec.st.smem[mdB.bufId],
           &bufD = ec.st.smem[mdD.bufId];
      auto ixAOpt = resolveMD(mdA), ixBOpt = resolveMD(mdB), ixDOpt = resolveMD(mdD);
      if (!ixAOpt || !ixBOpt || !ixDOpt) {
        ec.st.err = "Invalid tc_gen5_mma view rank";
        return false;
      }
      bool isAsync = o.getIsAsync() || !o.getBarriers().empty();
      if (o.getTwoCtas() || o.getMulticast())
        ec.st.approxHit = true;
      if (isAsync) {
        if (auto mod = o->getParentOfType<ModuleOp>()) {
          if (auto attr = mod->getAttrOfType<IntegerAttr>("ttg.num-ctas");
              attr && attr.getInt() > 1) {
            ec.st.approxHit = true;
            if (o.getToken())
              ec.setVal(o.getToken(), CToken{});
            return true;
          }
        }
      }
      const auto &ixA = *ixAOpt, &ixB = *ixBOpt, &ixD = *ixDOpt;
      if (ec.st.hasPendingWrite(mdA.bufId, ixA) || ec.st.hasPendingWrite(mdB.bufId, ixB) ||
          ec.st.hasActiveMBarrier(mdA.bufId, ixA) || ec.st.hasActiveMBarrier(mdB.bufId, ixB)) {
        ec.st.setUB("tc_gen5_mma async_copy or mbarrier hazard");
        return true;
      }
      if (ec.st.hasPendingRead(mdD.bufId, ixD) || ec.st.hasActiveMBarrier(mdD.bufId, ixD)) {
        ec.st.setUB("tc_gen5_mma TMEM async hazard");
        return true;
      }
      if ((mdA.bufId == mdD.bufId && sortedInt64Overlap(ixA, ixD)) ||
          (mdB.bufId == mdD.bufId && sortedInt64Overlap(ixB, ixD))) {
        ec.st.setUB("tc_gen5_mma self-aliasing operand and accumulator");
        return true;
      }
      // Both sync and async tc_gen5_mma pipeline onto prior pending tc_gen5_mma writes to D.
      std::vector<CElem> prevD = ec.st.readBufferForPipelinedTcGen5(mdD.bufId, ixD);
      if (ec.st.ub)
        return true;
      int64_t M = mdA.shape[0], K = mdA.shape[1], N = mdB.shape[1];
      Type tyA = o.getAElementType();
      Type tyB = o.getBElementType();
      if (!tyA)
        tyA = mdA.elemTy;
      if (!tyB)
        tyB = mdB.elemTy;
      if (tyA.isF32() || tyB.isF32())
        ec.st.approxHit = true;
      bool isFP = isa<FloatType>(mdD.elemTy), isU = o.getIsUnsigned();
      bool useD = !ue.poison && ((ue.bits & 1) != 0);
      if (isa<Float8E4M3FNType>(mdD.elemTy)) {
        ec.st.err = "Unsupported tc_gen5_mma f8E4M3FN accumulator";
        return false;
      }
      if (isFP) {
        if (!isa<FloatType>(tyA) || !isa<FloatType>(tyB) || !isSupportedEvalType(tyA) ||
            !isSupportedEvalType(tyB)) {
          ec.st.err = "Unsupported tc_gen5_mma FP operand element type";
          return false;
        }
      } else {
        if (!isa<IntegerType>(tyA) || !isa<IntegerType>(tyB) || !isa<IntegerType>(mdD.elemTy) ||
            mlirScalarBitWidth(tyA) > mlirScalarBitWidth(mdD.elemTy) ||
            mlirScalarBitWidth(tyB) > mlirScalarBitWidth(mdD.elemTy)) {
          ec.st.err = "Unsupported tc_gen5_mma integer operand element type";
          return false;
        }
      }
      auto sameCElem = [](const CElem &x, const CElem &y) {
        return x.poison == y.poison && x.bits == y.bits && x.anyZero == y.anyZero;
      };
      auto getInitD = [&](int64_t m, int64_t n) -> CElem {
        return prevD[static_cast<size_t>(m * N + n)];
      };
      bool aUniformRows = true;
      for (int64_t m = 1; m < M && aUniformRows; ++m)
        for (int64_t k = 0; k < K; ++k)
          if (!sameCElem(readSharedElem(bufA, ixA[m * K + k]), readSharedElem(bufA, ixA[k]))) {
            aUniformRows = false;
            break;
          }
      bool bUniformCols = true;
      for (int64_t k = 0; k < K && bUniformCols; ++k)
        for (int64_t n = 1; n < N; ++n)
          if (!sameCElem(readSharedElem(bufB, ixB[k * N + n]), readSharedElem(bufB, ixB[k * N]))) {
            bUniformCols = false;
            break;
          }
      bool dUniform = true;
      CElem d0 = getInitD(0, 0);
      for (int64_t m = 0; m < M && dUniform; ++m)
        for (int64_t n = 0; n < N; ++n)
          if (!sameCElem(getInitD(m, n), d0)) {
            dUniform = false;
            break;
          }
      bool canUniformShortcut = aUniformRows && bUniformCols && (!useD || dUniform);
      if (!canUniformShortcut && M * N * K > 2048) {
        ec.st.approxHit = true;
        if (o.getToken())
          ec.setVal(o.getToken(), CToken{});
        return true;
      }
      unsigned dbw = mlirScalarBitWidth(mdD.elemTy);
      unsigned abw = mlirScalarBitWidth(tyA), bbw = mlirScalarBitWidth(tyB);
      // Apply useD at k == 0 so tc_gen5_mma matches tt.dot and warp_group_dot IEEE-754 order.
      auto computeDot = [&](int64_t m, int64_t n, const CElem &initD) -> CElem {
        if (isFP) {
          if (useD && initD.anyZero)
            ec.st.approxHit = true;
          llvm::APFloat acc = llvm::APFloat::getZero(fpSem(mdD.elemTy));
          bool p = ue.poison || (useD && initD.poison);
          for (int64_t k = 0; k < K; ++k) {
            CElem ea = readSharedElem(bufA, ixA[m * K + k]);
            CElem eb = readSharedElem(bufB, ixB[k * N + n]);
            if (ea.anyZero || eb.anyZero)
              ec.st.approxHit = true;
            if (ea.poison || eb.poison) {
              p = true;
              continue;
            }
            llvm::APFloat fa = toAPF(ea.bits, tyA), fb = toAPF(eb.bits, tyB);
            bool l = false;
            if (tyA != mdD.elemTy)
              fa.convert(fpSem(mdD.elemTy), llvm::APFloat::rmNearestTiesToEven, &l);
            if (tyB != mdD.elemTy)
              fb.convert(fpSem(mdD.elemTy), llvm::APFloat::rmNearestTiesToEven, &l);
            fa.multiply(fb, llvm::APFloat::rmNearestTiesToEven);
            if (k == 0) {
              if (useD && !initD.poison) {
                acc = toAPF(initD.bits, mdD.elemTy);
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
        uint64_t acc = useD ? initD.bits : 0;
        bool p = ue.poison || (useD && initD.poison);
        for (int64_t k = 0; k < K; ++k) {
          CElem ea = readSharedElem(bufA, ixA[m * K + k]);
          CElem eb = readSharedElem(bufB, ixB[k * N + n]);
          if (ea.poison || eb.poison) {
            p = true;
            continue;
          }
          uint64_t va = isU ? maskU(ea.bits, abw) : static_cast<uint64_t>(toS(ea.bits, abw));
          uint64_t vb = isU ? maskU(eb.bits, bbw) : static_cast<uint64_t>(toS(eb.bits, bbw));
          acc = maskU(acc + va * vb, dbw);
        }
        return p ? CElem{true, 0} : CElem{false, acc};
      };
      std::vector<CElem> outD;
      if (canUniformShortcut) {
        CElem e0 = computeDot(0, 0, d0);
        outD.assign(static_cast<size_t>(M * N), e0);
      } else {
        outD.reserve(static_cast<size_t>(M * N));
        for (int64_t m = 0; m < M; ++m)
          for (int64_t n = 0; n < N; ++n)
            outD.push_back(computeDot(m, n, getInitD(m, n)));
      }
      if (!isAsync) {
        ec.st.drainAllTcGen5();
        writeMemDescElems(bufD, ixD, outD);
      } else {
        std::vector<CPendingMemRead> smemReads;
        smemReads.push_back(CPendingMemRead{mdA.bufId, ixA});
        smemReads.push_back(CPendingMemRead{mdB.bufId, ixB});
        ec.st.enqueueTcGen5Async(mdD.bufId, ixD, std::move(outD), std::move(smemReads));
        auto barriers = o.getBarriers();
        auto bPreds = o.getBarrierPreds();
        if (barriers.size() != bPreds.size()) {
          ec.st.err = "tc_gen5_mma barriers and barrier_preds count mismatch";
          return false;
        }
        if (!barriers.empty()) {
          std::vector<CMemDesc> activeBars;
          bool multiCtaBar = false;
          for (size_t bi = 0; bi < barriers.size(); ++bi) {
            CElem bpE = std::get<CTensor>(ec.env[bPreds[bi]]).elems[0];
            if (bpE.poison) {
              ec.st.setUB("tc_gen5_mma poison barrier_pred");
              continue;
            }
            if ((bpE.bits & 1) == 0)
              continue;
            const auto &barMd = std::get<CMemDesc>(ec.env[barriers[bi]]);
            if (numelFromShape(barMd.shape) != 1) {
              multiCtaBar = true;
              continue;
            }
            activeBars.push_back(barMd);
          }
          if (multiCtaBar) {
            ec.st.approxHit = true;
          } else if (!ec.st.ub && !activeBars.empty() &&
                     !ec.st.commitTcGen5ToBarriers(activeBars)) {
            return false;
          }
        }
      }
    }
    if (o.getToken())
      ec.setVal(o.getToken(), CToken{});
    return true;
  }
};

void registerGpuEvalOps(EvalOpRegistry &reg) {
  reg.add<triton::gpu::ConvertLayoutOp>();
  reg.add<UnrealizedConversionCastOp>();
  reg.addNamed("gluon.convert_layout", evalPassThroughLayout);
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
