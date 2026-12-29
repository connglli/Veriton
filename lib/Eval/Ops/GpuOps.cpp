#include "../EvalRegistry.h"

#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/Gluon/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;

namespace veriton {

static bool evalPassThroughLayout(Operation &op, EvalContext &ec) {
  if (op.getNumOperands() != 1 || op.getNumResults() != 1) {
    ec.st.err = "Unsupported conversion cast arity";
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
    ec.st.err = "Unsupported non-layout-only conversion cast";
    return false;
  }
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
    auto mdTy = cast<triton::gpu::MemDescType>(o.getType());
    auto sh = getShapeVec(mdTy);
    Type ety = mdTy.getElementType();
    int bid = ec.st.nextBuf++;
    CSharedBuf sb{sh, ety,
                  o.getSrc() ? std::get<CTensor>(ec.env[o.getSrc()]).elems
                             : std::vector<CElem>(numelFromShape(sh), {true, 0}),
                  true};
    ec.st.smem[bid] = std::move(sb);
    ec.setR(*o, 0, CMemDesc{bid, sh, sh, ety, {}, {}, {}});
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
    if (ec.st.hasPendingWrite(md.bufId) || !ec.st.smem[md.bufId].alive) {
      ec.st.setUB("local_dealloc race or double-free");
      return true;
    }
    ec.st.smem[md.bufId].alive = false;
    return true;
  }
};

template <> struct OpEval<triton::gpu::BarrierOp> {
  static bool eval(triton::gpu::BarrierOp, EvalContext &) { return true; }
};
template <> struct OpEval<triton::nvidia_gpu::TMEMWaitOp> {
  static bool eval(triton::nvidia_gpu::TMEMWaitOp, EvalContext &) { return true; }
};

template <> struct OpEval<triton::gpu::LocalLoadOp> {
  static bool eval(triton::gpu::LocalLoadOp o, EvalContext &ec) {
    const auto &md = std::get<CMemDesc>(ec.env[o.getSrc()]);
    if (md.poison) {
      ec.st.setUB("local_load poison memdesc");
      return true;
    }
    auto idxs = resolveMD(md);
    if (!idxs) {
      ec.st.err = "Invalid memdesc view rank";
      return false;
    }
    if (ec.st.hasPendingWrite(md.bufId, *idxs) || !ec.st.smem[md.bufId].alive) {
      ec.st.setUB("local_load race or UAF");
      return true;
    }
    const auto &buf = ec.st.smem[md.bufId];
    CTensor out{getShapeVec(o.getType()), md.elemTy, {}};
    for (int64_t k : *idxs)
      out.elems.push_back((k >= 0 && static_cast<size_t>(k) < buf.elems.size())
                              ? buf.elems[static_cast<size_t>(k)]
                              : CElem{true, 0});
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::gpu::LocalStoreOp> {
  static bool eval(triton::gpu::LocalStoreOp o, EvalContext &ec) {
    const auto &vt = std::get<CTensor>(ec.env[o.getSrc()]);
    const auto &md = std::get<CMemDesc>(ec.env[o.getDst()]);
    if (md.poison) {
      ec.st.setUB("local_store poison memdesc");
      return true;
    }
    auto idxs = resolveMD(md);
    if (!idxs) {
      ec.st.err = "Invalid memdesc view rank";
      return false;
    }
    if (ec.st.hasPendingWrite(md.bufId, *idxs) || !ec.st.smem[md.bufId].alive) {
      ec.st.setUB("local_store race or UAF");
      return true;
    }
    auto &buf = ec.st.smem[md.bufId];
    for (size_t i = 0; i < idxs->size(); ++i) {
      int64_t k = (*idxs)[i];
      if (k >= 0 && static_cast<size_t>(k) < buf.elems.size())
        buf.elems[static_cast<size_t>(k)] = vt.elems[i];
    }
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
      size_t dstDim = md.perm.empty() ? od : static_cast<size_t>(md.perm[od]);
      if (dstDim >= out.offsets.size()) {
        ec.st.err = "memdesc_subslice permutation dimension out of range";
        return false;
      }
      out.offsets[dstDim] += offs[od];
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
      } else {
        vals.push_back(ot ? ot->elems[i] : CElem{false, 0});
      }
    }
    auto idxs = resolveMD(md);
    if (!idxs) {
      ec.st.err = "Invalid async_copy memdesc view rank";
      return false;
    }
    if (ec.st.hasPendingWrite(md.bufId, *idxs)) {
      ec.st.setUB("async_copy WAW race");
      return true;
    }
    ec.st.curAsync.push_back({md.bufId, std::move(*idxs), std::move(vals)});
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
    while (!ec.st.pendingAsync.empty() && static_cast<int32_t>(ec.st.pendingAsync.size()) > num) {
      auto grp = std::move(ec.st.pendingAsync.front());
      ec.st.pendingAsync.erase(ec.st.pendingAsync.begin());
      for (const auto &c : grp) {
        auto &buf = ec.st.smem[c.bufId];
        for (size_t i = 0; i < c.idxs.size(); ++i)
          if (c.idxs[i] >= 0 && static_cast<size_t>(c.idxs[i]) < buf.elems.size())
            buf.elems[c.idxs[i]] = c.vals[i];
      }
    }
    if (o->getNumResults() > 0)
      ec.setR(*o, 0, CToken{});
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::TMEMAllocOp> {
  static bool eval(triton::nvidia_gpu::TMEMAllocOp o, EvalContext &ec) {
    auto mdTy = cast<triton::gpu::MemDescType>(o.getType());
    auto sh = getShapeVec(mdTy);
    Type ety = mdTy.getElementType();
    int bid = ec.st.nextBuf++;
    CSharedBuf sb{sh, ety,
                  o.getSrc() ? std::get<CTensor>(ec.env[o.getSrc()]).elems
                             : std::vector<CElem>(numelFromShape(sh), {true, 0}),
                  true};
    ec.st.smem[bid] = std::move(sb);
    ec.setVal(o.getResult(), CMemDesc{bid, sh, sh, ety, {}, {}, {}});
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
    if (dim < 0 || static_cast<size_t>(dim) >= out.shape.size()) {
      ec.st.err = "tmem_subslice dim out of range";
      return false;
    }
    size_t dstDim = out.perm.empty() ? static_cast<size_t>(dim)
                                     : static_cast<size_t>(out.perm[static_cast<size_t>(dim)]);
    if (dstDim >= out.offsets.size()) {
      ec.st.err = "tmem_subslice dim out of range";
      return false;
    }
    out.offsets[dstDim] += o.getOffset();
    ec.setR(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpEval<triton::nvidia_gpu::TMEMLoadOp> {
  static bool eval(triton::nvidia_gpu::TMEMLoadOp o, EvalContext &ec) {
    const auto &md = std::get<CMemDesc>(ec.env[o.getSrc()]);
    if (md.poison) {
      ec.st.setUB("tmem_load poison memdesc");
      return true;
    }
    if (!ec.st.smem[md.bufId].alive) {
      ec.st.setUB("tmem_load UAF");
      return true;
    }
    auto idxs = resolveMD(md);
    if (!idxs) {
      ec.st.err = "Invalid tmem_load view rank";
      return false;
    }
    const auto &buf = ec.st.smem[md.bufId];
    CTensor out{getShapeVec(o.getResult().getType()), md.elemTy, {}};
    for (int64_t k : *idxs)
      out.elems.push_back((k >= 0 && static_cast<size_t>(k) < buf.elems.size())
                              ? buf.elems[static_cast<size_t>(k)]
                              : CElem{true, 0});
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
      if (md.poison) {
        ec.st.setUB("tmem_store poison memdesc");
        return true;
      }
      if (!ec.st.smem[md.bufId].alive) {
        ec.st.setUB("tmem_store UAF");
        return true;
      }
      auto idxs = resolveMD(md);
      if (!idxs) {
        ec.st.err = "Invalid tmem_store view rank";
        return false;
      }
      auto &buf = ec.st.smem[md.bufId];
      for (size_t i = 0; i < idxs->size(); ++i) {
        int64_t k = (*idxs)[i];
        if (k >= 0 && static_cast<size_t>(k) < buf.elems.size())
          buf.elems[static_cast<size_t>(k)] = vt.elems[i];
      }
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
      if (ec.st.hasPendingWrite(mdA.bufId, *ixAOpt) || ec.st.hasPendingWrite(mdB.bufId, *ixBOpt)) {
        ec.st.setUB("tc_gen5_mma async_copy hazard");
        return true;
      }
      if (o.getTwoCtas() || o.getMulticast() || o.getIsAsync() || !o.getBarriers().empty())
        ec.st.approxHit = true;
      const auto &ixA = *ixAOpt, &ixB = *ixBOpt, &ixD = *ixDOpt;
      auto safeRead = [](const CSharedBuf &b, int64_t k) -> CElem {
        return (k >= 0 && static_cast<size_t>(k) < b.elems.size()) ? b.elems[static_cast<size_t>(k)]
                                                                   : CElem{true, 0};
      };
      int64_t M = mdA.shape[0], K = mdA.shape[1], N = mdB.shape[1];
      Type tyA = o.getAElementType();
      Type tyB = o.getBElementType();
      if (!tyA)
        tyA = mdA.elemTy;
      if (!tyB)
        tyB = mdB.elemTy;
      if (tyA.isF32() || tyB.isF32())
        ec.st.approxHit = true;
      bool isFP = isa<FloatType>(mdD.elemTy), isU = o.getIsUnsigned(), useD = (ue.bits & 1) != 0;
      if (isFP && (!isa<FloatType>(tyA) || !isa<FloatType>(tyB) || !isSupportedEvalType(tyA) ||
                   !isSupportedEvalType(tyB))) {
        ec.st.err = "Unsupported tc_gen5_mma FP operand element type";
        return false;
      }
      unsigned dbw = mlirScalarBitWidth(mdD.elemTy);
      unsigned abw = mlirScalarBitWidth(tyA), bbw = mlirScalarBitWidth(tyB);
      std::vector<CElem> outD(static_cast<size_t>(M * N));
      for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
          CElem prod{false, 0};
          if (isFP) {
            llvm::APFloat acc = llvm::APFloat::getZero(fpSem(mdD.elemTy));
            bool p = false;
            for (int64_t k = 0; k < K; ++k) {
              CElem ea = safeRead(bufA, ixA[m * K + k]), eb = safeRead(bufB, ixB[k * N + n]);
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
              if (k == 0)
                acc = fa;
              else
                acc.add(fa, llvm::APFloat::rmNearestTiesToEven);
            }
            prod = p ? CElem{true, 0} : CElem{false, fromAPFCanon(acc)};
          } else {
            uint64_t acc = 0;
            bool p = false;
            for (int64_t k = 0; k < K; ++k) {
              CElem ea = safeRead(bufA, ixA[m * K + k]), eb = safeRead(bufB, ixB[k * N + n]);
              if (ea.anyZero || eb.anyZero)
                ec.st.approxHit = true;
              if (ea.poison || eb.poison) {
                p = true;
                continue;
              }
              uint64_t va = isU ? maskU(ea.bits, abw) : static_cast<uint64_t>(toS(ea.bits, abw));
              uint64_t vb = isU ? maskU(eb.bits, bbw) : static_cast<uint64_t>(toS(eb.bits, bbw));
              acc = maskU(acc + va * vb, dbw);
            }
            prod = p ? CElem{true, 0} : CElem{false, acc};
          }
          CElem ed = safeRead(bufD, ixD[m * N + n]);
          if (isFP && ed.anyZero)
            ec.st.approxHit = true;
          CElem res = prod;
          if (ue.poison) {
            res = {true, 0};
          } else if (useD) {
            if (ed.poison || prod.poison)
              res = {true, 0};
            else if (isFP) {
              auto fd = toAPF(ed.bits, mdD.elemTy);
              fd.add(toAPF(prod.bits, mdD.elemTy), llvm::APFloat::rmNearestTiesToEven);
              res = {false, fromAPFCanon(fd)};
            } else {
              res = {false, maskU(ed.bits + prod.bits, dbw)};
            }
          }
          outD[static_cast<size_t>(m * N + n)] = res;
        }
      for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
          int64_t dk = ixD[m * N + n];
          if (dk >= 0 && static_cast<size_t>(dk) < bufD.elems.size())
            bufD.elems[static_cast<size_t>(dk)] = outD[static_cast<size_t>(m * N + n)];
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
