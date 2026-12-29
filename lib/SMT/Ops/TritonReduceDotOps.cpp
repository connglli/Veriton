#include "../OpRegistry.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;

namespace veriton {

namespace {

static bool isMemoryFreeRegion(Region &r) {
  bool pure = true;
  r.walk([&](Operation *op) {
    if (isa<triton::StoreOp, triton::AtomicStoreOp, triton::AtomicRMWOp, triton::AtomicCASOp,
            triton::DescriptorStoreOp, triton::DescriptorScatterOp, triton::amdgpu::BufferStoreOp,
            triton::gpu::LocalAllocOp, triton::gpu::LocalDeallocOp, triton::gpu::LocalStoreOp,
            triton::gpu::AsyncCopyGlobalToLocalOp, triton::gpu::AsyncCommitGroupOp,
            triton::gpu::AsyncWaitOp, triton::nvidia_gpu::TMEMAllocOp,
            triton::nvidia_gpu::TMEMStoreOp, triton::nvidia_gpu::TCGen5MMAOp, triton::CallOp,
            func::CallOp>(op))
      pure = false;
    if (auto lo = dyn_cast<triton::LoadOp>(op); lo && lo.getIsVolatile())
      pure = false;
    if (auto eo = dyn_cast<triton::ExternElementwiseOp>(op); eo && !eo.getPure())
      pure = false;
  });
  return pure;
}

static void eraseBlockVals(llvm::DenseMap<Value, SymVal> &env, Block &blk) {
  for (BlockArgument arg : blk.getArguments())
    env.erase(arg);
  blk.walk([&](Operation *op) {
    for (Value res : op->getResults())
      env.erase(res);
  });
}

} // namespace

template <> struct OpSMT<triton::DotOp> {
  static bool toSMT(triton::DotOp o, ExecContext &ec) {
    Z3Ctx &ctx = ec.ctx();
    const auto &a = std::get<TensorVal>(ec.env[o.getA()]);
    const auto &b = std::get<TensorVal>(ec.env[o.getB()]);
    const auto &c = std::get<TensorVal>(ec.env[o.getC()]);
    // Per Triton's DotOp spec, inputPrecision only applies to f32 inputs.
    if (o.getInputPrecision() != triton::InputPrecision::IEEE &&
        (a.elemType.isF32() || b.elemType.isF32()))
      ec.st.addApprox("dot_non_ieee");
    if (o.getMaxNumImpreciseAcc() > 0 &&
        (isFP8E4M3FN(a.elemType) || isa<Float8E5M2Type>(a.elemType) || isFP8E4M3FN(b.elemType) ||
         isa<Float8E5M2Type>(b.elemType)))
      ec.st.addApprox("dot_imprecise_acc");
    int64_t batch = 1, M = 0, K = 0, N = 0;
    if (a.shape.size() == 2 && b.shape.size() == 2 && c.shape.size() == 2 &&
        a.shape[1] == b.shape[0] && c.shape[0] == a.shape[0] && c.shape[1] == b.shape[1]) {
      M = a.shape[0];
      K = a.shape[1];
      N = b.shape[1];
    } else if (a.shape.size() == 3 && b.shape.size() == 3 && c.shape.size() == 3 &&
               a.shape[0] == b.shape[0] && a.shape[0] == c.shape[0] && a.shape[2] == b.shape[1] &&
               c.shape[1] == a.shape[1] && c.shape[2] == b.shape[2]) {
      batch = a.shape[0];
      M = a.shape[1];
      K = a.shape[2];
      N = b.shape[2];
    } else {
      ec.st.errorMsg = "Unsupported tt.dot rank or shape mismatch";
      return false;
    }
    if (getShapeVec(o.getType()) != c.shape || getElemType(o.getType()) != c.elemType) {
      ec.st.errorMsg = "Unsupported tt.dot result type mismatch";
      return false;
    }
    bool aIsFP = isa<FloatType>(a.elemType);
    bool bIsFP = isa<FloatType>(b.elemType);
    bool isFP = isa<FloatType>(c.elemType);
    if (aIsFP != isFP || bIsFP != isFP) {
      ec.st.errorMsg = "Unsupported mixed float/integer tt.dot operand types";
      return false;
    }
    if (!isFP) {
      if (!isa<IntegerType>(a.elemType) || !isa<IntegerType>(b.elemType) ||
          !isa<IntegerType>(c.elemType)) {
        ec.st.errorMsg = "Unsupported non-integer tt.dot operand types";
        return false;
      }
      unsigned cbw = mlirScalarBitWidth(c.elemType);
      if (mlirScalarBitWidth(a.elemType) > cbw || mlirScalarBitWidth(b.elemType) > cbw) {
        ec.st.errorMsg = "Unsupported integer tt.dot operand wider than accumulator";
        return false;
      }
    }
    if (isFP) {
      auto checkAZ = [&](const TensorVal &tv) {
        for (const auto &e : tv.elems) {
          if (e.anyZero && !e.anyZero->isFalse()) {
            ec.st.addApprox("fastmath_nsz_sign_observable");
            return;
          }
        }
      };
      checkAZ(a);
      checkAZ(b);
      checkAZ(c);
    }
    TensorVal out{getShapeVec(o.getType()), c.elemType, {}};
    size_t totalOut = static_cast<size_t>(batch * M * N);
    out.elems.reserve(totalOut);
    std::unordered_map<std::vector<Z3_ast>, Elem, AstVecHash> dotCache;
    std::vector<Z3_ast> key;
    if (totalOut > 1)
      key.reserve(static_cast<size_t>(2 + 4 * K));
    for (int64_t bi = 0; bi < batch; ++bi) {
      for (int64_t mi = 0; mi < M; ++mi) {
        for (int64_t ni = 0; ni < N; ++ni) {
          size_t ci = static_cast<size_t>(bi * M * N + mi * N + ni);
          if (totalOut > 1) {
            key.clear();
            key.push_back(c.elems[ci].val.raw());
            key.push_back(c.elems[ci].np.raw());
            for (int64_t ki = 0; ki < K; ++ki) {
              const Elem &ea = a.elems[static_cast<size_t>(bi * M * K + mi * K + ki)];
              const Elem &eb = b.elems[static_cast<size_t>(bi * K * N + ki * N + ni)];
              key.push_back(ea.val.raw());
              key.push_back(ea.np.raw());
              key.push_back(eb.val.raw());
              key.push_back(eb.np.raw());
            }
            auto it = dotCache.find(key);
            if (it != dotCache.end()) {
              out.elems.push_back(it->second);
              continue;
            }
          }
          Elem acc = c.elems[ci];
          bool cIsE4 = isFP8E4M3FN(c.elemType);
          Z3Sort f32 = ctx.fpSort(8, 24);
          for (int64_t ki = 0; ki < K; ++ki) {
            const Elem &ea = a.elems[static_cast<size_t>(bi * M * K + mi * K + ki)];
            const Elem &eb = b.elems[static_cast<size_t>(bi * K * N + ki * N + ni)];
            if (isFP) {
              if (cIsE4) {
                Z3Expr va = isFP8E4M3FN(a.elemType)
                                ? fp8E4M3FNToSort(ctx, ctx.rne(), ea.val, f32)
                                : fp8E4M3FNToSort(ctx, ctx.rne(),
                                                  fpToFP8E4M3FN(ctx, ctx.rne(), ea.val), f32);
                Z3Expr vb = isFP8E4M3FN(b.elemType)
                                ? fp8E4M3FNToSort(ctx, ctx.rne(), eb.val, f32)
                                : fp8E4M3FNToSort(ctx, ctx.rne(),
                                                  fpToFP8E4M3FN(ctx, ctx.rne(), eb.val), f32);
                Z3Expr prod8 = fpToFP8E4M3FN(ctx, ctx.rne(), ctx.fpMul(ctx.rne(), va, vb));
                Z3Expr sum8 = fpToFP8E4M3FN(ctx, ctx.rne(),
                                            ctx.fpAdd(ctx.rne(),
                                                      fp8E4M3FNToSort(ctx, ctx.rne(), acc.val, f32),
                                                      fp8E4M3FNToSort(ctx, ctx.rne(), prod8, f32)));
                acc = Elem{sum8, acc.np.land(ea.np).land(eb.np)};
              } else {
                Z3Sort s = acc.val.sort();
                Z3Expr va =
                    isFP8E4M3FN(a.elemType)
                        ? fp8E4M3FNToSort(ctx, ctx.rne(), ea.val, s)
                        : ((ea.val.sort() == s) ? ea.val : ctx.fpToFP(ctx.rne(), ea.val, s));
                Z3Expr vb =
                    isFP8E4M3FN(b.elemType)
                        ? fp8E4M3FNToSort(ctx, ctx.rne(), eb.val, s)
                        : ((eb.val.sort() == s) ? eb.val : ctx.fpToFP(ctx.rne(), eb.val, s));
                acc = Elem{ctx.fpAdd(ctx.rne(), acc.val, ctx.fpMul(ctx.rne(), va, vb)),
                           acc.np.land(ea.np).land(eb.np)};
              }
            } else {
              unsigned bw = acc.val.bvSize();
              Z3Expr va = (ea.val.bvSize() < bw) ? ea.val.sext(bw - ea.val.bvSize()) : ea.val;
              Z3Expr vb = (eb.val.bvSize() < bw) ? eb.val.sext(bw - eb.val.bvSize()) : eb.val;
              acc = Elem{acc.val.bvadd(va.bvmul(vb)), acc.np.land(ea.np).land(eb.np)};
            }
          }
          if (totalOut > 1)
            dotCache.emplace(key, acc);
          out.elems.push_back(std::move(acc));
        }
      }
    }
    ec.setRes(*o, 0, std::move(out));
    return true;
  }
};

template <> struct OpSMT<triton::ReduceOp> {
  static bool toSMT(triton::ReduceOp o, ExecContext &ec) {
    int32_t axis = o.getAxis();
    size_t nIn = o.getSrcs().size();
    std::vector<TensorVal> srcs;
    srcs.reserve(nIn);
    for (Value s : o.getSrcs())
      srcs.push_back(std::get<TensorVal>(ec.env[s]));
    auto srcShape = srcs[0].shape;
    int64_t axisLen = srcShape[axis];
    if (axisLen <= 0) {
      ec.st.errorMsg = "Unsupported zero-sized reduction axis";
      return false;
    }
    llvm::SmallVector<int64_t, 4> outShape;
    for (size_t d = 0; d < srcShape.size(); ++d)
      if (static_cast<int32_t>(d) != axis)
        outShape.push_back(srcShape[d]);
    size_t outN = numelFromShape(outShape);
    Block &comb = o.getCombineOp().front();
    bool canMemo = (outN > 1) && !ec.recorded && isMemoryFreeRegion(o.getCombineOp());

    std::vector<std::vector<Elem>> outLists(nIn);
    std::unordered_map<std::vector<Z3_ast>, std::vector<Elem>, AstVecHash> sliceCache;
    std::vector<Z3_ast> sliceKey;
    if (canMemo)
      sliceKey.reserve(static_cast<size_t>(axisLen) * nIn * 4);
    llvm::SmallVector<int64_t, 4> oc, sc;
    for (size_t of = 0; of < outN; ++of) {
      coordsFromFlat(of, outShape, oc);
      sc = oc;
      sc.insert(sc.begin() + axis, 0);
      if (canMemo) {
        sliceKey.clear();
        for (int64_t k = 0; k < axisLen; ++k) {
          sc[axis] = k;
          size_t fk = flatFromCoords(sc, srcShape);
          for (size_t r = 0; r < nIn; ++r) {
            const Elem &e = srcs[r].elems[fk];
            sliceKey.push_back(e.val.raw());
            sliceKey.push_back(e.np.raw());
            sliceKey.push_back(e.rawBits ? e.rawBits->raw() : nullptr);
            sliceKey.push_back(e.anyZero ? e.anyZero->raw() : nullptr);
          }
        }
        if (auto it = sliceCache.find(sliceKey); it != sliceCache.end()) {
          for (size_t r = 0; r < nIn; ++r)
            outLists[r].push_back(it->second[r]);
          continue;
        }
        sc[axis] = 0;
      }
      size_t f0 = flatFromCoords(sc, srcShape);
      std::vector<SymVal> accs;
      for (size_t r = 0; r < nIn; ++r)
        accs.push_back(TensorVal{{}, srcs[r].elemType, {srcs[r].elems[f0]}});
      for (int64_t k = 1; k < axisLen; ++k) {
        sc[axis] = k;
        size_t fk = flatFromCoords(sc, srcShape);
        for (size_t r = 0; r < nIn; ++r) {
          ec.env[comb.getArgument(r)] = accs[r];
          ec.env[comb.getArgument(nIn + r)] = TensorVal{{}, srcs[r].elemType, {srcs[r].elems[fk]}};
        }
        std::vector<SymVal> nextAccs;
        if (!ec.execBlock(comb, ec.env, ec.pathCond, nextAccs, ec.recorded)) {
          eraseBlockVals(ec.env, comb);
          return false;
        }
        accs = std::move(nextAccs);
      }
      eraseBlockVals(ec.env, comb);
      std::vector<Elem> resSlice;
      resSlice.reserve(nIn);
      for (size_t r = 0; r < nIn; ++r) {
        const Elem &re = std::get<TensorVal>(accs[r]).elems[0];
        outLists[r].push_back(re);
        if (canMemo)
          resSlice.push_back(re);
      }
      if (canMemo)
        sliceCache.emplace(sliceKey, std::move(resSlice));
    }
    for (size_t r = 0; r < nIn; ++r) {
      Type rty = o->getResult(r).getType();
      ec.setRes(*o, r, TensorVal{getShapeVec(rty), getElemType(rty), std::move(outLists[r])});
    }
    return true;
  }
};

template <> struct OpSMT<triton::ScanOp> {
  static bool toSMT(triton::ScanOp o, ExecContext &ec) {
    int32_t axis = o.getAxis();
    bool rev = o.getReverse();
    size_t nIn = o.getSrcs().size();
    std::vector<TensorVal> srcs;
    srcs.reserve(nIn);
    for (Value s : o.getSrcs())
      srcs.push_back(std::get<TensorVal>(ec.env[s]));
    auto srcShape = srcs[0].shape;
    int64_t axisLen = srcShape[axis];
    if (axisLen <= 0) {
      ec.st.errorMsg = "Unsupported zero-sized scan axis";
      return false;
    }
    llvm::SmallVector<int64_t, 4> otherShape;
    for (size_t d = 0; d < srcShape.size(); ++d)
      if (static_cast<int32_t>(d) != axis)
        otherShape.push_back(srcShape[d]);
    size_t otherN = numelFromShape(otherShape);
    Block &comb = o.getCombineOp().front();
    bool canMemo = (otherN > 1) && !ec.recorded && isMemoryFreeRegion(o.getCombineOp());

    std::vector<std::vector<Elem>> outLists(nIn, std::vector<Elem>(srcs[0].numel()));
    std::unordered_map<std::vector<Z3_ast>, std::vector<std::vector<Elem>>, AstVecHash> scanCache;
    std::vector<Z3_ast> sliceKey;
    if (canMemo)
      sliceKey.reserve(static_cast<size_t>(axisLen) * nIn * 4);
    llvm::SmallVector<int64_t, 4> oc, sc;
    for (size_t of = 0; of < otherN; ++of) {
      coordsFromFlat(of, otherShape, oc);
      sc = oc;
      sc.insert(sc.begin() + axis, 0);
      if (canMemo) {
        sliceKey.clear();
        for (int64_t step = 0; step < axisLen; ++step) {
          sc[axis] = rev ? (axisLen - 1 - step) : step;
          size_t fk = flatFromCoords(sc, srcShape);
          for (size_t r = 0; r < nIn; ++r) {
            const Elem &e = srcs[r].elems[fk];
            sliceKey.push_back(e.val.raw());
            sliceKey.push_back(e.np.raw());
            sliceKey.push_back(e.rawBits ? e.rawBits->raw() : nullptr);
            sliceKey.push_back(e.anyZero ? e.anyZero->raw() : nullptr);
          }
        }
        if (auto it = scanCache.find(sliceKey); it != scanCache.end()) {
          for (int64_t step = 0; step < axisLen; ++step) {
            sc[axis] = rev ? (axisLen - 1 - step) : step;
            size_t fk = flatFromCoords(sc, srcShape);
            for (size_t r = 0; r < nIn; ++r)
              outLists[r][fk] = it->second[r][static_cast<size_t>(step)];
          }
          continue;
        }
      }
      std::vector<SymVal> accs;
      std::vector<std::vector<Elem>> lineOut;
      if (canMemo) {
        lineOut.resize(nIn);
        for (size_t r = 0; r < nIn; ++r)
          lineOut[r].reserve(static_cast<size_t>(axisLen));
      }
      for (int64_t step = 0; step < axisLen; ++step) {
        sc[axis] = rev ? (axisLen - 1 - step) : step;
        size_t fk = flatFromCoords(sc, srcShape);
        std::vector<SymVal> cur;
        for (size_t r = 0; r < nIn; ++r)
          cur.push_back(TensorVal{{}, srcs[r].elemType, {srcs[r].elems[fk]}});
        if (step == 0) {
          accs = std::move(cur);
        } else {
          for (size_t r = 0; r < nIn; ++r) {
            ec.env[comb.getArgument(r)] = accs[r];
            ec.env[comb.getArgument(nIn + r)] = cur[r];
          }
          std::vector<SymVal> nextAccs;
          if (!ec.execBlock(comb, ec.env, ec.pathCond, nextAccs, ec.recorded)) {
            eraseBlockVals(ec.env, comb);
            return false;
          }
          accs = std::move(nextAccs);
        }
        for (size_t r = 0; r < nIn; ++r) {
          const Elem &re = std::get<TensorVal>(accs[r]).elems[0];
          outLists[r][fk] = re;
          if (canMemo)
            lineOut[r].push_back(re);
        }
      }
      eraseBlockVals(ec.env, comb);
      if (canMemo)
        scanCache.emplace(sliceKey, std::move(lineOut));
    }
    for (size_t r = 0; r < nIn; ++r) {
      Type rty = o->getResult(r).getType();
      ec.setRes(*o, r, TensorVal{getShapeVec(rty), getElemType(rty), std::move(outLists[r])});
    }
    return true;
  }
};

void registerTritonReduceDotSMTOps(SMTOpRegistry &reg) {
  reg.add<triton::DotOp>();
  reg.add<triton::ReduceOp>();
  reg.add<triton::ScanOp>();
  reg.addTerminator<triton::ReduceReturnOp>();
  reg.addTerminator<triton::ScanReturnOp>();
}

} // namespace veriton
