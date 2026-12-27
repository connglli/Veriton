#include "SemanticsDetail.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

namespace veriton {

namespace {

static bool isMemoryFreeRegion(Region &r) {
  bool pure = true;
  r.walk([&](Operation *op) {
    if (isa<triton::StoreOp, triton::AtomicStoreOp, triton::AtomicRMWOp,
            triton::AtomicCASOp, triton::amdgpu::BufferStoreOp,
            triton::gpu::LocalAllocOp, triton::gpu::LocalDeallocOp,
            triton::gpu::LocalStoreOp, triton::gpu::AsyncCopyGlobalToLocalOp,
            triton::gpu::AsyncCommitGroupOp, triton::gpu::AsyncWaitOp,
            triton::nvidia_gpu::TMEMAllocOp, triton::nvidia_gpu::TMEMStoreOp,
            triton::nvidia_gpu::TCGen5MMAOp>(op))
      pure = false;
    if (auto lo = dyn_cast<triton::LoadOp>(op); lo && lo.getIsVolatile())
      pure = false;
  });
  return pure;
}

} // namespace

std::optional<bool> execTritonOp(Operation &op, ExecContext &ec) {
  Z3Ctx &ctx = ec.ctx();

  if (op.getName().getStringRef() == "tt.cat") {
    const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
    const auto &b = std::get<TensorVal>(ec.env[op.getOperand(1)]);
    TensorVal out{getShapeVec(op.getResult(0).getType()), a.elemType, a.elems};
    out.elems.insert(out.elems.end(), b.elems.begin(), b.elems.end());
    ec.setRes(op, 0, std::move(out));
    return true;
  }

  return llvm::TypeSwitch<Operation *, std::optional<bool>>(&op)
      .Case<triton::MulhiUIOp>([&](auto) {
        return ec.runIntBinOp(op, [](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) {
          unsigned bw = x.bvSize();
          return x.zext(bw).bvmul(y.zext(bw)).extract(2 * bw - 1, bw);
        });
      })
      .Case<triton::PreciseDivFOp>([&](auto) {
        return ec.runFPBinOp(op, arith::FastMathFlags::none,
                             [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpDiv(ctx.rne(), x, y); });
      })
      .Case<triton::PreciseSqrtOp>([&](auto) {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          return Elem{ctx.fpSqrt(ctx.rne(), e.val), e.np};
        });
        ec.setRes(op, 0, TensorVal{a.shape, a.elemType, std::move(elems)});
        return true;
      })
      .Case<triton::BitcastOp>([&](auto) -> bool {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        Type rty = op.getResult(0).getType();
        Type dstEt = getElemType(rty);
        auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt, ec.st.mem.ptrBits());
        if (!dstSortOpt) {
          ec.st.errorMsg = "Unsupported bitcast destination type";
          return false;
        }
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          Z3Expr bv = elemToBV(ctx, e);
          if (dstSortOpt->isFP())
            return Elem{ctx.fpFromBV(bv, *dstSortOpt), e.np, bv, std::nullopt};
          return Elem{bv, e.np};
        });
        ec.setRes(op, 0, TensorVal{getShapeVec(rty), dstEt, std::move(elems)});
        return true;
      })
      .Case<triton::FpToFpOp>([&](auto o) -> bool {
        const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
        Type dstEt = getElemType(o.getType());
        auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt);
        if (!dstSortOpt || !dstSortOpt->isFP()) {
          ec.st.errorMsg = "Unsupported FP cast target type";
          return false;
        }
        Z3Expr rm = (o.getRounding() && *o.getRounding() == triton::RoundingMode::RTZ)
                        ? ctx.rtz()
                        : ctx.rne();
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          return Elem{ctx.fpToFP(rm, e.val, *dstSortOpt), e.np};
        });
        ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
        return true;
      })
      .Case<triton::IntToPtrOp>([&](auto) {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          unsigned bw = e.val.bvSize();
          Z3Expr v = (bw < 64) ? e.val.zext(64 - bw) : (bw > 64 ? e.val.extract(63, 0) : e.val);
          return Elem{v, e.np};
        });
        ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
        return true;
      })
      .Case<triton::PtrToIntOp>([&](auto) {
        const auto &a = std::get<TensorVal>(ec.env[op.getOperand(0)]);
        Type dstEt = getElemType(op.getResult(0).getType());
        unsigned dstBW = mlirScalarBitWidth(dstEt);
        auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
          Z3Expr v = (dstBW < 64) ? e.val.extract(dstBW - 1, 0) : e.val;
          return Elem{v, e.np};
        });
        ec.setRes(op, 0, TensorVal{a.shape, dstEt, std::move(elems)});
        return true;
      })
      .Case<triton::AddPtrOp>([&](auto o) {
        const auto &ptrT = std::get<TensorVal>(ec.env[o.getPtr()]);
        const auto &offT = std::get<TensorVal>(ec.env[o.getOffset()]);
        auto ptrTy = cast<triton::PointerType>(ptrT.elemType);
        unsigned elemBytes = mlirScalarByteWidth(ptrTy.getPointeeType());
        unsigned pbw = ec.st.mem.ptrBits();
        auto elems = mapBinaryElems(ptrT.elems, offT.elems, [&](const Elem &ep, const Elem &eo) {
          unsigned obw = eo.val.bvSize();
          Z3Expr oPtr = (obw < pbw) ? eo.val.sext(pbw - obw)
                                    : (obw > pbw ? eo.val.extract(pbw - 1, 0) : eo.val);
          return Elem{ep.val.bvadd(oPtr.bvmul(ctx.bvVal(elemBytes, pbw))), ep.np.land(eo.np)};
        });
        ec.setRes(op, 0, TensorVal{ptrT.shape, ptrT.elemType, std::move(elems)});
        return true;
      })
      .Case<triton::ClampFOp>([&](auto o) {
        const auto &xt = std::get<TensorVal>(ec.env[o.getX()]);
        const auto &lot = std::get<TensorVal>(ec.env[o.getMin()]);
        const auto &hit = std::get<TensorVal>(ec.env[o.getMax()]);
        bool propNan = (o.getPropagateNan() == triton::PropagateNan::ALL);
        auto elems = mapTernaryElems(xt.elems, lot.elems, hit.elems, false,
                                     [&](const Elem &ex, const Elem &elo, const Elem &ehi) {
          Z3Sort s = ex.val.sort();
          auto fpMax = [&](const Z3Expr &a, const Z3Expr &b) {
            Z3Expr posZ = a.fpIsZero().land(b.fpIsZero()).land(a.fpIsPos().lor(b.fpIsPos()));
            Z3Expr ord = ctx.ite(posZ, ctx.fpZero(s, false), ctx.ite(a.fpGt(b), a, b));
            if (propNan)
              return ctx.ite(a.fpIsNaN().lor(b.fpIsNaN()), ctx.fpNaN(s), ord);
            return ctx.ite(a.fpIsNaN(), b, ctx.ite(b.fpIsNaN(), a, ord));
          };
          auto fpMin = [&](const Z3Expr &a, const Z3Expr &b) {
            Z3Expr negZ = a.fpIsZero().land(b.fpIsZero()).land(a.fpIsNeg().lor(b.fpIsNeg()));
            Z3Expr ord = ctx.ite(negZ, ctx.fpZero(s, true), ctx.ite(a.fpLt(b), a, b));
            if (propNan)
              return ctx.ite(a.fpIsNaN().lor(b.fpIsNaN()), ctx.fpNaN(s), ord);
            return ctx.ite(a.fpIsNaN(), b, ctx.ite(b.fpIsNaN(), a, ord));
          };
          return Elem{fpMin(fpMax(ex.val, elo.val), ehi.val), ex.np.land(elo.np).land(ehi.np)};
        });
        ec.setRes(op, 0, TensorVal{xt.shape, xt.elemType, std::move(elems)});
        return true;
      })
      .Case<triton::MakeRangeOp>([&](auto o) {
        Type rty = o.getType();
        Type ety = getElemType(rty);
        unsigned bw = mlirScalarBitWidth(ety);
        TensorVal out{getShapeVec(rty), ety, {}};
        int64_t startV = static_cast<int32_t>(o.getStart());
        int64_t endV = static_cast<int32_t>(o.getEnd());
        for (int64_t k = startV; k < endV; ++k)
          out.elems.push_back(Elem{ctx.bvVal(static_cast<uint64_t>(k), bw), ctx.boolVal(true)});
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::SplatOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
        auto shape = getShapeVec(o.getType());
        ec.setRes(op, 0, TensorVal{shape, a.elemType, std::vector<Elem>(numelFromShape(shape), a.elems[0])});
        return true;
      })
      .Case<triton::UnsplatOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
        ec.setRes(op, 0, TensorVal{{}, a.elemType, {a.elems[0]}});
        return true;
      })
      .Case<triton::ExpandDimsOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
        ec.setRes(op, 0, TensorVal{getShapeVec(o.getType()), a.elemType, a.elems});
        return true;
      })
      .Case<triton::BroadcastOp>([&](auto o) {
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
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::ReshapeOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
        if (auto ar = op.getAttrOfType<BoolAttr>("allow_reorder"); ar && ar.getValue())
          ec.st.approxs.push_back("reshape_allow_reorder");
        ec.setRes(op, 0, TensorVal{getShapeVec(o.getType()), a.elemType, a.elems});
        return true;
      })
      .Case<triton::TransOp>([&](auto o) {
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
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::JoinOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getLhs()]);
        const auto &b = std::get<TensorVal>(ec.env[o.getRhs()]);
        TensorVal out{getShapeVec(o.getType()), a.elemType, {}};
        out.elems.reserve(a.numel() * 2);
        for (size_t i = 0; i < a.numel(); ++i) {
          out.elems.push_back(a.elems[i]);
          out.elems.push_back(b.elems[i]);
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::SplitOp>([&](auto o) {
        const auto &a = std::get<TensorVal>(ec.env[o.getSrc()]);
        TensorVal r0{getShapeVec(o.getOutLHS().getType()), a.elemType, {}};
        TensorVal r1{getShapeVec(o.getOutRHS().getType()), a.elemType, {}};
        for (size_t i = 0; i < a.numel() / 2; ++i) {
          r0.elems.push_back(a.elems[2 * i]);
          r1.elems.push_back(a.elems[2 * i + 1]);
        }
        ec.setRes(op, 0, std::move(r0));
        ec.setRes(op, 1, std::move(r1));
        return true;
      })
      .Case<triton::GatherOp>([&](auto o) {
        const auto &src = std::get<TensorVal>(ec.env[o.getSrc()]);
        const auto &idx = std::get<TensorVal>(ec.env[o.getIndices()]);
        int32_t axis = o.getAxis();
        auto dstShape = getShapeVec(o.getType());
        int64_t axisLen = src.shape[axis];
        TensorVal out{dstShape, src.elemType, {}};
        llvm::SmallVector<int64_t, 4> dc;
        for (size_t df = 0; df < numelFromShape(dstShape); ++df) {
          coordsFromFlat(df, dstShape, dc);
          const Elem &ei = idx.elems[df];
          unsigned ibw = ei.val.bvSize();
          Z3Expr inRng = ei.val.bvsge(ctx.bvVal(0, ibw)).land(ei.val.bvslt(ctx.bvVal(axisLen, ibw)));
          Elem cur{defaultScalarVal(ctx, src.elemType, ec.st.mem.ptrBits()), ctx.boolVal(false)};
          for (int64_t k = axisLen - 1; k >= 0; --k) {
            dc[axis] = k;
            cur = iteElem(ctx, ei.val.eq(ctx.bvVal(k, ibw)), src.elems[flatFromCoords(dc, src.shape)], cur);
          }
          out.elems.push_back(Elem{cur.val, ei.np.land(inRng).land(cur.np)});
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::HistogramOp>([&](auto o) {
        const auto &src = std::get<TensorVal>(ec.env[o.getSrc()]);
        const TensorVal *mask = o.getMask() ? &std::get<TensorVal>(ec.env[o.getMask()]) : nullptr;
        auto dstShape = getShapeVec(o.getType());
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
            Z3Expr hit = l.m.land(l.src.val.eq(ctx.bvVal(b, l.src.val.bvSize())));
            cnt = cnt.bvadd(ctx.ite(hit, ctx.bvVal(l.mult, bw), ctx.bvVal(0, bw)));
          }
          out.elems.push_back(Elem{cnt, sharedNp});
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::DotOp>([&](auto o) -> bool {
        const auto &a = std::get<TensorVal>(ec.env[o.getA()]);
        const auto &b = std::get<TensorVal>(ec.env[o.getB()]);
        const auto &c = std::get<TensorVal>(ec.env[o.getC()]);
        if (o.getInputPrecision() != triton::InputPrecision::IEEE)
          ec.st.approxs.push_back("dot_non_ieee");
        int64_t batch = 1, M = 0, K = 0, N = 0;
        if (a.shape.size() == 2) {
          M = a.shape[0]; K = a.shape[1]; N = b.shape[1];
        } else if (a.shape.size() == 3) {
          batch = a.shape[0]; M = a.shape[1]; K = a.shape[2]; N = b.shape[2];
        } else {
          ec.st.errorMsg = "Unsupported tt.dot rank";
          return false;
        }
        bool isFP = isa<FloatType>(c.elemType);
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
                  key.push_back(ea.val.raw()); key.push_back(ea.np.raw());
                  key.push_back(eb.val.raw()); key.push_back(eb.np.raw());
                }
                auto it = dotCache.find(key);
                if (it != dotCache.end()) {
                  out.elems.push_back(it->second);
                  continue;
                }
              }
              Elem acc = c.elems[ci];
              for (int64_t ki = 0; ki < K; ++ki) {
                const Elem &ea = a.elems[static_cast<size_t>(bi * M * K + mi * K + ki)];
                const Elem &eb = b.elems[static_cast<size_t>(bi * K * N + ki * N + ni)];
                if (isFP) {
                  Z3Sort s = acc.val.sort();
                  Z3Expr va = (ea.val.sort() == s) ? ea.val : ctx.fpToFP(ctx.rne(), ea.val, s);
                  Z3Expr vb = (eb.val.sort() == s) ? eb.val : ctx.fpToFP(ctx.rne(), eb.val, s);
                  acc = Elem{ctx.fpAdd(ctx.rne(), acc.val, ctx.fpMul(ctx.rne(), va, vb)),
                             acc.np.land(ea.np).land(eb.np)};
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
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Case<triton::ReduceOp>([&](auto o) -> bool {
        int32_t axis = o.getAxis();
        size_t nIn = o.getSrcs().size();
        std::vector<const TensorVal *> srcs;
        for (Value s : o.getSrcs())
          srcs.push_back(&std::get<TensorVal>(ec.env[s]));
        auto srcShape = srcs[0]->shape;
        int64_t axisLen = srcShape[axis];
        llvm::SmallVector<int64_t, 4> outShape;
        for (size_t d = 0; d < srcShape.size(); ++d)
          if (static_cast<int32_t>(d) != axis)
            outShape.push_back(srcShape[d]);
        size_t outN = numelFromShape(outShape);
        Block &comb = o.getCombineOp().front();
        bool canMemo = (outN > 1) && isMemoryFreeRegion(o.getCombineOp());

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
                const Elem &e = srcs[r]->elems[fk];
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
            accs.push_back(TensorVal{{}, srcs[r]->elemType, {srcs[r]->elems[f0]}});
          for (int64_t k = 1; k < axisLen; ++k) {
            sc[axis] = k;
            size_t fk = flatFromCoords(sc, srcShape);
            llvm::DenseMap<Value, SymVal> subEnv = ec.env;
            for (size_t r = 0; r < nIn; ++r) {
              subEnv[comb.getArgument(r)] = accs[r];
              subEnv[comb.getArgument(nIn + r)] = TensorVal{{}, srcs[r]->elemType, {srcs[r]->elems[fk]}};
            }
            std::vector<SymVal> nextAccs;
            if (!ec.execBlock(comb, subEnv, ec.pathCond, nextAccs, nullptr))
              return false;
            accs = std::move(nextAccs);
          }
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
          Type rty = op.getResult(r).getType();
          ec.setRes(op, r, TensorVal{getShapeVec(rty), getElemType(rty), std::move(outLists[r])});
        }
        return true;
      })
      .Case<triton::ScanOp>([&](auto o) -> bool {
        int32_t axis = o.getAxis();
        bool rev = o.getReverse();
        size_t nIn = o.getSrcs().size();
        std::vector<const TensorVal *> srcs;
        for (Value s : o.getSrcs())
          srcs.push_back(&std::get<TensorVal>(ec.env[s]));
        auto srcShape = srcs[0]->shape;
        int64_t axisLen = srcShape[axis];
        llvm::SmallVector<int64_t, 4> otherShape;
        for (size_t d = 0; d < srcShape.size(); ++d)
          if (static_cast<int32_t>(d) != axis)
            otherShape.push_back(srcShape[d]);
        size_t otherN = numelFromShape(otherShape);
        Block &comb = o.getCombineOp().front();
        bool canMemo = (otherN > 1) && isMemoryFreeRegion(o.getCombineOp());

        std::vector<std::vector<Elem>> outLists(nIn, std::vector<Elem>(srcs[0]->numel()));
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
                const Elem &e = srcs[r]->elems[fk];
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
              cur.push_back(TensorVal{{}, srcs[r]->elemType, {srcs[r]->elems[fk]}});
            if (step == 0) {
              accs = std::move(cur);
            } else {
              llvm::DenseMap<Value, SymVal> subEnv = ec.env;
              for (size_t r = 0; r < nIn; ++r) {
                subEnv[comb.getArgument(r)] = accs[r];
                subEnv[comb.getArgument(nIn + r)] = cur[r];
              }
              std::vector<SymVal> nextAccs;
              if (!ec.execBlock(comb, subEnv, ec.pathCond, nextAccs, nullptr))
                return false;
              accs = std::move(nextAccs);
            }
            for (size_t r = 0; r < nIn; ++r) {
              const Elem &re = std::get<TensorVal>(accs[r]).elems[0];
              outLists[r][fk] = re;
              if (canMemo)
                lineOut[r].push_back(re);
            }
          }
          if (canMemo)
            scanCache.emplace(sliceKey, std::move(lineOut));
        }
        for (size_t r = 0; r < nIn; ++r) {
          Type rty = op.getResult(r).getType();
          ec.setRes(op, r, TensorVal{getShapeVec(rty), getElemType(rty), std::move(outLists[r])});
        }
        return true;
      })
      .Case<triton::GetProgramIdOp>([&](auto o) {
        unsigned ax = static_cast<unsigned>(o.getAxis());
        ec.setRes(op, 0, TensorVal{{}, o.getType(), {Elem{ec.st.shared().progId[ax], ctx.boolVal(true)}}});
        return true;
      })
      .Case<triton::GetNumProgramsOp>([&](auto o) {
        unsigned ax = static_cast<unsigned>(o.getAxis());
        ec.setRes(op, 0, TensorVal{{}, o.getType(), {Elem{ec.st.shared().numProgs[ax], ctx.boolVal(true)}}});
        return true;
      })
      .Case<triton::ExternElementwiseOp>([&](auto o) -> bool {
        std::vector<const TensorVal *> srcs;
        std::vector<Z3Sort> dom;
        for (Value v : o.getSrcs()) {
          const auto &tv = std::get<TensorVal>(ec.env[v]);
          srcs.push_back(&tv);
          auto s = mlirScalarToZ3Sort(ctx, tv.elemType);
          if (!s) {
            ec.st.errorMsg = "Unsupported extern_elementwise operand sort";
            return false;
          }
          dom.push_back(*s);
        }
        Type rty = o.getType();
        Type dstEt = getElemType(rty);
        auto rng = mlirScalarToZ3Sort(ctx, dstEt);
        if (!rng) {
          ec.st.errorMsg = "Unsupported extern_elementwise result sort";
          return false;
        }
        auto uf = ec.st.shared().getUF(o.getSymbol().str(), dom, *rng);
        TensorVal out{getShapeVec(rty), dstEt, {}};
        for (size_t i = 0; i < srcs[0]->numel(); ++i) {
          std::vector<Z3Expr> args;
          Z3Expr np = ctx.boolVal(true);
          for (const auto *tv : srcs) {
            args.push_back(tv->elems[i].val);
            np = np.land(tv->elems[i].np);
          }
          out.elems.push_back(Elem{ctx.mkApp(uf, args), np});
        }
        ec.setRes(op, 0, std::move(out));
        return true;
      })
      .Default([](Operation *) -> std::optional<bool> { return std::nullopt; });
}

} // namespace veriton
