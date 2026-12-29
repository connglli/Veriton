// Structured control-flow, function/block entry, and call/region execution for
// Veriton's symbolic executor. Unstructured CFG execution lives in CFGExecutor.cpp.

#include "ControlFlowDetail.h"
#include "OpRegistry.h"
#include "VerifierDetail.h"
#include "veriton/Semantics.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <vector>

using namespace mlir;

namespace veriton {

//===----------------------------------------------------------------------===//
// SymbolicExecutor: Function Entry, Block Ops, and SymVal Merging
//===----------------------------------------------------------------------===//

bool SymbolicExecutor::execFunction(Operation *funcOp, const std::vector<SymVal> &argVals,
                                    std::vector<SymVal> &outRets,
                                    std::vector<RecordedVal> *recorded) {
  if (funcOp->getNumRegions() == 0 || funcOp->getRegion(0).empty())
    return true;
  Region &body = funcOp->getRegion(0);
  Block &entry = body.front();
  Z3Expr entryTrue = st_.ctx().boolVal(true);
  llvm::DenseMap<Value, SymVal> env;
  for (size_t i = 0; i < entry.getNumArguments() && i < argVals.size(); ++i) {
    env[entry.getArgument(i)] = argVals[i];
    if (recorded)
      recorded->push_back(RecordedVal{entry.getArgument(i), argVals[i], entryTrue});
  }
  if (body.hasOneBlock())
    return execBlockOps(entry, env, entryTrue, outRets, recorded);
  return execCFG(body, &entry, std::move(env), entryTrue, outRets, recorded);
}

bool SymbolicExecutor::execBlockOps(Block &blk, llvm::DenseMap<Value, SymVal> &env,
                                    const Z3Expr &pathCond, std::vector<SymVal> &yielded,
                                    std::vector<RecordedVal> *recorded) {
  for (Operation &op : blk) {
    if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp, scf::ConditionOp,
            triton::ReduceReturnOp, triton::ScanReturnOp, triton::gpu::WarpYieldOp>(op)) {
      yielded.clear();
      for (Value v : op.getOperands())
        yielded.push_back(env[v]);
      return true;
    }
    Z3Expr livePath = st_.guardActive(pathCond);
    if (!execOp(op, env, livePath, recorded))
      return false;
  }
  return true;
}

std::optional<SymVal> SymbolicExecutor::iteSymVal(const Z3Expr &c, const SymVal &a,
                                                  const SymVal &b) {
  if (c.isTrue())
    return a;
  if (c.isFalse())
    return b;
  if (sameSymVal(a, b))
    return a;
  if (std::holds_alternative<TensorVal>(a) && std::holds_alternative<TensorVal>(b))
    return SymVal{iteTensor(st_.ctx(), c, std::get<TensorVal>(a), std::get<TensorVal>(b))};
  if (std::holds_alternative<MemDescVal>(a) && std::holds_alternative<MemDescVal>(b)) {
    const auto &ma = std::get<MemDescVal>(a);
    const auto &mb = std::get<MemDescVal>(b);
    bool offCompat = ma.subviewOffsets.size() == mb.subviewOffsets.size() ||
                     (ma.subviewOffsets.empty() && mb.subviewOffsets.size() == ma.shape.size()) ||
                     (mb.subviewOffsets.empty() && ma.subviewOffsets.size() == ma.shape.size());
    if (ma.bufId == mb.bufId && ma.shape == mb.shape && ma.baseShape == mb.baseShape &&
        ma.perm == mb.perm && ma.prefixIndices.size() == mb.prefixIndices.size() && offCompat) {
      MemDescVal out = ma;
      auto mergeIdx = [&](const SymIdx &x, const SymIdx &y) -> SymIdx {
        if (x.isStatic && y.isStatic && x.staticVal == y.staticVal)
          return x;
        Z3Expr xv = x.isStatic ? st_.ctx().bvVal(x.staticVal, 64) : x.symVal;
        Z3Expr yv = y.isStatic ? st_.ctx().bvVal(y.staticVal, 64) : y.symVal;
        return SymIdx::fromSym(st_.ctx().ite(c, xv, yv));
      };
      for (size_t i = 0; i < ma.prefixIndices.size(); ++i)
        out.prefixIndices[i] = mergeIdx(ma.prefixIndices[i], mb.prefixIndices[i]);
      size_t offN = std::max(ma.subviewOffsets.size(), mb.subviewOffsets.size());
      out.subviewOffsets.resize(offN, SymIdx::fromConst(0));
      for (size_t i = 0; i < offN; ++i) {
        SymIdx oa = i < ma.subviewOffsets.size() ? ma.subviewOffsets[i] : SymIdx::fromConst(0);
        SymIdx ob = i < mb.subviewOffsets.size() ? mb.subviewOffsets[i] : SymIdx::fromConst(0);
        out.subviewOffsets[i] = mergeIdx(oa, ob);
      }
      if (ma.np || mb.np) {
        Z3Expr aNp = ma.np ? *ma.np : st_.ctx().boolVal(true);
        Z3Expr bNp = mb.np ? *mb.np : st_.ctx().boolVal(true);
        Z3Expr mNp = st_.ctx().ite(c, aNp, bNp);
        if (mNp.isTrue())
          out.np.reset();
        else
          out.np = mNp;
      }
      return SymVal{std::move(out)};
    }
    st_.errorMsg = "Cannot merge distinct MemDescVals across branch";
    return std::nullopt;
  }
  if (std::holds_alternative<BufferDescVal>(a) && std::holds_alternative<BufferDescVal>(b)) {
    const auto &ba = std::get<BufferDescVal>(a);
    const auto &bb = std::get<BufferDescVal>(b);
    return SymVal{BufferDescVal{iteElem(st_.ctx(), c, ba.base, bb.base),
                                iteElem(st_.ctx(), c, ba.numRecords, bb.numRecords), ba.elemType}};
  }
  if (std::holds_alternative<TensorDescVal>(a) && std::holds_alternative<TensorDescVal>(b)) {
    const auto &da = std::get<TensorDescVal>(a);
    const auto &db = std::get<TensorDescVal>(b);
    if (da.shape.size() != db.shape.size() || da.strides.size() != db.strides.size()) {
      st_.errorMsg = "Cannot merge incompatible TensorDesc values across control flow";
      return std::nullopt;
    }
    TensorDescVal out;
    out.base = iteElem(st_.ctx(), c, da.base, db.base);
    out.shape.reserve(da.shape.size());
    for (size_t i = 0; i < da.shape.size(); ++i)
      out.shape.push_back(iteElem(st_.ctx(), c, da.shape[i], db.shape[i]));
    out.strides.reserve(da.strides.size());
    for (size_t i = 0; i < da.strides.size(); ++i)
      out.strides.push_back(iteElem(st_.ctx(), c, da.strides[i], db.strides[i]));
    out.blockShape = da.blockShape;
    out.elemType = da.elemType;
    out.padNaN = st_.ctx().ite(c, da.padNaN, db.padNaN);
    return SymVal{std::move(out)};
  }
  if (std::holds_alternative<AsyncTokenVal>(a) && std::holds_alternative<AsyncTokenVal>(b))
    return a;
  st_.errorMsg = "Cannot merge incompatible value kinds across control flow";
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Structured Control Flow: scf.if, scf.for, scf.while
//===----------------------------------------------------------------------===//

static std::optional<SymVal> makePoisonSymVal(Z3Ctx &ctx, Type rty, unsigned ptrBits,
                                              std::string &errOut) {
  if (auto tdTy = dyn_cast<triton::TensorDescType>(rty)) {
    TensorDescVal td;
    td.base = Elem{ctx.bvVal(0, ptrBits), ctx.boolVal(false)};
    auto bsh = tdTy.getShape();
    td.blockShape.assign(bsh.begin(), bsh.end());
    td.elemType = tdTy.getSignlessBlockType().getElementType();
    td.shape.assign(bsh.size(), Elem{ctx.bvVal(0, 32), ctx.boolVal(false)});
    td.strides.assign(bsh.size(), Elem{ctx.bvVal(0, 64), ctx.boolVal(false)});
    td.padNaN = ctx.boolVal(false);
    return SymVal{std::move(td)};
  }
  if (auto bdTy = dyn_cast<triton::amdgpu::BufferDescType>(rty)) {
    return SymVal{BufferDescVal{Elem{ctx.bvVal(0, ptrBits), ctx.boolVal(false)},
                                Elem{ctx.bvVal(0, 32), ctx.boolVal(false)}, bdTy.getElementType()}};
  }
  if (isa<triton::gpu::AsyncTokenType>(rty))
    return SymVal{AsyncTokenVal{}};
  if (!isa<IntegerType, IndexType, FloatType, triton::PointerType, RankedTensorType>(rty)) {
    errOut = "Cannot synthesize unreachable result of non-tensor type";
    return std::nullopt;
  }
  Type ety = getElemType(rty);
  if (!mlirScalarToZ3Sort(ctx, ety, ptrBits)) {
    errOut = "Unsupported result scalar type";
    return std::nullopt;
  }
  auto sh = getShapeVec(rty);
  return SymVal{
      TensorVal{sh, ety,
                std::vector<Elem>(numelFromShape(sh),
                                  Elem{defaultScalarVal(ctx, ety, ptrBits), ctx.boolVal(false)})}};
}

static void eraseRegionVals(llvm::DenseMap<Value, SymVal> &env, Region &reg) {
  for (Block &blk : reg) {
    for (BlockArgument arg : blk.getArguments())
      env.erase(arg);
    blk.walk([&](Operation *op) {
      for (Value res : op->getResults())
        env.erase(res);
    });
  }
}

bool SymbolicExecutor::execStructuredControlFlow(Operation &op, llvm::DenseMap<Value, SymVal> &env,
                                                 const Z3Expr &pathCond,
                                                 std::vector<RecordedVal> *recorded) {
  Z3Ctx &ctx = st_.ctx();
  auto setRes = [&](unsigned idx, SymVal val) {
    Value v = op.getResult(idx);
    env[v] = val;
    if (recorded)
      recorded->push_back(RecordedVal{v, std::move(val), pathCond});
  };
  auto bindFallback = [&]() -> bool {
    for (unsigned i = 0; i < op.getNumResults(); ++i) {
      auto v = makePoisonSymVal(ctx, op.getResult(i).getType(), st_.mem.ptrBits(), st_.errorMsg);
      if (!v)
        return false;
      setRes(i, std::move(*v));
    }
    return true;
  };

  if (auto o = dyn_cast<scf::IfOp>(op)) {
    if (pathCond.isFalse())
      return bindFallback();
    const auto &ct = std::get<TensorVal>(env[o.getCondition()]);
    const Elem &ce = ct.elems[0];
    st_.addUB(pathCond.land(ce.np.lnot()));
    Z3Expr condPath = pathCond.land(ce.np);
    if (condPath.isFalse())
      return bindFallback();
    Z3Expr cBool = ce.val.eq(ctx.bvVal(1, 1));

    if (cBool.isTrue()) {
      std::vector<SymVal> tRets;
      bool ok = execBlockOps(o.getThenRegion().front(), env, condPath, tRets, recorded);
      eraseRegionVals(env, o.getThenRegion());
      if (!ok)
        return false;
      for (unsigned i = 0; i < o.getNumResults() && i < tRets.size(); ++i)
        setRes(i, std::move(tRets[i]));
      return true;
    }
    if (cBool.isFalse()) {
      std::vector<SymVal> fRets;
      if (!o.getElseRegion().empty()) {
        bool ok = execBlockOps(o.getElseRegion().front(), env, condPath, fRets, recorded);
        eraseRegionVals(env, o.getElseRegion());
        if (!ok)
          return false;
      }
      for (unsigned i = 0; i < o.getNumResults() && i < fRets.size(); ++i)
        setRes(i, std::move(fRets[i]));
      return true;
    }

    auto snap0 = st_.snapshot();
    std::vector<SymVal> tRets;
    bool tOk = execBlockOps(o.getThenRegion().front(), env, condPath.land(cBool), tRets, recorded);
    eraseRegionVals(env, o.getThenRegion());
    if (!tOk)
      return false;
    auto tSnap = st_.snapshot();

    st_.restore(snap0);
    std::vector<SymVal> fRets;
    if (!o.getElseRegion().empty()) {
      bool fOk = execBlockOps(o.getElseRegion().front(), env, condPath.land(cBool.lnot()), fRets,
                              recorded);
      eraseRegionVals(env, o.getElseRegion());
      if (!fOk)
        return false;
    }
    auto fSnap = st_.snapshot();
    st_.mergeFromIf(cBool, tSnap, fSnap);
    for (unsigned i = 0; i < o.getNumResults(); ++i) {
      auto m = iteSymVal(cBool, tRets[i], fRets[i]);
      if (!m)
        return false;
      setRes(i, std::move(*m));
    }
    return true;
  }

  if (auto o = dyn_cast<scf::ForOp>(op)) {
    Elem lbE = std::get<TensorVal>(env[o.getLowerBound()]).elems[0];
    Elem ubE = std::get<TensorVal>(env[o.getUpperBound()]).elems[0];
    Elem stE = std::get<TensorVal>(env[o.getStep()]).elems[0];
    bool isUnsigned = o.getUnsignedCmp();
    Z3Expr boundsDef = lbE.np.land(ubE.np).land(stE.np);
    st_.addUB(pathCond.land(boundsDef.lnot()));
    Z3Expr loopPath = pathCond.land(boundsDef);
    unsigned stepBW = stE.val.bvSize();
    Z3Expr stepNonPos =
        isUnsigned ? stE.val.eq(ctx.bvVal(0, stepBW)) : stE.val.bvsle(ctx.bvVal(0, stepBW));
    st_.addUB(loopPath.land(stepNonPos));
    loopPath = loopPath.land(stepNonPos.lnot());

    std::vector<SymVal> curArgs;
    for (Value init : o.getInitArgs())
      curArgs.push_back(env[init]);
    if (loopPath.isFalse()) {
      for (unsigned i = 0; i < o.getNumResults(); ++i)
        setRes(i, curArgs[i]);
      return true;
    }
    Block &body = o.getRegion().front();
    Type ivTy = o.getInductionVar().getType();

    // Fast exact unrolling when bounds are static constants (enforcing MLIR
    // SCFOps.td positive-step and LB + n*Step no-overflow UB up to maxUnroll).
    Z3Expr lbS = lbE.val.simplify(), ubS = ubE.val.simplify(), stS = stE.val.simplify();
    uint64_t lbU = 0, ubU = 0, stU = 0;
    if (lbS.bvSize() <= 64 && lbS.isBVNumeral(lbU) && ubS.isBVNumeral(ubU) &&
        stS.isBVNumeral(stU)) {
      unsigned bw = lbS.bvSize();
      uint64_t mask = (bw == 64) ? ~0ULL : ((1ULL << bw) - 1ULL);
      auto toSigned = [&](uint64_t u) -> int64_t {
        if (bw == 64)
          return static_cast<int64_t>(u);
        uint64_t signBit = 1ULL << (bw - 1);
        return (u & signBit) ? static_cast<int64_t>(u | (~0ULL << bw)) : static_cast<int64_t>(u);
      };
      auto inBounds = [&](uint64_t iv) -> bool {
        return isUnsigned ? (iv < (ubU & mask)) : (toSigned(iv) < toSigned(ubU & mask));
      };
      uint64_t stepM = stU & mask;
      int64_t maxSigned = static_cast<int64_t>(mask >> 1);
      uint64_t curIvU = lbU & mask;
      bool ivOverflowed = false;
      for (unsigned iter = 0; iter < st_.maxUnroll && inBounds(curIvU); ++iter) {
        Z3Expr curIterPath = st_.guardActive(loopPath);
        if (curIterPath.isFalse())
          break;
        SymVal ivSym = TensorVal{{}, ivTy, {Elem{ctx.bvVal(curIvU, bw), ctx.boolVal(true)}}};
        env[body.getArgument(0)] = ivSym;
        if (recorded)
          recorded->push_back(RecordedVal{body.getArgument(0), ivSym, curIterPath});
        for (size_t i = 0; i < curArgs.size(); ++i) {
          env[body.getArgument(i + 1)] = curArgs[i];
          if (recorded)
            recorded->push_back(RecordedVal{body.getArgument(i + 1), curArgs[i], curIterPath});
        }
        std::vector<SymVal> nextArgs;
        if (!execBlockOps(body, env, curIterPath, nextArgs, recorded)) {
          eraseRegionVals(env, o.getRegion());
          return false;
        }
        curArgs = std::move(nextArgs);
        bool ivOv =
            isUnsigned ? (curIvU > mask - stepM) : (toSigned(curIvU) > maxSigned - toSigned(stepM));
        if (ivOv) {
          st_.addUB(curIterPath);
          ivOverflowed = true;
          break;
        }
        curIvU = (curIvU + stepM) & mask;
      }
      eraseRegionVals(env, o.getRegion());
      if (!ivOverflowed && inBounds(curIvU))
        st_.addHitUnrollBound(loopPath);
      for (unsigned i = 0; i < o.getNumResults(); ++i)
        setRes(i, curArgs[i]);
      return true;
    }

    // Symbolic bounded unrolling with exact #sink-safe bound tracking
    Elem curIv = lbE;
    Z3Expr alive = ctx.boolVal(true);
    for (unsigned step = 0; step < st_.maxUnroll; ++step) {
      Z3Expr inLoop = isUnsigned ? curIv.val.bvult(ubE.val) : curIv.val.bvslt(ubE.val);
      Z3Expr stepCond = alive.land(inLoop);
      if (stepCond.simplify().isFalse())
        break;
      auto snap0 = st_.snapshot();
      Z3Expr iterPath = st_.guardActive(loopPath.land(stepCond));
      if (iterPath.isFalse())
        break;
      SymVal ivSym = TensorVal{{}, ivTy, {curIv}};
      env[body.getArgument(0)] = ivSym;
      if (recorded)
        recorded->push_back(RecordedVal{body.getArgument(0), ivSym, iterPath});
      for (size_t i = 0; i < curArgs.size(); ++i) {
        env[body.getArgument(i + 1)] = curArgs[i];
        if (recorded)
          recorded->push_back(RecordedVal{body.getArgument(i + 1), curArgs[i], iterPath});
      }
      std::vector<SymVal> nextArgs;
      if (!execBlockOps(body, env, iterPath, nextArgs, recorded)) {
        eraseRegionVals(env, o.getRegion());
        return false;
      }
      auto snap1 = st_.snapshot();
      st_.mergeFromIf(stepCond, snap1, snap0);
      for (size_t i = 0; i < curArgs.size(); ++i) {
        auto m = iteSymVal(stepCond, nextArgs[i], curArgs[i]);
        if (!m) {
          eraseRegionVals(env, o.getRegion());
          return false;
        }
        curArgs[i] = std::move(*m);
      }
      Z3Expr ivNoOv = curIv.val.bvaddNoOverflow(stE.val, !isUnsigned);
      st_.addUB(iterPath.land(ivNoOv.lnot()));
      curIv = Elem{curIv.val.bvadd(stE.val), curIv.np.land(stE.np)};
      alive = stepCond.land(ivNoOv);
    }
    eraseRegionVals(env, o.getRegion());
    Z3Expr stillIn = alive.land(isUnsigned ? curIv.val.bvult(ubE.val) : curIv.val.bvslt(ubE.val));
    st_.addHitUnrollBound(loopPath.land(stillIn));
    for (unsigned i = 0; i < o.getNumResults(); ++i)
      setRes(i, curArgs[i]);
    return true;
  }

  if (auto o = dyn_cast<scf::WhileOp>(op)) {
    if (pathCond.isFalse())
      return bindFallback();
    std::vector<SymVal> curArgs;
    for (Value v : o.getInits())
      curArgs.push_back(env[v]);
    Block &beforeBlk = o.getBefore().front();
    Block &afterBlk = o.getAfter().front();
    Z3Expr alive = ctx.boolVal(true);
    std::vector<SymVal> finalVals;
    bool hasFinal = false;
    auto clearWhileEnv = [&]() {
      eraseRegionVals(env, o.getBefore());
      eraseRegionVals(env, o.getAfter());
    };

    for (unsigned step = 0; step < st_.maxUnroll; ++step) {
      auto snap0 = st_.snapshot();
      Z3Expr beforePath = st_.guardActive(pathCond.land(alive));
      if (beforePath.isFalse())
        break;
      for (size_t i = 0; i < curArgs.size(); ++i) {
        env[beforeBlk.getArgument(i)] = curArgs[i];
        if (recorded)
          recorded->push_back(RecordedVal{beforeBlk.getArgument(i), curArgs[i], beforePath});
      }
      std::vector<SymVal> condRes;
      if (!execBlockOps(beforeBlk, env, beforePath, condRes, recorded)) {
        clearWhileEnv();
        return false;
      }
      auto snapB = st_.snapshot();
      st_.mergeFromIf(alive, snapB, snap0);

      const Elem &ce = std::get<TensorVal>(condRes[0]).elems[0];
      st_.addUB(beforePath.land(ce.np.lnot()));
      Z3Expr cBool = ce.val.eq(ctx.bvVal(1, 1));
      std::vector<SymVal> yielded(condRes.begin() + 1, condRes.end());

      Z3Expr exitNow = alive.land(ce.np).land(cBool.lnot());
      if (!hasFinal) {
        finalVals = yielded;
        hasFinal = true;
      } else {
        for (size_t i = 0; i < finalVals.size(); ++i) {
          auto m = iteSymVal(exitNow, yielded[i], finalVals[i]);
          if (!m) {
            clearWhileEnv();
            return false;
          }
          finalVals[i] = std::move(*m);
        }
      }
      Z3Expr stepCond = alive.land(ce.np).land(cBool);
      if (stepCond.simplify().isFalse()) {
        alive = ctx.boolVal(false);
        break;
      }
      auto snap1 = st_.snapshot();
      Z3Expr afterPath = st_.guardActive(pathCond.land(stepCond));
      for (size_t i = 0; i < yielded.size(); ++i) {
        env[afterBlk.getArgument(i)] = yielded[i];
        if (recorded)
          recorded->push_back(RecordedVal{afterBlk.getArgument(i), yielded[i], afterPath});
      }
      std::vector<SymVal> nextArgs;
      if (!execBlockOps(afterBlk, env, afterPath, nextArgs, recorded)) {
        clearWhileEnv();
        return false;
      }
      auto snap2 = st_.snapshot();
      st_.mergeFromIf(stepCond, snap2, snap1);
      for (size_t i = 0; i < curArgs.size(); ++i) {
        auto m = iteSymVal(stepCond, nextArgs[i], curArgs[i]);
        if (!m) {
          clearWhileEnv();
          return false;
        }
        curArgs[i] = std::move(*m);
      }
      alive = stepCond;
    }
    clearWhileEnv();
    st_.addHitUnrollBound(pathCond.land(alive));
    if (!hasFinal)
      return bindFallback();
    for (unsigned i = 0; i < o.getNumResults() && i < finalVals.size(); ++i)
      setRes(i, finalVals[i]);
    return true;
  }

  return false;
}

template <> struct OpSMT<scf::IfOp> {
  static bool toSMT(scf::IfOp o, ExecContext &ec) { return ec.execStructuredCF(*o); }
};

template <> struct OpSMT<scf::ForOp> {
  static bool toSMT(scf::ForOp o, ExecContext &ec) { return ec.execStructuredCF(*o); }
};

template <> struct OpSMT<scf::WhileOp> {
  static bool toSMT(scf::WhileOp o, ExecContext &ec) { return ec.execStructuredCF(*o); }
};

static bool bindRegionResults(Operation &op, ExecContext &ec, const std::vector<SymVal> &rets) {
  Z3Ctx &ctx = ec.ctx();
  for (unsigned i = 0; i < op.getNumResults(); ++i) {
    if (i < rets.size()) {
      ec.setRes(op, i, rets[i]);
    } else {
      auto v =
          makePoisonSymVal(ctx, op.getResult(i).getType(), ec.st.mem.ptrBits(), ec.st.errorMsg);
      if (!v)
        return false;
      ec.setRes(op, i, std::move(*v));
    }
  }
  return true;
}

template <> struct OpSMT<scf::ExecuteRegionOp> {
  static bool toSMT(scf::ExecuteRegionOp o, ExecContext &ec) {
    if (ec.pathCond.isFalse())
      return bindRegionResults(*o, ec, {});
    Region &reg = o.getRegion();
    if (reg.empty())
      return true;
    std::vector<SymVal> rets;
    if (!ec.execRegionCFG(reg, &reg.front(), ec.env, ec.pathCond, rets))
      return false;
    return bindRegionResults(*o, ec, rets);
  }
};

static bool callOpToSMT(Operation &op, StringRef calleeName, ValueRange operands, ExecContext &ec) {
  if (ec.pathCond.isFalse())
    return bindRegionResults(op, ec, {});
  ModuleOp mod = op.getParentOfType<ModuleOp>();
  if (!mod) {
    ec.st.errorMsg = "Call op outside module";
    return false;
  }
  auto callee = mod.lookupSymbol<FunctionOpInterface>(calleeName);
  if (!callee || callee.isExternal() || callee->getNumRegions() == 0 ||
      callee->getRegion(0).empty()) {
    ec.st.errorMsg = "Unsupported call to external function @" + calleeName.str();
    return false;
  }
  if (ec.st.callDepth >= std::max(8u, ec.st.maxUnroll)) {
    ec.st.addHitUnrollBound(ec.pathCond);
    return bindRegionResults(op, ec, {});
  }
  Region &body = callee->getRegion(0);
  Block &entry = body.front();
  llvm::DenseMap<Value, SymVal> callEnv;
  for (size_t i = 0; i < entry.getNumArguments() && i < operands.size(); ++i) {
    callEnv[entry.getArgument(i)] = ec.env[operands[i]];
    if (ec.recorded)
      ec.recorded->push_back(RecordedVal{entry.getArgument(i), ec.env[operands[i]], ec.pathCond});
    if (DictionaryAttr attrs = callee.getArgAttrDict(i)) {
      if (std::holds_alternative<TensorVal>(ec.env[operands[i]])) {
        std::vector<Z3Expr> hintUBs;
        bool nszSignObs = false;
        verifier_detail::collectArgHintConstraints(
            ec.ctx(), std::get<TensorVal>(ec.env[operands[i]]), attrs,
            /*isTargetUB=*/true, /*skipScalarDiv=*/false, hintUBs, &nszSignObs);
        if (nszSignObs)
          ec.st.addApprox("fastmath_nsz_sign_observable");
        for (const auto &u : hintUBs)
          ec.st.addUB(ec.pathCond.land(u));
      }
    }
  }
  ++ec.st.callDepth;
  std::vector<SymVal> rets;
  bool ok = ec.execRegionCFG(body, &entry, std::move(callEnv), ec.pathCond, rets);
  --ec.st.callDepth;
  if (!ok)
    return false;
  return bindRegionResults(op, ec, rets);
}

template <> struct OpSMT<triton::CallOp> {
  static bool toSMT(triton::CallOp o, ExecContext &ec) {
    return callOpToSMT(*o, o.getCallee(), o.getOperands(), ec);
  }
};

template <> struct OpSMT<func::CallOp> {
  static bool toSMT(func::CallOp o, ExecContext &ec) {
    return callOpToSMT(*o, o.getCallee(), o.getOperands(), ec);
  }
};

void registerControlFlowSMTOps(SMTOpRegistry &reg) {
  reg.add<scf::IfOp>();
  reg.add<scf::ForOp>();
  reg.add<scf::WhileOp>();
  reg.add<scf::ExecuteRegionOp>();
  reg.add<triton::CallOp>();
  reg.add<func::CallOp>();
  reg.addTerminator<cf::BranchOp>();
  reg.addTerminator<cf::CondBranchOp>();
  reg.addTerminator<func::ReturnOp>();
  reg.addTerminator<triton::ReturnOp>();
  reg.addTerminator<scf::YieldOp>();
  reg.addTerminator<scf::ConditionOp>();
}

} // namespace veriton
