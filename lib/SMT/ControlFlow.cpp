// Control-flow execution for Veriton's symbolic executor:
//   - Structured SCF ops (scf.if, scf.for, scf.while)
//   - Unstructured CFGs (cf.br, cf.cond_br) via DFS backedge detection,
//     topological DAG merging (eliminating O(2^B) diamond blowup), and
//     bounded wavefront loop unrolling with dead-path pruning.

#include "OpRegistry.h"
#include "veriton/Semantics.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <vector>

using namespace mlir;

namespace veriton {

namespace {

static bool sameElem(const Elem &a, const Elem &b) {
  return a.val.raw() == b.val.raw() && a.np.raw() == b.np.raw() &&
         ((!a.rawBits && !b.rawBits) ||
          (a.rawBits && b.rawBits && a.rawBits->raw() == b.rawBits->raw())) &&
         ((!a.anyZero && !b.anyZero) ||
          (a.anyZero && b.anyZero && a.anyZero->raw() == b.anyZero->raw()));
}

static bool sameSymIdx(const SymIdx &a, const SymIdx &b) {
  if (a.isStatic != b.isStatic)
    return false;
  return a.isStatic ? (a.staticVal == b.staticVal)
                    : (a.symVal.raw() == b.symVal.raw());
}

static bool sameSymVal(const SymVal &a, const SymVal &b) {
  if (a.index() != b.index())
    return false;
  if (std::holds_alternative<TensorVal>(a)) {
    const auto &ta = std::get<TensorVal>(a);
    const auto &tb = std::get<TensorVal>(b);
    if (ta.numel() != tb.numel() || ta.shape != tb.shape)
      return false;
    for (size_t i = 0; i < ta.numel(); ++i)
      if (!sameElem(ta.elems[i], tb.elems[i]))
        return false;
    return true;
  }
  if (std::holds_alternative<MemDescVal>(a)) {
    const auto &ma = std::get<MemDescVal>(a);
    const auto &mb = std::get<MemDescVal>(b);
    if (ma.bufId != mb.bufId || ma.shape != mb.shape || ma.baseShape != mb.baseShape ||
        ma.perm != mb.perm ||
        ma.prefixIndices.size() != mb.prefixIndices.size() ||
        ma.subviewOffsets.size() != mb.subviewOffsets.size())
      return false;
    for (size_t i = 0; i < ma.prefixIndices.size(); ++i)
      if (!sameSymIdx(ma.prefixIndices[i], mb.prefixIndices[i]))
        return false;
    for (size_t i = 0; i < ma.subviewOffsets.size(); ++i)
      if (!sameSymIdx(ma.subviewOffsets[i], mb.subviewOffsets[i]))
        return false;
    return true;
  }
  if (std::holds_alternative<BufferDescVal>(a)) {
    const auto &ba = std::get<BufferDescVal>(a);
    const auto &bb = std::get<BufferDescVal>(b);
    return sameElem(ba.base, bb.base) && sameElem(ba.numRecords, bb.numRecords);
  }
  if (std::holds_alternative<TensorDescVal>(a)) {
    const auto &da = std::get<TensorDescVal>(a);
    const auto &db = std::get<TensorDescVal>(b);
    if (!sameElem(da.base, db.base) || da.shape.size() != db.shape.size() ||
        da.strides.size() != db.strides.size() || da.blockShape != db.blockShape ||
        da.padNaN.raw() != db.padNaN.raw())
      return false;
    for (size_t i = 0; i < da.shape.size(); ++i)
      if (!sameElem(da.shape[i], db.shape[i]))
        return false;
    for (size_t i = 0; i < da.strides.size(); ++i)
      if (!sameElem(da.strides[i], db.strides[i]))
        return false;
    return true;
  }
  return true; // AsyncTokenVal
}

// Check if Z3 AST `a` is syntactically `(not b)` or `b` is `(not a)`.
static bool isSyntacticNegation(Z3_context c, Z3_ast a, Z3_ast b) {
  auto isNotOf = [&](Z3_ast x, Z3_ast y) {
    if (Z3_get_ast_kind(c, x) != Z3_APP_AST)
      return false;
    Z3_app app = Z3_to_app(c, x);
    return Z3_get_decl_kind(c, Z3_get_app_decl(c, app)) == Z3_OP_NOT &&
           Z3_get_app_arg(c, app, 0) == y;
  };
  return isNotOf(a, b) || isNotOf(b, a);
}

// Collapse `(c || !c) -> true` and `((p && c) || (p && !c)) -> p` so
// chained CFG diamonds keep O(1) reachability conditions.
static Z3Expr simplifyOrPair(Z3Ctx &ctx, const Z3Expr &a, const Z3Expr &b) {
  Z3_context c = ctx.raw();
  if (isSyntacticNegation(c, a.raw(), b.raw()))
    return ctx.boolVal(true);
  auto asAnd2 = [&](Z3_ast x, Z3_ast &x0, Z3_ast &x1) {
    if (Z3_get_ast_kind(c, x) != Z3_APP_AST)
      return false;
    Z3_app app = Z3_to_app(c, x);
    if (Z3_get_decl_kind(c, Z3_get_app_decl(c, app)) != Z3_OP_AND ||
        Z3_get_app_num_args(c, app) != 2)
      return false;
    x0 = Z3_get_app_arg(c, app, 0);
    x1 = Z3_get_app_arg(c, app, 1);
    return true;
  };
  Z3_ast a0, a1, b0, b1;
  if (asAnd2(a.raw(), a0, a1) && asAnd2(b.raw(), b0, b1)) {
    if (a0 == b0 && isSyntacticNegation(c, a1, b1))
      return Z3Expr(c, a0);
    if (a1 == b1 && isSyntacticNegation(c, a0, b0))
      return Z3Expr(c, a1);
    if (a0 == b1 && isSyntacticNegation(c, a1, b0))
      return Z3Expr(c, a0);
    if (a1 == b0 && isSyntacticNegation(c, a0, b1))
      return Z3Expr(c, a1);
  }
  return a.lor(b);
}

static void getSuccessors(Block *blk, llvm::SmallVectorImpl<Block *> &succs) {
  succs.clear();
  if (blk->empty())
    return;
  Operation &term = blk->back();
  if (auto br = dyn_cast<cf::BranchOp>(term)) {
    succs.push_back(br.getDest());
  } else if (auto cbr = dyn_cast<cf::CondBranchOp>(term)) {
    succs.push_back(cbr.getTrueDest());
    if (cbr.getFalseDest() != cbr.getTrueDest())
      succs.push_back(cbr.getFalseDest());
  }
}

struct IncomingEdge {
  Z3Expr cond;
  MemorySnapshot mem;
  llvm::DenseMap<Value, SymVal> env;
  std::vector<SymVal> destArgs;
};

} // namespace

//===----------------------------------------------------------------------===//
// SymbolicExecutor: Function Entry, Block Ops, and SymVal Merging
//===----------------------------------------------------------------------===//

bool SymbolicExecutor::execFunction(Operation *funcOp,
                                    const std::vector<SymVal> &argVals,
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

bool SymbolicExecutor::execBlockOps(Block &blk,
                                    llvm::DenseMap<Value, SymVal> &env,
                                    const Z3Expr &pathCond,
                                    std::vector<SymVal> &yielded,
                                    std::vector<RecordedVal> *recorded) {
  for (Operation &op : blk) {
    if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp, scf::ConditionOp,
            triton::ReduceReturnOp, triton::ScanReturnOp,
            triton::gpu::WarpYieldOp>(op)) {
      yielded.clear();
      for (Value v : op.getOperands())
        yielded.push_back(env[v]);
      return true;
    }
    if (!execOp(op, env, pathCond, recorded))
      return false;
  }
  return true;
}

std::optional<SymVal> SymbolicExecutor::iteSymVal(const Z3Expr &c,
                                                  const SymVal &a,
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
    if (ma.bufId == mb.bufId && ma.shape == mb.shape && ma.baseShape == mb.baseShape &&
        ma.perm == mb.perm &&
        ma.prefixIndices.size() == mb.prefixIndices.size() &&
        ma.subviewOffsets.size() == mb.subviewOffsets.size()) {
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
      for (size_t i = 0; i < ma.subviewOffsets.size(); ++i)
        out.subviewOffsets[i] = mergeIdx(ma.subviewOffsets[i], mb.subviewOffsets[i]);
      return SymVal{std::move(out)};
    }
    st_.errorMsg = "Cannot merge distinct MemDescVals across branch";
    return std::nullopt;
  }
  if (std::holds_alternative<BufferDescVal>(a) && std::holds_alternative<BufferDescVal>(b)) {
    const auto &ba = std::get<BufferDescVal>(a);
    const auto &bb = std::get<BufferDescVal>(b);
    return SymVal{BufferDescVal{iteElem(st_.ctx(), c, ba.base, bb.base),
                                iteElem(st_.ctx(), c, ba.numRecords, bb.numRecords),
                                ba.elemType}};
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
  return a;
}

//===----------------------------------------------------------------------===//
// Topological CFG Executor with Bounded Loop Peeling (Item 5a)
//===----------------------------------------------------------------------===//

bool SymbolicExecutor::execCFG(Region &region, Block *entry,
                               llvm::DenseMap<Value, SymVal> initEnv,
                               const Z3Expr &initPathCond,
                               std::vector<SymVal> &outRets,
                               std::vector<RecordedVal> *recorded) {
  Z3Ctx &ctx = st_.ctx();

  // 1. Compute reachable blocks in reverse-postorder (topological DAG order)
  //    and count DFS backedges (edges u -> v where topoIdx[v] <= topoIdx[u]).
  llvm::DenseMap<Block *, uint8_t> color; // 0=unvisited, 1=visiting, 2=done
  std::vector<Block *> postOrder;
  unsigned numBackedges = 0;

  auto dfs = [&](auto &self, Block *u) -> void {
    color[u] = 1;
    llvm::SmallVector<Block *, 4> succs;
    getSuccessors(u, succs);
    for (Block *v : succs) {
      uint8_t cv = color.lookup(v);
      if (cv == 1)
        ++numBackedges;
      else if (cv == 0)
        self(self, v);
    }
    color[u] = 2;
    postOrder.push_back(u);
  };
  dfs(dfs, entry);

  std::vector<Block *> topo(postOrder.rbegin(), postOrder.rend());
  llvm::DenseMap<Block *, size_t> topoIdx;
  for (size_t i = 0; i < topo.size(); ++i)
    topoIdx[topo[i]] = i;

  // Acyclic CFGs finish in 1 pass (0 backedges). Symbolic loops run up to
  // symMaxPasses backedge rounds, while purely deterministic constant-bound
  // backedges (edgeCond == true) may unroll up to constMaxPasses.
  unsigned symMaxPasses =
      (numBackedges == 0) ? 0u
                          : ((numBackedges == 1) ? st_.maxUnroll : (st_.maxUnroll * 2 + 2));
  unsigned constMaxPasses = (numBackedges == 0) ? 0u : (st_.maxUnroll * 4 + 8);
  unsigned maxPasses = std::max(symMaxPasses, constMaxPasses);

  size_t numBlks = topo.size();
  std::vector<std::vector<IncomingEdge>> curIncoming(numBlks);
  std::vector<std::vector<IncomingEdge>> nextIncoming(numBlks);
  std::vector<IncomingEdge> returnEdges;

  curIncoming[0].push_back(
      IncomingEdge{initPathCond, st_.mem.snapshot(), std::move(initEnv), {}});

  Z3Expr globalUB = st_.ub;
  Z3Expr globalHitUnroll = st_.hitUnrollBound;

  auto mergeEdgeList = [&](std::vector<IncomingEdge> &edges,
                           Z3Expr &outCond,
                           MemorySnapshot &outMem,
                           llvm::DenseMap<Value, SymVal> &outEnv,
                           std::vector<SymVal> &outArgs,
                           bool mergeEnv) -> bool {
    if (edges.size() == 1) {
      outCond = edges[0].cond;
      outMem = std::move(edges[0].mem);
      if (mergeEnv)
        outEnv = std::move(edges[0].env);
      outArgs = std::move(edges[0].destArgs);
      return true;
    }

    if (edges.size() == 2) {
      outCond = simplifyOrPair(ctx, edges[0].cond, edges[1].cond);
    } else {
      std::vector<Z3Expr> conds;
      conds.reserve(edges.size());
      for (const auto &e : edges)
        conds.push_back(e.cond);
      outCond = ctx.mkOr(conds);
    }

    outMem = std::move(edges[0].mem);
    if (mergeEnv)
      outEnv = std::move(edges[0].env);
    outArgs = std::move(edges[0].destArgs);

    for (size_t k = 1; k < edges.size(); ++k) {
      const Z3Expr &ck = edges[k].cond;
      st_.mem.mergeFromIf(ck, edges[k].mem, outMem);
      outMem = st_.mem.snapshot();

      if (edges[k].destArgs.size() == outArgs.size()) {
        for (size_t i = 0; i < outArgs.size(); ++i) {
          auto m = iteSymVal(ck, edges[k].destArgs[i], outArgs[i]);
          if (!m)
            return false;
          outArgs[i] = std::move(*m);
        }
      } else if (outArgs.empty()) {
        outArgs = std::move(edges[k].destArgs);
      }

      if (mergeEnv) {
        llvm::SmallVector<Value, 8> toErase;
        for (auto &[val, accSym] : outEnv) {
          auto it = edges[k].env.find(val);
          if (it == edges[k].env.end()) {
            toErase.push_back(val);
            continue;
          }
          if (!sameSymVal(accSym, it->second)) {
            auto m = iteSymVal(ck, it->second, accSym);
            if (!m)
              return false;
            accSym = std::move(*m);
          }
        }
        for (Value v : toErase)
          outEnv.erase(v);
      }
    }
    return true;
  };

  // 2. Execute topological DAG waves up to maxPasses backedge rounds.
  for (unsigned pass = 0; pass <= maxPasses; ++pass) {
    bool anyActive = false;
    for (size_t bi = 0; bi < numBlks; ++bi) {
      if (!curIncoming[bi].empty()) {
        anyActive = true;
        break;
      }
    }
    if (!anyActive)
      break;

    for (size_t bi = 0; bi < numBlks; ++bi) {
      auto &edges = curIncoming[bi];
      if (edges.empty())
        continue;

      Block *blk = topo[bi];
      Z3Expr reachCond;
      MemorySnapshot entryMem;
      llvm::DenseMap<Value, SymVal> env;
      std::vector<SymVal> blkArgs;
      if (!mergeEdgeList(edges, reachCond, entryMem, env, blkArgs, /*mergeEnv=*/true))
        return false;
      edges.clear();

      if (reachCond.isFalse() || reachCond.simplify().isFalse())
        continue;

      for (size_t i = 0; i < blk->getNumArguments() && i < blkArgs.size(); ++i) {
        env[blk->getArgument(i)] = blkArgs[i];
        if (recorded)
          recorded->push_back(RecordedVal{blk->getArgument(i), blkArgs[i], reachCond});
      }

      st_.mem.restore(entryMem);
      st_.ub = ctx.boolVal(false);
      st_.hitUnrollBound = ctx.boolVal(false);

      auto pushSuccEdge = [&](Block *dst, ValueRange destOps, const Z3Expr &edgeCond,
                              const MemorySnapshot &snap) {
        if (edgeCond.isFalse() || edgeCond.simplify().isFalse())
          return;
        size_t dstIdx = topoIdx.at(dst);
        bool isBackedge = (dstIdx <= bi);
        if (isBackedge) {
          unsigned limit = edgeCond.isTrue() ? constMaxPasses : symMaxPasses;
          if (pass >= limit) {
            globalHitUnroll = globalHitUnroll.lor(edgeCond);
            return;
          }
        }
        std::vector<SymVal> args;
        args.reserve(destOps.size());
        for (Value v : destOps)
          args.push_back(env[v]);
        auto &bucket = isBackedge ? nextIncoming[dstIdx] : curIncoming[dstIdx];
        bucket.push_back(IncomingEdge{edgeCond, snap, env, std::move(args)});
      };

      bool terminated = false;
      for (Operation &op : *blk) {
        if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp>(op)) {
          std::vector<SymVal> rets;
          rets.reserve(op.getNumOperands());
          for (Value v : op.getOperands())
            rets.push_back(env[v]);
          globalUB = globalUB.lor(st_.ub);
          globalHitUnroll = globalHitUnroll.lor(st_.hitUnrollBound);
          returnEdges.push_back(
              IncomingEdge{reachCond, st_.mem.snapshot(), {}, std::move(rets)});
          terminated = true;
          break;
        }
        if (auto br = dyn_cast<cf::BranchOp>(op)) {
          globalUB = globalUB.lor(st_.ub);
          globalHitUnroll = globalHitUnroll.lor(st_.hitUnrollBound);
          pushSuccEdge(br.getDest(), br.getDestOperands(), reachCond, st_.mem.snapshot());
          terminated = true;
          break;
        }
        if (auto cbr = dyn_cast<cf::CondBranchOp>(op)) {
          const auto &ct = std::get<TensorVal>(env[cbr.getCondition()]);
          const Elem &ce = ct.elems[0];
          st_.addUB(reachCond.land(ce.np.lnot()));
          globalUB = globalUB.lor(st_.ub);
          globalHitUnroll = globalHitUnroll.lor(st_.hitUnrollBound);

          Z3Expr cBool = ce.val.eq(ctx.bvVal(1, 1));
          MemorySnapshot snap = st_.mem.snapshot();
          pushSuccEdge(cbr.getTrueDest(), cbr.getTrueDestOperands(),
                       reachCond.land(cBool), snap);
          pushSuccEdge(cbr.getFalseDest(), cbr.getFalseDestOperands(),
                       reachCond.land(cBool.lnot()), snap);
          terminated = true;
          break;
        }
        if (!execOp(op, env, reachCond, recorded))
          return false;
      }

      if (!terminated) {
        globalUB = globalUB.lor(st_.ub);
        globalHitUnroll = globalHitUnroll.lor(st_.hitUnrollBound);
        returnEdges.push_back(IncomingEdge{reachCond, st_.mem.snapshot(), {}, {}});
      }
    }

    std::swap(curIncoming, nextIncoming);
    for (auto &v : nextIncoming)
      v.clear();
  }

  // 3. Merge all returning exits into final memory state and return values.
  if (!returnEdges.empty()) {
    Z3Expr retCond;
    MemorySnapshot finalMem;
    llvm::DenseMap<Value, SymVal> unusedEnv;
    if (!mergeEdgeList(returnEdges, retCond, finalMem, unusedEnv, outRets, /*mergeEnv=*/false))
      return false;
    st_.mem.restore(finalMem);
  } else {
    outRets.clear();
  }
  st_.ub = globalUB;
  st_.hitUnrollBound = globalHitUnroll;
  return true;
}

//===----------------------------------------------------------------------===//
// Structured Control Flow: scf.if, scf.for, scf.while
//===----------------------------------------------------------------------===//

static std::optional<SymVal> makePoisonSymVal(Z3Ctx &ctx, Type rty,
                                              unsigned ptrBits,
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
                                Elem{ctx.bvVal(0, 32), ctx.boolVal(false)},
                                bdTy.getElementType()}};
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
  return SymVal{TensorVal{sh, ety,
                          std::vector<Elem>(numelFromShape(sh),
                                            Elem{defaultScalarVal(ctx, ety, ptrBits),
                                                 ctx.boolVal(false)})}};
}

bool SymbolicExecutor::execStructuredControlFlow(
    Operation &op,
    llvm::DenseMap<Value, SymVal> &env,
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
    Z3Expr cBool = ce.val.eq(ctx.bvVal(1, 1));

    if (cBool.isTrue()) {
      auto tEnv = env;
      std::vector<SymVal> tRets;
      if (!execBlockOps(o.getThenRegion().front(), tEnv, pathCond, tRets, nullptr))
        return false;
      for (unsigned i = 0; i < o.getNumResults() && i < tRets.size(); ++i)
        setRes(i, std::move(tRets[i]));
      return true;
    }
    if (cBool.isFalse()) {
      std::vector<SymVal> fRets;
      if (!o.getElseRegion().empty()) {
        auto fEnv = env;
        if (!execBlockOps(o.getElseRegion().front(), fEnv, pathCond, fRets, nullptr))
          return false;
      }
      for (unsigned i = 0; i < o.getNumResults() && i < fRets.size(); ++i)
        setRes(i, std::move(fRets[i]));
      return true;
    }

    auto snap0 = st_.snapshot();
    auto tEnv = env;
    std::vector<SymVal> tRets;
    if (!execBlockOps(o.getThenRegion().front(), tEnv, pathCond.land(cBool), tRets, nullptr))
      return false;
    auto tSnap = st_.snapshot();

    st_.restore(snap0);
    std::vector<SymVal> fRets;
    if (!o.getElseRegion().empty()) {
      auto fEnv = env;
      if (!execBlockOps(o.getElseRegion().front(), fEnv, pathCond.land(cBool.lnot()), fRets, nullptr))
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
    const auto &lbT = std::get<TensorVal>(env[o.getLowerBound()]);
    const auto &ubT = std::get<TensorVal>(env[o.getUpperBound()]);
    const auto &stT = std::get<TensorVal>(env[o.getStep()]);
    const Elem &lbE = lbT.elems[0];
    const Elem &ubE = ubT.elems[0];
    const Elem &stE = stT.elems[0];
    bool isUnsigned = o.getUnsignedCmp();
    st_.addUB(pathCond.land(lbE.np.lnot().lor(ubE.np.lnot()).lor(stE.np.lnot())));

    std::vector<SymVal> curArgs;
    for (Value init : o.getInitArgs())
      curArgs.push_back(env[init]);
    Block &body = o.getRegion().front();
    Type ivTy = o.getInductionVar().getType();

    // Fast exact unrolling when bounds are static constants
    Z3Expr lbS = lbE.val.simplify(), ubS = ubE.val.simplify(), stS = stE.val.simplify();
    uint64_t lbU = 0, ubU = 0, stU = 0;
    if (lbS.bvSize() <= 64 && lbS.isBVNumeral(lbU) && ubS.isBVNumeral(ubU) && stS.isBVNumeral(stU)) {
      unsigned bw = lbS.bvSize();
      auto toSigned = [&](uint64_t u) -> int64_t {
        if (bw == 64) return static_cast<int64_t>(u);
        uint64_t signBit = 1ULL << (bw - 1);
        return (u & signBit) ? static_cast<int64_t>(u | (~0ULL << bw)) : static_cast<int64_t>(u);
      };
      bool positiveStep = isUnsigned ? (stU > 0) : (toSigned(stU) > 0);
      if (positiveStep) {
        uint64_t stepMag = isUnsigned ? stU : static_cast<uint64_t>(toSigned(stU));
        uint64_t iters = 0;
        if (isUnsigned) {
          if (lbU < ubU) {
            uint64_t diff = ubU - lbU;
            iters = 1ULL + (diff - 1ULL) / stepMag;
          }
        } else {
          int64_t lbI = toSigned(lbU), ubI = toSigned(ubU);
          if (lbI < ubI) {
            uint64_t diff = static_cast<uint64_t>(ubI) - static_cast<uint64_t>(lbI);
            iters = 1ULL + (diff - 1ULL) / stepMag;
          }
        }
        if (iters > st_.maxUnroll) {
          st_.hitUnrollBound = st_.hitUnrollBound.lor(pathCond);
          iters = st_.maxUnroll;
        }
        for (uint64_t k = 0; k < iters; ++k) {
          uint64_t ivVal = lbU + k * stU;
          llvm::DenseMap<Value, SymVal> subEnv = env;
          subEnv[body.getArgument(0)] = TensorVal{{}, ivTy, {Elem{ctx.bvVal(ivVal, bw), ctx.boolVal(true)}}};
          for (size_t i = 0; i < curArgs.size(); ++i)
            subEnv[body.getArgument(i + 1)] = curArgs[i];
          std::vector<SymVal> nextArgs;
          if (!execBlockOps(body, subEnv, pathCond, nextArgs, nullptr))
            return false;
          curArgs = std::move(nextArgs);
        }
        for (unsigned i = 0; i < o.getNumResults(); ++i)
          setRes(i, curArgs[i]);
        return true;
      }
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
      llvm::DenseMap<Value, SymVal> subEnv = env;
      subEnv[body.getArgument(0)] = TensorVal{{}, ivTy, {curIv}};
      for (size_t i = 0; i < curArgs.size(); ++i)
        subEnv[body.getArgument(i + 1)] = curArgs[i];
      std::vector<SymVal> nextArgs;
      if (!execBlockOps(body, subEnv, pathCond.land(stepCond), nextArgs, nullptr))
        return false;
      auto snap1 = st_.snapshot();
      st_.mergeFromIf(stepCond, snap1, snap0);
      for (size_t i = 0; i < curArgs.size(); ++i) {
        auto m = iteSymVal(stepCond, nextArgs[i], curArgs[i]);
        if (!m) return false;
        curArgs[i] = std::move(*m);
      }
      curIv = Elem{curIv.val.bvadd(stE.val), curIv.np.land(stE.np)};
      alive = stepCond;
    }
    Z3Expr stillIn = alive.land(isUnsigned ? curIv.val.bvult(ubE.val) : curIv.val.bvslt(ubE.val));
    st_.hitUnrollBound = st_.hitUnrollBound.lor(pathCond.land(stillIn));
    for (unsigned i = 0; i < o.getNumResults(); ++i)
      setRes(i, curArgs[i]);
    return true;
  }

  if (auto o = dyn_cast<scf::WhileOp>(op)) {
    std::vector<SymVal> curArgs;
    for (Value v : o.getInits())
      curArgs.push_back(env[v]);
    Block &beforeBlk = o.getBefore().front();
    Block &afterBlk = o.getAfter().front();
    Z3Expr alive = ctx.boolVal(true);
    std::vector<SymVal> finalVals;
    bool hasFinal = false;

    for (unsigned step = 0; step < st_.maxUnroll; ++step) {
      auto snap0 = st_.snapshot();
      llvm::DenseMap<Value, SymVal> bEnv = env;
      for (size_t i = 0; i < curArgs.size(); ++i)
        bEnv[beforeBlk.getArgument(i)] = curArgs[i];
      std::vector<SymVal> condRes;
      if (!execBlockOps(beforeBlk, bEnv, pathCond.land(alive), condRes, nullptr))
        return false;
      auto snapB = st_.snapshot();
      st_.mergeFromIf(alive, snapB, snap0);

      const Elem &ce = std::get<TensorVal>(condRes[0]).elems[0];
      st_.addUB(pathCond.land(alive).land(ce.np.lnot()));
      Z3Expr cBool = ce.val.eq(ctx.bvVal(1, 1));
      std::vector<SymVal> yielded(condRes.begin() + 1, condRes.end());

      Z3Expr exitNow = alive.land(cBool.lnot());
      if (!hasFinal) {
        finalVals = yielded;
        hasFinal = true;
      } else {
        for (size_t i = 0; i < finalVals.size(); ++i) {
          auto m = iteSymVal(exitNow, yielded[i], finalVals[i]);
          if (!m) return false;
          finalVals[i] = std::move(*m);
        }
      }
      Z3Expr stepCond = alive.land(cBool);
      if (stepCond.simplify().isFalse()) {
        alive = ctx.boolVal(false);
        break;
      }
      auto snap1 = st_.snapshot();
      llvm::DenseMap<Value, SymVal> aEnv = env;
      for (size_t i = 0; i < yielded.size(); ++i)
        aEnv[afterBlk.getArgument(i)] = yielded[i];
      std::vector<SymVal> nextArgs;
      if (!execBlockOps(afterBlk, aEnv, pathCond.land(stepCond), nextArgs, nullptr))
        return false;
      auto snap2 = st_.snapshot();
      st_.mergeFromIf(stepCond, snap2, snap1);
      for (size_t i = 0; i < curArgs.size(); ++i) {
        auto m = iteSymVal(stepCond, nextArgs[i], curArgs[i]);
        if (!m) return false;
        curArgs[i] = std::move(*m);
      }
      alive = stepCond;
    }
    st_.hitUnrollBound = st_.hitUnrollBound.lor(pathCond.land(alive));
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

static bool bindRegionResults(Operation &op, ExecContext &ec,
                              const std::vector<SymVal> &rets) {
  Z3Ctx &ctx = ec.ctx();
  for (unsigned i = 0; i < op.getNumResults(); ++i) {
    if (i < rets.size()) {
      ec.setRes(op, i, rets[i]);
    } else {
      auto v = makePoisonSymVal(ctx, op.getResult(i).getType(),
                                ec.st.mem.ptrBits(), ec.st.errorMsg);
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

static bool callOpToSMT(Operation &op, StringRef calleeName, ValueRange operands,
                        ExecContext &ec) {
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
    ec.st.hitUnrollBound = ec.st.hitUnrollBound.lor(ec.pathCond);
    return bindRegionResults(op, ec, {});
  }
  Region &body = callee->getRegion(0);
  Block &entry = body.front();
  llvm::DenseMap<Value, SymVal> callEnv;
  for (size_t i = 0; i < entry.getNumArguments() && i < operands.size(); ++i)
    callEnv[entry.getArgument(i)] = ec.env[operands[i]];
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
