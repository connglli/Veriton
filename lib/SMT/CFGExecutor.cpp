// Unstructured CFG execution for Veriton's symbolic executor:
//   - DFS backedge detection and topological DAG merging (O(B) diamond merges)
//   - Bounded wavefront loop peeling with dead-path pruning

#include "ControlFlowDetail.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <vector>

using namespace mlir;

namespace veriton {

namespace {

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

bool SymbolicExecutor::execCFG(Block *entry, llvm::DenseMap<Value, SymVal> initEnv,
                               const Z3Expr &initPathCond, std::vector<SymVal> &outRets,
                               std::vector<RecordedVal> *recorded) {
  Z3Ctx &ctx = st_.ctx();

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

  unsigned symMaxPasses =
      (numBackedges == 0) ? 0u : ((numBackedges == 1) ? st_.maxUnroll : (st_.maxUnroll * 2 + 2));
  unsigned constMaxPasses = (numBackedges == 0) ? 0u : (st_.maxUnroll * 4 + 8);
  unsigned maxPasses = std::max(symMaxPasses, constMaxPasses);

  size_t numBlks = topo.size();
  std::vector<std::vector<IncomingEdge>> curIncoming(numBlks);
  std::vector<std::vector<IncomingEdge>> nextIncoming(numBlks);
  std::vector<IncomingEdge> returnEdges;

  Z3Expr entryCond = st_.guardActive(initPathCond);
  if (entryCond.isFalse()) {
    outRets.clear();
    return true;
  }
  MemorySnapshot initMem = st_.mem.snapshot();
  curIncoming[0].push_back(IncomingEdge{entryCond, initMem, std::move(initEnv), {}});

  Z3Expr globalUB = st_.ub;
  Z3Expr globalHitUnroll = st_.hitUnrollBound;

  auto mergeEdgeList = [&](std::vector<IncomingEdge> &edges, Z3Expr &outCond,
                           MemorySnapshot &outMem, llvm::DenseMap<Value, SymVal> &outEnv,
                           std::vector<SymVal> &outArgs, bool mergeEnv) -> bool {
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
            Z3Expr liveHit = globalUB.isFalse() ? edgeCond : edgeCond.land(globalUB.lnot());
            if (!liveHit.isFalse())
              globalHitUnroll = liveHit.isTrue() ? ctx.boolVal(true) : globalHitUnroll.lor(liveHit);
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

      auto mergeBlockStatus = [&]() {
        if (!st_.ub.isFalse()) {
          Z3Expr newUB = globalHitUnroll.isFalse() ? st_.ub : st_.ub.land(globalHitUnroll.lnot());
          if (!newUB.isFalse())
            globalUB = newUB.isTrue() ? ctx.boolVal(true) : globalUB.lor(newUB);
        }
        if (!st_.hitUnrollBound.isFalse()) {
          Z3Expr newHit =
              globalUB.isFalse() ? st_.hitUnrollBound : st_.hitUnrollBound.land(globalUB.lnot());
          if (!newHit.isFalse())
            globalHitUnroll = newHit.isTrue() ? ctx.boolVal(true) : globalHitUnroll.lor(newHit);
        }
      };

      auto blockExitCond = [&]() -> Z3Expr {
        if (st_.ub.isTrue())
          return ctx.boolVal(false);
        return st_.guardActive(reachCond);
      };

      bool terminated = false;
      for (Operation &op : *blk) {
        if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp>(op)) {
          if (isa<triton::ReturnOp, func::ReturnOp>(op)) {
            Z3Expr retLive = st_.guardActive(reachCond);
            if (!retLive.isFalse()) {
              for (Value v : op.getOperands()) {
                auto it = env.find(v);
                if (it != env.end() && std::holds_alternative<TensorVal>(it->second)) {
                  for (const auto &[wid, g] : std::get<TensorVal>(it->second).pendingWgmma)
                    st_.addUB(st_.mem.isWgmmaResultPending(wid, retLive.land(g)));
                }
              }
            }
          }
          mergeBlockStatus();
          Z3Expr exitCond = blockExitCond();
          if (!exitCond.isFalse() && !exitCond.simplify().isFalse()) {
            std::vector<SymVal> rets;
            rets.reserve(op.getNumOperands());
            for (Value v : op.getOperands())
              rets.push_back(env[v]);
            returnEdges.push_back(IncomingEdge{exitCond, st_.mem.snapshot(), {}, std::move(rets)});
          }
          terminated = true;
          break;
        }
        if (auto br = dyn_cast<cf::BranchOp>(op)) {
          mergeBlockStatus();
          Z3Expr exitCond = blockExitCond();
          pushSuccEdge(br.getDest(), br.getDestOperands(), exitCond, st_.mem.snapshot());
          terminated = true;
          break;
        }
        if (auto cbr = dyn_cast<cf::CondBranchOp>(op)) {
          const auto &ct = std::get<TensorVal>(env[cbr.getCondition()]);
          const Elem &ce = ct.elems[0];
          Z3Expr condDef = (ce.np.isTrue() || ce.np.isFalse()) ? ce.np : ce.np.simplify();
          Z3Expr termLive = st_.guardActive(reachCond);
          st_.addUB(termLive.land(condDef.lnot()));
          mergeBlockStatus();

          Z3Expr exitCond = blockExitCond();
          Z3Expr cBool = ce.val.eq(ctx.bvVal(1, 1));
          Z3Expr liveCond = exitCond.land(condDef);
          MemorySnapshot snap = st_.mem.snapshot();
          pushSuccEdge(cbr.getTrueDest(), cbr.getTrueDestOperands(), liveCond.land(cBool), snap);
          pushSuccEdge(cbr.getFalseDest(), cbr.getFalseDestOperands(), liveCond.land(cBool.lnot()),
                       snap);
          terminated = true;
          break;
        }
        Z3Expr liveCond = st_.guardActive(reachCond);
        if (!execOp(op, env, liveCond, recorded))
          return false;
      }

      if (!terminated) {
        mergeBlockStatus();
        Z3Expr exitCond = blockExitCond();
        if (!exitCond.isFalse() && !exitCond.simplify().isFalse())
          returnEdges.push_back(IncomingEdge{exitCond, st_.mem.snapshot(), {}, {}});
      }
    }

    std::swap(curIncoming, nextIncoming);
    for (auto &v : nextIncoming)
      v.clear();
  }

  if (!returnEdges.empty()) {
    Z3Expr retCond;
    MemorySnapshot finalMem;
    llvm::DenseMap<Value, SymVal> unusedEnv;
    if (!mergeEdgeList(returnEdges, retCond, finalMem, unusedEnv, outRets, /*mergeEnv=*/false))
      return false;
    st_.mem.restore(finalMem);
  } else {
    st_.mem.restore(initMem);
    outRets.clear();
  }
  st_.ub = globalUB;
  st_.hitUnrollBound = globalHitUnroll;
  return true;
}

} // namespace veriton
