#include "EvalRegistry.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;

namespace veriton {

namespace {

static void bindVal(llvm::DenseMap<Value, CVal> &env, std::vector<std::pair<Value, CVal>> *rec,
                    Value v, CVal val) {
  env[v] = val;
  if (rec)
    rec->emplace_back(v, std::move(val));
}

static void transferBlockArgs(Block *dest, ValueRange operands, llvm::DenseMap<Value, CVal> &env,
                              std::vector<std::pair<Value, CVal>> *rec) {
  std::vector<CVal> vals;
  vals.reserve(operands.size());
  for (Value v : operands)
    vals.push_back(env[v]);
  for (size_t i = 0; i < dest->getNumArguments(); ++i)
    bindVal(env, rec, dest->getArgument(i), std::move(vals[i]));
}

} // namespace

bool ConcreteExec::execFunc(Operation *fn, const std::vector<CVal> &args, std::vector<CVal> &rets,
                            std::vector<std::pair<Value, CVal>> *rec) {
  if (!fn || fn->getNumRegions() == 0 || fn->getRegion(0).empty()) {
    st_.err = "Cannot execute external function declaration";
    return false;
  }
  Region &body = fn->getRegion(0);
  Block &entry = body.front();
  llvm::DenseMap<Value, CVal> env;
  for (size_t i = 0; i < entry.getNumArguments() && i < args.size(); ++i)
    bindVal(env, rec, entry.getArgument(i), args[i]);
  bool ok = execRegion(body, std::move(env), rets, rec);
  if (ok && !st_.ub && !st_.boundHit)
    st_.drainAllTmaStores();
  return ok;
}

bool ConcreteExec::execRegion(Region &reg, llvm::DenseMap<Value, CVal> env, std::vector<CVal> &rets,
                              std::vector<std::pair<Value, CVal>> *rec) {
  Block *entry = &reg.front();
  llvm::DenseMap<Block *, size_t> topoIdx;
  if (regionUsesCFG(reg)) {
    llvm::DenseMap<Block *, uint8_t> color;
    std::vector<Block *> postOrder;
    auto dfs = [&](auto &self, Block *u) -> void {
      color[u] = 1;
      if (!u->empty()) {
        for (Block *v : u->back().getSuccessors()) {
          if (color.lookup(v) == 0)
            self(self, v);
        }
      }
      color[u] = 2;
      postOrder.push_back(u);
    };
    dfs(dfs, entry);
    size_t n = postOrder.size();
    for (size_t i = 0; i < n; ++i)
      topoIdx[postOrder[n - 1 - i]] = i;
  }

  Block *cur = entry;
  unsigned backedges = 0;
  unsigned maxBackedges = st_.maxUnroll * 4 + 8;
  while (cur) {
    Block *nextBlk = nullptr;
    for (Operation &op : *cur) {
      if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp>(op)) {
        if (isa<triton::ReturnOp, func::ReturnOp>(op)) {
          for (Value v : op.getOperands()) {
            auto it = env.find(v);
            if (it != env.end() && std::holds_alternative<CTensor>(it->second)) {
              uint32_t wid = std::get<CTensor>(it->second).pendingWgmmaId;
              if (wid != 0 && st_.isWgmmaResultPending(wid)) {
                st_.setUB("return of unwaited async warp_group_dot result");
                return true;
              }
            }
          }
        }
        rets.clear();
        for (Value v : op.getOperands())
          rets.push_back(env[v]);
        return true;
      }
      if (auto br = dyn_cast<cf::BranchOp>(op)) {
        nextBlk = br.getDest();
        transferBlockArgs(nextBlk, br.getDestOperands(), env, rec);
        break;
      }
      if (auto cbr = dyn_cast<cf::CondBranchOp>(op)) {
        CElem c = std::get<CTensor>(env[cbr.getCondition()]).elems[0];
        if (c.poison) {
          st_.setUB("cond_br on poison");
          return true;
        }
        bool take = (c.bits & 1) != 0;
        nextBlk = take ? cbr.getTrueDest() : cbr.getFalseDest();
        transferBlockArgs(nextBlk, take ? cbr.getTrueDestOperands() : cbr.getFalseDestOperands(),
                          env, rec);
        break;
      }
      if (!execOp(op, env, rec))
        return false;
      if (st_.ub || st_.boundHit)
        return true;
    }
    if (nextBlk && topoIdx.lookup(nextBlk) <= topoIdx.lookup(cur)) {
      if (++backedges > maxBackedges) {
        st_.boundHit = true;
        return true;
      }
    }
    cur = nextBlk;
  }
  return true;
}

bool ConcreteExec::execBlock(Block &blk, llvm::DenseMap<Value, CVal> &env,
                             std::vector<CVal> &yielded, std::vector<std::pair<Value, CVal>> *rec) {
  for (Operation &op : blk) {
    if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp, scf::ConditionOp,
            triton::ReduceReturnOp, triton::ScanReturnOp>(op)) {
      if (isa<triton::ReturnOp, func::ReturnOp>(op)) {
        for (Value v : op.getOperands()) {
          auto it = env.find(v);
          if (it != env.end() && std::holds_alternative<CTensor>(it->second)) {
            uint32_t wid = std::get<CTensor>(it->second).pendingWgmmaId;
            if (wid != 0 && st_.isWgmmaResultPending(wid)) {
              st_.setUB("return of unwaited async warp_group_dot result");
              return true;
            }
          }
        }
      }
      yielded.clear();
      for (Value v : op.getOperands())
        yielded.push_back(env[v]);
      return true;
    }
    if (!execOp(op, env, rec))
      return false;
    if (st_.ub || st_.boundHit)
      return true;
  }
  return true;
}

bool ConcreteExec::execStructuredControlFlow(Operation &op, llvm::DenseMap<Value, CVal> &env,
                                             std::vector<std::pair<Value, CVal>> *rec) {
  auto setR = [&](unsigned idx, CVal v) { bindVal(env, rec, op.getResult(idx), std::move(v)); };

  if (auto o = dyn_cast<scf::IfOp>(op)) {
    CElem c = std::get<CTensor>(env[o.getCondition()]).elems[0];
    if (c.poison) {
      st_.setUB("scf.if poison");
      return true;
    }
    std::vector<CVal> res;
    if (c.bits & 1) {
      auto sub = env;
      if (!execBlock(o.getThenRegion().front(), sub, res, rec))
        return false;
    } else if (!o.getElseRegion().empty()) {
      auto sub = env;
      if (!execBlock(o.getElseRegion().front(), sub, res, rec))
        return false;
    }
    if (st_.ub || st_.boundHit)
      return true;
    for (unsigned i = 0; i < o.getNumResults(); ++i)
      setR(i, res[i]);
    return true;
  }

  if (auto o = dyn_cast<scf::ForOp>(op)) {
    const auto &lbT = std::get<CTensor>(env[o.getLowerBound()]);
    const auto &ubT = std::get<CTensor>(env[o.getUpperBound()]);
    const auto &stT = std::get<CTensor>(env[o.getStep()]);
    CElem lb = lbT.elems[0], ub = ubT.elems[0], st = stT.elems[0];
    if (lb.poison || ub.poison || st.poison) {
      st_.setUB("scf.for poison bound");
      return true;
    }
    unsigned bw = mlirScalarBitWidth(lbT.elemTy);
    bool isU = o.getUnsignedCmp();
    std::vector<CVal> cur;
    for (Value v : o.getInitArgs())
      cur.push_back(env[v]);
    uint64_t iv = maskU(lb.bits, bw);
    uint64_t ubU = maskU(ub.bits, bw), stU = maskU(st.bits, bw);
    if (isU ? (stU == 0) : (toS(stU, bw) <= 0)) {
      st_.setUB("scf.for non-positive step");
      return true;
    }
    unsigned iters = 0;
    Block &body = o.getRegion().front();
    while (isU ? (iv < ubU) : (toS(iv, bw) < toS(ubU, bw))) {
      if (++iters > st_.maxUnroll) {
        st_.boundHit = true;
        return true;
      }
      auto sub = env;
      bindVal(sub, rec, body.getArgument(0), CTensor{{}, lbT.elemTy, {{false, iv}}});
      for (size_t i = 0; i < cur.size(); ++i)
        bindVal(sub, rec, body.getArgument(i + 1), cur[i]);
      std::vector<CVal> nxt;
      if (!execBlock(body, sub, nxt, rec))
        return false;
      if (st_.ub || st_.boundHit)
        return true;
      cur = std::move(nxt);
      uint64_t maxU = maskU(~0ULL, bw);
      bool ivOv = isU ? (iv > maxU - stU) : (toS(iv, bw) > toS(maxU >> 1, bw) - toS(stU, bw));
      if (ivOv) {
        st_.setUB("scf.for IV increment overflow");
        return true;
      }
      iv = maskU(iv + stU, bw);
    }
    for (unsigned i = 0; i < o.getNumResults(); ++i)
      setR(i, cur[i]);
    return true;
  }

  if (auto o = dyn_cast<scf::WhileOp>(op)) {
    std::vector<CVal> cur;
    for (Value v : o.getInits())
      cur.push_back(env[v]);
    Block &bef = o.getBefore().front(), &aft = o.getAfter().front();
    unsigned iters = 0;
    while (true) {
      if (++iters > st_.maxUnroll) {
        st_.boundHit = true;
        return true;
      }
      auto bEnv = env;
      for (size_t i = 0; i < cur.size(); ++i)
        bindVal(bEnv, rec, bef.getArgument(i), cur[i]);
      std::vector<CVal> condRes;
      if (!execBlock(bef, bEnv, condRes, rec))
        return false;
      if (st_.ub || st_.boundHit)
        return true;
      CElem ce = std::get<CTensor>(condRes[0]).elems[0];
      if (ce.poison) {
        st_.setUB("scf.while poison cond");
        return true;
      }
      std::vector<CVal> yld(condRes.begin() + 1, condRes.end());
      if ((ce.bits & 1) == 0) {
        for (unsigned i = 0; i < o.getNumResults(); ++i)
          setR(i, yld[i]);
        return true;
      }
      auto aEnv = env;
      for (size_t i = 0; i < yld.size(); ++i)
        bindVal(aEnv, rec, aft.getArgument(i), yld[i]);
      std::vector<CVal> nxt;
      if (!execBlock(aft, aEnv, nxt, rec))
        return false;
      if (st_.ub || st_.boundHit)
        return true;
      cur = std::move(nxt);
    }
  }

  st_.err = "Unsupported op: " + op.getName().getStringRef().str();
  return false;
}

bool ConcreteExec::execOp(Operation &op, llvm::DenseMap<Value, CVal> &env,
                          std::vector<std::pair<Value, CVal>> *rec) {
  auto checkOpTy = [&](Type ty) -> bool {
    if (isa<triton::gpu::AsyncTokenType>(ty))
      return true;
    if (auto bdTy = dyn_cast<triton::amdgpu::BufferDescType>(ty)) {
      if (!isSupportedEvalType(bdTy.getElementType())) {
        st_.err = "Unsupported buffer descriptor element type";
        return false;
      }
      return true;
    }
    if (auto mdTy = dyn_cast<triton::gpu::MemDescType>(ty)) {
      size_t n = 0;
      if (!numelFromShapeChecked(mdTy.getShape(), n)) {
        st_.err = "Unsupported memdesc shape (dynamic or exceeds element limit)";
        return false;
      }
      if (!isSupportedEvalType(mdTy.getElementType())) {
        st_.err = "Unsupported memdesc element type";
        return false;
      }
      return true;
    }
    if (!isSupportedEvalType(ty)) {
      st_.err = "Unsupported op operand/result type";
      return false;
    }
    return true;
  };
  for (Type rty : op.getResultTypes())
    if (!checkOpTy(rty))
      return false;
  for (Type oty : op.getOperandTypes())
    if (!checkOpTy(oty))
      return false;

  // Reading a register tensor produced by an unwaited async warp_group_dot is UB,
  // except when passed to warp_group_dot_wait, chained as accumulator (operand C) of
  // another warp_group_dot, no-op layout-cast/annotate, or forwarded through control flow.
  bool isNoopLayoutCast = (isa<triton::gpu::ConvertLayoutOp>(op) ||
                           op.getName().getStringRef() == "gluon.convert_layout") &&
                          op.getNumOperands() == 1 && op.getNumResults() == 1 &&
                          op.getOperand(0).getType() == op.getResult(0).getType();
  if (!isNoopLayoutCast &&
      !isa<triton::nvidia_gpu::WarpGroupDotWaitOp, triton::AnnotateOp, UnrealizedConversionCastOp,
           scf::ForOp, scf::IfOp, scf::WhileOp, scf::YieldOp, scf::ConditionOp, cf::BranchOp,
           cf::CondBranchOp>(op)) {
    auto wgmmaOp = dyn_cast<triton::nvidia_gpu::WarpGroupDotOp>(op);
    unsigned wgmmaCOpIdx = wgmmaOp ? wgmmaOp.getCMutable().getOperandNumber() : ~0u;
    for (unsigned oi = 0; oi < op.getNumOperands(); ++oi) {
      if (wgmmaOp && oi == wgmmaCOpIdx)
        continue;
      auto it = env.find(op.getOperand(oi));
      if (it == env.end() || !std::holds_alternative<CTensor>(it->second))
        continue;
      uint32_t wid = std::get<CTensor>(it->second).pendingWgmmaId;
      if (wid != 0 && st_.isWgmmaResultPending(wid)) {
        st_.setUB("read of unwaited async warp_group_dot result");
        return true;
      }
    }
  }

  EvalContext ec{*this, st_, env, rec};
  if (auto res = EvalOpRegistry::instance().dispatch(op, ec))
    return *res;
  st_.err = "Unsupported op: " + op.getName().getStringRef().str();
  return false;
}

template <> struct OpEval<scf::IfOp> {
  static bool eval(scf::IfOp o, EvalContext &ec) { return ec.execStructuredCF(*o); }
};
template <> struct OpEval<scf::ForOp> {
  static bool eval(scf::ForOp o, EvalContext &ec) { return ec.execStructuredCF(*o); }
};
template <> struct OpEval<scf::WhileOp> {
  static bool eval(scf::WhileOp o, EvalContext &ec) { return ec.execStructuredCF(*o); }
};

template <> struct OpEval<scf::ExecuteRegionOp> {
  static bool eval(scf::ExecuteRegionOp o, EvalContext &ec) {
    Region &reg = o.getRegion();
    if (reg.empty())
      return true;
    std::vector<CVal> rets;
    if (!ec.execRegion(reg, ec.env, rets))
      return false;
    if (ec.st.ub || ec.st.boundHit)
      return true;
    for (unsigned i = 0; i < o.getNumResults() && i < rets.size(); ++i)
      ec.setR(*o, i, rets[i]);
    return true;
  }
};

void checkConcreteArgHintsUB(const CTensor &tv, DictionaryAttr attrs, EvalState &st,
                             llvm::StringRef role) {
  if (!attrs)
    return;
  auto contVec = parseHintIntVec(attrs.get("tt.contiguity"));
  auto divVec = parseHintIntVec(attrs.get("tt.divisibility"));
  auto consVec = parseHintIntVec(attrs.get("tt.constancy"));
  if (contVec.empty() && divVec.empty() && consVec.empty())
    return;
  std::string prefix = role.str() + " parameter ";
  bool isIntOrPtr = isa<IntegerType, IndexType, triton::PointerType>(tv.elemTy);
  unsigned bw = mlirScalarBitWidth(tv.elemTy);
  unsigned ptrStride = 1;
  if (auto pt = dyn_cast<triton::PointerType>(tv.elemTy))
    ptrStride = mlirScalarByteWidth(pt.getPointeeType());
  if (tv.shape.empty()) {
    if (isIntOrPtr && !divVec.empty() && divVec[0] > 1 && !tv.elems[0].poison) {
      if (!isConcreteDivisibleBy(tv.elems[0].bits, bw, static_cast<uint64_t>(divVec[0]),
                                 isa<triton::PointerType>(tv.elemTy)))
        st.setUB(prefix + "tt.divisibility violated");
    }
    return;
  }
  size_t rank = tv.shape.size();
  auto strides = computeRowMajorStrides(tv.shape);
  for (size_t d = 0; d < rank; ++d) {
    int64_t cont = (d < contVec.size() && contVec[d] > 0) ? contVec[d] : 1;
    int64_t div = (d < divVec.size()) ? divVec[d] : 1;
    int64_t cons = (d < consVec.size() && consVec[d] > 0) ? consVec[d] : 1;
    for (size_t f = 0; f < tv.elems.size(); ++f) {
      int64_t cd = static_cast<int64_t>((f / strides[d]) % static_cast<size_t>(tv.shape[d]));
      if (isIntOrPtr && cont > 1 && (cd % cont) != 0) {
        size_t bf = f - static_cast<size_t>(cd % cont) * strides[d];
        if (tv.elems[bf].poison != tv.elems[f].poison) {
          st.setUB(prefix + "tt.contiguity violated");
        } else if (!tv.elems[bf].poison) {
          uint64_t exp =
              maskU(tv.elems[bf].bits + static_cast<uint64_t>(cd % cont) * ptrStride, bw);
          if (maskU(tv.elems[f].bits, bw) != exp)
            st.setUB(prefix + "tt.contiguity violated");
        }
      }
      if (isIntOrPtr && div > 1 && (cd % cont) == 0 && !tv.elems[f].poison) {
        if (!isConcreteDivisibleBy(tv.elems[f].bits, bw, static_cast<uint64_t>(div),
                                   isa<triton::PointerType>(tv.elemTy)))
          st.setUB(prefix + "tt.divisibility violated");
      }
      if (cons > 1 && (cd % cons) != 0) {
        size_t bf = f - static_cast<size_t>(cd % cons) * strides[d];
        if (isa<FloatType>(tv.elemTy) && (tv.elems[bf].anyZero || tv.elems[f].anyZero))
          st.approxHit = true;
        if (tv.elems[bf].poison != tv.elems[f].poison) {
          st.setUB(prefix + "tt.constancy violated");
        } else if (!tv.elems[bf].poison) {
          bool same = isa<FloatType>(tv.elemTy)
                          ? (tv.elems[bf].bits == tv.elems[f].bits)
                          : (maskU(tv.elems[bf].bits, bw) == maskU(tv.elems[f].bits, bw));
          if (!same)
            st.setUB(prefix + "tt.constancy violated");
        }
      }
    }
  }
}

static bool evalCallOp(Operation &op, StringRef calleeName, ValueRange operands, EvalContext &ec) {
  ModuleOp mod = op.getParentOfType<ModuleOp>();
  if (!mod) {
    ec.st.err = "Call op outside module";
    return false;
  }
  auto callee = mod.lookupSymbol<FunctionOpInterface>(calleeName);
  if (!callee || callee.isExternal() || callee->getNumRegions() == 0 ||
      callee->getRegion(0).empty()) {
    ec.st.err = "Unsupported call to external function @" + calleeName.str();
    return false;
  }
  if (ec.st.callDepth >= std::max(8u, ec.st.maxUnroll)) {
    ec.st.boundHit = true;
    return true;
  }
  Region &body = callee->getRegion(0);
  Block &entry = body.front();
  llvm::DenseMap<Value, CVal> callEnv;
  for (size_t i = 0; i < entry.getNumArguments() && i < operands.size(); ++i) {
    bindVal(callEnv, ec.rec, entry.getArgument(i), ec.env[operands[i]]);
    if (DictionaryAttr attrs = callee.getArgAttrDict(i)) {
      if (std::holds_alternative<CTensor>(ec.env[operands[i]]))
        checkConcreteArgHintsUB(std::get<CTensor>(ec.env[operands[i]]), attrs, ec.st);
    }
  }
  if (ec.st.ub)
    return true;
  ++ec.st.callDepth;
  std::vector<CVal> rets;
  bool ok = ec.execRegion(body, std::move(callEnv), rets);
  --ec.st.callDepth;
  if (!ok)
    return false;
  if (ec.st.ub || ec.st.boundHit)
    return true;
  for (unsigned i = 0; i < op.getNumResults() && i < rets.size(); ++i)
    ec.setR(op, i, rets[i]);
  return true;
}

template <> struct OpEval<triton::CallOp> {
  static bool eval(triton::CallOp o, EvalContext &ec) {
    return evalCallOp(*o, o.getCallee(), o.getOperands(), ec);
  }
};

template <> struct OpEval<func::CallOp> {
  static bool eval(func::CallOp o, EvalContext &ec) {
    return evalCallOp(*o, o.getCallee(), o.getOperands(), ec);
  }
};

void registerControlFlowEvalOps(EvalOpRegistry &reg) {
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
