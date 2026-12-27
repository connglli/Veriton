#include "EvalRegistry.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;

namespace veriton {

bool ConcreteExec::execFunc(Operation *fn, const std::vector<CVal> &args,
                            std::vector<CVal> &rets,
                            llvm::DenseMap<Value, CVal> *rec) {
  Region &body = fn->getRegion(0);
  Block &entry = body.front();
  llvm::DenseMap<Value, CVal> env;
  for (size_t i = 0; i < entry.getNumArguments() && i < args.size(); ++i) {
    env[entry.getArgument(i)] = args[i];
    if (rec)
      (*rec)[entry.getArgument(i)] = args[i];
  }
  return execRegion(body, std::move(env), rets, rec);
}

bool ConcreteExec::execRegion(Region &reg, llvm::DenseMap<Value, CVal> env,
                              std::vector<CVal> &rets,
                              llvm::DenseMap<Value, CVal> *rec) {
  Block *cur = &reg.front();
  unsigned steps = 0;
  while (cur) {
    if (++steps > st_.maxUnroll * 4 + 32) {
      st_.boundHit = true;
      return true;
    }
    Block *nextBlk = nullptr;
    for (Operation &op : *cur) {
      if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp>(op)) {
        rets.clear();
        for (Value v : op.getOperands())
          rets.push_back(env[v]);
        return true;
      }
      if (auto br = dyn_cast<cf::BranchOp>(op)) {
        nextBlk = br.getDest();
        std::vector<CVal> vals;
        for (Value v : br.getDestOperands())
          vals.push_back(env[v]);
        for (size_t i = 0; i < nextBlk->getNumArguments(); ++i)
          env[nextBlk->getArgument(i)] = vals[i];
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
        auto ops = take ? cbr.getTrueDestOperands() : cbr.getFalseDestOperands();
        std::vector<CVal> vals;
        for (Value v : ops)
          vals.push_back(env[v]);
        for (size_t i = 0; i < nextBlk->getNumArguments(); ++i)
          env[nextBlk->getArgument(i)] = vals[i];
        break;
      }
      if (!execOp(op, env, rec))
        return false;
      if (st_.ub || st_.boundHit)
        return true;
    }
    cur = nextBlk;
  }
  return true;
}

bool ConcreteExec::execBlock(Block &blk, llvm::DenseMap<Value, CVal> &env,
                             std::vector<CVal> &yielded,
                             llvm::DenseMap<Value, CVal> *rec) {
  for (Operation &op : blk) {
    if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp, scf::ConditionOp,
            triton::ReduceReturnOp, triton::ScanReturnOp>(op)) {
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

bool ConcreteExec::execStructuredControlFlow(Operation &op,
                                             llvm::DenseMap<Value, CVal> &env,
                                             llvm::DenseMap<Value, CVal> *rec) {
  auto setR = [&](unsigned idx, CVal v) {
    Value res = op.getResult(idx);
    env[res] = v;
    if (rec)
      (*rec)[res] = std::move(v);
  };

  if (auto o = dyn_cast<scf::IfOp>(op)) {
    CElem c = std::get<CTensor>(env[o.getCondition()]).elems[0];
    if (c.poison) {
      st_.setUB("scf.if poison");
      return true;
    }
    std::vector<CVal> res;
    if (c.bits & 1) {
      auto sub = env;
      if (!execBlock(o.getThenRegion().front(), sub, res, nullptr))
        return false;
    } else if (!o.getElseRegion().empty()) {
      auto sub = env;
      if (!execBlock(o.getElseRegion().front(), sub, res, nullptr))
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
    unsigned iters = 0;
    Block &body = o.getRegion().front();
    while (isU ? (iv < ubU) : (toS(iv, bw) < toS(ubU, bw))) {
      if (++iters > st_.maxUnroll) {
        st_.boundHit = true;
        return true;
      }
      auto sub = env;
      sub[body.getArgument(0)] = CTensor{{}, lbT.elemTy, {{false, iv}}};
      for (size_t i = 0; i < cur.size(); ++i)
        sub[body.getArgument(i + 1)] = cur[i];
      std::vector<CVal> nxt;
      if (!execBlock(body, sub, nxt, nullptr))
        return false;
      if (st_.ub || st_.boundHit)
        return true;
      cur = std::move(nxt);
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
        bEnv[bef.getArgument(i)] = cur[i];
      std::vector<CVal> condRes;
      if (!execBlock(bef, bEnv, condRes, nullptr))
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
        aEnv[aft.getArgument(i)] = yld[i];
      std::vector<CVal> nxt;
      if (!execBlock(aft, aEnv, nxt, nullptr))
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
                          llvm::DenseMap<Value, CVal> *rec) {
  for (Type rty : op.getResultTypes()) {
    Type ety = getElemType(rty);
    if (auto it = dyn_cast<IntegerType>(ety); it && it.getWidth() > 64) {
      st_.err = "Unsupported integer width > 64";
      return false;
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

static bool evalCallOp(Operation &op, StringRef calleeName, ValueRange operands,
                       EvalContext &ec) {
  ModuleOp mod = op.getParentOfType<ModuleOp>();
  if (!mod) { ec.st.err = "Call op outside module"; return false; }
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
  for (size_t i = 0; i < entry.getNumArguments() && i < operands.size(); ++i)
    callEnv[entry.getArgument(i)] = ec.env[operands[i]];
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
