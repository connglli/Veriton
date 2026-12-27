#include "SemanticsDetail.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

#include <cassert>

using namespace mlir;

namespace veriton {

//===----------------------------------------------------------------------===//
// Tensor Helpers & SharedEnv / SymState
//===----------------------------------------------------------------------===//

TensorVal iteTensor(Z3Ctx &ctx, const Z3Expr &c, const TensorVal &a, const TensorVal &b) {
  assert(a.numel() == b.numel());
  TensorVal out;
  out.shape = a.shape;
  out.elemType = a.elemType;
  out.elems.reserve(a.numel());
  for (size_t i = 0; i < a.numel(); ++i)
    out.elems.push_back(iteElem(ctx, c, a.elems[i], b.elems[i]));
  return out;
}

SharedEnv::SharedEnv(Z3Ctx &c, const GlobalMemConfig &memCfg)
    : ctx(c), mem(c, memCfg) {
  for (int i = 0; i < 3; ++i) {
    progId[i] = ctx.constVar("pid_" + std::to_string(i), ctx.bvSort(32));
    numProgs[i] = ctx.constVar("nprog_" + std::to_string(i), ctx.bvSort(32));
  }
}

Z3_func_decl SharedEnv::getUF(const std::string &name,
                              const std::vector<Z3Sort> &dom,
                              const Z3Sort &rng) {
  std::string key = name;
  for (const auto &d : dom) {
    key += "_";
    key += std::to_string(reinterpret_cast<uintptr_t>(d.raw()));
  }
  key += "->";
  key += std::to_string(reinterpret_cast<uintptr_t>(rng.raw()));
  auto it = ufns.find(key);
  if (it != ufns.end())
    return it->second;
  Z3_func_decl f = ctx.mkFuncDecl("uf_" + std::to_string(ufns.size()) + "_" + name, dom, rng);
  ufns[key] = f;
  return f;
}

SymState::SymState(SharedEnv &shared, unsigned maxUnroll, std::string prefix)
    : mem(shared.mem),
      ub(shared.ctx.boolVal(false)), hitUnrollBound(shared.ctx.boolVal(false)),
      maxUnroll(maxUnroll), shared_(shared), prefix_(std::move(prefix)) {}

void SymState::addUB(const Z3Expr &cond) {
  if (cond.isFalse())
    return;
  ub = cond.isTrue() ? ctx().boolVal(true) : ub.lor(cond);
}

SymStateSnapshot SymState::snapshot() const {
  return SymStateSnapshot{mem.snapshot(), ub, hitUnrollBound};
}

void SymState::restore(const SymStateSnapshot &s) {
  mem.restore(s.mem);
  ub = s.ub;
  hitUnrollBound = s.hitUnrollBound;
}

void SymState::mergeFromIf(const Z3Expr &cond, const SymStateSnapshot &tSnap,
                           const SymStateSnapshot &fSnap) {
  mem.mergeFromIf(cond, tSnap.mem, fSnap.mem);
  ub = ctx().ite(cond, tSnap.ub, fSnap.ub);
  hitUnrollBound = ctx().ite(cond, tSnap.hitUnrollBound, fSnap.hitUnrollBound);
}

//===----------------------------------------------------------------------===//
// SymbolicExecutor: O(1) Dialect Dispatch Router
//===----------------------------------------------------------------------===//

bool SymbolicExecutor::execOp(Operation &op,
                              llvm::DenseMap<Value, SymVal> &env,
                              const Z3Expr &pathCond,
                              llvm::DenseMap<Value, SymVal> *recordedEnv) {
  ExecContext ec{*this, st_, env, pathCond, recordedEnv};
  StringRef ns = op.getDialect() ? op.getDialect()->getNamespace() : "";

  std::optional<bool> res;
  if (ns == "arith" || ns == "ub") {
    res = execArithOrUBOp(op, ec);
  } else if (ns == "math") {
    res = execMathOp(op, ec);
  } else if (ns == "tt") {
    res = execTritonOp(op, ec);
    if (!res)
      res = execTritonMemOp(op, ec);
  } else if (ns == "amdg" || ns == "llvm") {
    res = execTritonMemOp(op, ec);
  } else if (ns == "ttg" || ns == "ttng" || ns == "gluon" || ns == "builtin") {
    res = execGpuOp(op, ec);
  } else if (ns == "scf") {
    if (isa<scf::IfOp, scf::ForOp, scf::WhileOp>(op))
      return execStructuredControlFlow(op, env, pathCond, recordedEnv);
  }

  if (res.has_value())
    return *res;
  st_.errorMsg = "Unsupported op: " + op.getName().getStringRef().str();
  return false;
}

} // namespace veriton
