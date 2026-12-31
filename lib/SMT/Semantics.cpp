#include "OpRegistry.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include <algorithm>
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

SharedEnv::SharedEnv(Z3Ctx &c, const GlobalMemConfig &memCfg) : ctx(c), mem(c, memCfg) {
  for (int i = 0; i < 3; ++i) {
    // Grid coordinates and sizes are strictly non-negative signed 32-bit integers ([0, 2^31 - 1]).
    // Encoding as zext(bv31, 1) exposes known-zero bit 31 so sext(pid, 32) == zext(pid, 32).
    progId[i] = ctx.constVar("pid_" + std::to_string(i), ctx.bvSort(31)).zext(1);
    numProgs[i] = ctx.constVar("nprog_" + std::to_string(i), ctx.bvSort(31)).zext(1);
  }
}

SharedEnv::~SharedEnv() {
  for (auto &[k, f] : ufns)
    Z3_dec_ref(ctx.raw(), Z3_func_decl_to_ast(ctx.raw(), f));
}

Z3_func_decl SharedEnv::getUF(const std::string &name, const std::vector<Z3Sort> &dom,
                              const Z3Sort &rng) {
  std::string key = std::to_string(name.size()) + ":" + name + ":" + std::to_string(dom.size());
  for (const auto &d : dom) {
    key += "_";
    key += std::to_string(Z3_get_sort_id(ctx.raw(), d.raw()));
  }
  key += "->";
  key += std::to_string(Z3_get_sort_id(ctx.raw(), rng.raw()));
  auto it = ufns.find(key);
  if (it != ufns.end())
    return it->second;
  Z3_func_decl f = ctx.mkFuncDecl("uf_" + std::to_string(ufns.size()) + "_" + name, dom, rng);
  Z3_inc_ref(ctx.raw(), Z3_func_decl_to_ast(ctx.raw(), f));
  ufns[key] = f;
  return f;
}

SymState::SymState(SharedEnv &shared, unsigned maxUnroll)
    : mem(shared.mem), ub(shared.ctx.boolVal(false)), hitUnrollBound(shared.ctx.boolVal(false)),
      maxUnroll(maxUnroll), shared_(shared) {}

void SymState::addUB(const Z3Expr &cond) {
  if (cond.isFalse() || hitUnrollBound.isTrue())
    return;
  Z3Expr live = hitUnrollBound.isFalse() ? cond : cond.land(hitUnrollBound.lnot());
  if (live.isFalse())
    return;
  ub = live.isTrue() ? ctx().boolVal(true) : ub.lor(live);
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
// SMTOpRegistry & O(1) Per-Op ::toSMT Dispatch
//===----------------------------------------------------------------------===//

SMTOpRegistry::SMTOpRegistry() {
  registerArithIntSMTOps(*this);
  registerArithFpSMTOps(*this);
  registerArithCastSMTOps(*this);
  registerMathSMTOps(*this);
  registerTritonElemSMTOps(*this);
  registerTritonShapeSMTOps(*this);
  registerTritonReduceDotSMTOps(*this);
  registerTritonMemSMTOps(*this);
  registerTritonDescSMTOps(*this);
  registerGpuSMTOps(*this);
  registerControlFlowSMTOps(*this);
}

const SMTOpRegistry &SMTOpRegistry::instance() {
  static const SMTOpRegistry reg;
  return reg;
}

std::vector<std::string> SMTOpRegistry::supportedOps() const {
  std::vector<std::string> ops;
  ops.reserve(handlers_.size() + terminators_.size());
  for (const auto &kv : handlers_)
    ops.push_back(kv.getKey().str());
  for (const auto &kv : terminators_)
    if (!handlers_.count(kv.getKey()))
      ops.push_back(kv.getKey().str());
  std::sort(ops.begin(), ops.end());
  return ops;
}

bool SymbolicExecutor::execOp(Operation &op, llvm::DenseMap<Value, SymVal> &env,
                              const Z3Expr &pathCond, std::vector<RecordedVal> *recorded) {
  auto checkOpTy = [&](Type ty) -> bool {
    if (isa<triton::gpu::AsyncTokenType>(ty))
      return true;
    if (auto bdTy = dyn_cast<triton::amdgpu::BufferDescType>(ty)) {
      if (!mlirScalarToZ3Sort(st_.ctx(), bdTy.getElementType(), st_.mem.ptrBits())) {
        st_.errorMsg = "Unsupported buffer descriptor element type";
        return false;
      }
      return true;
    }
    if (auto tdTy = dyn_cast<triton::TensorDescType>(ty)) {
      size_t n = 0;
      if (tdTy.getShape().empty() || !numelFromShapeChecked(tdTy.getShape(), n)) {
        st_.errorMsg =
            "Unsupported tensor descriptor shape (0D, dynamic, or exceeds element limit)";
        return false;
      }
      if (!mlirScalarToZ3Sort(st_.ctx(), tdTy.getSignlessBlockType().getElementType(),
                              st_.mem.ptrBits())) {
        st_.errorMsg = "Unsupported tensor descriptor element type";
        return false;
      }
      return true;
    }
    if (auto mdTy = dyn_cast<triton::gpu::MemDescType>(ty)) {
      size_t n = 0;
      if (!numelFromShapeChecked(mdTy.getShape(), n)) {
        st_.errorMsg = "Unsupported memdesc shape (dynamic or exceeds element limit)";
        return false;
      }
      if (!mlirScalarToZ3Sort(st_.ctx(), mdTy.getElementType(), st_.mem.ptrBits())) {
        st_.errorMsg = "Unsupported memdesc element type";
        return false;
      }
      return true;
    }
    if (auto st = dyn_cast<ShapedType>(ty)) {
      if (!isa<RankedTensorType>(ty) || !st.hasRank()) {
        st_.errorMsg = "Unsupported shaped type";
        return false;
      }
      size_t n = 0;
      if (!numelFromShapeChecked(st.getShape(), n)) {
        st_.errorMsg = "Unsupported tensor shape (dynamic or exceeds element limit)";
        return false;
      }
      if (!mlirScalarToZ3Sort(st_.ctx(), st.getElementType(), st_.mem.ptrBits())) {
        st_.errorMsg = "Unsupported tensor element type";
        return false;
      }
      return true;
    }
    if (!mlirScalarToZ3Sort(st_.ctx(), ty, st_.mem.ptrBits())) {
      st_.errorMsg = "Unsupported scalar type";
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
  ExecContext ec{*this, st_, env, pathCond, recorded};
  if (auto res = SMTOpRegistry::instance().dispatch(op, ec))
    return *res;
  st_.errorMsg = "Unsupported op: " + op.getName().getStringRef().str();
  return false;
}

std::vector<std::string> getSupportedSMTOps() { return SMTOpRegistry::instance().supportedOps(); }

} // namespace veriton
