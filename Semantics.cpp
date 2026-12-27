#include "Semantics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/Gluon/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <unordered_map>

using namespace mlir;

namespace veriton {

namespace {

static Z3Expr apIntToBV(Z3Ctx &ctx, const llvm::APInt &ap) {
  unsigned bw = ap.getBitWidth();
  if (bw <= 64)
    return ctx.bvVal(ap.getZExtValue(), bw);
  llvm::SmallString<64> dec;
  ap.toStringUnsigned(dec, 10);
  return ctx.bvValStr(std::string(dec), bw);
}

static Z3Expr apFloatToFP(Z3Ctx &ctx, const llvm::APFloat &apf, Type ty) {
  auto sortOpt = mlirScalarToZ3Sort(ctx, ty);
  assert(sortOpt && sortOpt->isFP());
  llvm::APInt bits = apf.bitcastToAPInt();
  return ctx.fpFromBV(apIntToBV(ctx, bits), *sortOpt);
}

static Z3Expr bvSDivSafe(Z3Ctx &ctx, const Z3Expr &a, const Z3Expr &b) {
  unsigned bw = a.bvSize();
  Z3Expr zero = ctx.bvVal(0, bw);
  Z3Expr intMin = (bw == 64) ? ctx.bvVal(1ULL << 63, 64)
                             : ctx.bvVal(1ULL << (bw - 1), bw);
  Z3Expr negOne = (bw == 64) ? ctx.bvVal(~0ULL, 64)
                             : ctx.bvVal((1ULL << bw) - 1, bw);
  return b.ne(zero).land(a.eq(intMin).land(b.eq(negOne)).lnot());
}

static Z3Expr evalCmpI(arith::CmpIPredicate pred, const Z3Expr &a, const Z3Expr &b) {
  switch (pred) {
  case arith::CmpIPredicate::eq: return a.eq(b);
  case arith::CmpIPredicate::ne: return a.ne(b);
  case arith::CmpIPredicate::slt: return a.bvslt(b);
  case arith::CmpIPredicate::sle: return a.bvsle(b);
  case arith::CmpIPredicate::sgt: return a.bvsgt(b);
  case arith::CmpIPredicate::sge: return a.bvsge(b);
  case arith::CmpIPredicate::ult: return a.bvult(b);
  case arith::CmpIPredicate::ule: return a.bvule(b);
  case arith::CmpIPredicate::ugt: return a.bvugt(b);
  case arith::CmpIPredicate::uge: return a.bvuge(b);
  }
  llvm_unreachable("unhandled CmpIPredicate");
}

static Z3Expr evalCmpF(Z3Ctx &ctx, arith::CmpFPredicate pred, const Z3Expr &a, const Z3Expr &b) {
  Z3Expr nan = a.fpIsNaN().lor(b.fpIsNaN());
  switch (pred) {
  case arith::CmpFPredicate::AlwaysFalse: return ctx.boolVal(false);
  case arith::CmpFPredicate::AlwaysTrue: return ctx.boolVal(true);
  case arith::CmpFPredicate::ORD: return nan.lnot();
  case arith::CmpFPredicate::UNO: return nan;
  case arith::CmpFPredicate::OEQ: return a.fpEq(b);
  case arith::CmpFPredicate::OGT: return a.fpGt(b);
  case arith::CmpFPredicate::OGE: return a.fpGeq(b);
  case arith::CmpFPredicate::OLT: return a.fpLt(b);
  case arith::CmpFPredicate::OLE: return a.fpLeq(b);
  case arith::CmpFPredicate::ONE: return nan.lnot().land(a.fpEq(b).lnot());
  case arith::CmpFPredicate::UEQ: return nan.lor(a.fpEq(b));
  case arith::CmpFPredicate::UGT: return nan.lor(a.fpGt(b));
  case arith::CmpFPredicate::UGE: return nan.lor(a.fpGeq(b));
  case arith::CmpFPredicate::ULT: return nan.lor(a.fpLt(b));
  case arith::CmpFPredicate::ULE: return nan.lor(a.fpLeq(b));
  case arith::CmpFPredicate::UNE: return nan.lor(a.fpEq(b).lnot());
  }
  llvm_unreachable("unhandled CmpFPredicate");
}

// ---- Exact AST-key helpers for uniform/duplicate tensor lane CSE ----

struct ElemKey {
  Z3_ast val;
  Z3_ast np;
  Z3_ast rawBits;
  Z3_ast anyZero;
  bool operator==(const ElemKey &o) const = default;
};

static inline ElemKey makeElemKey(const Elem &e) {
  return ElemKey{e.val.raw(), e.np.raw(),
                 e.rawBits ? e.rawBits->raw() : nullptr,
                 e.anyZero ? e.anyZero->raw() : nullptr};
}

static inline size_t hashCombine(size_t h, const void *p) {
  size_t k = std::hash<const void *>{}(p);
  return h ^ (k + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
}

struct ElemKeyHash {
  size_t operator()(const ElemKey &k) const {
    size_t h = std::hash<const void *>{}(k.val);
    h = hashCombine(h, k.np);
    h = hashCombine(h, k.rawBits);
    h = hashCombine(h, k.anyZero);
    return h;
  }
};

struct ElemPairKey {
  ElemKey a, b;
  bool operator==(const ElemPairKey &o) const = default;
};

struct ElemPairKeyHash {
  size_t operator()(const ElemPairKey &k) const {
    ElemKeyHash eh;
    size_t h = eh(k.a);
    size_t h2 = eh(k.b);
    return h ^ (h2 + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
  }
};

struct ElemTripleKey {
  ElemKey a, b, c;
  bool operator==(const ElemTripleKey &o) const = default;
};

struct ElemTripleKeyHash {
  size_t operator()(const ElemTripleKey &k) const {
    ElemKeyHash eh;
    size_t h = eh(k.a);
    h ^= eh(k.b) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= eh(k.c) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct AstVecHash {
  size_t operator()(const std::vector<Z3_ast> &v) const {
    size_t h = v.size();
    for (Z3_ast a : v)
      h = hashCombine(h, a);
    return h;
  }
};

template <typename Fn>
static std::vector<Elem> mapUnaryElems(const std::vector<Elem> &in, Fn &&fn) {
  size_t n = in.size();
  std::vector<Elem> out;
  out.reserve(n);
  if (n == 0)
    return out;
  if (n == 1) {
    out.push_back(fn(in[0]));
    return out;
  }
  ElemKey prevK = makeElemKey(in[0]);
  out.push_back(fn(in[0]));
  std::unordered_map<ElemKey, Elem, ElemKeyHash> cache;
  for (size_t i = 1; i < n; ++i) {
    ElemKey k = makeElemKey(in[i]);
    if (k == prevK) {
      out.push_back(out.back());
      continue;
    }
    if (n > 2) {
      if (cache.empty())
        cache.emplace(prevK, out.back());
      auto it = cache.find(k);
      if (it != cache.end()) {
        out.push_back(it->second);
        prevK = k;
        continue;
      }
      Elem r = fn(in[i]);
      cache.emplace(k, r);
      out.push_back(std::move(r));
      prevK = k;
    } else {
      out.push_back(fn(in[i]));
      prevK = k;
    }
  }
  return out;
}

template <typename Fn>
static std::vector<Elem> mapBinaryElems(const std::vector<Elem> &a,
                                        const std::vector<Elem> &b, Fn &&fn) {
  size_t n = a.size();
  std::vector<Elem> out;
  out.reserve(n);
  if (n == 0)
    return out;
  if (n == 1) {
    out.push_back(fn(a[0], b[0]));
    return out;
  }
  ElemPairKey prevK{makeElemKey(a[0]), makeElemKey(b[0])};
  out.push_back(fn(a[0], b[0]));
  std::unordered_map<ElemPairKey, Elem, ElemPairKeyHash> cache;
  for (size_t i = 1; i < n; ++i) {
    ElemPairKey k{makeElemKey(a[i]), makeElemKey(b[i])};
    if (k == prevK) {
      out.push_back(out.back());
      continue;
    }
    if (n > 2) {
      if (cache.empty())
        cache.emplace(prevK, out.back());
      auto it = cache.find(k);
      if (it != cache.end()) {
        out.push_back(it->second);
        prevK = k;
        continue;
      }
      Elem r = fn(a[i], b[i]);
      cache.emplace(k, r);
      out.push_back(std::move(r));
      prevK = k;
    } else {
      out.push_back(fn(a[i], b[i]));
      prevK = k;
    }
  }
  return out;
}

template <typename Fn>
static std::vector<Elem> mapTernaryElems(const std::vector<Elem> &a,
                                         const std::vector<Elem> &b,
                                         const std::vector<Elem> &c,
                                         bool scalarA, Fn &&fn) {
  size_t n = b.size();
  std::vector<Elem> out;
  out.reserve(n);
  if (n == 0)
    return out;
  auto getA = [&](size_t i) -> const Elem & { return scalarA ? a[0] : a[i]; };
  if (n == 1) {
    out.push_back(fn(getA(0), b[0], c[0]));
    return out;
  }
  ElemTripleKey prevK{makeElemKey(getA(0)), makeElemKey(b[0]), makeElemKey(c[0])};
  out.push_back(fn(getA(0), b[0], c[0]));
  std::unordered_map<ElemTripleKey, Elem, ElemTripleKeyHash> cache;
  for (size_t i = 1; i < n; ++i) {
    ElemTripleKey k{makeElemKey(getA(i)), makeElemKey(b[i]), makeElemKey(c[i])};
    if (k == prevK) {
      out.push_back(out.back());
      continue;
    }
    if (n > 2) {
      if (cache.empty())
        cache.emplace(prevK, out.back());
      auto it = cache.find(k);
      if (it != cache.end()) {
        out.push_back(it->second);
        prevK = k;
        continue;
      }
      Elem r = fn(getA(i), b[i], c[i]);
      cache.emplace(k, r);
      out.push_back(std::move(r));
      prevK = k;
    } else {
      out.push_back(fn(getA(i), b[i], c[i]));
      prevK = k;
    }
  }
  return out;
}

static bool isMemoryFreeRegion(Region &r) {
  bool pure = true;
  r.walk([&](Operation *op) {
    if (isa<triton::StoreOp, triton::AtomicStoreOp, triton::AtomicRMWOp,
            triton::amdgpu::BufferStoreOp, triton::gpu::LocalAllocOp,
            triton::gpu::LocalDeallocOp, triton::gpu::LocalStoreOp,
            triton::gpu::AsyncCopyGlobalToLocalOp, triton::gpu::AsyncCommitGroupOp,
            triton::gpu::AsyncWaitOp, triton::nvidia_gpu::TMEMAllocOp,
            triton::nvidia_gpu::TMEMStoreOp, triton::nvidia_gpu::TCGen5MMAOp>(op))
      pure = false;
  });
  return pure;
}

} // namespace

//===----------------------------------------------------------------------===//
// Tensor helpers & SharedEnv / SymState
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
// SymbolicExecutor
//===----------------------------------------------------------------------===//

bool SymbolicExecutor::execFunction(Operation *funcOp,
                                    const std::vector<SymVal> &argVals,
                                    std::vector<SymVal> &outRets,
                                    llvm::DenseMap<Value, SymVal> *recordedEnv) {
  if (funcOp->getNumRegions() == 0 || funcOp->getRegion(0).empty())
    return true;
  Region &body = funcOp->getRegion(0);
  Block &entry = body.front();
  llvm::DenseMap<Value, SymVal> env;
  for (size_t i = 0; i < entry.getNumArguments() && i < argVals.size(); ++i) {
    env[entry.getArgument(i)] = argVals[i];
    if (recordedEnv)
      (*recordedEnv)[entry.getArgument(i)] = argVals[i];
  }
  if (body.hasOneBlock())
    return execBlockOps(entry, env, st_.ctx().boolVal(true), outRets, recordedEnv);
  return execCFG(body, &entry, std::move(env), st_.ctx().boolVal(true), outRets, 0, recordedEnv);
}

bool SymbolicExecutor::execCFG(Region &region, Block *blk,
                               llvm::DenseMap<Value, SymVal> env,
                               const Z3Expr &pathCond,
                               std::vector<SymVal> &outRets,
                               unsigned depth,
                               llvm::DenseMap<Value, SymVal> *recordedEnv) {
  if (depth > st_.maxUnroll * 4 + 8) {
    st_.hitUnrollBound = st_.hitUnrollBound.lor(pathCond);
    return true;
  }
  for (Operation &op : *blk) {
    if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp>(op)) {
      outRets.clear();
      for (Value v : op.getOperands())
        outRets.push_back(env[v]);
      return true;
    }
    if (auto br = dyn_cast<cf::BranchOp>(op)) {
      Block *dst = br.getDest();
      llvm::DenseMap<Value, SymVal> nextEnv = env;
      for (size_t i = 0; i < dst->getNumArguments(); ++i)
        nextEnv[dst->getArgument(i)] = env[br.getDestOperands()[i]];
      return execCFG(region, dst, std::move(nextEnv), pathCond, outRets, depth + 1, recordedEnv);
    }
    if (auto cbr = dyn_cast<cf::CondBranchOp>(op)) {
      const auto &ct = std::get<TensorVal>(env[cbr.getCondition()]);
      const Elem &ce = ct.elems[0];
      st_.addUB(pathCond.land(ce.np.lnot()));
      Z3Expr cBool = ce.val.eq(st_.ctx().bvVal(1, 1));

      auto snap0 = st_.snapshot();
      llvm::DenseMap<Value, SymVal> tEnv = env;
      for (size_t i = 0; i < cbr.getTrueDest()->getNumArguments(); ++i)
        tEnv[cbr.getTrueDest()->getArgument(i)] = env[cbr.getTrueDestOperands()[i]];
      std::vector<SymVal> tRets;
      if (!execCFG(region, cbr.getTrueDest(), std::move(tEnv), pathCond.land(cBool), tRets, depth + 1, recordedEnv))
        return false;
      auto tSnap = st_.snapshot();

      st_.restore(snap0);
      llvm::DenseMap<Value, SymVal> fEnv = env;
      for (size_t i = 0; i < cbr.getFalseDest()->getNumArguments(); ++i)
        fEnv[cbr.getFalseDest()->getArgument(i)] = env[cbr.getFalseDestOperands()[i]];
      std::vector<SymVal> fRets;
      if (!execCFG(region, cbr.getFalseDest(), std::move(fEnv), pathCond.land(cBool.lnot()), fRets, depth + 1, recordedEnv))
        return false;
      auto fSnap = st_.snapshot();

      st_.mergeFromIf(cBool, tSnap, fSnap);
      outRets.clear();
      if (tRets.size() == fRets.size()) {
        for (size_t i = 0; i < tRets.size(); ++i) {
          auto m = iteSymVal(cBool, tRets[i], fRets[i]);
          if (!m)
            return false;
          outRets.push_back(std::move(*m));
        }
      } else {
        outRets = !tRets.empty() ? std::move(tRets) : std::move(fRets);
      }
      return true;
    }
    if (!execOp(op, env, pathCond, recordedEnv))
      return false;
  }
  return true;
}

bool SymbolicExecutor::execBlockOps(Block &blk,
                                    llvm::DenseMap<Value, SymVal> &env,
                                    const Z3Expr &pathCond,
                                    std::vector<SymVal> &yielded,
                                    llvm::DenseMap<Value, SymVal> *recordedEnv) {
  for (Operation &op : blk) {
    if (isa<triton::ReturnOp, func::ReturnOp, scf::YieldOp, scf::ConditionOp,
            triton::ReduceReturnOp, triton::ScanReturnOp,
            triton::gpu::WarpYieldOp>(op)) {
      yielded.clear();
      for (Value v : op.getOperands())
        yielded.push_back(env[v]);
      return true;
    }
    if (!execOp(op, env, pathCond, recordedEnv))
      return false;
  }
  return true;
}

std::optional<SymVal> SymbolicExecutor::iteSymVal(const Z3Expr &c,
                                                  const SymVal &a,
                                                  const SymVal &b) {
  if (std::holds_alternative<TensorVal>(a) && std::holds_alternative<TensorVal>(b))
    return SymVal{iteTensor(st_.ctx(), c, std::get<TensorVal>(a), std::get<TensorVal>(b))};
  if (std::holds_alternative<MemDescVal>(a) && std::holds_alternative<MemDescVal>(b)) {
    const auto &ma = std::get<MemDescVal>(a);
    const auto &mb = std::get<MemDescVal>(b);
    if (ma.bufId == mb.bufId && ma.shape == mb.shape && ma.perm == mb.perm &&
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
  return a;
}

bool SymbolicExecutor::execOp(Operation &op,
                              llvm::DenseMap<Value, SymVal> &env,
                              const Z3Expr &pathCond,
                              llvm::DenseMap<Value, SymVal> *recordedEnv) {
  Z3Ctx &ctx = st_.ctx();
  auto setRes = [&](unsigned idx, SymVal val) {
    Value v = op.getResult(idx);
    env[v] = val;
    if (recordedEnv)
      (*recordedEnv)[v] = std::move(val);
  };

  auto checkFMF1 = [&](arith::FastMathFlags fmf, const Z3Expr &ea,
                       const Z3Expr &res, Z3Expr &np) {
    if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::reassoc |
                                           arith::FastMathFlags::arcp |
                                           arith::FastMathFlags::afn)) {
      st_.approxs.push_back("fastmath(" + op.getName().getStringRef().str() + ")");
    }
    if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nnan))
      np = np.land(ea.fpIsNaN().lnot()).land(res.fpIsNaN().lnot());
    if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::ninf))
      np = np.land(ea.fpIsInf().lnot()).land(res.fpIsInf().lnot());
  };

  auto checkFMF = [&](arith::FastMathFlags fmf, const Z3Expr &ea, const Z3Expr &eb,
                      const Z3Expr &res, Z3Expr &np) {
    if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::reassoc |
                                           arith::FastMathFlags::arcp |
                                           arith::FastMathFlags::afn)) {
      st_.approxs.push_back("fastmath(" + op.getName().getStringRef().str() + ")");
    }
    if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nnan))
      np = np.land(ea.fpIsNaN().lnot()).land(eb.fpIsNaN().lnot()).land(res.fpIsNaN().lnot());
    if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::ninf))
      np = np.land(ea.fpIsInf().lnot()).land(eb.fpIsInf().lnot()).land(res.fpIsInf().lnot());
  };

  auto checkFMF3 = [&](arith::FastMathFlags fmf, const Z3Expr &ea, const Z3Expr &eb,
                       const Z3Expr &ec, const Z3Expr &res, Z3Expr &np) {
    checkFMF(fmf, ea, eb, res, np);
    if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nnan))
      np = np.land(ec.fpIsNaN().lnot());
    if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::ninf))
      np = np.land(ec.fpIsInf().lnot());
  };

  // ---- arith.constant ----
  if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
    Type rty = cst.getType();
    Type ety = getElemType(rty);
    auto shape = getShapeVec(rty);
    if (!mlirScalarToZ3Sort(ctx, ety)) {
      st_.errorMsg = "Unsupported constant scalar type";
      return false;
    }
    TensorVal tv;
    tv.shape = shape;
    tv.elemType = ety;
    Attribute val = cst.getValue();
    if (auto ia = dyn_cast<IntegerAttr>(val)) {
      tv.elems.push_back(Elem{apIntToBV(ctx, ia.getValue()), ctx.boolVal(true)});
    } else if (auto fa = dyn_cast<FloatAttr>(val)) {
      std::optional<Z3Expr> rb;
      if (st_.shared().mem.trackFPRawBits)
        rb = apIntToBV(ctx, fa.getValue().bitcastToAPInt());
      tv.elems.push_back(Elem{apFloatToFP(ctx, fa.getValue(), ety), ctx.boolVal(true), std::move(rb), std::nullopt});
    } else if (auto dea = dyn_cast<DenseElementsAttr>(val)) {
      size_t n = numelFromShape(shape);
      tv.elems.reserve(n);
      if (dea.isSplat()) {
        Elem e{defaultScalarVal(ctx, ety), ctx.boolVal(true)};
        if (isa<IntegerType, IndexType>(ety)) {
          e.val = apIntToBV(ctx, dea.getSplatValue<llvm::APInt>());
        } else if (isa<FloatType>(ety)) {
          llvm::APFloat apf = dea.getSplatValue<llvm::APFloat>();
          e.val = apFloatToFP(ctx, apf, ety);
          if (st_.shared().mem.trackFPRawBits)
            e.rawBits = apIntToBV(ctx, apf.bitcastToAPInt());
        }
        tv.elems.assign(n, e);
      } else {
        if (isa<IntegerType, IndexType>(ety)) {
          for (const llvm::APInt &ap : dea.getValues<llvm::APInt>())
            tv.elems.push_back(Elem{apIntToBV(ctx, ap), ctx.boolVal(true)});
        } else if (isa<FloatType>(ety)) {
          for (const llvm::APFloat &apf : dea.getValues<llvm::APFloat>()) {
            std::optional<Z3Expr> rb;
            if (st_.shared().mem.trackFPRawBits)
              rb = apIntToBV(ctx, apf.bitcastToAPInt());
            tv.elems.push_back(Elem{apFloatToFP(ctx, apf, ety), ctx.boolVal(true), std::move(rb), std::nullopt});
          }
        } else {
          st_.errorMsg = "Unsupported DenseElementsAttr element type";
          return false;
        }
      }
    } else {
      st_.errorMsg = "Unsupported arith.constant attribute";
      return false;
    }
    setRes(0, std::move(tv));
    return true;
  }

  // ---- ub.poison ----
  if (auto p = dyn_cast<ub::PoisonOp>(op)) {
    Type rty = p.getType();
    Type ety = getElemType(rty);
    auto shape = getShapeVec(rty);
    unsigned pbw = st_.mem.ptrBits();
    if (!mlirScalarToZ3Sort(ctx, ety, pbw)) {
      st_.errorMsg = "Unsupported ub.poison type";
      return false;
    }
    TensorVal tv{shape, ety, std::vector<Elem>(numelFromShape(shape), Elem{defaultScalarVal(ctx, ety, pbw), ctx.boolVal(false)})};
    setRes(0, std::move(tv));
    return true;
  }

  // ---- Integer binary ops ----
  auto runIntBinOp = [&](auto fn, bool nsw = false, bool nuw = false, bool divPoisonUB = false) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    const auto &b = std::get<TensorVal>(env[op.getOperand(1)]);
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      Z3Expr ubC = ctx.boolVal(false);
      Z3Expr npC = ctx.boolVal(true);
      Z3Expr v = fn(ea.val, eb.val, nsw, nuw, npC, ubC);
      if (divPoisonUB)
        ubC = ubC.lor(eb.np.lnot());
      if (!ubC.isFalse())
        st_.addUB(pathCond.land(ubC));
      return Elem{v, ea.np.land(eb.np).land(npC)};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  };

  if (auto o = dyn_cast<arith::AddIOp>(op)) {
    auto fl = o.getOverflowFlags();
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
      if (nsw) np = np.land(x.bvaddNoOverflow(y, true)).land(x.bvaddNoUnderflow(y));
      if (nuw) np = np.land(x.bvaddNoOverflow(y, false));
      return x.bvadd(y);
    }, arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
       arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
  }
  if (auto o = dyn_cast<arith::SubIOp>(op)) {
    auto fl = o.getOverflowFlags();
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
      if (nsw) np = np.land(x.bvsubNoOverflow(y)).land(x.bvsubNoUnderflow(y, true));
      if (nuw) np = np.land(x.bvsubNoUnderflow(y, false));
      return x.bvsub(y);
    }, arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
       arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
  }
  if (auto o = dyn_cast<arith::MulIOp>(op)) {
    auto fl = o.getOverflowFlags();
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
      if (nsw) np = np.land(x.bvmulNoOverflow(y, true)).land(x.bvmulNoUnderflow(y));
      if (nuw) np = np.land(x.bvmulNoOverflow(y, false));
      return x.bvmul(y);
    }, arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
       arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
  }
  if (auto o = dyn_cast<arith::DivSIOp>(op)) {
    bool exact = o.getIsExact();
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &ub) {
      ub = bvSDivSafe(ctx, x, y).lnot();
      if (exact) np = x.bvsrem(y).eq(ctx.bvVal(0, x.bvSize()));
      return x.bvsdiv(y);
    }, false, false, /*divPoisonUB=*/true);
  }
  if (isa<arith::RemSIOp>(op)) {
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
      ub = bvSDivSafe(ctx, x, y).lnot();
      return x.bvsrem(y);
    }, false, false, /*divPoisonUB=*/true);
  }
  if (auto o = dyn_cast<arith::DivUIOp>(op)) {
    bool exact = o.getIsExact();
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &ub) {
      ub = y.eq(ctx.bvVal(0, y.bvSize()));
      if (exact) np = x.bvurem(y).eq(ctx.bvVal(0, x.bvSize()));
      return x.bvudiv(y);
    }, false, false, /*divPoisonUB=*/true);
  }
  if (isa<arith::RemUIOp>(op)) {
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
      ub = y.eq(ctx.bvVal(0, y.bvSize()));
      return x.bvurem(y);
    }, false, false, /*divPoisonUB=*/true);
  }
  if (isa<arith::CeilDivUIOp>(op)) {
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
      unsigned bw = x.bvSize();
      ub = y.eq(ctx.bvVal(0, bw));
      Z3Expr q = x.bvudiv(y);
      Z3Expr r = x.bvurem(y);
      return ctx.ite(r.ne(ctx.bvVal(0, bw)), q.bvadd(ctx.bvVal(1, bw)), q);
    }, false, false, /*divPoisonUB=*/true);
  }
  if (isa<arith::CeilDivSIOp>(op)) {
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
      unsigned bw = x.bvSize();
      Z3Expr zero = ctx.bvVal(0, bw);
      ub = bvSDivSafe(ctx, x, y).lnot();
      Z3Expr q = x.bvsdiv(y);
      Z3Expr r = x.bvsrem(y);
      Z3Expr sameSign = x.bvsgt(zero).land(y.bvsgt(zero)).lor(x.bvslt(zero).land(y.bvslt(zero)));
      return ctx.ite(r.ne(zero).land(sameSign), q.bvadd(ctx.bvVal(1, bw)), q);
    }, false, false, /*divPoisonUB=*/true);
  }
  if (isa<arith::FloorDivSIOp>(op)) {
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &ub) {
      unsigned bw = x.bvSize();
      Z3Expr zero = ctx.bvVal(0, bw);
      ub = bvSDivSafe(ctx, x, y).lnot();
      Z3Expr q = x.bvsdiv(y);
      Z3Expr r = x.bvsrem(y);
      Z3Expr diffSign = x.bvsgt(zero).land(y.bvslt(zero)).lor(x.bvslt(zero).land(y.bvsgt(zero)));
      return ctx.ite(r.ne(zero).land(diffSign), q.bvsub(ctx.bvVal(1, bw)), q);
    }, false, false, /*divPoisonUB=*/true);
  }
  if (isa<arith::AndIOp>(op))
    return runIntBinOp([](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return x.bvand(y); });
  if (isa<arith::OrIOp>(op))
    return runIntBinOp([](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return x.bvor(y); });
  if (isa<arith::XOrIOp>(op))
    return runIntBinOp([](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return x.bvxor(y); });
  if (auto o = dyn_cast<arith::ShLIOp>(op)) {
    auto fl = o.getOverflowFlags();
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool nsw, bool nuw, Z3Expr &np, Z3Expr &) {
      unsigned bw = x.bvSize();
      Z3Expr r = x.bvshl(y);
      np = y.bvult(ctx.bvVal(bw, bw));
      if (nsw) np = np.land(r.bvashr(y).eq(x));
      if (nuw) np = np.land(r.bvlshr(y).eq(x));
      return r;
    }, arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw),
       arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw));
  }
  if (auto o = dyn_cast<arith::ShRSIOp>(op)) {
    bool exact = o.getIsExact();
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &) {
      unsigned bw = x.bvSize();
      Z3Expr r = x.bvashr(y);
      np = y.bvult(ctx.bvVal(bw, bw));
      if (exact) np = np.land(r.bvshl(y).eq(x));
      return r;
    });
  }
  if (auto o = dyn_cast<arith::ShRUIOp>(op)) {
    bool exact = o.getIsExact();
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &np, Z3Expr &) {
      unsigned bw = x.bvSize();
      Z3Expr r = x.bvlshr(y);
      np = y.bvult(ctx.bvVal(bw, bw));
      if (exact) np = np.land(r.bvshl(y).eq(x));
      return r;
    });
  }
  if (isa<arith::MinSIOp>(op))
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return ctx.ite(x.bvslt(y), x, y); });
  if (isa<arith::MaxSIOp>(op))
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return ctx.ite(x.bvsgt(y), x, y); });
  if (isa<arith::MinUIOp>(op))
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return ctx.ite(x.bvult(y), x, y); });
  if (isa<arith::MaxUIOp>(op))
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) { return ctx.ite(x.bvugt(y), x, y); });

  if (isa<triton::MulhiUIOp>(op)) {
    return runIntBinOp([&](const Z3Expr &x, const Z3Expr &y, bool, bool, Z3Expr &, Z3Expr &) {
      unsigned bw = x.bvSize();
      Z3Expr p = x.zext(bw).bvmul(y.zext(bw));
      return p.extract(2 * bw - 1, bw);
    });
  }

  // ---- Floating-point binary ops ----
  auto runFPBinOp = [&](arith::FastMathFlags fmf, auto fn) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    const auto &b = std::get<TensorVal>(env[op.getOperand(1)]);
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      Z3Expr r = fn(ea.val, eb.val);
      Z3Expr np = ea.np.land(eb.np);
      checkFMF(fmf, ea.val, eb.val, r, np);
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
      return Elem{r, np, std::nullopt, az};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  };

  auto runFPMinMaxOp = [&](arith::FastMathFlags fmf, auto fn) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    const auto &b = std::get<TensorVal>(env[op.getOperand(1)]);
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      const Z3Expr &x = ea.val;
      const Z3Expr &y = eb.val;
      Z3Expr r = fn(x, y);
      Z3Expr np = ea.np.land(eb.np);
      checkFMF(fmf, x, y, r, np);
      std::optional<Z3Expr> az;
      if (hasNsz || ea.anyZero || eb.anyZero) {
        Z3Expr azA = elemAnyZero(ctx, ea);
        Z3Expr azB = elemAnyZero(ctx, eb);
        Z3Expr aZ = x.fpIsZero();
        Z3Expr bZ = y.fpIsZero();
        Z3Expr bothZ = aZ.land(bZ);
        Z3Expr oppSignZ = bothZ.land(x.fpIsNeg().eq(y.fpIsNeg()).lnot());
        az = r.fpIsZero().land(
            ctx.ite(bothZ, azA.lor(azB).lor(hasNsz ? oppSignZ : ctx.boolVal(false)),
                    ctx.ite(aZ, azA, azB)));
      }
      return Elem{r, np, std::nullopt, az};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  };

  if (auto o = dyn_cast<arith::AddFOp>(op))
    return runFPBinOp(o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpAdd(ctx.rne(), x, y); });
  if (auto o = dyn_cast<arith::SubFOp>(op))
    return runFPBinOp(o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpSub(ctx.rne(), x, y); });
  if (auto o = dyn_cast<arith::MulFOp>(op))
    return runFPBinOp(o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpMul(ctx.rne(), x, y); });
  if (auto o = dyn_cast<arith::DivFOp>(op))
    return runFPBinOp(o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpDiv(ctx.rne(), x, y); });
  if (isa<triton::PreciseDivFOp>(op))
    return runFPBinOp(arith::FastMathFlags::none, [&](const Z3Expr &x, const Z3Expr &y) { return ctx.fpDiv(ctx.rne(), x, y); });
  if (auto o = dyn_cast<arith::RemFOp>(op)) {
    return runFPBinOp(o.getFastmath(), [&](const Z3Expr &a, const Z3Expr &b) {
      // Exact C fmod (quotient rounded toward zero, sign of dividend a).
      Z3Sort s = a.sort();
      Z3Expr rhs = b.fpAbs();
      Z3Expr rem = a.fpAbs().fpRem(rhs);
      Z3Expr adj = ctx.ite(rem.fpIsNeg(), ctx.fpAdd(ctx.rne(), rem, rhs), rem);
      Z3Expr aBV = a.fpToIEEEBV();
      Z3Expr adjBV = adj.fpToIEEEBV();
      unsigned bw = aBV.bvSize();
      Z3Expr signedRes = ctx.fpFromBV(
          aBV.extract(bw - 1, bw - 1).concat(adjBV.extract(bw - 2, 0)), s);
      Z3Expr invalid = a.fpIsNaN().lor(b.fpIsNaN()).lor(a.fpIsInf()).lor(b.fpIsZero());
      return ctx.ite(invalid, ctx.fpNaN(s), ctx.ite(b.fpIsInf(), a, signedRes));
    });
  }
  if (auto o = dyn_cast<arith::MinimumFOp>(op)) {
    return runFPMinMaxOp(o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) {
      Z3Sort s = x.sort();
      Z3Expr isNan = x.fpIsNaN().lor(y.fpIsNaN());
      Z3Expr negZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsNeg().lor(y.fpIsNeg()));
      return ctx.ite(isNan, ctx.fpNaN(s), ctx.ite(negZ, ctx.fpZero(s, true), ctx.ite(x.fpLt(y), x, y)));
    });
  }
  if (auto o = dyn_cast<arith::MaximumFOp>(op)) {
    return runFPMinMaxOp(o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) {
      Z3Sort s = x.sort();
      Z3Expr isNan = x.fpIsNaN().lor(y.fpIsNaN());
      Z3Expr posZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsPos().lor(y.fpIsPos()));
      return ctx.ite(isNan, ctx.fpNaN(s), ctx.ite(posZ, ctx.fpZero(s, false), ctx.ite(x.fpGt(y), x, y)));
    });
  }
  if (auto o = dyn_cast<arith::MinNumFOp>(op)) {
    return runFPMinMaxOp(o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) {
      Z3Sort s = x.sort();
      Z3Expr negZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsNeg().lor(y.fpIsNeg()));
      return ctx.ite(x.fpIsNaN(), y,
                     ctx.ite(y.fpIsNaN(), x,
                             ctx.ite(negZ, ctx.fpZero(s, true), ctx.ite(x.fpLt(y), x, y))));
    });
  }
  if (auto o = dyn_cast<arith::MaxNumFOp>(op)) {
    return runFPMinMaxOp(o.getFastmath(), [&](const Z3Expr &x, const Z3Expr &y) {
      Z3Sort s = x.sort();
      Z3Expr posZ = x.fpIsZero().land(y.fpIsZero()).land(x.fpIsPos().lor(y.fpIsPos()));
      return ctx.ite(x.fpIsNaN(), y,
                     ctx.ite(y.fpIsNaN(), x,
                             ctx.ite(posZ, ctx.fpZero(s, false), ctx.ite(x.fpGt(y), x, y))));
    });
  }
  if (auto o = dyn_cast<arith::NegFOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getOperand()]);
    auto fmf = o.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr r = e.val.fpNeg();
      Z3Expr np = e.np;
      checkFMF1(fmf, e.val, r, np);
      std::optional<Z3Expr> rb;
      if (e.rawBits) {
        unsigned bw = e.rawBits->bvSize();
        Z3Expr sbit = e.rawBits->extract(bw - 1, bw - 1).bvxor(ctx.bvVal(1, 1));
        rb = sbit.concat(e.rawBits->extract(bw - 2, 0));
      }
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : e.anyZero;
      return Elem{r, np, rb, az};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }

  // ---- Comparisons & Select ----
  if (auto o = dyn_cast<arith::CmpIOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getLhs()]);
    const auto &b = std::get<TensorVal>(env[o.getRhs()]);
    Type ety = getElemType(o.getType());
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      Z3Expr c = evalCmpI(o.getPredicate(), ea.val, eb.val);
      return Elem{ctx.ite(c, ctx.bvVal(1, 1), ctx.bvVal(0, 1)), ea.np.land(eb.np)};
    });
    setRes(0, TensorVal{a.shape, ety, std::move(elems)});
    return true;
  }
  if (auto o = dyn_cast<arith::CmpFOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getLhs()]);
    const auto &b = std::get<TensorVal>(env[o.getRhs()]);
    Type ety = getElemType(o.getType());
    auto fmf = o.getFastmath();
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      Z3Expr c = evalCmpF(ctx, o.getPredicate(), ea.val, eb.val);
      Z3Expr np = ea.np.land(eb.np);
      if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nnan))
        np = np.land(ea.val.fpIsNaN().lnot()).land(eb.val.fpIsNaN().lnot());
      if (arith::bitEnumContainsAny(fmf, arith::FastMathFlags::ninf))
        np = np.land(ea.val.fpIsInf().lnot()).land(eb.val.fpIsInf().lnot());
      return Elem{ctx.ite(c, ctx.bvVal(1, 1), ctx.bvVal(0, 1)), np};
    });
    setRes(0, TensorVal{a.shape, ety, std::move(elems)});
    return true;
  }
  if (auto o = dyn_cast<arith::SelectOp>(op)) {
    const auto &c = std::get<TensorVal>(env[o.getCondition()]);
    const auto &t = std::get<TensorVal>(env[o.getTrueValue()]);
    const auto &f = std::get<TensorVal>(env[o.getFalseValue()]);
    auto elems = mapTernaryElems(c.elems, t.elems, f.elems, c.numel() == 1,
                                 [&](const Elem &ec, const Elem &et, const Elem &ef) {
      Z3Expr cb = ec.val.eq(ctx.bvVal(1, 1));
      Elem chosen = iteElem(ctx, cb, et, ef);
      chosen.np = ec.np.land(chosen.np);
      return chosen;
    });
    setRes(0, TensorVal{t.shape, t.elemType, std::move(elems)});
    return true;
  }

  // ---- Casts ----
  if (isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
          arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    Type dstEt = getElemType(op.getResult(0).getType());
    unsigned dstBW = mlirScalarBitWidth(dstEt);
    unsigned srcBW = mlirScalarBitWidth(a.elemType);
    bool isUnsigned = isa<arith::ExtUIOp, arith::IndexCastUIOp>(op);
    bool nneg = false;
    if (auto eo = dyn_cast<arith::ExtUIOp>(op))
      nneg = eo.getNonNeg();
    bool truncNsw = false, truncNuw = false;
    if (auto to = dyn_cast<arith::TruncIOp>(op)) {
      auto fl = to.getOverflowFlags();
      truncNsw = arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nsw);
      truncNuw = arith::bitEnumContainsAny(fl, arith::IntegerOverflowFlags::nuw);
    }
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr v = e.val;
      Z3Expr np = e.np;
      if (nneg)
        np = np.land(e.val.bvsge(ctx.bvVal(0, srcBW)));
      if (dstBW > srcBW) {
        v = isUnsigned ? v.zext(dstBW - srcBW) : v.sext(dstBW - srcBW);
      } else if (dstBW < srcBW) {
        v = v.extract(dstBW - 1, 0);
        if (truncNuw)
          np = np.land(v.zext(srcBW - dstBW).eq(e.val));
        if (truncNsw)
          np = np.land(v.sext(srcBW - dstBW).eq(e.val));
      }
      return Elem{v, np};
    });
    setRes(0, TensorVal{a.shape, dstEt, std::move(elems)});
    return true;
  }

  if (isa<arith::BitcastOp, triton::BitcastOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    Type rty = op.getResult(0).getType();
    Type dstEt = getElemType(rty);
    auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt, st_.mem.ptrBits());
    if (!dstSortOpt) {
      st_.errorMsg = "Unsupported bitcast destination type";
      return false;
    }
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr bv = elemToBV(ctx, e);
      if (dstSortOpt->isFP())
        return Elem{ctx.fpFromBV(bv, *dstSortOpt), e.np, bv, std::nullopt};
      return Elem{bv, e.np};
    });
    setRes(0, TensorVal{getShapeVec(rty), dstEt, std::move(elems)});
    return true;
  }

  if (isa<arith::ExtFOp, arith::TruncFOp, triton::FpToFpOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    Type dstEt = getElemType(op.getResult(0).getType());
    auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt);
    if (!dstSortOpt || !dstSortOpt->isFP()) {
      st_.errorMsg = "Unsupported FP cast target type";
      return false;
    }
    Z3Expr rm = ctx.rne();
    arith::FastMathFlags fmf = arith::FastMathFlags::none;
    if (auto eo = dyn_cast<arith::ExtFOp>(op))
      fmf = eo.getFastmath().value_or(arith::FastMathFlags::none);
    else if (auto to = dyn_cast<arith::TruncFOp>(op))
      fmf = to.getFastmath().value_or(arith::FastMathFlags::none);
    else if (auto f2f = dyn_cast<triton::FpToFpOp>(op)) {
      if (f2f.getRounding() && *f2f.getRounding() == triton::RoundingMode::RTZ)
        rm = ctx.rtz();
    }
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr r = ctx.fpToFP(rm, e.val, *dstSortOpt);
      Z3Expr np = e.np;
      checkFMF1(fmf, e.val, r, np);
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
      return Elem{r, np, std::nullopt, az};
    });
    setRes(0, TensorVal{a.shape, dstEt, std::move(elems)});
    return true;
  }

  if (isa<arith::SIToFPOp, arith::UIToFPOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    Type dstEt = getElemType(op.getResult(0).getType());
    auto dstSortOpt = mlirScalarToZ3Sort(ctx, dstEt);
    if (!dstSortOpt || !dstSortOpt->isFP()) {
      st_.errorMsg = "Unsupported int-to-fp target type";
      return false;
    }
    bool isSigned = isa<arith::SIToFPOp>(op);
    bool nneg = false;
    if (auto uo = dyn_cast<arith::UIToFPOp>(op))
      nneg = uo.getNonNeg();
    unsigned srcBW = mlirScalarBitWidth(a.elemType);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr np = e.np;
      if (nneg)
        np = np.land(e.val.bvsge(ctx.bvVal(0, srcBW)));
      return Elem{isSigned ? ctx.bvToFPSigned(ctx.rne(), e.val, *dstSortOpt)
                           : ctx.bvToFPUnsigned(ctx.rne(), e.val, *dstSortOpt),
                  np};
    });
    setRes(0, TensorVal{a.shape, dstEt, std::move(elems)});
    return true;
  }

  if (isa<arith::FPToSIOp, arith::FPToUIOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    Type dstEt = getElemType(op.getResult(0).getType());
    unsigned dstBW = mlirScalarBitWidth(dstEt);
    bool isSigned = isa<arith::FPToSIOp>(op);
    // Exact exponent limit and significand precision (including implicit bit) per IEEE float type.
    unsigned maxExp = isa<Float16Type, Float8E5M2Type>(a.elemType) ? 15u
                    : isa<BFloat16Type, Float32Type>(a.elemType) ? 127u
                    : 1023u;
    unsigned sigBits = isa<Float8E5M2Type>(a.elemType) ? 3u
                     : isa<BFloat16Type>(a.elemType) ? 8u
                     : isa<Float16Type>(a.elemType) ? 11u
                     : isa<Float32Type>(a.elemType) ? 24u
                     : 53u;
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Sort s = e.val.sort();
      Z3Expr v = isSigned ? ctx.fpToSBV(ctx.rtz(), e.val, dstBW)
                          : ctx.fpToUBV(ctx.rtz(), e.val, dstBW);
      Z3Expr inRng = e.val.fpIsNaN().lnot().land(e.val.fpIsInf().lnot());
      if (isSigned) {
        unsigned expBits = dstBW - 1;
        if (expBits <= maxExp) {
          double p = std::ldexp(1.0, static_cast<int>(expBits));
          Z3Expr loOk = (expBits < sigBits)
                            ? e.val.fpGt(ctx.fpFromDouble(-p - 1.0, s))
                            : e.val.fpGeq(ctx.fpFromDouble(-p, s));
          inRng = inRng.land(loOk).land(e.val.fpLt(ctx.fpFromDouble(p, s)));
        }
      } else {
        inRng = inRng.land(e.val.fpGt(ctx.fpFromDouble(-1.0, s)));
        if (dstBW <= maxExp) {
          double p = std::ldexp(1.0, static_cast<int>(dstBW));
          inRng = inRng.land(e.val.fpLt(ctx.fpFromDouble(p, s)));
        }
      }
      return Elem{v, e.np.land(inRng)};
    });
    setRes(0, TensorVal{a.shape, dstEt, std::move(elems)});
    return true;
  }

  // ---- Math ops ----
  if (isa<math::AbsIOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    unsigned bw = mlirScalarBitWidth(a.elemType);
    Z3Expr z = ctx.bvVal(0, bw);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      return Elem{ctx.ite(e.val.bvslt(z), e.val.bvneg(), e.val), e.np};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
  if (auto o = dyn_cast<math::AbsFOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getOperand()]);
    auto fmf = o.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr r = e.val.fpAbs();
      Z3Expr np = e.np;
      checkFMF1(fmf, e.val, r, np);
      std::optional<Z3Expr> rb;
      if (e.rawBits) {
        unsigned bw = e.rawBits->bvSize();
        rb = ctx.bvVal(0, 1).concat(e.rawBits->extract(bw - 2, 0));
      }
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
      return Elem{r, np, rb, az};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
  if (auto o = dyn_cast<math::FmaOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getA()]);
    const auto &b = std::get<TensorVal>(env[o.getB()]);
    const auto &c = std::get<TensorVal>(env[o.getC()]);
    auto fmf = o.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    Z3Expr rm = ctx.rne();
    if (auto rmode = o.getRoundingmode()) {
      switch (*rmode) {
      case arith::RoundingMode::toward_zero: rm = ctx.rtz(); break;
      case arith::RoundingMode::downward: rm = ctx.rtn(); break;
      case arith::RoundingMode::upward: rm = ctx.rtp(); break;
      case arith::RoundingMode::to_nearest_away: rm = ctx.rna(); break;
      default: rm = ctx.rne(); break;
      }
    }
    auto elems = mapTernaryElems(a.elems, b.elems, c.elems, false,
                                 [&](const Elem &ea, const Elem &eb, const Elem &ec) {
      Z3Expr r = ctx.fpFMA(rm, ea.val, eb.val, ec.val);
      Z3Expr np = ea.np.land(eb.np).land(ec.np);
      checkFMF3(fmf, ea.val, eb.val, ec.val, r, np);
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
      return Elem{r, np, std::nullopt, az};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
  if (isa<math::SqrtOp, triton::PreciseSqrtOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    arith::FastMathFlags fmf = arith::FastMathFlags::none;
    if (auto so = dyn_cast<math::SqrtOp>(op))
      fmf = so.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr r = ctx.fpSqrt(ctx.rne(), e.val);
      Z3Expr np = e.np;
      checkFMF1(fmf, e.val, r, np);
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
      return Elem{r, np, std::nullopt, az};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
  if (isa<math::FloorOp, math::CeilOp, math::TruncOp, math::RoundOp, math::RoundEvenOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    arith::FastMathFlags fmf = arith::FastMathFlags::none;
    if (auto fo = dyn_cast<math::FloorOp>(op)) fmf = fo.getFastmath();
    else if (auto co = dyn_cast<math::CeilOp>(op)) fmf = co.getFastmath();
    else if (auto to = dyn_cast<math::TruncOp>(op)) fmf = to.getFastmath();
    else if (auto ro = dyn_cast<math::RoundOp>(op)) fmf = ro.getFastmath();
    else if (auto reo = dyn_cast<math::RoundEvenOp>(op)) fmf = reo.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    Z3Expr rm = isa<math::FloorOp>(op) ? ctx.rtn()
                : isa<math::CeilOp>(op) ? ctx.rtp()
                : isa<math::TruncOp>(op) ? ctx.rtz()
                : isa<math::RoundOp>(op) ? ctx.rna()
                : ctx.rne();
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr r = ctx.fpRoundToIntegral(rm, e.val);
      Z3Expr np = e.np;
      checkFMF1(fmf, e.val, r, np);
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
      return Elem{r, np, std::nullopt, az};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
  if (auto o = dyn_cast<math::CopySignOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getLhs()]);
    const auto &b = std::get<TensorVal>(env[o.getRhs()]);
    auto fmf = o.getFastmath();
    bool hasNsz = arith::bitEnumContainsAny(fmf, arith::FastMathFlags::nsz);
    auto elems = mapBinaryElems(a.elems, b.elems, [&](const Elem &ea, const Elem &eb) {
      Z3Expr r = ctx.ite(eb.val.fpIsNeg(), ea.val.fpAbs().fpNeg(), ea.val.fpAbs());
      Z3Expr np = ea.np.land(eb.np);
      checkFMF(fmf, ea.val, eb.val, r, np);
      std::optional<Z3Expr> az = hasNsz ? std::optional<Z3Expr>(r.fpIsZero()) : std::nullopt;
      return Elem{r, np, std::nullopt, az};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
  if (isa<math::CountLeadingZerosOp, math::CountTrailingZerosOp, math::CtPopOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    unsigned bw = mlirScalarBitWidth(a.elemType);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr v = ctx.bvVal(0, bw);
      if (isa<math::CtPopOp>(op)) {
        for (unsigned k = 0; k < bw; ++k)
          v = v.bvadd(e.val.extract(k, k).zext(bw - 1));
      } else if (isa<math::CountLeadingZerosOp>(op)) {
        v = ctx.bvVal(bw, bw);
        for (unsigned k = 0; k < bw; ++k)
          v = ctx.ite(e.val.extract(k, k).eq(ctx.bvVal(1, 1)), ctx.bvVal(bw - 1 - k, bw), v);
      } else {
        v = ctx.bvVal(bw, bw);
        for (int k = static_cast<int>(bw) - 1; k >= 0; --k)
          v = ctx.ite(e.val.extract(k, k).eq(ctx.bvVal(1, 1)), ctx.bvVal(k, bw), v);
      }
      return Elem{v, e.np};
    });
    setRes(0, TensorVal{a.shape, a.elemType, std::move(elems)});
    return true;
  }
  if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::Log2Op, math::SinOp,
          math::CosOp, math::RsqrtOp, math::ErfOp, math::TanhOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    Type dstEt = getElemType(op.getResult(0).getType());
    auto sIn = mlirScalarToZ3Sort(ctx, a.elemType);
    auto sOut = mlirScalarToZ3Sort(ctx, dstEt);
    if (!sIn || !sOut) {
      st_.errorMsg = "Unsupported math unary sort";
      return false;
    }
    auto uf = st_.shared().getUF(op.getName().getStringRef().str(), {*sIn}, *sOut);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      return Elem{ctx.mkApp(uf, {e.val}), e.np};
    });
    setRes(0, TensorVal{a.shape, dstEt, std::move(elems)});
    return true;
  }

  // ---- Triton Pointer Ops ----
  if (isa<triton::IntToPtrOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    Type dstEt = getElemType(op.getResult(0).getType());
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      unsigned bw = e.val.bvSize();
      Z3Expr v = (bw < 64) ? e.val.zext(64 - bw) : (bw > 64 ? e.val.extract(63, 0) : e.val);
      return Elem{v, e.np};
    });
    setRes(0, TensorVal{a.shape, dstEt, std::move(elems)});
    return true;
  }
  if (isa<triton::PtrToIntOp>(op)) {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    Type dstEt = getElemType(op.getResult(0).getType());
    unsigned dstBW = mlirScalarBitWidth(dstEt);
    auto elems = mapUnaryElems(a.elems, [&](const Elem &e) {
      Z3Expr v = (dstBW < 64) ? e.val.extract(dstBW - 1, 0) : e.val;
      return Elem{v, e.np};
    });
    setRes(0, TensorVal{a.shape, dstEt, std::move(elems)});
    return true;
  }
  if (auto o = dyn_cast<triton::AddPtrOp>(op)) {
    const auto &ptrT = std::get<TensorVal>(env[o.getPtr()]);
    const auto &offT = std::get<TensorVal>(env[o.getOffset()]);
    auto ptrTy = cast<triton::PointerType>(ptrT.elemType);
    unsigned elemBytes = mlirScalarByteWidth(ptrTy.getPointeeType());
    unsigned pbw = st_.mem.ptrBits();
    auto elems = mapBinaryElems(ptrT.elems, offT.elems, [&](const Elem &ep, const Elem &eo) {
      unsigned obw = eo.val.bvSize();
      Z3Expr oPtr = (obw < pbw) ? eo.val.sext(pbw - obw)
                                : (obw > pbw ? eo.val.extract(pbw - 1, 0) : eo.val);
      Z3Expr addr = ep.val.bvadd(oPtr.bvmul(ctx.bvVal(elemBytes, pbw)));
      return Elem{addr, ep.np.land(eo.np)};
    });
    setRes(0, TensorVal{ptrT.shape, ptrT.elemType, std::move(elems)});
    return true;
  }

  // ---- Triton ClampF ----
  if (auto o = dyn_cast<triton::ClampFOp>(op)) {
    const auto &xt = std::get<TensorVal>(env[o.getX()]);
    const auto &lot = std::get<TensorVal>(env[o.getMin()]);
    const auto &hit = std::get<TensorVal>(env[o.getMax()]);
    bool propNan = (o.getPropagateNan() == triton::PropagateNan::ALL);
    auto elems = mapTernaryElems(xt.elems, lot.elems, hit.elems, false,
                                 [&](const Elem &ex, const Elem &elo, const Elem &ehi) {
      const Z3Expr &x = ex.val;
      const Z3Expr &lo = elo.val;
      const Z3Expr &hi = ehi.val;
      Z3Sort s = x.sort();
      Z3Expr v;
      if (propNan) {
        Z3Expr anyNan = x.fpIsNaN().lor(lo.fpIsNaN()).lor(hi.fpIsNaN());
        v = ctx.ite(anyNan, ctx.fpNaN(s), ctx.ite(x.fpLt(lo), lo, ctx.ite(x.fpGt(hi), hi, x)));
      } else {
        Z3Expr mx = ctx.ite(x.fpIsNaN(), lo, ctx.ite(lo.fpIsNaN(), x, ctx.ite(x.fpGt(lo), x, lo)));
        v = ctx.ite(mx.fpIsNaN(), hi, ctx.ite(hi.fpIsNaN(), mx, ctx.ite(mx.fpLt(hi), mx, hi)));
      }
      return Elem{v, ex.np.land(elo.np).land(ehi.np)};
    });
    setRes(0, TensorVal{xt.shape, xt.elemType, std::move(elems)});
    return true;
  }

  // ---- Triton Tensor / Shape Ops ----
  if (auto o = dyn_cast<triton::MakeRangeOp>(op)) {
    Type rty = o.getType();
    Type ety = getElemType(rty);
    unsigned bw = mlirScalarBitWidth(ety);
    TensorVal out{getShapeVec(rty), ety, {}};
    int64_t startV = static_cast<int32_t>(o.getStart());
    int64_t endV = static_cast<int32_t>(o.getEnd());
    for (int64_t k = startV; k < endV; ++k)
      out.elems.push_back(Elem{ctx.bvVal(static_cast<uint64_t>(k), bw), ctx.boolVal(true)});
    setRes(0, std::move(out));
    return true;
  }
  if (auto o = dyn_cast<triton::SplatOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getSrc()]);
    auto shape = getShapeVec(o.getType());
    TensorVal out{shape, a.elemType, std::vector<Elem>(numelFromShape(shape), a.elems[0])};
    setRes(0, std::move(out));
    return true;
  }
  if (auto o = dyn_cast<triton::UnsplatOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getSrc()]);
    TensorVal out{{}, a.elemType, {a.elems[0]}};
    setRes(0, std::move(out));
    return true;
  }
  if (auto o = dyn_cast<triton::ExpandDimsOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getSrc()]);
    TensorVal out{getShapeVec(o.getType()), a.elemType, a.elems};
    setRes(0, std::move(out));
    return true;
  }
  if (auto o = dyn_cast<triton::BroadcastOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getSrc()]);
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
    setRes(0, std::move(out));
    return true;
  }
  if (auto o = dyn_cast<triton::ReshapeOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getSrc()]);
    if (auto ar = op.getAttrOfType<BoolAttr>("allow_reorder"); ar && ar.getValue())
      st_.approxs.push_back("reshape_allow_reorder");
    TensorVal out{getShapeVec(o.getType()), a.elemType, a.elems};
    setRes(0, std::move(out));
    return true;
  }
  if (auto o = dyn_cast<triton::TransOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getSrc()]);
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
    setRes(0, std::move(out));
    return true;
  }
  if (auto o = dyn_cast<triton::JoinOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getLhs()]);
    const auto &b = std::get<TensorVal>(env[o.getRhs()]);
    TensorVal out{getShapeVec(o.getType()), a.elemType, {}};
    out.elems.reserve(a.numel() * 2);
    for (size_t i = 0; i < a.numel(); ++i) {
      out.elems.push_back(a.elems[i]);
      out.elems.push_back(b.elems[i]);
    }
    setRes(0, std::move(out));
    return true;
  }
  if (auto o = dyn_cast<triton::SplitOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getSrc()]);
    TensorVal r0{getShapeVec(o.getOutLHS().getType()), a.elemType, {}};
    TensorVal r1{getShapeVec(o.getOutRHS().getType()), a.elemType, {}};
    for (size_t i = 0; i < a.numel() / 2; ++i) {
      r0.elems.push_back(a.elems[2 * i]);
      r1.elems.push_back(a.elems[2 * i + 1]);
    }
    setRes(0, std::move(r0));
    setRes(1, std::move(r1));
    return true;
  }
  if (op.getName().getStringRef() == "tt.cat") {
    const auto &a = std::get<TensorVal>(env[op.getOperand(0)]);
    const auto &b = std::get<TensorVal>(env[op.getOperand(1)]);
    TensorVal out{getShapeVec(op.getResult(0).getType()), a.elemType, a.elems};
    out.elems.insert(out.elems.end(), b.elems.begin(), b.elems.end());
    setRes(0, std::move(out));
    return true;
  }
  if (auto o = dyn_cast<triton::GatherOp>(op)) {
    const auto &src = std::get<TensorVal>(env[o.getSrc()]);
    const auto &idx = std::get<TensorVal>(env[o.getIndices()]);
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
      Elem cur{defaultScalarVal(ctx, src.elemType, st_.mem.ptrBits()), ctx.boolVal(false)};
      for (int64_t k = axisLen - 1; k >= 0; --k) {
        dc[axis] = k;
        cur = iteElem(ctx, ei.val.eq(ctx.bvVal(k, ibw)), src.elems[flatFromCoords(dc, src.shape)], cur);
      }
      out.elems.push_back(Elem{cur.val, ei.np.land(inRng).land(cur.np)});
    }
    setRes(0, std::move(out));
    return true;
  }
  if (auto o = dyn_cast<triton::HistogramOp>(op)) {
    const auto &src = std::get<TensorVal>(env[o.getSrc()]);
    const TensorVal *mask = o.getMask() ? &std::get<TensorVal>(env[o.getMask()]) : nullptr;
    auto dstShape = getShapeVec(o.getType());
    Type ety = getElemType(o.getType());
    unsigned bw = mlirScalarBitWidth(ety);
    int64_t nbins = dstShape[0];

    // Deduplicate identical (src, mask) lanes into weighted contributions.
    struct HistLane {
      Elem src;
      Z3Expr m;
      Z3Expr mNp;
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
    setRes(0, std::move(out));
    return true;
  }

  // ---- Triton Dot / Reduce / Scan ----
  if (auto o = dyn_cast<triton::DotOp>(op)) {
    const auto &a = std::get<TensorVal>(env[o.getA()]);
    const auto &b = std::get<TensorVal>(env[o.getB()]);
    const auto &c = std::get<TensorVal>(env[o.getC()]);
    if (o.getInputPrecision() != triton::InputPrecision::IEEE)
      st_.approxs.push_back("dot_non_ieee");
    int64_t batch = 1, M = 0, K = 0, N = 0;
    if (a.shape.size() == 2) {
      M = a.shape[0]; K = a.shape[1]; N = b.shape[1];
    } else if (a.shape.size() == 3) {
      batch = a.shape[0]; M = a.shape[1]; K = a.shape[2]; N = b.shape[2];
    } else {
      st_.errorMsg = "Unsupported tt.dot rank";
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
          for (int64_t ki = 0; ki < K; ++ki) {
            const Elem &ea = a.elems[static_cast<size_t>(bi * M * K + mi * K + ki)];
            const Elem &eb = b.elems[static_cast<size_t>(bi * K * N + ki * N + ni)];
            if (isFP) {
              Z3Sort s = acc.val.sort();
              Z3Expr va = (ea.val.sort() == s) ? ea.val : ctx.fpToFP(ctx.rne(), ea.val, s);
              Z3Expr vb = (eb.val.sort() == s) ? eb.val : ctx.fpToFP(ctx.rne(), eb.val, s);
              Z3Expr prod = ctx.fpMul(ctx.rne(), va, vb);
              acc = Elem{ctx.fpAdd(ctx.rne(), acc.val, prod), acc.np.land(ea.np).land(eb.np)};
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
    setRes(0, std::move(out));
    return true;
  }

  if (auto o = dyn_cast<triton::ReduceOp>(op)) {
    int32_t axis = o.getAxis();
    size_t nIn = o.getSrcs().size();
    std::vector<const TensorVal *> srcs;
    for (Value s : o.getSrcs())
      srcs.push_back(&std::get<TensorVal>(env[s]));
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
        auto it = sliceCache.find(sliceKey);
        if (it != sliceCache.end()) {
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
        llvm::DenseMap<Value, SymVal> subEnv = env;
        for (size_t r = 0; r < nIn; ++r) {
          subEnv[comb.getArgument(r)] = accs[r];
          subEnv[comb.getArgument(nIn + r)] = TensorVal{{}, srcs[r]->elemType, {srcs[r]->elems[fk]}};
        }
        std::vector<SymVal> nextAccs;
        if (!execBlockOps(comb, subEnv, pathCond, nextAccs, nullptr))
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
      setRes(r, TensorVal{getShapeVec(rty), getElemType(rty), std::move(outLists[r])});
    }
    return true;
  }

  if (auto o = dyn_cast<triton::ScanOp>(op)) {
    int32_t axis = o.getAxis();
    bool rev = o.getReverse();
    size_t nIn = o.getSrcs().size();
    std::vector<const TensorVal *> srcs;
    for (Value s : o.getSrcs())
      srcs.push_back(&std::get<TensorVal>(env[s]));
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
          int64_t k = rev ? (axisLen - 1 - step) : step;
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
        auto it = scanCache.find(sliceKey);
        if (it != scanCache.end()) {
          for (int64_t step = 0; step < axisLen; ++step) {
            int64_t k = rev ? (axisLen - 1 - step) : step;
            sc[axis] = k;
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
        int64_t k = rev ? (axisLen - 1 - step) : step;
        sc[axis] = k;
        size_t fk = flatFromCoords(sc, srcShape);
        std::vector<SymVal> cur;
        for (size_t r = 0; r < nIn; ++r)
          cur.push_back(TensorVal{{}, srcs[r]->elemType, {srcs[r]->elems[fk]}});
        if (step == 0) {
          accs = std::move(cur);
        } else {
          llvm::DenseMap<Value, SymVal> subEnv = env;
          for (size_t r = 0; r < nIn; ++r) {
            subEnv[comb.getArgument(r)] = accs[r];
            subEnv[comb.getArgument(nIn + r)] = cur[r];
          }
          std::vector<SymVal> nextAccs;
          if (!execBlockOps(comb, subEnv, pathCond, nextAccs, nullptr))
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
      setRes(r, TensorVal{getShapeVec(rty), getElemType(rty), std::move(outLists[r])});
    }
    return true;
  }

  // ---- Triton Global Memory Ops ----
  if (auto o = dyn_cast<triton::LoadOp>(op)) {
    const auto &ptrT = std::get<TensorVal>(env[o.getPtr()]);
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(env[o.getMask()]) : nullptr;
    const TensorVal *otherT = o.getOther() ? &std::get<TensorVal>(env[o.getOther()]) : nullptr;
    Type rty = o.getType();
    Type ety = getElemType(rty);
    unsigned nbytes = mlirScalarByteWidth(ety);
    TensorVal out{getShapeVec(rty), ety, {}};
    out.elems.reserve(ptrT.numel());
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        const Elem &em = maskT->elems[i];
        st_.addUB(pathCond.land(em.np.lnot()));
        m = em.val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = pathCond.land(m);
      st_.addUB(active.land(ep.np.lnot()));
      Elem loaded = st_.loadBytes(ep.val, nbytes, ety, active);
      if (maskT) {
        Elem fb = otherT ? otherT->elems[i] : Elem{defaultScalarVal(ctx, ety, st_.mem.ptrBits()), ctx.boolVal(false)};
        out.elems.push_back(iteElem(ctx, m, loaded, fb));
      } else {
        out.elems.push_back(loaded);
      }
    }
    setRes(0, std::move(out));
    return true;
  }

  if (auto o = dyn_cast<triton::StoreOp>(op)) {
    const auto &ptrT = std::get<TensorVal>(env[o.getPtr()]);
    const auto &valT = std::get<TensorVal>(env[o.getValue()]);
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(env[o.getMask()]) : nullptr;
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        const Elem &em = maskT->elems[i];
        st_.addUB(pathCond.land(em.np.lnot()));
        m = em.val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = pathCond.land(m);
      st_.addUB(active.land(ep.np.lnot()));
      st_.storeBytes(ep.val, valT.elems[i], valT.elemType, active);
    }
    return true;
  }

  if (auto o = dyn_cast<triton::AtomicStoreOp>(op)) {
    const auto &ptrT = std::get<TensorVal>(env[o.getPtr()]);
    const auto &valT = std::get<TensorVal>(env[o.getValue()]);
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(env[o.getMask()]) : nullptr;
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        const Elem &em = maskT->elems[i];
        st_.addUB(pathCond.land(em.np.lnot()));
        m = em.val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = pathCond.land(m);
      st_.addUB(active.land(ep.np.lnot()));
      st_.storeBytes(ep.val, valT.elems[i], valT.elemType, active);
    }
    return true;
  }

  if (auto o = dyn_cast<LLVM::AssumeOp>(op)) {
    const auto &ct = std::get<TensorVal>(env[o.getCond()]);
    for (const auto &e : ct.elems)
      st_.addUB(pathCond.land(e.np.lnot().lor(e.val.eq(ctx.bvVal(0, 1)))));
    return true;
  }

  // ---- TritonAMDGPU Buffer Memory Ops ----
  if (auto o = dyn_cast<triton::amdgpu::MakeBufferDescOp>(op)) {
    const auto &baseT = std::get<TensorVal>(env[o.getBase()]);
    const auto &nrT = std::get<TensorVal>(env[o.getNumRecords()]);
    auto ptrTy = cast<triton::PointerType>(o.getBase().getType());
    setRes(0, BufferDescVal{baseT.elems[0], nrT.elems[0], ptrTy.getPointeeType()});
    return true;
  }

  if (auto o = dyn_cast<triton::amdgpu::BufferLoadOp>(op)) {
    const SymVal &baseSym = env[o.getPtr()];
    Elem basePtr{ctx.bvVal(0, 64), ctx.boolVal(true)};
    Elem numRec{ctx.bvVal(static_cast<uint64_t>(triton::amdgpu::kDefaultBufferSizeBytes), 32),
                ctx.boolVal(true)};
    if (std::holds_alternative<BufferDescVal>(baseSym)) {
      const auto &bd = std::get<BufferDescVal>(baseSym);
      basePtr = bd.base;
      numRec = bd.numRecords;
    } else {
      basePtr = std::get<TensorVal>(baseSym).elems[0];
    }
    const auto &offT = std::get<TensorVal>(env[o.getOffsets()]);
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(env[o.getMask()]) : nullptr;
    const TensorVal *otherT = o.getOther() ? &std::get<TensorVal>(env[o.getOther()]) : nullptr;
    const TensorVal *soffT = o.getSoffset() ? &std::get<TensorVal>(env[o.getSoffset()]) : nullptr;

    Type rty = o.getType();
    Type ety = getElemType(rty);
    unsigned nbytes = mlirScalarByteWidth(ety);
    Z3Expr elemBytes32 = ctx.bvVal(nbytes, 32);
    Z3Expr elemBytes64 = ctx.bvVal(nbytes, 64);
    Z3Expr numRec64 = numRec.val.zext(32);

    TensorVal out{getShapeVec(rty), ety, {}};
    out.elems.reserve(offT.numel());
    for (size_t i = 0; i < offT.numel(); ++i) {
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        st_.addUB(pathCond.land(maskT->elems[i].np.lnot()));
        m = maskT->elems[i].val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = pathCond.land(m);
      const Elem &eo = offT.elems[i];
      Z3Expr offNp = eo.np;
      // 32-bit modular byte offset: vOffsetBytes = i32(elemBytes) * vOffsetElems
      Z3Expr vOffBytes32 = eo.val.bvmul(elemBytes32);
      Z3Expr sOffBytes32 = ctx.bvVal(0, 32);
      if (soffT) {
        const Elem &es = (soffT->numel() == 1) ? soffT->elems[0] : soffT->elems[i];
        offNp = offNp.land(es.np);
        Z3Expr sv = es.val;
        if (sv.bvSize() > 32) sv = sv.extract(31, 0);
        else if (sv.bvSize() < 32) sv = sv.sext(32 - sv.bvSize());
        sOffBytes32 = sv.bvmul(elemBytes32);
      }
      st_.addUB(active.land(basePtr.np.lnot().lor(numRec.np.lnot()).lor(offNp.lnot())));
      // Exact AMDGPU range check: uint64(vOffBytes32) + uint64(sOffBytes32) + nbytes <= uint64(numRec)
      Z3Expr totalOff64 = vOffBytes32.zext(32).bvadd(sOffBytes32.zext(32));
      Z3Expr endOff64 = totalOff64.bvadd(elemBytes64);
      Z3Expr inBounds = endOff64.bvule(numRec64);
      Z3Expr doLoad = active.land(inBounds);
      Z3Expr addr = basePtr.val.bvadd(totalOff64);
      Elem loaded = st_.loadBytes(addr, nbytes, ety, doLoad);
      Elem zeroVal{defaultScalarVal(ctx, ety), ctx.boolVal(true)};
      Elem resActive = iteElem(ctx, inBounds, loaded, zeroVal);
      if (maskT) {
        Elem fb = otherT ? otherT->elems[i] : zeroVal;
        out.elems.push_back(iteElem(ctx, m, resActive, fb));
      } else {
        out.elems.push_back(resActive);
      }
    }
    setRes(0, std::move(out));
    return true;
  }

  if (auto o = dyn_cast<triton::amdgpu::BufferStoreOp>(op)) {
    const SymVal &baseSym = env[o.getPtr()];
    Elem basePtr{ctx.bvVal(0, 64), ctx.boolVal(true)};
    Elem numRec{ctx.bvVal(static_cast<uint64_t>(triton::amdgpu::kDefaultBufferSizeBytes), 32),
                ctx.boolVal(true)};
    if (std::holds_alternative<BufferDescVal>(baseSym)) {
      const auto &bd = std::get<BufferDescVal>(baseSym);
      basePtr = bd.base;
      numRec = bd.numRecords;
    } else {
      basePtr = std::get<TensorVal>(baseSym).elems[0];
    }
    const auto &valT = std::get<TensorVal>(env[o.getValue()]);
    const auto &offT = std::get<TensorVal>(env[o.getOffsets()]);
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(env[o.getMask()]) : nullptr;
    const TensorVal *soffT = o.getSoffset() ? &std::get<TensorVal>(env[o.getSoffset()]) : nullptr;

    unsigned nbytes = mlirScalarByteWidth(valT.elemType);
    Z3Expr elemBytes32 = ctx.bvVal(nbytes, 32);
    Z3Expr elemBytes64 = ctx.bvVal(nbytes, 64);
    Z3Expr numRec64 = numRec.val.zext(32);

    for (size_t i = 0; i < offT.numel(); ++i) {
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        st_.addUB(pathCond.land(maskT->elems[i].np.lnot()));
        m = maskT->elems[i].val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = pathCond.land(m);
      const Elem &eo = offT.elems[i];
      Z3Expr offNp = eo.np;
      Z3Expr vOffBytes32 = eo.val.bvmul(elemBytes32);
      Z3Expr sOffBytes32 = ctx.bvVal(0, 32);
      if (soffT) {
        const Elem &es = (soffT->numel() == 1) ? soffT->elems[0] : soffT->elems[i];
        offNp = offNp.land(es.np);
        Z3Expr sv = es.val;
        if (sv.bvSize() > 32) sv = sv.extract(31, 0);
        else if (sv.bvSize() < 32) sv = sv.sext(32 - sv.bvSize());
        sOffBytes32 = sv.bvmul(elemBytes32);
      }
      st_.addUB(active.land(basePtr.np.lnot().lor(numRec.np.lnot()).lor(offNp.lnot())));
      Z3Expr totalOff64 = vOffBytes32.zext(32).bvadd(sOffBytes32.zext(32));
      Z3Expr endOff64 = totalOff64.bvadd(elemBytes64);
      Z3Expr inBounds = endOff64.bvule(numRec64);
      Z3Expr doStore = active.land(inBounds);
      Z3Expr addr = basePtr.val.bvadd(totalOff64);
      st_.storeBytes(addr, valT.elems[i], valT.elemType, doStore);
    }
    return true;
  }

  if (auto o = dyn_cast<triton::AtomicRMWOp>(op)) {
    const auto &ptrT = std::get<TensorVal>(env[o.getPtr()]);
    const auto &valT = std::get<TensorVal>(env[o.getVal()]);
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(env[o.getMask()]) : nullptr;
    Type ety = valT.elemType;
    unsigned nbytes = mlirScalarByteWidth(ety);
    TensorVal out{valT.shape, ety, {}};
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      const Elem &ev = valT.elems[i];
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        st_.addUB(pathCond.land(maskT->elems[i].np.lnot()));
        m = maskT->elems[i].val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = pathCond.land(m);
      st_.addUB(active.land(ep.np.lnot()));
      Elem old = st_.loadBytes(ep.val, nbytes, ety, active);
      Z3Expr nv = old.val;
      switch (o.getAtomicRmwOp()) {
      case triton::RMWOp::ADD: nv = old.val.bvadd(ev.val); break;
      case triton::RMWOp::FADD: nv = ctx.fpAdd(ctx.rne(), old.val, ev.val); break;
      case triton::RMWOp::AND: nv = old.val.bvand(ev.val); break;
      case triton::RMWOp::OR: nv = old.val.bvor(ev.val); break;
      case triton::RMWOp::XOR: nv = old.val.bvxor(ev.val); break;
      case triton::RMWOp::XCHG: nv = ev.val; break;
      case triton::RMWOp::MAX: nv = ctx.ite(old.val.bvsgt(ev.val), old.val, ev.val); break;
      case triton::RMWOp::MIN: nv = ctx.ite(old.val.bvslt(ev.val), old.val, ev.val); break;
      case triton::RMWOp::UMAX: nv = ctx.ite(old.val.bvugt(ev.val), old.val, ev.val); break;
      case triton::RMWOp::UMIN: nv = ctx.ite(old.val.bvult(ev.val), old.val, ev.val); break;
      }
      Z3Expr newNp = (o.getAtomicRmwOp() == triton::RMWOp::XCHG) ? ev.np : old.np.land(ev.np);
      std::optional<Z3Expr> newRB = (o.getAtomicRmwOp() == triton::RMWOp::XCHG) ? ev.rawBits : std::nullopt;
      st_.storeBytes(ep.val, Elem{nv, newNp, newRB, std::nullopt}, ety, active);
      out.elems.push_back(maskT ? iteElem(ctx, m, old, Elem{defaultScalarVal(ctx, ety), ctx.boolVal(false)}) : old);
    }
    setRes(0, std::move(out));
    return true;
  }

  if (auto o = dyn_cast<triton::GetProgramIdOp>(op)) {
    unsigned ax = static_cast<unsigned>(o.getAxis());
    setRes(0, TensorVal{{}, o.getType(), {Elem{st_.shared().progId[ax], ctx.boolVal(true)}}});
    return true;
  }
  if (auto o = dyn_cast<triton::GetNumProgramsOp>(op)) {
    unsigned ax = static_cast<unsigned>(o.getAxis());
    setRes(0, TensorVal{{}, o.getType(), {Elem{st_.shared().numProgs[ax], ctx.boolVal(true)}}});
    return true;
  }
  if (auto o = dyn_cast<triton::AssertOp>(op)) {
    const auto &ct = std::get<TensorVal>(env[o.getCondition()]);
    for (const auto &e : ct.elems)
      st_.addUB(pathCond.land(e.np.lnot().lor(e.val.eq(ctx.bvVal(0, 1)))));
    return true;
  }
  if (auto o = dyn_cast<triton::ExternElementwiseOp>(op)) {
    std::vector<const TensorVal *> srcs;
    std::vector<Z3Sort> dom;
    for (Value v : o.getSrcs()) {
      const auto &tv = std::get<TensorVal>(env[v]);
      srcs.push_back(&tv);
      auto s = mlirScalarToZ3Sort(ctx, tv.elemType);
      if (!s) { st_.errorMsg = "Unsupported extern_elementwise operand sort"; return false; }
      dom.push_back(*s);
    }
    Type rty = o.getType();
    Type dstEt = getElemType(rty);
    auto rng = mlirScalarToZ3Sort(ctx, dstEt);
    if (!rng) { st_.errorMsg = "Unsupported extern_elementwise result sort"; return false; }
    auto uf = st_.shared().getUF(o.getSymbol().str(), dom, *rng);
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
    setRes(0, std::move(out));
    return true;
  }

  // ---- TritonGPU Layout & Shared Memory & Async Ops ----
  if (isa<triton::gpu::ConvertLayoutOp, UnrealizedConversionCastOp>(op) ||
      op.getName().getStringRef() == "gluon.convert_layout") {
    if (op.getNumOperands() == 1 && op.getNumResults() == 1) {
      const auto &in = env[op.getOperand(0)];
      if (std::holds_alternative<TensorVal>(in)) {
        const auto &a = std::get<TensorVal>(in);
        setRes(0, TensorVal{getShapeVec(op.getResult(0).getType()), a.elemType, a.elems});
      } else {
        setRes(0, in);
      }
      return true;
    }
  }

  if (auto o = dyn_cast<triton::gpu::LocalAllocOp>(op)) {
    auto mdTy = cast<triton::gpu::MemDescType>(o.getType());
    auto shape = getShapeVec(mdTy);
    Type ety = mdTy.getElementType();
    std::vector<Elem> initElems;
    if (o.getSrc())
      initElems = std::get<TensorVal>(env[o.getSrc()]).elems;
    int bid = st_.mem.allocBuffer(shape, ety, std::move(initElems));
    setRes(0, MemDescVal{bid, shape, shape, ety, {}, {}, {}});
    return true;
  }
  if (auto o = dyn_cast<triton::gpu::LocalDeallocOp>(op)) {
    const auto &md = std::get<MemDescVal>(env[o.getSrc()]);
    st_.mem.deallocBuffer(md.bufId, pathCond, st_.ub, /*checkAsyncHazard=*/true);
    return true;
  }
  if (isa<triton::gpu::BarrierOp, triton::nvidia_gpu::TMEMWaitOp>(op))
    return true;

  if (auto o = dyn_cast<triton::gpu::LocalLoadOp>(op)) {
    const auto &md = std::get<MemDescVal>(env[o.getSrc()]);
    auto idxs = st_.mem.resolveViewIndices(md, st_.errorMsg);
    if (!idxs)
      return false;
    auto elems = st_.mem.readBuffer(md.bufId, *idxs, pathCond, st_.ub, /*checkAsyncHazard=*/true);
    setRes(0, TensorVal{getShapeVec(o.getType()), md.elemType, std::move(elems)});
    return true;
  }

  if (auto o = dyn_cast<triton::gpu::LocalStoreOp>(op)) {
    const auto &valT = std::get<TensorVal>(env[o.getSrc()]);
    const auto &md = std::get<MemDescVal>(env[o.getDst()]);
    auto idxs = st_.mem.resolveViewIndices(md, st_.errorMsg);
    if (!idxs)
      return false;
    st_.mem.writeBuffer(md.bufId, *idxs, valT.elems, pathCond, st_.ub, /*checkAsyncHazard=*/true);
    return true;
  }

  // ---- TritonNvidiaGPU Tensor Memory (TMEM) & TCGen5 MMA Ops ----
  if (auto o = dyn_cast<triton::nvidia_gpu::TMEMAllocOp>(op)) {
    auto mdTy = cast<triton::gpu::MemDescType>(o.getType());
    auto shape = getShapeVec(mdTy);
    Type ety = mdTy.getElementType();
    std::vector<Elem> initElems;
    if (o.getSrc())
      initElems = std::get<TensorVal>(env[o.getSrc()]).elems;
    int bid = st_.mem.allocBuffer(shape, ety, std::move(initElems));
    env[o.getResult()] = MemDescVal{bid, shape, shape, ety, {}, {}, {}};
    if (recordedEnv) (*recordedEnv)[o.getResult()] = env[o.getResult()];
    if (o.getToken()) {
      env[o.getToken()] = AsyncTokenVal{};
      if (recordedEnv) (*recordedEnv)[o.getToken()] = AsyncTokenVal{};
    }
    return true;
  }

  if (auto o = dyn_cast<triton::nvidia_gpu::TMEMSubSliceOp>(op)) {
    const auto &md = std::get<MemDescVal>(env[o.getSrc()]);
    MemDescVal out = md;
    out.shape = getShapeVec(o.getType());
    if (out.subviewOffsets.empty())
      out.subviewOffsets.assign(md.shape.size(), SymIdx::fromConst(0));
    int32_t dim = o.getDim();
    int32_t off = o.getOffset();
    if (dim < 0 || static_cast<size_t>(dim) >= out.subviewOffsets.size()) {
      st_.errorMsg = "tmem_subslice dim out of range";
      return false;
    }
    if (out.subviewOffsets[dim].isStatic)
      out.subviewOffsets[dim] = SymIdx::fromConst(out.subviewOffsets[dim].staticVal + off);
    else
      out.subviewOffsets[dim] = SymIdx::fromSym(out.subviewOffsets[dim].symVal.bvadd(ctx.bvVal(off, 64)));
    setRes(0, std::move(out));
    return true;
  }

  if (auto o = dyn_cast<triton::nvidia_gpu::TMEMLoadOp>(op)) {
    const auto &md = std::get<MemDescVal>(env[o.getSrc()]);
    auto idxs = st_.mem.resolveViewIndices(md, st_.errorMsg);
    if (!idxs)
      return false;
    auto elems = st_.mem.readBuffer(md.bufId, *idxs, pathCond, st_.ub, /*checkAsyncHazard=*/false);
    TensorVal out{getShapeVec(o.getResult().getType()), md.elemType, std::move(elems)};
    if (o.getRed()) {
      int64_t M = out.shape[0];
      int64_t N = out.shape[1];
      bool isMin = (o.getRedOp() && *o.getRedOp() == triton::nvidia_gpu::TMEMLoadReduceModifier::MIN);
      bool doAbs = o.getAbs().value_or(false);
      bool propNaN = o.getNaN().value_or(false);
      TensorVal redOut{getShapeVec(o.getRed().getType()), md.elemType, {}};
      redOut.elems.reserve(static_cast<size_t>(M));
      std::unordered_map<std::vector<Z3_ast>, Elem, AstVecHash> rowCache;
      std::vector<Z3_ast> rowKey;
      if (M > 1)
        rowKey.reserve(static_cast<size_t>(2 * N));
      for (int64_t m = 0; m < M; ++m) {
        if (M > 1) {
          rowKey.clear();
          for (int64_t n = 0; n < N; ++n) {
            const Elem &e = out.elems[static_cast<size_t>(m * N + n)];
            rowKey.push_back(e.val.raw());
            rowKey.push_back(e.np.raw());
          }
          auto it = rowCache.find(rowKey);
          if (it != rowCache.end()) {
            redOut.elems.push_back(it->second);
            continue;
          }
        }
        auto prep = [&](const Elem &e) -> Elem {
          return Elem{doAbs ? e.val.fpAbs() : e.val, e.np};
        };
        Elem acc = prep(out.elems[static_cast<size_t>(m * N)]);
        for (int64_t n = 1; n < N; ++n) {
          Elem cur = prep(out.elems[static_cast<size_t>(m * N + n)]);
          Z3Expr cmp = isMin ? cur.val.fpLt(acc.val) : cur.val.fpGt(acc.val);
          Z3Expr nv = propNaN
                          ? ctx.ite(acc.val.fpIsNaN().lor(cur.val.fpIsNaN()),
                                    ctx.fpNaN(acc.val.sort()),
                                    ctx.ite(cmp, cur.val, acc.val))
                          : ctx.ite(acc.val.fpIsNaN(), cur.val,
                                    ctx.ite(cur.val.fpIsNaN(), acc.val,
                                            ctx.ite(cmp, cur.val, acc.val)));
          acc = Elem{nv, acc.np.land(cur.np)};
        }
        if (M > 1)
          rowCache.emplace(rowKey, acc);
        redOut.elems.push_back(acc);
      }
      env[o.getRed()] = std::move(redOut);
      if (recordedEnv) (*recordedEnv)[o.getRed()] = env[o.getRed()];
    }
    env[o.getResult()] = std::move(out);
    if (recordedEnv) (*recordedEnv)[o.getResult()] = env[o.getResult()];
    if (o.getToken()) {
      env[o.getToken()] = AsyncTokenVal{};
      if (recordedEnv) (*recordedEnv)[o.getToken()] = AsyncTokenVal{};
    }
    return true;
  }

  if (auto o = dyn_cast<triton::nvidia_gpu::TMEMStoreOp>(op)) {
    const auto &valT = std::get<TensorVal>(env[o.getSrc()]);
    const auto &md = std::get<MemDescVal>(env[o.getDst()]);
    const Elem &pe = std::get<TensorVal>(env[o.getPred()]).elems[0];
    st_.addUB(pathCond.land(pe.np.lnot()));
    Z3Expr active = pathCond.land(pe.val.eq(ctx.bvVal(1, 1)));
    auto idxs = st_.mem.resolveViewIndices(md, st_.errorMsg);
    if (!idxs)
      return false;
    st_.mem.writeBuffer(md.bufId, *idxs, valT.elems, active, st_.ub, /*checkAsyncHazard=*/false);
    if (o.getToken()) {
      env[o.getToken()] = AsyncTokenVal{};
      if (recordedEnv) (*recordedEnv)[o.getToken()] = AsyncTokenVal{};
    }
    return true;
  }

  if (auto o = dyn_cast<triton::nvidia_gpu::TCGen5MMAOp>(op)) {
    const auto &mdA = std::get<MemDescVal>(env[o.getA()]);
    const auto &mdB = std::get<MemDescVal>(env[o.getB()]);
    const auto &mdD = std::get<MemDescVal>(env[o.getD()]);
    const Elem &predE = std::get<TensorVal>(env[o.getPred()]).elems[0];
    const Elem &useDE = std::get<TensorVal>(env[o.getUseD()]).elems[0];
    st_.addUB(pathCond.land(predE.np.lnot()));
    Z3Expr active = pathCond.land(predE.val.eq(ctx.bvVal(1, 1)));
    st_.addUB(active.land(useDE.np.lnot()));
    Z3Expr useDBool = useDE.val.eq(ctx.bvVal(1, 1));

    auto idxA = st_.mem.resolveViewIndices(mdA, st_.errorMsg);
    auto idxB = st_.mem.resolveViewIndices(mdB, st_.errorMsg);
    auto idxD = st_.mem.resolveViewIndices(mdD, st_.errorMsg);
    if (!idxA || !idxB || !idxD)
      return false;

    auto elemsA = st_.mem.readBuffer(mdA.bufId, *idxA, active, st_.ub, /*checkAsyncHazard=*/false);
    auto elemsB = st_.mem.readBuffer(mdB.bufId, *idxB, active, st_.ub, /*checkAsyncHazard=*/false);
    auto elemsD = st_.mem.readBuffer(mdD.bufId, *idxD, active, st_.ub, /*checkAsyncHazard=*/false);

    int64_t M = mdA.shape[0], K = mdA.shape[1], N = mdB.shape[1];
    bool isFP = isa<FloatType>(mdD.elemType);
    bool isUnsigned = o.getIsUnsigned();

    // Check if A rows are identical and B cols are identical (exact zero-approximation CSE!)
    bool aUniformRows = true;
    for (int64_t m = 1; m < M && aUniformRows; ++m)
      for (int64_t k = 0; k < K; ++k)
        if (elemsA[m * K + k].val.raw() != elemsA[k].val.raw() ||
            elemsA[m * K + k].np.raw() != elemsA[k].np.raw()) {
          aUniformRows = false;
          break;
        }
    bool bUniformCols = true;
    for (int64_t k = 0; k < K && bUniformCols; ++k)
      for (int64_t n = 1; n < N; ++n)
        if (elemsB[k * N + n].val.raw() != elemsB[k * N].val.raw() ||
            elemsB[k * N + n].np.raw() != elemsB[k * N].np.raw()) {
          bUniformCols = false;
          break;
        }

    if (!(aUniformRows && bUniformCols) && M * N * K > 2048) {
      st_.approxs.push_back("tc_gen5_mma_large");
      if (o.getToken()) {
        env[o.getToken()] = AsyncTokenVal{};
        if (recordedEnv) (*recordedEnv)[o.getToken()] = AsyncTokenVal{};
      }
      return true;
    }

    auto computeDot = [&](int64_t m, int64_t n) -> Elem {
      if (isFP) {
        Z3Sort s = elemsD[0].val.sort();
        Elem acc{ctx.fpZero(s, false), ctx.boolVal(true)};
        for (int64_t k = 0; k < K; ++k) {
          const Elem &ea = elemsA[static_cast<size_t>(m * K + k)];
          const Elem &eb = elemsB[static_cast<size_t>(k * N + n)];
          Z3Expr va = (ea.val.sort() == s) ? ea.val : ctx.fpToFP(ctx.rne(), ea.val, s);
          Z3Expr vb = (eb.val.sort() == s) ? eb.val : ctx.fpToFP(ctx.rne(), eb.val, s);
          Z3Expr prod = ctx.fpMul(ctx.rne(), va, vb);
          acc = (k == 0) ? Elem{prod, ea.np.land(eb.np)}
                         : Elem{ctx.fpAdd(ctx.rne(), acc.val, prod), acc.np.land(ea.np).land(eb.np)};
        }
        return acc;
      } else {
        unsigned bw = elemsD[0].val.bvSize();
        Elem acc{ctx.bvVal(0, bw), ctx.boolVal(true)};
        for (int64_t k = 0; k < K; ++k) {
          const Elem &ea = elemsA[static_cast<size_t>(m * K + k)];
          const Elem &eb = elemsB[static_cast<size_t>(k * N + n)];
          Z3Expr va = (ea.val.bvSize() < bw)
                          ? (isUnsigned ? ea.val.zext(bw - ea.val.bvSize()) : ea.val.sext(bw - ea.val.bvSize()))
                          : ea.val;
          Z3Expr vb = (eb.val.bvSize() < bw)
                          ? (isUnsigned ? eb.val.zext(bw - eb.val.bvSize()) : eb.val.sext(bw - eb.val.bvSize()))
                          : eb.val;
          acc = Elem{acc.val.bvadd(va.bvmul(vb)), acc.np.land(ea.np).land(eb.np)};
        }
        return acc;
      }
    };

    std::optional<Elem> sharedProd;
    if (aUniformRows && bUniformCols)
      sharedProd = computeDot(0, 0);

    std::vector<Elem> newElems;
    newElems.reserve(static_cast<size_t>(M * N));
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t n = 0; n < N; ++n) {
        size_t flat = static_cast<size_t>(m * N + n);
        Elem prod = sharedProd ? *sharedProd : computeDot(m, n);
        const Elem &ed = elemsD[flat];
        Elem withD = isFP ? Elem{ctx.fpAdd(ctx.rne(), ed.val, prod.val), ed.np.land(prod.np)}
                          : Elem{ed.val.bvadd(prod.val), ed.np.land(prod.np)};
        newElems.push_back(iteElem(ctx, useDBool, withD, prod));
      }
    }
    st_.mem.writeBuffer(mdD.bufId, *idxD, newElems, active, st_.ub, /*checkAsyncHazard=*/false);
    if (o.getToken()) {
      env[o.getToken()] = AsyncTokenVal{};
      if (recordedEnv) (*recordedEnv)[o.getToken()] = AsyncTokenVal{};
    }
    return true;
  }

  if (auto o = dyn_cast<triton::gpu::MemDescIndexOp>(op)) {
    const auto &md = std::get<MemDescVal>(env[o.getSrc()]);
    const auto &idxT = std::get<TensorVal>(env[o.getIndex()]);
    const Elem &ie = idxT.elems[0];
    st_.addUB(pathCond.land(ie.np.lnot()));
    MemDescVal out = md;
    out.shape = getShapeVec(o.getType());
    Z3Expr iv = ie.val;
    if (iv.bvSize() < 64) iv = iv.zext(64 - iv.bvSize());
    out.prefixIndices.push_back(SymIdx::fromSym(iv));
    setRes(0, std::move(out));
    return true;
  }

  if (auto o = dyn_cast<triton::gpu::MemDescSubsliceOp>(op)) {
    const auto &md = std::get<MemDescVal>(env[o.getSrc()]);
    MemDescVal out = md;
    out.shape = getShapeVec(o.getType());
    out.subviewOffsets.clear();
    for (int32_t off : o.getOffsets())
      out.subviewOffsets.push_back(SymIdx::fromConst(off));
    setRes(0, std::move(out));
    return true;
  }

  if (auto o = dyn_cast<triton::gpu::MemDescTransOp>(op)) {
    const auto &md = std::get<MemDescVal>(env[o.getSrc()]);
    MemDescVal out = md;
    out.shape = getShapeVec(o.getType());
    out.perm.assign(o.getOrder().begin(), o.getOrder().end());
    setRes(0, std::move(out));
    return true;
  }

  if (auto o = dyn_cast<triton::gpu::AsyncCopyGlobalToLocalOp>(op)) {
    const auto &ptrT = std::get<TensorVal>(env[o.getSrc()]);
    const auto &md = std::get<MemDescVal>(env[o.getResult()]);
    const TensorVal *maskT = o.getMask() ? &std::get<TensorVal>(env[o.getMask()]) : nullptr;
    const TensorVal *otherT = o.getOther() ? &std::get<TensorVal>(env[o.getOther()]) : nullptr;
    auto idxs = st_.mem.resolveViewIndices(md, st_.errorMsg);
    if (!idxs)
      return false;
    unsigned nbytes = mlirScalarByteWidth(md.elemType);
    std::vector<Elem> vals;
    vals.reserve(ptrT.numel());
    for (size_t i = 0; i < ptrT.numel(); ++i) {
      const Elem &ep = ptrT.elems[i];
      Z3Expr m = ctx.boolVal(true);
      if (maskT) {
        st_.addUB(pathCond.land(maskT->elems[i].np.lnot()));
        m = maskT->elems[i].val.eq(ctx.bvVal(1, 1));
      }
      Z3Expr active = pathCond.land(m);
      st_.addUB(active.land(ep.np.lnot()));
      Elem loaded = st_.loadBytes(ep.val, nbytes, md.elemType, active);
      if (maskT) {
        Elem fb = otherT ? otherT->elems[i] : Elem{defaultScalarVal(ctx, md.elemType), ctx.boolVal(true)};
        vals.push_back(iteElem(ctx, m, loaded, fb));
      } else {
        vals.push_back(loaded);
      }
    }
    st_.mem.enqueueAsyncCopy(md.bufId, std::move(*idxs), std::move(vals), pathCond, st_.ub);
    setRes(0, AsyncTokenVal{});
    return true;
  }

  if (isa<triton::gpu::AsyncCommitGroupOp>(op)) {
    st_.mem.commitAsyncGroup();
    if (op.getNumResults() > 0)
      setRes(0, AsyncTokenVal{});
    return true;
  }

  if (auto o = dyn_cast<triton::gpu::AsyncWaitOp>(op)) {
    st_.mem.waitAsyncGroups(o.getNum());
    if (op.getNumResults() > 0)
      setRes(0, AsyncTokenVal{});
    return true;
  }

  // ---- Structured Control Flow: scf.if, scf.for, scf.while ----
  if (auto o = dyn_cast<scf::IfOp>(op)) {
    const auto &ct = std::get<TensorVal>(env[o.getCondition()]);
    const Elem &ce = ct.elems[0];
    st_.addUB(pathCond.land(ce.np.lnot()));
    Z3Expr cBool = ce.val.eq(ctx.bvVal(1, 1));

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
    if (lbS.isBVNumeral(lbU) && ubS.isBVNumeral(ubU) && stS.isBVNumeral(stU)) {
      unsigned bw = lbS.bvSize();
      auto toSigned = [&](uint64_t u) -> int64_t {
        if (bw == 64) return static_cast<int64_t>(u);
        uint64_t signBit = 1ULL << (bw - 1);
        return (u & signBit) ? static_cast<int64_t>(u | (~0ULL << bw)) : static_cast<int64_t>(u);
      };
      int64_t stepSigned = isUnsigned ? static_cast<int64_t>(stU) : toSigned(stU);
      if (stepSigned > 0) {
        uint64_t iters = 0;
        if (isUnsigned) {
          if (lbU < ubU) iters = (ubU - lbU + stU - 1) / stU;
        } else {
          int64_t lbI = toSigned(lbU), ubI = toSigned(ubU);
          if (lbI < ubI) iters = static_cast<uint64_t>((ubI - lbI + stepSigned - 1) / stepSigned);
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
    for (unsigned i = 0; i < o.getNumResults() && i < finalVals.size(); ++i)
      setRes(i, finalVals[i]);
    return true;
  }

  st_.errorMsg = "Unsupported op: " + op.getName().getStringRef().str();
  return false;
}

} // namespace veriton
