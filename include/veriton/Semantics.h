#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "veriton/Common.h"
#include "veriton/Memory.h"
#include "veriton/Z3Wrap.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace veriton {

struct TensorVal {
  llvm::SmallVector<int64_t, 4> shape;
  mlir::Type elemType;
  std::vector<Elem> elems;

  size_t numel() const { return elems.size(); }
  bool isScalar() const { return shape.empty(); }
};

using SymVal = std::variant<TensorVal, MemDescVal, AsyncTokenVal, BufferDescVal, TensorDescVal>;

struct RecordedVal {
  mlir::Value val;
  SymVal sym;
  Z3Expr reachCond;
};

struct SymStateSnapshot {
  MemorySnapshot mem;
  Z3Expr ub;
  Z3Expr hitUnrollBound;
};

struct SharedEnv {
  Z3Ctx &ctx;
  GlobalMemEnv mem;
  Z3Expr progId[3];
  Z3Expr numProgs[3];
  std::map<std::string, Z3_func_decl> ufns;

  explicit SharedEnv(Z3Ctx &c, const GlobalMemConfig &memCfg = {});
  ~SharedEnv();
  SharedEnv(const SharedEnv &) = delete;
  SharedEnv &operator=(const SharedEnv &) = delete;
  Z3_func_decl getUF(const std::string &name, const std::vector<Z3Sort> &dom, const Z3Sort &rng);
};

class SymState {
public:
  SymState(SharedEnv &shared, unsigned maxUnroll, std::string prefix);

  Z3Ctx &ctx() { return shared_.ctx; }
  SharedEnv &shared() { return shared_; }

  void addUB(const Z3Expr &cond);
  void addApprox(llvm::StringRef tag) {
    for (const auto &existing : approxs)
      if (existing == tag)
        return;
    approxs.emplace_back(tag.str());
  }
  void addHitUnrollBound(const Z3Expr &cond) {
    if (cond.isFalse() || ub.isTrue())
      return;
    Z3Expr live = ub.isFalse() ? cond : cond.land(ub.lnot());
    if (!live.isFalse())
      hitUnrollBound = live.isTrue() ? shared_.ctx.boolVal(true) : hitUnrollBound.lor(live);
  }
  Z3Expr guardActive(const Z3Expr &active) const {
    if (active.isFalse() || hitUnrollBound.isTrue())
      return shared_.ctx.boolVal(false);
    return hitUnrollBound.isFalse() ? active : active.land(hitUnrollBound.lnot());
  }
  Elem loadBytes(const Z3Expr &addr, unsigned nbytes, mlir::Type elemTy, const Z3Expr &active) {
    return mem.loadBytes(addr, nbytes, elemTy, guardActive(active), ub);
  }
  Elem loadVolatileBytes(const Z3Expr &addr, unsigned nbytes, mlir::Type elemTy,
                         const Z3Expr &active) {
    return mem.loadVolatileBytes(addr, nbytes, elemTy, guardActive(active), ub);
  }
  void storeBytes(const Z3Expr &addr, const Elem &e, mlir::Type elemTy, const Z3Expr &active) {
    Z3Expr live = guardActive(active);
    if (e.anyZero && !e.anyZero->isFalse() && !live.isFalse())
      addApprox("fastmath_nsz_sign_observable");
    mem.storeBytes(addr, e, elemTy, live, ub);
  }

  SymStateSnapshot snapshot() const;
  void restore(const SymStateSnapshot &s);
  void mergeFromIf(const Z3Expr &cond, const SymStateSnapshot &tSnap,
                   const SymStateSnapshot &fSnap);

  MemoryState mem;
  Z3Expr ub;
  Z3Expr hitUnrollBound;
  std::vector<std::string> approxs;
  std::string errorMsg;
  unsigned maxUnroll = 8;
  unsigned callDepth = 0;

private:
  SharedEnv &shared_;
  std::string prefix_;
};

TensorVal iteTensor(Z3Ctx &ctx, const Z3Expr &c, const TensorVal &a, const TensorVal &b);
std::vector<std::string> getSupportedSMTOps();

class SymbolicExecutor {
  friend struct ExecContext;

public:
  explicit SymbolicExecutor(SymState &st) : st_(st) {}

  bool execFunction(mlir::Operation *funcOp, const std::vector<SymVal> &argVals,
                    std::vector<SymVal> &outRets, std::vector<RecordedVal> *recorded = nullptr);

private:
  bool execBlockOps(mlir::Block &blk, llvm::DenseMap<mlir::Value, SymVal> &env,
                    const Z3Expr &pathCond, std::vector<SymVal> &yielded,
                    std::vector<RecordedVal> *recorded);

  bool execCFG(mlir::Region &region, mlir::Block *entry,
               llvm::DenseMap<mlir::Value, SymVal> initEnv, const Z3Expr &initPathCond,
               std::vector<SymVal> &outRets, std::vector<RecordedVal> *recorded);

  bool execStructuredControlFlow(mlir::Operation &op, llvm::DenseMap<mlir::Value, SymVal> &env,
                                 const Z3Expr &pathCond, std::vector<RecordedVal> *recorded);

  bool execOp(mlir::Operation &op, llvm::DenseMap<mlir::Value, SymVal> &env, const Z3Expr &pathCond,
              std::vector<RecordedVal> *recorded);

  std::optional<SymVal> iteSymVal(const Z3Expr &c, const SymVal &a, const SymVal &b);

  SymState &st_;
};

} // namespace veriton
