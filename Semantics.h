#pragma once

#include "Common.h"
#include "Z3Wrap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace veriton {

struct Elem {
  Z3Expr val;
  Z3Expr np; // true => non-poison, false => poison
  std::optional<Z3Expr> rawBits; // exact IEEE bitvector when known (preserves NaN payloads)
  std::optional<Z3Expr> anyZero; // bool: true => FP zero may take either sign (fastmath<nsz>)
};

struct TensorVal {
  llvm::SmallVector<int64_t, 4> shape;
  mlir::Type elemType;
  std::vector<Elem> elems;

  size_t numel() const { return elems.size(); }
  bool isScalar() const { return shape.empty(); }
};

// Index component in a MemDesc view: either static int64_t or symbolic Z3 BitVec(64)
struct SymIdx {
  bool isStatic = true;
  int64_t staticVal = 0;
  Z3Expr symVal;

  static SymIdx fromConst(int64_t v) { return SymIdx{true, v, {}}; }
  static SymIdx fromSym(Z3Expr e) {
    Z3Expr s = e.simplify();
    uint64_t u = 0;
    if (s.isBVNumeral(u))
      return fromConst(static_cast<int64_t>(u));
    return SymIdx{false, 0, s};
  }
};

struct MemDescVal {
  int bufId = -1;
  llvm::SmallVector<int64_t, 4> shape;
  llvm::SmallVector<int64_t, 4> baseShape;
  mlir::Type elemType;
  std::vector<SymIdx> prefixIndices;
  std::vector<SymIdx> subviewOffsets;
  std::vector<int32_t> perm; // non-empty if transposed
};

struct AsyncTokenVal {};

struct BufferDescVal {
  Elem base;
  Elem numRecords;
  mlir::Type elemType;
};

using SymVal = std::variant<TensorVal, MemDescVal, AsyncTokenVal, BufferDescVal>;

struct SharedBuffer {
  int bufId = -1;
  llvm::SmallVector<int64_t, 4> shape;
  mlir::Type elemType;
  std::vector<Elem> elems;
  Z3Expr alive;
};

struct PendingAsyncCopy {
  int bufId = -1;
  std::vector<SymIdx> flatIndices;
  std::vector<Elem> values;
  Z3Expr pathCond;
};

struct WrittenRange {
  Z3Expr addr;
  unsigned nbytes;
  Z3Expr active;
};

struct SymStateSnapshot {
  Z3Expr mem;
  Z3Expr memNp;
  Z3Expr ub;
  Z3Expr hitUnrollBound;
  std::map<int, SharedBuffer> smem;
  std::vector<PendingAsyncCopy> curAsyncGroup;
  std::vector<std::vector<PendingAsyncCopy>> pendingAsyncGroups;
};

struct SharedEnv {
  Z3Ctx &ctx;
  Z3Expr initMem;
  Z3Expr initMemNp;
  Z3Expr validRead;
  Z3Expr validWrite;
  Z3Expr progId[3];
  Z3Expr numProgs[3];
  std::map<std::string, Z3_func_decl> ufns;

  explicit SharedEnv(Z3Ctx &c, bool allowPoisonInput = true);
  Z3_func_decl getUF(const std::string &name, const std::vector<Z3Sort> &dom, const Z3Sort &rng);
};

class SymState {
public:
  SymState(SharedEnv &shared, unsigned maxUnroll, std::string prefix);

  Z3Ctx &ctx() { return shared_.ctx; }
  SharedEnv &shared() { return shared_; }

  void addUB(const Z3Expr &cond);
  Elem loadBytes(const Z3Expr &addr, unsigned nbytes, mlir::Type elemTy, const Z3Expr &active);
  void storeBytes(const Z3Expr &addr, const Elem &e, mlir::Type elemTy, const Z3Expr &active);

  SymStateSnapshot snapshot() const;
  void restore(const SymStateSnapshot &s);
  void mergeFromIf(const Z3Expr &cond, const SymStateSnapshot &tSnap, const SymStateSnapshot &fSnap);

  void applyAsyncCopy(const PendingAsyncCopy &copy);
  Z3Expr hasPendingWriteTo(int bufId, const Z3Expr &pathCond) const;

  Z3Expr mem;
  Z3Expr memNp;
  Z3Expr ub;
  Z3Expr hitUnrollBound;
  std::vector<std::string> approxs;
  std::string errorMsg;

  std::map<int, SharedBuffer> smem;
  int nextBufId = 0;
  std::vector<PendingAsyncCopy> curAsyncGroup;
  std::vector<std::vector<PendingAsyncCopy>> pendingAsyncGroups;
  std::vector<WrittenRange> writtenAddrs;
  unsigned maxUnroll = 8;

private:
  SharedEnv &shared_;
  std::string prefix_;
};

// Utility helpers
std::optional<Z3Sort> mlirScalarToZ3Sort(Z3Ctx &ctx, mlir::Type ty);
Z3Expr defaultScalarVal(Z3Ctx &ctx, mlir::Type ty);
Z3Expr elemToBV(Z3Ctx &ctx, const Elem &e);
Z3Expr elemAnyZero(Z3Ctx &ctx, const Elem &e);
Elem iteElem(Z3Ctx &ctx, const Z3Expr &c, const Elem &a, const Elem &b);
TensorVal iteTensor(Z3Ctx &ctx, const Z3Expr &c, const TensorVal &a, const TensorVal &b);

class SymbolicExecutor {
public:
  explicit SymbolicExecutor(SymState &st) : st_(st) {}

  bool execFunction(mlir::Operation *funcOp,
                    const std::vector<SymVal> &argVals,
                    std::vector<SymVal> &outRets,
                    llvm::DenseMap<mlir::Value, SymVal> *recordedEnv = nullptr);

private:
  bool execBlockOps(mlir::Block &blk,
                    llvm::DenseMap<mlir::Value, SymVal> &env,
                    const Z3Expr &pathCond,
                    std::vector<SymVal> &yielded,
                    llvm::DenseMap<mlir::Value, SymVal> *recordedEnv);

  bool execCFG(mlir::Region &region,
               mlir::Block *blk,
               llvm::DenseMap<mlir::Value, SymVal> env,
               const Z3Expr &pathCond,
               std::vector<SymVal> &outRets,
               unsigned depth,
               llvm::DenseMap<mlir::Value, SymVal> *recordedEnv);

  bool execOp(mlir::Operation &op,
              llvm::DenseMap<mlir::Value, SymVal> &env,
              const Z3Expr &pathCond,
              llvm::DenseMap<mlir::Value, SymVal> *recordedEnv);

  std::optional<SymVal> iteSymVal(const Z3Expr &c, const SymVal &a, const SymVal &b);
  std::optional<std::vector<SymIdx>> resolveMemDescIndices(const MemDescVal &md);

  SymState &st_;
};

} // namespace veriton
