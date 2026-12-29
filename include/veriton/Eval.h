#pragma once

// Zero-Z3 Concrete MLIR Evaluator for Triton.
// Executes MLIR ops using native CPU integers, llvm::APFloat (exact IEEE-754
// f16/bf16/f32/f64/f8e5m2), and concrete byte maps.

#include "veriton/Common.h"

#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace veriton {

struct CElem {
  bool poison = false;
  uint64_t bits = 0;    // raw bit pattern (unsigned masked for int/ptr, IEEE bits for fp)
  bool anyZero = false; // true => FP zero may take either sign (fastmath<nsz>)
};

struct CTensor {
  llvm::SmallVector<int64_t, 4> shape;
  mlir::Type elemTy;
  std::vector<CElem> elems;
};

struct CMemDesc {
  int bufId = -1;
  llvm::SmallVector<int64_t, 4> shape;
  llvm::SmallVector<int64_t, 4> baseShape;
  mlir::Type elemTy;
  std::vector<int64_t> prefix;
  std::vector<int64_t> offsets;
  std::vector<int32_t> perm;
  bool poison = false;
};

struct CBufferDesc {
  CElem base;
  CElem numRecords;
  mlir::Type elemTy;
};

struct CTensorDesc {
  CElem base;
  std::vector<CElem> shape;
  std::vector<CElem> strides;
  llvm::SmallVector<int64_t, 4> blockShape;
  mlir::Type elemTy;
  bool padNaN = false;
  bool padPoison = false;
};

struct CToken {};

using CVal = std::variant<CTensor, CMemDesc, CBufferDesc, CToken, CTensorDesc>;

struct CSharedBuf {
  llvm::SmallVector<int64_t, 4> shape;
  mlir::Type elemTy;
  std::vector<CElem> elems;
  bool alive = true;
};

struct CPendingAsync {
  int bufId = -1;
  std::vector<int64_t> idxs;
  std::vector<CElem> vals;
};

struct CVolEvent {
  uint64_t addr = 0;
  unsigned nbytes = 0;
  bool operator==(const CVolEvent &o) const { return addr == o.addr && nbytes == o.nbytes; }
  bool operator!=(const CVolEvent &o) const { return !(*this == o); }
};

struct EvalState {
  unsigned maxUnroll = 8;
  unsigned callDepth = 0;
  bool ub = false;
  std::string ubReason;
  bool boundHit = false;
  bool approxHit = false;
  std::string err;

  std::unordered_map<uint64_t, std::pair<bool, uint8_t>> mem; // addr -> (poison, byte)
  std::set<uint64_t> readAddrs;
  std::set<uint64_t> writeAddrs;
  std::vector<CVolEvent> volEvents;
  std::map<int, CSharedBuf> smem;
  int nextBuf = 0;
  std::vector<CPendingAsync> curAsync;
  std::vector<std::vector<CPendingAsync>> pendingAsync;
  uint32_t progId[3] = {0, 0, 0};
  uint32_t numProgs[3] = {1, 1, 1};

  static uint8_t initByte(uint64_t a);
  void setUB(const std::string &why);
  CElem loadBytes(uint64_t addr, unsigned nb, mlir::Type ety);
  CElem loadVolatileBytes(uint64_t addr, unsigned nb, mlir::Type ety);
  void storeBytes(uint64_t addr, const CElem &e, mlir::Type ety);
  bool hasPendingWrite(int bid) const;
  bool hasPendingWrite(int bid, llvm::ArrayRef<int64_t> idxs) const;
};

bool isSupportedEvalType(mlir::Type ty);
bool elemEqual(const CElem &a, const CElem &b, mlir::Type ty);
bool elemRefines(const CElem &src, const CElem &tgt, mlir::Type ty);
std::string fmtEvalElem(const CElem &e, mlir::Type ty);
std::optional<CTensor> parseArgTensor(const std::string &raw, mlir::Type ty,
                                      std::string *errOut = nullptr);
void checkConcreteArgHintsUB(const CTensor &tv, mlir::DictionaryAttr attrs, EvalState &st,
                             llvm::StringRef role = "callee", bool isEntryPrecond = false);
std::vector<std::string> getSupportedEvalOps();

// Fast concrete pre-check for translation validation: probes a few deterministic
// inputs without Z3 to refute obvious miscompiles in <1ms. Always bails out
// conservatively on unsupported ops/types, arg hints, unroll bounds, or src UB.
struct ConcreteRefutation {
  bool found = false;
  std::string reason;
  std::map<std::string, std::string> counterexample;
  double elapsedSec = 0.0;
};

ConcreteRefutation tryConcretePrecheck(mlir::Operation *srcFunc, mlir::Operation *tgtFunc,
                                       unsigned srcUnroll, unsigned tgtUnroll,
                                       bool checkMemory = true, bool cexFull = false);

class ConcreteExec {
  friend struct EvalContext;

public:
  explicit ConcreteExec(EvalState &st) : st_(st) {}

  bool execFunc(mlir::Operation *fn, const std::vector<CVal> &args, std::vector<CVal> &rets,
                std::vector<std::pair<mlir::Value, CVal>> *rec = nullptr);

  bool execRegion(mlir::Region &reg, llvm::DenseMap<mlir::Value, CVal> initEnv,
                  std::vector<CVal> &rets,
                  std::vector<std::pair<mlir::Value, CVal>> *rec = nullptr);

private:
  bool execBlock(mlir::Block &blk, llvm::DenseMap<mlir::Value, CVal> &env,
                 std::vector<CVal> &yielded, std::vector<std::pair<mlir::Value, CVal>> *rec);

  bool execOp(mlir::Operation &op, llvm::DenseMap<mlir::Value, CVal> &env,
              std::vector<std::pair<mlir::Value, CVal>> *rec);

  bool execStructuredControlFlow(mlir::Operation &op, llvm::DenseMap<mlir::Value, CVal> &env,
                                 std::vector<std::pair<mlir::Value, CVal>> *rec);

  EvalState &st_;
};

} // namespace veriton
