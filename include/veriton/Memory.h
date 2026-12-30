#pragma once

#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "veriton/Common.h"
#include "veriton/Z3Wrap.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace veriton {

//===----------------------------------------------------------------------===//
// Symbolic Scalar & Index Primitives
//===----------------------------------------------------------------------===//

struct Elem {
  Z3Expr val;
  Z3Expr np;                     // true => non-poison, false => poison
  std::optional<Z3Expr> rawBits; // exact IEEE bitvector when known (preserves NaN payloads)
  std::optional<Z3Expr> anyZero; // bool: true => FP zero may take either sign (fastmath<nsz>)
};

inline bool sameElem(const Elem &a, const Elem &b) {
  return a.val.raw() == b.val.raw() && a.np.raw() == b.np.raw() &&
         ((!a.rawBits && !b.rawBits) ||
          (a.rawBits && b.rawBits && a.rawBits->raw() == b.rawBits->raw())) &&
         ((!a.anyZero && !b.anyZero) ||
          (a.anyZero && b.anyZero && a.anyZero->raw() == b.anyZero->raw()));
}

// Index component in a MemDesc view: either static int64_t or symbolic Z3 BitVec(64)
struct SymIdx {
  bool isStatic = true;
  int64_t staticVal = 0;
  Z3Expr symVal;
  // Optional strided dynamic decomposition for fast SMEM indexing:
  // flatIdx == stridedBase + dynIdx * stridedStride for k in [0, stridedCount).
  bool nonWrapping = false;
  bool isStrided = false;
  int64_t stridedBase = 0;
  int64_t stridedStride = 0;
  int64_t stridedCount = 0;
  Z3Expr stridedDynIdx;

  static SymIdx fromConst(int64_t v) { return SymIdx{true, v, {}, true}; }
  static SymIdx fromSym(Z3Expr e, bool nonWrap = false) {
    Z3Expr s = e.simplify();
    uint64_t u = 0;
    if (s.isBVNumeral(u))
      return fromConst(static_cast<int64_t>(u));
    SymIdx idx;
    idx.isStatic = false;
    idx.symVal = std::move(s);
    idx.nonWrapping = nonWrap;
    return idx;
  }
};

std::optional<Z3Sort> mlirScalarToZ3Sort(Z3Ctx &ctx, mlir::Type ty, unsigned ptrBits = 64);
Z3Expr defaultScalarVal(Z3Ctx &ctx, mlir::Type ty, unsigned ptrBits = 64);
Z3Expr elemToBV(Z3Ctx &ctx, const Elem &e);
Z3Expr elemAnyZero(Z3Ctx &ctx, const Elem &e);
Elem iteElem(Z3Ctx &ctx, const Z3Expr &c, const Elem &a, const Elem &b);

//===----------------------------------------------------------------------===//
// Triton Multi-Space Memory Model (Global, SMEM/TMEM, Async Copy Queue)
//===----------------------------------------------------------------------===//

struct MemDescVal {
  int bufId = -1;
  llvm::SmallVector<int64_t, 4> shape;
  llvm::SmallVector<int64_t, 4> baseShape;
  mlir::Type elemType;
  std::vector<SymIdx> prefixIndices;
  std::vector<SymIdx> subviewOffsets;
  std::vector<int32_t> perm; // non-empty if transposed
  std::optional<Z3Expr> np;  // absent => always non-poison; false => poison view
};

struct AsyncTokenVal {};

struct BufferDescVal {
  Elem base;
  Elem numRecords;
  mlir::Type elemType;
};

struct TensorDescVal {
  Elem base;
  std::vector<Elem> shape;   // i32 parent tensor dimensions
  std::vector<Elem> strides; // i64 element strides
  llvm::SmallVector<int64_t, 4> blockShape;
  mlir::Type elemType;
  Z3Expr padNaN; // Bool: true => PAD_NAN, false => PAD_ZERO
};

struct SharedBuffer {
  int bufId = -1;
  llvm::SmallVector<int64_t, 4> shape;
  mlir::Type elemType;
  size_t numElems = 0;
  std::vector<Elem> elems; // used while !useArray
  bool useArray = false;   // lazily promoted to compact Array(bvK, ...) on large dynamic access
  unsigned idxBits = 1;
  Z3Expr valArr;
  Z3Expr npArr;
  std::optional<Z3Expr> rawBitsArr;
  std::optional<Z3Expr> anyZeroArr;
  Z3Expr alive;
};

struct PendingAsyncCopy {
  int bufId = -1;
  MemDescVal dstView;
  std::vector<SymIdx> flatIndices;
  std::vector<Elem> values;
  Z3Expr pathCond;
};

struct WrittenRange {
  Z3Expr baseSlot;
  unsigned nSlots;
  Z3Expr active;
};

struct SlotStoreEntry {
  Z3Expr slot;
  Z3_ast baseAst;
  uint64_t constOff;
  bool isConstSlot;
  uint64_t constSlotVal;
  Z3Expr val;
  Z3Expr np;
  Z3Expr active;
};

struct VolatileEvent {
  Z3Expr active;
  Z3Expr addr;
  unsigned nbytes;
};

struct GlobalMemConfig {
  bool allowPoisonInput = true;
  unsigned granularity = 1;   // power of 2 in {1, 2, 4, 8} bytes per global memory slot
  unsigned ptrBits = 64;      // compact address bitwidth in [12, 64] for non-escaping pointers
  bool trackFPRawBits = true; // true iff any op observes exact FP bit patterns (bitcast / FP store)
};

// Statically analyze functions to pick the largest sound power-of-two global
// memory slot granularity (1, 2, 4, or 8 bytes) and smallest sound pointer
// bitwidth when pointers do not escape.
GlobalMemConfig analyzeGlobalMem(llvm::ArrayRef<mlir::Operation *> funcs, bool allowPoisonInput,
                                 unsigned maxUnroll = 8, bool hasPinnedPtrArg = false);

// Shared initial global memory state and slot-level read/write permissions.
// Shared between src and tgt during translation validation.
struct GlobalMemEnv {
  Z3Ctx &ctx;
  unsigned granularity = 1; // bytes per memory slot (1, 2, 4, or 8)
  unsigned granShift = 0;   // log2(granularity)
  unsigned ptrBits = 64;    // bitwidth of !tt.ptr<...> values in this context
  bool allowPoisonInput = true;
  bool initMemNpAllTrue = false;
  bool trackFPRawBits = true;
  Z3Expr initMem;    // Array(bv(ptrBits - granShift), bv(8 * granularity))
  Z3Expr initMemNp;  // Array(bv(ptrBits - granShift), bool)
  Z3Expr validRead;  // Array(bv(ptrBits - granShift), bool)
  Z3Expr validWrite; // Array(bv(ptrBits - granShift), bool)
  std::map<unsigned, std::pair<Z3Expr, Z3Expr>> volatileReadArrs;

  explicit GlobalMemEnv(Z3Ctx &c, const GlobalMemConfig &cfg = {});
  Elem getVolatileRead(const Z3Expr &seqIdx, mlir::Type elemTy);
};

struct MemorySnapshot {
  Z3Expr mem;
  Z3Expr memNp;
  bool memNpAllTrue = false;
  std::map<int, SharedBuffer> smem;
  std::vector<PendingAsyncCopy> curAsyncGroup;
  std::vector<std::vector<PendingAsyncCopy>> pendingAsyncGroups;
  std::vector<SlotStoreEntry> recentStores;
  bool memHistoryComplete = true;
};

struct MemoryRefinementQuery {
  bool hasWrites = false;
  Z3Expr mismatchCond;
  Z3Expr probeAddr;
  Z3Expr srcByte;
  Z3Expr tgtByte;
  Z3Expr tgtNp;
};

// Per-execution memory state encapsulating:
//   1. Global flat 64-bit little-endian byte-addressed memory (with per-byte poison)
//   2. Disjoint logical SMEM/TMEM buffers with view indexing and UAF/double-free liveness
//   3. Asynchronous global-to-SMEM copy queue (cp.async commit/wait & in-flight hazard detection)
class MemoryState {
public:
  explicit MemoryState(GlobalMemEnv &env);

  Z3Ctx &ctx() const { return env_.ctx; }
  unsigned ptrBits() const { return env_.ptrBits; }

  // ---- Global flat byte-addressed memory ----
  Elem loadBytes(const Z3Expr &addr, unsigned nbytes, mlir::Type elemTy, const Z3Expr &active,
                 Z3Expr &ubOut);
  Elem loadVolatileBytes(const Z3Expr &addr, unsigned nbytes, mlir::Type elemTy,
                         const Z3Expr &active, Z3Expr &ubOut);
  void storeBytes(const Z3Expr &addr, const Elem &e, mlir::Type elemTy, const Z3Expr &active,
                  Z3Expr &ubOut);

  bool identicalGlobalTo(const MemoryState &other) const {
    return mem_.raw() == other.mem_.raw() && memNpAllTrue_ == other.memNpAllTrue_ &&
           (memNpAllTrue_ || memNp_.raw() == other.memNp_.raw());
  }
  MemoryRefinementQuery buildGlobalRefinementMismatch(const MemoryState &tgt) const;
  Z3Expr buildVolatileMismatch(const MemoryState &tgt) const;

  // ---- Disjoint logical SMEM / TMEM buffers & MemDesc views ----
  int allocBuffer(llvm::ArrayRef<int64_t> shape, mlir::Type elemTy, std::vector<Elem> initElems);
  void deallocBuffer(int bufId, const Z3Expr &active, Z3Expr &ubOut, bool checkAsyncHazard = true);

  std::optional<std::vector<SymIdx>> resolveViewIndices(const MemDescVal &md,
                                                        std::string &errOut) const;
  std::vector<Elem> readBuffer(int bufId, const std::vector<SymIdx> &flatIdxs, const Z3Expr &active,
                               Z3Expr &ubOut, const MemDescVal *asyncHazardView = nullptr) const;
  void writeBuffer(int bufId, const std::vector<SymIdx> &flatIdxs, const std::vector<Elem> &vals,
                   const Z3Expr &active, Z3Expr &ubOut,
                   const MemDescVal *asyncHazardView = nullptr);

  // ---- Asynchronous global-to-SMEM copy queue ----
  void enqueueAsyncCopy(const MemDescVal &dstView, std::vector<SymIdx> flatIdxs,
                        std::vector<Elem> vals, const Z3Expr &pathCond, Z3Expr &ubOut);
  void commitAsyncGroup();
  void waitAsyncGroups(int32_t keepNum);
  Z3Expr hasPendingWriteTo(int bufId, const Z3Expr &pathCond) const;
  Z3Expr hasPendingWriteTo(const MemDescVal &md, const Z3Expr &pathCond,
                           const std::vector<SymIdx> *accessFlatIdxs = nullptr) const;

  // ---- Control-flow snapshot / restore / conditional merge ----
  MemorySnapshot snapshot() const;
  void restore(const MemorySnapshot &s);
  void mergeFromIf(const Z3Expr &cond, const MemorySnapshot &tSnap, const MemorySnapshot &fSnap);

private:
  static void recordUB(Z3Ctx &c, Z3Expr &ubOut, const Z3Expr &cond);
  void applyAsyncCopy(const PendingAsyncCopy &copy);
  SharedBuffer mergeSharedBuffer(const Z3Expr &cond, const SharedBuffer &tb,
                                 const SharedBuffer &fb) const;

  GlobalMemEnv &env_;
  Z3Expr mem_;
  Z3Expr memNp_;
  bool memNpAllTrue_ = false;
  mutable std::map<int, SharedBuffer> smem_;
  int nextBufId_ = 0;
  std::vector<PendingAsyncCopy> curAsyncGroup_;
  std::vector<std::vector<PendingAsyncCopy>> pendingAsyncGroups_;
  std::vector<WrittenRange> writtenAddrs_;
  std::vector<VolatileEvent> volatileEvents_;
  Z3Expr activeVolCount_;
  bool allPriorVolTrue_ = true;
  std::vector<SlotStoreEntry> recentStores_;
  bool memHistoryComplete_ = true;
  bool hasReadInitMem_ = false;
};

} // namespace veriton
