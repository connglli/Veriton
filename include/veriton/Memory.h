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

struct PendingGlobalRange {
  Z3Expr addr;
  unsigned nbytes = 0;
  Z3Expr active;
};

struct PendingAsyncCopy {
  uint32_t opId = 0;
  int bufId = -1;
  MemDescVal dstView;
  std::vector<SymIdx> flatIndices;
  std::vector<Elem> values;
  std::vector<PendingGlobalRange> globalReads;
  Z3Expr pathCond;
};

struct MBarrierKey {
  int bufId = -1;
  int64_t slot = 0;
  auto operator<=>(const MBarrierKey &) const = default;
};

struct MBarrierState {
  Z3Expr valid;           // Bool: true after init_barrier, false after inval_barrier
  Z3Expr initCount;       // BV32: expected arrival count per phase
  Z3Expr arriveCount;     // BV32: remaining arrivals in current phase
  Z3Expr expectedTx;      // BV32: expected transaction bytes in current phase
  Z3Expr issuedTx;        // BV32: completed/issued transaction bytes in current phase
  Z3Expr phase;           // BV32: current phase parity (0 or 1)
  Z3Expr completedPhases; // BV32: monotonic count of completed phases
};

struct PendingMemRead {
  int bufId = -1;
  MemDescVal view;
  std::vector<SymIdx> flatIndices;
};

struct BarrierPendingWrite {
  uint32_t opId = 0;
  MBarrierKey bar;
  Z3Expr issuePhase; // BV32: barrier.completedPhases at issue time
  int dstBufId = -1;
  MemDescVal dstView;
  std::vector<SymIdx> flatIndices;
  std::vector<Elem> values;
  std::vector<PendingGlobalRange> globalReads;
  Z3Expr pathCond;
  bool isTcGen5 = false;
};

struct BarrierPendingRead {
  uint32_t opId = 0;
  MBarrierKey bar;
  Z3Expr issuePhase; // BV32: barrier.completedPhases at issue time
  int srcBufId = -1;
  MemDescVal srcView;
  std::vector<SymIdx> flatIndices;
  Z3Expr pathCond;
};

struct TcGen5CommitRecord {
  MBarrierKey bar;
  Z3Expr issuePhase; // BV32: barrier.completedPhases at commit time
  uint32_t cutoffOpId = 0;
  uint32_t commitSeq = 0;
  Z3Expr pathCond;
};

struct CpAsyncBarrierArriveRecord {
  MBarrierKey bar;
  Z3Expr issuePhase; // BV32: barrier.completedPhases at arrive issue time
  Z3Expr pathCond;
};

struct PendingTcGen5Op {
  uint32_t opId = 0;
  int dBufId = -1;
  MemDescVal dView;
  std::vector<SymIdx> dIndices;
  std::vector<Elem> dValues;
  std::vector<PendingMemRead> smemReads;
  Z3Expr pathCond;
};

struct PendingGlobalWrite {
  Z3Expr addr;
  Elem val;
  mlir::Type elemType;
  Z3Expr active;
};

struct PendingTmaStore {
  uint32_t opId = 0;
  int srcBufId = -1;
  MemDescVal srcView;
  std::vector<SymIdx> srcIndices;
  std::vector<PendingGlobalWrite> globalWrites;
  Z3Expr pathCond;
  Z3Expr readPending;  // Bool: SMEM read still in flight (cleared by wait/read_only wait)
  Z3Expr writePending; // Bool: global write still in flight (cleared by full wait or exit)
};

struct PendingWgmmaOp {
  uint32_t wgmmaId = 0;
  std::vector<PendingMemRead> smemReads;
  Z3Expr pathCond;
  Z3Expr smemReadPending; // Bool: SMEM reads still in flight
  Z3Expr resultPending;   // Bool: register result still in flight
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
  std::map<MBarrierKey, MBarrierState> mbarriers;
  std::vector<BarrierPendingWrite> barrierPendingWrites;
  std::vector<BarrierPendingRead> barrierPendingReads;
  std::vector<PendingTcGen5Op> uncommittedTcGen5;
  std::vector<TcGen5CommitRecord> tcGen5Commits;
  std::vector<CpAsyncBarrierArriveRecord> cpAsyncArrives;
  std::vector<std::vector<PendingTmaStore>> pendingTmaStoreGroups;
  std::vector<std::vector<PendingWgmmaOp>> pendingWgmmaGroups;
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
                  Z3Expr &ubOut, uint32_t skipTmaOpId = 0);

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
                        std::vector<Elem> vals, std::vector<PendingGlobalRange> globalReads,
                        const Z3Expr &pathCond, Z3Expr &ubOut);
  void commitAsyncGroup();
  void waitAsyncGroups(int32_t keepNum);
  Z3Expr hasPendingWriteTo(int bufId, const Z3Expr &pathCond,
                           bool ignoreTcGen5Writes = false) const;
  Z3Expr hasPendingWriteTo(const MemDescVal &md, const Z3Expr &pathCond,
                           const std::vector<SymIdx> *accessFlatIdxs = nullptr,
                           bool ignoreTcGen5Writes = false) const;
  Z3Expr hasPendingReadFrom(int bufId, const Z3Expr &pathCond) const;
  Z3Expr hasPendingReadFrom(const MemDescVal &md, const Z3Expr &pathCond,
                            const std::vector<SymIdx> *accessFlatIdxs = nullptr) const;
  Z3Expr hasPendingBarrierOpsForBuf(int bufId, const Z3Expr &pathCond) const;
  Z3Expr hasActiveMBarrierIn(int bufId, const Z3Expr &pathCond) const;
  Z3Expr hasActiveMBarrierIn(int bufId, const std::vector<SymIdx> &flatIdxs,
                             const Z3Expr &pathCond) const;
  Z3Expr viewsMayOverlap(int bufId, const MemDescVal &aView, const std::vector<SymIdx> &aIdxs,
                         const MemDescVal &bView, const std::vector<SymIdx> *bIdxs) const;

  // ---- Hopper / Blackwell MBarrier, TMA, WGMMA, and Async TCGen5 ----
  bool resolveBarrierTargets(const MemDescVal &barMd, const Z3Expr &active, Z3Expr &ubOut,
                             std::vector<std::pair<MBarrierKey, Z3Expr>> &targetsOut,
                             std::string &errOut) const;
  bool initBarrier(const MemDescVal &barMd, uint32_t count, const Z3Expr &active, Z3Expr &ubOut,
                   std::string &errOut);
  bool invalBarrier(const MemDescVal &barMd, const Z3Expr &active, Z3Expr &ubOut,
                    std::string &errOut);
  bool barrierExpect(const MemDescVal &barMd, uint32_t txBytes, uint32_t arriveDec,
                     const Z3Expr &active, Z3Expr &ubOut, std::string &errOut);
  bool arriveBarrier(const MemDescVal &barMd, uint32_t count, const Z3Expr &active, Z3Expr &ubOut,
                     std::string &errOut);
  bool waitBarrier(const MemDescVal &barMd, const Z3Expr &reqPhase, const Z3Expr &active,
                   Z3Expr &ubOut, std::string &errOut);
  bool asyncCopyMbarrierArrive(const MemDescVal &barMd, uint32_t arriveDec, uint32_t peakInc,
                               const Z3Expr &active, Z3Expr &ubOut, std::string &errOut);
  bool enqueueTmaLoad(const MemDescVal &dstView, std::vector<SymIdx> flatIdxs,
                      std::vector<Elem> vals, std::vector<PendingGlobalRange> globalReads,
                      uint32_t txBytes, const MemDescVal &barMd, const Z3Expr &active,
                      Z3Expr &ubOut, std::string &errOut);
  void enqueueTmaStore(const MemDescVal &srcView, std::vector<SymIdx> srcIdxs,
                       std::vector<PendingGlobalWrite> globalWrites, const Z3Expr &active,
                       Z3Expr &ubOut);
  void waitTmaStores(int32_t keepNum, bool readOnly, const Z3Expr &active, Z3Expr &ubOut);
  void drainAllTmaStores(const Z3Expr &active, Z3Expr &ubOut);
  uint32_t enqueueWgmma(std::vector<PendingMemRead> smemReads, const Z3Expr &active);
  void waitWgmma(int32_t keepNum, bool releaseSmemReads, const Z3Expr &active);
  void releaseCompletedWgmmaSmemReads(const Z3Expr &active);
  bool hasPendingWgmma() const { return !pendingWgmmaGroups_.empty(); }
  Z3Expr isWgmmaResultPending(uint32_t wgmmaId, const Z3Expr &active) const;
  std::vector<Elem> readBufferForPipelinedTcGen5(int bufId, const MemDescVal &md,
                                                 const std::vector<SymIdx> &flatIdxs,
                                                 const Z3Expr &active, Z3Expr &ubOut) const;
  uint32_t enqueueTcGen5Async(const MemDescVal &dView, std::vector<SymIdx> dIdxs,
                              std::vector<Elem> dVals, std::vector<PendingMemRead> smemReads,
                              const Z3Expr &active);
  bool commitTcGen5ToBarriers(llvm::ArrayRef<std::pair<MemDescVal, Z3Expr>> bars, Z3Expr &ubOut,
                              std::string &errOut);
  void drainAllTcGen5(const Z3Expr &active);
  void applyBufferWrite(int bufId, const std::vector<SymIdx> &flatIdxs,
                        const std::vector<Elem> &vals, const Z3Expr &active);

  // ---- Control-flow snapshot / restore / conditional merge ----
  MemorySnapshot snapshot() const;
  void restore(const MemorySnapshot &s);
  void mergeFromIf(const Z3Expr &cond, const MemorySnapshot &tSnap, const MemorySnapshot &fSnap);

private:
  static void recordUB(Z3Ctx &c, Z3Expr &ubOut, const Z3Expr &cond);
  void applyAsyncCopy(const PendingAsyncCopy &copy);
  void checkPendingGlobalWriteHazard(const Z3Expr &addr, unsigned nbytes, const Z3Expr &active,
                                     Z3Expr &ubOut, uint32_t skipTmaOpId = 0) const;
  void checkPendingGlobalReadHazard(const Z3Expr &addr, unsigned nbytes, const Z3Expr &active,
                                    Z3Expr &ubOut) const;
  void commitPendingTmaStore(PendingTmaStore &ps, const Z3Expr &cond, Z3Expr &ubOut);
  void maybeCompleteBarrierPhase(MBarrierState &bs, const Z3Expr &hit, Z3Expr &ubOut);
  void mergeAsyncStateFromIf(const Z3Expr &cond, const MemorySnapshot &tSnap,
                             const MemorySnapshot &fSnap);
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
  std::map<MBarrierKey, MBarrierState> mbarriers_;
  std::vector<BarrierPendingWrite> barrierPendingWrites_;
  std::vector<BarrierPendingRead> barrierPendingReads_;
  std::vector<PendingTcGen5Op> uncommittedTcGen5_;
  std::vector<TcGen5CommitRecord> tcGen5Commits_;
  std::vector<CpAsyncBarrierArriveRecord> cpAsyncArrives_;
  std::vector<std::vector<PendingTmaStore>> pendingTmaStoreGroups_;
  std::vector<std::vector<PendingWgmmaOp>> pendingWgmmaGroups_;
  uint32_t nextAsyncOpId_ = 1;
  uint32_t nextTcGen5CommitSeq_ = 1;
  uint32_t nextWgmmaId_ = 1;
  std::vector<WrittenRange> writtenAddrs_;
  std::vector<VolatileEvent> volatileEvents_;
  Z3Expr activeVolCount_;
  bool allPriorVolTrue_ = true;
  std::vector<SlotStoreEntry> recentStores_;
  bool memHistoryComplete_ = true;
  bool hasReadInitMem_ = false;
};

} // namespace veriton
