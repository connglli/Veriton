#pragma once

// Zero-Z3 Concrete MLIR Evaluator for Triton.
// Executes MLIR ops using native CPU integers, llvm::APFloat (exact IEEE-754
// f16/bf16/f32/f64/f8e5m2/f8e4m3fn), and concrete byte maps.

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
  uint32_t pendingWgmmaId = 0; // non-zero if produced by unwaited async warp_group_dot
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
};

struct CTensorDesc {
  CElem base;
  std::vector<CElem> shape;
  std::vector<CElem> strides;
  llvm::SmallVector<int64_t, 4> blockShape;
  mlir::Type elemTy;
  bool padNaN = false;
};

struct CToken {};

using CVal = std::variant<CTensor, CMemDesc, CBufferDesc, CToken, CTensorDesc>;

struct CSharedBuf {
  std::vector<CElem> elems;
  bool alive = true;
};

struct CPendingGlobalRange {
  uint64_t addr = 0;
  unsigned nbytes = 0;
};

struct CPendingAsync {
  uint32_t opId = 0;
  int bufId = -1;
  std::vector<int64_t> idxs;
  std::vector<CElem> vals;
  std::vector<CPendingGlobalRange> globalReads;
};

struct CMBarrierKey {
  int bufId = -1;
  int64_t slot = 0;
  auto operator<=>(const CMBarrierKey &) const = default;
};

struct CMBarrierState {
  bool valid = false;
  uint32_t initCount = 0;
  uint32_t arriveCount = 0;
  uint32_t expectedTx = 0;
  uint32_t issuedTx = 0;
  uint32_t phase = 0;
  uint32_t completedPhases = 0;
};

struct CPendingMemRead {
  int bufId = -1;
  std::vector<int64_t> idxs;
};

struct CBarrierPendingWrite {
  uint32_t opId = 0;
  CMBarrierKey bar;
  uint32_t issuePhase = 0;
  int dstBufId = -1;
  std::vector<int64_t> idxs;
  std::vector<CElem> vals;
  std::vector<CPendingGlobalRange> globalReads;
  bool isTcGen5 = false;
};

struct CBarrierPendingRead {
  uint32_t opId = 0;
  CMBarrierKey bar;
  uint32_t issuePhase = 0;
  int srcBufId = -1;
  std::vector<int64_t> idxs;
};

struct CTcGen5CommitRecord {
  CMBarrierKey bar;
  uint32_t issuePhase = 0;
  uint32_t cutoffOpId = 0;
  uint32_t commitSeq = 0;
};

struct CCpAsyncBarrierArriveRecord {
  CMBarrierKey bar;
  uint32_t issuePhase = 0;
};

struct CPendingTcGen5 {
  uint32_t opId = 0;
  int dBufId = -1;
  std::vector<int64_t> dIdxs;
  std::vector<CElem> dVals;
  std::vector<CPendingMemRead> smemReads;
};

struct CPendingGlobalWrite {
  uint64_t addr = 0;
  CElem val;
  mlir::Type elemTy;
};

struct CPendingTmaStore {
  uint32_t opId = 0;
  int srcBufId = -1;
  std::vector<int64_t> srcIdxs;
  std::vector<CPendingGlobalWrite> globalWrites;
  bool readPending = true;
  bool writePending = true;
};

struct CPendingWgmma {
  uint32_t wgmmaId = 0;
  std::vector<CPendingMemRead> smemReads;
  bool smemReadPending = true;
  bool resultPending = true;
};

struct CVolEvent {
  uint64_t addr = 0;
  unsigned nbytes = 0;
  bool operator==(const CVolEvent &o) const = default;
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
  std::map<CMBarrierKey, CMBarrierState> mbarriers;
  std::vector<CBarrierPendingWrite> barrierPendingWrites;
  std::vector<CBarrierPendingRead> barrierPendingReads;
  std::vector<CPendingTcGen5> uncommittedTcGen5;
  std::vector<CTcGen5CommitRecord> tcGen5Commits;
  std::vector<CCpAsyncBarrierArriveRecord> cpAsyncArrives;
  std::vector<CPendingTmaStore> pendingTmaStores;
  std::vector<CPendingWgmma> pendingWgmma;
  uint32_t nextAsyncOpId = 1;
  uint32_t nextTcGen5CommitSeq = 1;
  uint32_t nextWgmmaId = 1;
  uint32_t progId[3] = {0, 0, 0};
  uint32_t numProgs[3] = {1, 1, 1};

  static uint8_t initByte(uint64_t a);
  void setUB(const std::string &why);
  CElem loadBytes(uint64_t addr, unsigned nb, mlir::Type ety);
  CElem loadVolatileBytes(uint64_t addr, unsigned nb, mlir::Type ety);
  void storeBytes(uint64_t addr, const CElem &e, mlir::Type ety, uint32_t skipTmaOpId = 0);
  void checkPendingGlobalWriteHazard(uint64_t addr, unsigned nb, uint32_t skipTmaOpId = 0);
  void checkPendingGlobalReadHazard(uint64_t addr, unsigned nb);
  bool hasPendingWrite(int bid, bool ignoreTcGen5 = false) const;
  bool hasPendingWrite(int bid, llvm::ArrayRef<int64_t> idxs, bool ignoreTcGen5 = false) const;
  bool hasPendingRead(int bid) const;
  bool hasPendingRead(int bid, llvm::ArrayRef<int64_t> idxs) const;
  bool hasPendingBarrierOpsForBuf(int bid) const;
  bool hasPendingBarrierOps(CMBarrierKey key) const;
  bool hasActiveMBarrier(int bid) const;
  bool hasActiveMBarrier(int bid, llvm::ArrayRef<int64_t> idxs) const;
  void waitAsyncGroups(int32_t keepNum);
  bool resolveBarrierSlot(const CMemDesc &barMd, CMBarrierKey &keyOut, const char *tag);
  void maybeCompleteBarrierPhase(CMBarrierState &bs, const char *tag);
  bool initBarrier(const CMemDesc &barMd, uint32_t count);
  bool invalBarrier(const CMemDesc &barMd);
  bool barrierExpect(const CMemDesc &barMd, uint32_t txBytes, uint32_t arriveDec);
  bool arriveBarrier(const CMemDesc &barMd, uint32_t count);
  bool waitBarrier(const CMemDesc &barMd, uint32_t reqPhase);
  bool asyncCopyMbarrierArrive(const CMemDesc &barMd, uint32_t arriveDec, uint32_t peakInc);
  bool enqueueTmaLoad(const CMemDesc &dstMd, std::vector<int64_t> idxs, std::vector<CElem> vals,
                      std::vector<CPendingGlobalRange> globalReads, uint32_t txBytes,
                      const CMemDesc &barMd);
  void enqueueTmaStore(int srcBufId, std::vector<int64_t> srcIdxs,
                       std::vector<CPendingGlobalWrite> globalWrites);
  void waitTmaStores(int32_t keepNum, bool readOnly);
  void drainAllTmaStores();
  uint32_t enqueueWgmma(std::vector<CPendingMemRead> smemReads);
  void waitWgmma(int32_t keepNum, bool releaseSmemReads);
  void releaseCompletedWgmmaSmemReads();
  bool isWgmmaResultPending(uint32_t wgmmaId) const;
  std::vector<CElem> readBufferForPipelinedTcGen5(int bufId, llvm::ArrayRef<int64_t> idxs);
  uint32_t enqueueTcGen5Async(int dBufId, std::vector<int64_t> dIdxs, std::vector<CElem> dVals,
                              std::vector<CPendingMemRead> smemReads);
  bool commitTcGen5ToBarriers(llvm::ArrayRef<CMemDesc> bars);
  void drainAllTcGen5();
};

enum class EvalFormat { Human, SmtHex };

bool isSupportedEvalType(mlir::Type ty);
bool elemRefines(const CElem &src, const CElem &tgt, mlir::Type ty);
std::string fmtEvalElem(const CElem &e, mlir::Type ty, EvalFormat fmt = EvalFormat::Human);
std::string fmtCVal(const CVal &v, mlir::MLIRContext *ctx, bool full = false,
                    EvalFormat fmt = EvalFormat::Human);
bool hasAnyPoison(const CVal &v);

std::optional<CTensor> parseArgTensor(const std::string &raw, mlir::Type ty,
                                      std::string *errOut = nullptr);
void checkConcreteArgHintsUB(const CTensor &tv, mlir::DictionaryAttr attrs, EvalState &st,
                             llvm::StringRef role = "callee");
std::vector<std::string> getSupportedEvalOps();

//===----------------------------------------------------------------------===//
// Shared zero-Z3 concrete comparison, argument seeding, and AxisInfo runner
//===----------------------------------------------------------------------===//

using MemInitList = std::vector<std::pair<uint64_t, std::vector<uint8_t>>>;

struct ConcreteRunConfig {
  std::map<unsigned, std::string> argMap;
  MemInitList memInits;
  uint32_t progId[3] = {0, 0, 0};
  uint32_t numProgs[3] = {1, 1, 1};
  unsigned maxUnroll = 8;
  unsigned srcUnroll = 0;
  unsigned tgtUnroll = 0;
};

CTensorDesc makeDefaultTensorDesc(mlir::Type tdType, uint64_t baseAddr, uint64_t dimScale,
                                  uint64_t dimBias, bool padNaN = false);
void applyConcreteConfig(EvalState &st, const ConcreteRunConfig &cfg, unsigned unroll);
bool buildConcreteArgs(mlir::Operation *fn, const std::map<unsigned, std::string> &argMap,
                       std::vector<CVal> &args, std::string &errOut, bool &isUnsupported);

enum class ConcreteDiffKind {
  Equal,
  Unsupported,
  Error,
  TargetUB,
  OOBReadUB,
  OOBWriteUB,
  ReturnPoison,
  ReturnVal,
  GlobalMem,
  Volatile,
};

struct ConcreteDiff {
  ConcreteDiffKind kind = ConcreteDiffKind::Equal;
  std::string detail;
  uint64_t addr = 0;
};

ConcreteDiff compareConcreteRuns(mlir::MLIRContext *ctx, const EvalState &sSt, const EvalState &tSt,
                                 const std::vector<CVal> &sRets, const std::vector<CVal> &tRets,
                                 bool checkMemory, bool checkOOBBeforeReturns);

struct ConcreteAxisInfoOutcome {
  int exitCode = 0;
  std::string message;
  bool toStderr = false;
};

ConcreteAxisInfoOutcome runConcreteAxisInfoCheck(mlir::ModuleOp mod, llvm::StringRef funcFilter,
                                                 const ConcreteRunConfig &cfg);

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
