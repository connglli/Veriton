// Hopper / Blackwell Intra-CTA Asynchronous Concrete State for Veriton's EvalState:
//   - Logical mbarrier lifecycle (init, inval, expect_tx, arrive, wait, cp.async arrive)
//   - Asynchronous TMA global<->SMEM copies and FIFO bulk store wait queues
//   - Asynchronous WarpGroup MMA (WGMMA) SMEM read hazard and register wait queues
//   - Asynchronous Blackwell TCGen5 MMA pipelined TMEM writes, SMEM read hazards, and FIFO commits

#include "EvalDetail.h"

#include <algorithm>
#include <map>
#include <unordered_set>

using namespace mlir;

namespace veriton {

namespace {

// PTX ISA §9.7.12.15: mbarrier arrival counts and transaction counts are 20-bit bounded.
static constexpr uint32_t kMaxMBarrierCount = (1u << 20) - 1u;

static void writeSharedElemsLocal(CSharedBuf &buf, const std::vector<int64_t> &idxs,
                                  const std::vector<CElem> &vals) {
  for (size_t i = 0; i < idxs.size(); ++i) {
    int64_t k = idxs[i];
    if (k >= 0 && static_cast<size_t>(k) < buf.elems.size())
      buf.elems[static_cast<size_t>(k)] = vals[i];
  }
}

} // namespace

//===----------------------------------------------------------------------===//
// Global & Shared Pending-Read / MBarrier / Barrier-Op Hazard Queries
//===----------------------------------------------------------------------===//

void EvalState::checkPendingGlobalWriteHazard(uint64_t addr, unsigned nb, uint32_t skipTmaOpId) {
  if (pendingTmaStores.empty() || nb == 0)
    return;
  for (const auto &ps : pendingTmaStores) {
    if (!ps.writePending || (skipTmaOpId != 0 && ps.opId == skipTmaOpId))
      continue;
    for (const auto &gw : ps.globalWrites) {
      unsigned gb = mlirScalarByteWidth(gw.elemTy);
      if (gb == 0)
        continue;
      if ((addr - gw.addr) < gb || (gw.addr - addr) < nb) {
        setUB("unwaited async_tma_copy_local_to_global global memory hazard");
        return;
      }
    }
  }
}

void EvalState::checkPendingGlobalReadHazard(uint64_t addr, unsigned nb) {
  if ((barrierPendingWrites.empty() && curAsync.empty() && pendingAsync.empty()) || nb == 0)
    return;
  auto checkRanges = [&](const std::vector<CPendingGlobalRange> &ranges) -> bool {
    for (const auto &gr : ranges) {
      if (gr.nbytes == 0)
        continue;
      if ((addr - gr.addr) < gr.nbytes || (gr.addr - addr) < nb) {
        setUB("unwaited async global-to-SMEM load global WAR hazard");
        return true;
      }
    }
    return false;
  };
  for (const auto &bw : barrierPendingWrites)
    if (checkRanges(bw.globalReads))
      return;
  for (const auto &cp : curAsync)
    if (checkRanges(cp.globalReads))
      return;
  for (const auto &grp : pendingAsync)
    for (const auto &cp : grp)
      if (checkRanges(cp.globalReads))
        return;
}

bool EvalState::hasPendingRead(int bid) const {
  for (const auto &ps : pendingTmaStores)
    if (ps.readPending && ps.srcBufId == bid)
      return true;
  for (const auto &pw : pendingWgmma) {
    if (!pw.smemReadPending)
      continue;
    for (const auto &rd : pw.smemReads)
      if (rd.bufId == bid)
        return true;
  }
  for (const auto &br : barrierPendingReads)
    if (br.srcBufId == bid)
      return true;
  for (const auto &tc : uncommittedTcGen5)
    for (const auto &rd : tc.smemReads)
      if (rd.bufId == bid)
        return true;
  return false;
}

bool EvalState::hasPendingRead(int bid, llvm::ArrayRef<int64_t> idxs) const {
  for (const auto &ps : pendingTmaStores)
    if (ps.readPending && ps.srcBufId == bid && sortedInt64Overlap(ps.srcIdxs, idxs))
      return true;
  for (const auto &pw : pendingWgmma) {
    if (!pw.smemReadPending)
      continue;
    for (const auto &rd : pw.smemReads)
      if (rd.bufId == bid && sortedInt64Overlap(rd.idxs, idxs))
        return true;
  }
  for (const auto &br : barrierPendingReads)
    if (br.srcBufId == bid && sortedInt64Overlap(br.idxs, idxs))
      return true;
  for (const auto &tc : uncommittedTcGen5)
    for (const auto &rd : tc.smemReads)
      if (rd.bufId == bid && sortedInt64Overlap(rd.idxs, idxs))
        return true;
  return false;
}

bool EvalState::hasPendingBarrierOpsForBuf(int bid) const {
  for (const auto &bw : barrierPendingWrites)
    if (bw.bar.bufId == bid)
      return true;
  for (const auto &br : barrierPendingReads)
    if (br.bar.bufId == bid)
      return true;
  for (const auto &rec : tcGen5Commits)
    if (rec.bar.bufId == bid)
      return true;
  for (const auto &rec : cpAsyncArrives)
    if (rec.bar.bufId == bid)
      return true;
  return false;
}

bool EvalState::hasPendingBarrierOps(CMBarrierKey key) const {
  for (const auto &bw : barrierPendingWrites)
    if (bw.bar == key)
      return true;
  for (const auto &br : barrierPendingReads)
    if (br.bar == key)
      return true;
  for (const auto &rec : tcGen5Commits)
    if (rec.bar == key)
      return true;
  for (const auto &rec : cpAsyncArrives)
    if (rec.bar == key)
      return true;
  return false;
}

bool EvalState::hasActiveMBarrier(int bid) const {
  for (const auto &[key, bs] : mbarriers)
    if (key.bufId == bid && bs.valid)
      return true;
  return false;
}

bool EvalState::hasActiveMBarrier(int bid, llvm::ArrayRef<int64_t> idxs) const {
  if (mbarriers.empty())
    return false;
  for (const auto &[key, bs] : mbarriers) {
    if (key.bufId != bid || !bs.valid)
      continue;
    for (int64_t idx : idxs)
      if (idx == key.slot)
        return true;
  }
  return false;
}

void EvalState::waitAsyncGroups(int32_t keepNum) {
  if (keepNum < 0)
    keepNum = 0;
  std::unordered_set<uint32_t> completedOpIds;
  while (!pendingAsync.empty() && static_cast<int32_t>(pendingAsync.size()) > keepNum) {
    auto grp = std::move(pendingAsync.front());
    pendingAsync.erase(pendingAsync.begin());
    for (const auto &c : grp) {
      if (auto it = smem.find(c.bufId); it != smem.end())
        writeSharedElemsLocal(it->second, c.idxs, c.vals);
      if (c.opId != 0)
        completedOpIds.insert(c.opId);
    }
  }
  if (!completedOpIds.empty()) {
    std::erase_if(barrierPendingWrites,
                  [&](const CBarrierPendingWrite &w) { return completedOpIds.count(w.opId) != 0; });
  }
}

//===----------------------------------------------------------------------===//
// MBarrier Resolution & Lifecycle
//===----------------------------------------------------------------------===//

bool EvalState::resolveBarrierSlot(const CMemDesc &barMd, CMBarrierKey &keyOut, const char *tag) {
  if (barMd.poison) {
    setUB(std::string(tag) + " poison mbarrier memdesc");
    return false;
  }
  auto bufIt = smem.find(barMd.bufId);
  if (bufIt == smem.end()) {
    err = "Unknown mbarrier buffer id";
    return false;
  }
  if (!bufIt->second.alive) {
    setUB(std::string(tag) + " UAF mbarrier");
    return false;
  }
  auto idxsOpt = resolveMD(barMd);
  if (!idxsOpt) {
    err = std::string("Invalid ") + tag + " mbarrier view rank";
    return false;
  }
  if (idxsOpt->size() != 1) {
    err = "Expected single-element mbarrier memdesc";
    return false;
  }
  int64_t slot = (*idxsOpt)[0];
  if (slot < 0 || static_cast<size_t>(slot) >= bufIt->second.elems.size()) {
    setUB(std::string(tag) + " OOB mbarrier index");
    return false;
  }
  keyOut = CMBarrierKey{barMd.bufId, slot};
  return true;
}

void EvalState::maybeCompleteBarrierPhase(CMBarrierState &bs, const char *tag) {
  if (!bs.valid)
    return;
  if (bs.arriveCount == 0 && bs.issuedTx > bs.expectedTx) {
    setUB(std::string(tag) + " mbarrier tx-count underflow");
    return;
  }
  if (bs.arriveCount == 0 && bs.issuedTx == bs.expectedTx) {
    bs.phase ^= 1u;
    bs.completedPhases += 1u;
    bs.arriveCount = bs.initCount;
    bs.expectedTx = 0;
    bs.issuedTx = 0;
  }
}

bool EvalState::initBarrier(const CMemDesc &barMd, uint32_t count) {
  CMBarrierKey key;
  if (!resolveBarrierSlot(barMd, key, "init_barrier"))
    return err.empty();
  std::vector<int64_t> slotVec{key.slot};
  if (hasPendingWrite(key.bufId, slotVec) || hasPendingRead(key.bufId, slotVec)) {
    setUB("init_barrier async hazard");
    return true;
  }
  if (count == 0 || count > kMaxMBarrierCount) {
    setUB("init_barrier invalid count");
    return true;
  }
  CMBarrierState &bs = mbarriers[key];
  if (bs.valid) {
    setUB("init_barrier double init");
    return true;
  }
  smem[key.bufId].elems[static_cast<size_t>(key.slot)] = CElem{true, 0};
  bs = CMBarrierState{true, count, count, 0, 0, 0, 0};
  return true;
}

bool EvalState::invalBarrier(const CMemDesc &barMd) {
  CMBarrierKey key;
  if (!resolveBarrierSlot(barMd, key, "inval_barrier"))
    return err.empty();
  std::vector<int64_t> slotVec{key.slot};
  if (hasPendingWrite(key.bufId, slotVec) || hasPendingRead(key.bufId, slotVec)) {
    setUB("inval_barrier async hazard");
    return true;
  }
  CMBarrierState &bs = mbarriers[key];
  if (!bs.valid) {
    setUB("inval_barrier uninitialized barrier");
    return true;
  }
  if (bs.arriveCount != bs.initCount || bs.expectedTx != 0u || bs.issuedTx != 0u) {
    setUB("inval_barrier incomplete phase");
    return true;
  }
  if (hasPendingBarrierOps(key)) {
    setUB("inval_barrier with pending async ops");
    return true;
  }
  std::erase_if(tcGen5Commits, [&](const CTcGen5CommitRecord &r) { return r.bar == key; });
  std::erase_if(cpAsyncArrives, [&](const CCpAsyncBarrierArriveRecord &r) { return r.bar == key; });
  smem[key.bufId].elems[static_cast<size_t>(key.slot)] = CElem{true, 0};
  bs = CMBarrierState{};
  return true;
}

bool EvalState::barrierExpect(const CMemDesc &barMd, uint32_t txBytes, uint32_t arriveDec) {
  if (arriveDec == 0) {
    setUB("barrier_expect zero arrive count");
    return true;
  }
  CMBarrierKey key;
  if (!resolveBarrierSlot(barMd, key, "barrier_expect"))
    return err.empty();
  CMBarrierState &bs = mbarriers[key];
  if (!bs.valid) {
    setUB("barrier_expect uninitialized barrier");
    return true;
  }
  if (bs.arriveCount < arriveDec) {
    setUB("barrier_expect arrive count underflow");
    return true;
  }
  uint32_t newExp = bs.expectedTx + txBytes;
  if (newExp < bs.expectedTx || newExp > kMaxMBarrierCount) {
    setUB("barrier_expect tx-count overflow");
    return true;
  }
  bs.expectedTx = newExp;
  bs.arriveCount -= arriveDec;
  maybeCompleteBarrierPhase(bs, "barrier_expect");
  return true;
}

bool EvalState::arriveBarrier(const CMemDesc &barMd, uint32_t count) {
  return barrierExpect(barMd, /*txBytes=*/0, count);
}

bool EvalState::waitBarrier(const CMemDesc &barMd, uint32_t reqPhase) {
  if (reqPhase > 1u) {
    setUB("wait_barrier invalid phase parity");
    return true;
  }
  CMBarrierKey key;
  if (!resolveBarrierSlot(barMd, key, "wait_barrier"))
    return err.empty();
  CMBarrierState &bs = mbarriers[key];
  if (!bs.valid) {
    setUB("wait_barrier uninitialized barrier");
    return true;
  }
  if (bs.completedPhases == 0u || reqPhase == bs.phase) {
    setUB("wait_barrier deadlock or invalid phase before phase 0 completion");
    return true;
  }

  // Collect Blackwell tcgen05 FIFO commit cutoffs satisfied by this wait, and
  // transitively clear all earlier commit records in sequential FIFO order.
  uint32_t maxTcCutoff = 0;
  uint32_t maxCommitSeq = 0;
  for (const auto &rec : tcGen5Commits) {
    if (rec.bar == key && rec.issuePhase < bs.completedPhases) {
      maxTcCutoff = std::max(maxTcCutoff, rec.cutoffOpId);
      maxCommitSeq = std::max(maxCommitSeq, rec.commitSeq);
    }
  }
  if (maxCommitSeq > 0) {
    std::erase_if(tcGen5Commits,
                  [&](const CTcGen5CommitRecord &rec) { return rec.commitSeq <= maxCommitSeq; });
  }
  std::erase_if(cpAsyncArrives, [&](const CCpAsyncBarrierArriveRecord &rec) {
    return rec.bar == key && rec.issuePhase < bs.completedPhases;
  });

  // Collect all completing ops in strictly ascending opId order so sequential writes
  // always apply in exact issue order without stale overwrites.
  std::map<uint32_t, const CBarrierPendingWrite *> opWriteRep;
  std::unordered_set<uint32_t> completedOpIds;
  for (const auto &bw : barrierPendingWrites) {
    bool direct = (bw.bar == key && bw.issuePhase < bs.completedPhases);
    bool viaFifo = (bw.isTcGen5 && maxTcCutoff > 0 && bw.opId <= maxTcCutoff);
    if (direct || viaFifo) {
      completedOpIds.insert(bw.opId);
      opWriteRep.try_emplace(bw.opId, &bw);
    }
  }
  for (const auto &br : barrierPendingReads) {
    bool direct = (br.bar == key && br.issuePhase < bs.completedPhases);
    bool viaFifo = (maxTcCutoff > 0 && br.opId <= maxTcCutoff);
    if (direct || viaFifo)
      completedOpIds.insert(br.opId);
  }

  for (const auto &[opId, bw] : opWriteRep) {
    if (auto it = smem.find(bw->dstBufId); it != smem.end())
      writeSharedElemsLocal(it->second, bw->idxs, bw->vals);
  }
  if (!completedOpIds.empty()) {
    std::erase_if(barrierPendingWrites,
                  [&](const CBarrierPendingWrite &w) { return completedOpIds.count(w.opId) != 0; });
    std::erase_if(barrierPendingReads,
                  [&](const CBarrierPendingRead &r) { return completedOpIds.count(r.opId) != 0; });
    std::erase_if(curAsync,
                  [&](const CPendingAsync &cp) { return completedOpIds.count(cp.opId) != 0; });
    for (auto &grp : pendingAsync)
      std::erase_if(grp,
                    [&](const CPendingAsync &cp) { return completedOpIds.count(cp.opId) != 0; });
  }
  return true;
}

bool EvalState::asyncCopyMbarrierArrive(const CMemDesc &barMd, uint32_t arriveDec,
                                        uint32_t peakInc) {
  CMBarrierKey key;
  if (!resolveBarrierSlot(barMd, key, "async_copy_mbarrier_arrive"))
    return err.empty();
  CMBarrierState &bs = mbarriers[key];
  if (!bs.valid) {
    setUB("async_copy_mbarrier_arrive uninitialized barrier");
    return true;
  }
  if (arriveDec > 0 && bs.arriveCount < arriveDec) {
    setUB("async_copy_mbarrier_arrive arrive count underflow");
    return true;
  }
  if (arriveDec == 0 &&
      (peakInc > kMaxMBarrierCount || bs.arriveCount > kMaxMBarrierCount - peakInc)) {
    setUB("async_copy_mbarrier_arrive arrive count overflow");
    return true;
  }
  cpAsyncArrives.push_back(CCpAsyncBarrierArriveRecord{key, bs.completedPhases});
  auto attachCopy = [&](const CPendingAsync &cp) {
    barrierPendingWrites.push_back(CBarrierPendingWrite{cp.opId, key, bs.completedPhases, cp.bufId,
                                                        cp.idxs, cp.vals, cp.globalReads,
                                                        /*isTcGen5=*/false});
  };
  for (const auto &grp : pendingAsync)
    for (const auto &cp : grp)
      attachCopy(cp);
  for (const auto &cp : curAsync)
    attachCopy(cp);
  if (arriveDec > 0) {
    bs.arriveCount -= arriveDec;
    maybeCompleteBarrierPhase(bs, "async_copy_mbarrier_arrive");
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Hopper TMA Async Transfers
//===----------------------------------------------------------------------===//

bool EvalState::enqueueTmaLoad(const CMemDesc &dstMd, std::vector<int64_t> idxs,
                               std::vector<CElem> vals,
                               std::vector<CPendingGlobalRange> globalReads, uint32_t txBytes,
                               const CMemDesc &barMd) {
  if (dstMd.poison) {
    setUB("async_tma_copy_global_to_local poison dst memdesc");
    return true;
  }
  if (!smem[dstMd.bufId].alive) {
    setUB("async_tma_copy_global_to_local UAF");
    return true;
  }
  if (hasPendingWrite(dstMd.bufId, idxs) || hasPendingRead(dstMd.bufId, idxs) ||
      hasActiveMBarrier(dstMd.bufId, idxs)) {
    setUB("async_tma_copy_global_to_local SMEM async hazard");
    return true;
  }
  CMBarrierKey key;
  if (!resolveBarrierSlot(barMd, key, "async_tma_copy_global_to_local"))
    return err.empty();
  CMBarrierState &bs = mbarriers[key];
  if (!bs.valid) {
    setUB("async_tma_copy_global_to_local uninitialized barrier");
    return true;
  }
  uint32_t newIss = bs.issuedTx + txBytes;
  if (newIss < bs.issuedTx || newIss > kMaxMBarrierCount) {
    setUB("async_tma_copy_global_to_local tx-count overflow");
    return true;
  }
  barrierPendingWrites.push_back(CBarrierPendingWrite{nextAsyncOpId++, key, bs.completedPhases,
                                                      dstMd.bufId, std::move(idxs), std::move(vals),
                                                      std::move(globalReads), /*isTcGen5=*/false});
  bs.issuedTx = newIss;
  maybeCompleteBarrierPhase(bs, "async_tma_copy_global_to_local");
  return true;
}

void EvalState::enqueueTmaStore(int srcBufId, std::vector<int64_t> srcIdxs,
                                std::vector<CPendingGlobalWrite> globalWrites) {
  for (const auto &gw : globalWrites) {
    unsigned nb = mlirScalarByteWidth(gw.elemTy);
    checkPendingGlobalWriteHazard(gw.addr, nb);
    checkPendingGlobalReadHazard(gw.addr, nb);
    if (ub)
      return;
    for (unsigned k = 0; k < nb; ++k)
      writeAddrs.insert(gw.addr + k);
  }
  uint32_t opId = nextAsyncOpId++;
  pendingTmaStores.push_back(
      CPendingTmaStore{opId, srcBufId, std::move(srcIdxs), std::move(globalWrites), true, true});
}

void EvalState::waitTmaStores(int32_t keepNum, bool readOnly) {
  if (pendingTmaStores.empty())
    return;
  if (keepNum < 0)
    keepNum = 0;
  size_t n = pendingTmaStores.size();
  if (n <= static_cast<size_t>(keepNum))
    return;
  size_t drainCount = n - static_cast<size_t>(keepNum);
  for (size_t i = 0; i < drainCount; ++i) {
    auto &ps = pendingTmaStores[i];
    ps.readPending = false;
    if (!readOnly && ps.writePending) {
      ps.writePending = false;
      for (const auto &gw : ps.globalWrites)
        storeBytes(gw.addr, gw.val, gw.elemTy, /*skipTmaOpId=*/ps.opId);
    }
  }
  std::erase_if(pendingTmaStores,
                [](const CPendingTmaStore &ps) { return !ps.readPending && !ps.writePending; });
}

void EvalState::drainAllTmaStores() {
  if (pendingTmaStores.empty() || ub)
    return;
  auto stores = std::move(pendingTmaStores);
  pendingTmaStores.clear();
  for (const auto &ps : stores) {
    if (!ps.writePending)
      continue;
    for (const auto &gw : ps.globalWrites)
      storeBytes(gw.addr, gw.val, gw.elemTy, /*skipTmaOpId=*/ps.opId);
  }
}

//===----------------------------------------------------------------------===//
// Hopper Async WGMMA
//===----------------------------------------------------------------------===//

uint32_t EvalState::enqueueWgmma(std::vector<CPendingMemRead> smemReads) {
  uint32_t id = nextWgmmaId++;
  pendingWgmma.push_back(CPendingWgmma{id, std::move(smemReads), true, true});
  return id;
}

void EvalState::waitWgmma(int32_t keepNum, bool releaseSmemReads) {
  if (pendingWgmma.empty())
    return;
  if (keepNum < 0)
    keepNum = 0;
  size_t n = pendingWgmma.size();
  if (n <= static_cast<size_t>(keepNum))
    return;
  size_t drainCount = n - static_cast<size_t>(keepNum);
  for (size_t i = 0; i < drainCount; ++i) {
    pendingWgmma[i].resultPending = false;
    if (releaseSmemReads)
      pendingWgmma[i].smemReadPending = false;
  }
  std::erase_if(pendingWgmma,
                [](const CPendingWgmma &pw) { return !pw.smemReadPending && !pw.resultPending; });
}

void EvalState::releaseCompletedWgmmaSmemReads() {
  if (pendingWgmma.empty())
    return;
  for (auto &pw : pendingWgmma)
    if (!pw.resultPending)
      pw.smemReadPending = false;
  std::erase_if(pendingWgmma,
                [](const CPendingWgmma &pw) { return !pw.smemReadPending && !pw.resultPending; });
}

bool EvalState::isWgmmaResultPending(uint32_t wgmmaId) const {
  if (wgmmaId == 0)
    return false;
  for (const auto &pw : pendingWgmma)
    if (pw.wgmmaId == wgmmaId && pw.resultPending)
      return true;
  return false;
}

//===----------------------------------------------------------------------===//
// Blackwell Async TCGen5 MMA & Commit
//===----------------------------------------------------------------------===//

std::vector<CElem> EvalState::readBufferForPipelinedTcGen5(int bufId,
                                                           llvm::ArrayRef<int64_t> idxs) {
  if (hasPendingWrite(bufId, idxs, /*ignoreTcGen5=*/true) || hasActiveMBarrier(bufId, idxs)) {
    setUB("tc_gen5_mma non-MMA pending write or mbarrier hazard on TMEM");
    return {};
  }
  const auto &buf = smem[bufId];
  size_t numElems = buf.elems.size();
  std::vector<CElem> out;
  out.reserve(idxs.size());
  for (int64_t k : idxs)
    out.push_back((k >= 0 && static_cast<size_t>(k) < numElems) ? buf.elems[static_cast<size_t>(k)]
                                                                : CElem{true, 0});

  auto overlay = [&](const std::vector<int64_t> &wIdxs, const std::vector<CElem> &wVals) {
    std::map<int64_t, size_t> slotToPos;
    for (size_t j = 0; j < wIdxs.size(); ++j) {
      int64_t k = wIdxs[j];
      if (k >= 0 && static_cast<size_t>(k) < numElems)
        slotToPos[k] = j;
    }
    for (size_t q = 0; q < idxs.size(); ++q) {
      int64_t k = idxs[q];
      if (k >= 0 && static_cast<size_t>(k) < numElems) {
        if (auto it = slotToPos.find(k); it != slotToPos.end())
          out[q] = wVals[it->second];
      }
    }
  };

  std::map<uint32_t, std::pair<const std::vector<int64_t> *, const std::vector<CElem> *>> byOpId;
  for (const auto &bw : barrierPendingWrites)
    if (bw.isTcGen5 && bw.dstBufId == bufId)
      byOpId.try_emplace(bw.opId, &bw.idxs, &bw.vals);
  for (const auto &tc : uncommittedTcGen5)
    if (tc.dBufId == bufId)
      byOpId.try_emplace(tc.opId, &tc.dIdxs, &tc.dVals);
  for (const auto &[opId, pv] : byOpId)
    overlay(*pv.first, *pv.second);
  return out;
}

uint32_t EvalState::enqueueTcGen5Async(int dBufId, std::vector<int64_t> dIdxs,
                                       std::vector<CElem> dVals,
                                       std::vector<CPendingMemRead> smemReads) {
  uint32_t id = nextAsyncOpId++;
  uncommittedTcGen5.push_back(
      CPendingTcGen5{id, dBufId, std::move(dIdxs), std::move(dVals), std::move(smemReads)});
  return id;
}

bool EvalState::commitTcGen5ToBarriers(llvm::ArrayRef<CMemDesc> bars) {
  bool anyCommitted = false;
  uint32_t cutoffOpId = (nextAsyncOpId > 1) ? (nextAsyncOpId - 1) : 0;
  for (const auto &barMd : bars) {
    CMBarrierKey key;
    if (!resolveBarrierSlot(barMd, key, "tc_gen5_commit"))
      return err.empty();
    CMBarrierState &bs = mbarriers[key];
    if (!bs.valid) {
      setUB("tc_gen5_commit uninitialized barrier");
      return true;
    }
    if (bs.arriveCount < 1u) {
      setUB("tc_gen5_commit arrive count underflow");
      return true;
    }
    anyCommitted = true;
    uint32_t cSeq = nextTcGen5CommitSeq++;
    tcGen5Commits.push_back(CTcGen5CommitRecord{key, bs.completedPhases, cutoffOpId, cSeq});
    for (const auto &tc : uncommittedTcGen5) {
      barrierPendingWrites.push_back(CBarrierPendingWrite{
          tc.opId, key, bs.completedPhases, tc.dBufId, tc.dIdxs, tc.dVals, {}, /*isTcGen5=*/true});
      for (const auto &rd : tc.smemReads) {
        barrierPendingReads.push_back(
            CBarrierPendingRead{tc.opId, key, bs.completedPhases, rd.bufId, rd.idxs});
      }
    }
    bs.arriveCount -= 1u;
    maybeCompleteBarrierPhase(bs, "tc_gen5_commit");
    if (ub)
      return true;
  }
  if (anyCommitted)
    uncommittedTcGen5.clear();
  return true;
}

void EvalState::drainAllTcGen5() {
  struct PendingTcWrite {
    int dstBufId = -1;
    const std::vector<int64_t> *idxs = nullptr;
    const std::vector<CElem> *vals = nullptr;
  };
  std::map<uint32_t, PendingTcWrite> byOpId;
  for (const auto &bw : barrierPendingWrites)
    if (bw.isTcGen5)
      byOpId.try_emplace(bw.opId, PendingTcWrite{bw.dstBufId, &bw.idxs, &bw.vals});
  for (const auto &tc : uncommittedTcGen5)
    byOpId.try_emplace(tc.opId, PendingTcWrite{tc.dBufId, &tc.dIdxs, &tc.dVals});
  for (const auto &[opId, w] : byOpId)
    if (auto it = smem.find(w.dstBufId); it != smem.end())
      writeSharedElemsLocal(it->second, *w.idxs, *w.vals);
  std::erase_if(barrierPendingWrites, [](const CBarrierPendingWrite &w) { return w.isTcGen5; });
  barrierPendingReads.clear();
  uncommittedTcGen5.clear();
  tcGen5Commits.clear();
}

} // namespace veriton
