// Hopper / Blackwell Intra-CTA Asynchronous Memory Model for Veriton's MemoryState:
//   - Logical mbarrier lifecycle (init, inval, expect_tx, arrive, wait, cp.async arrive)
//   - Asynchronous TMA global<->SMEM copies and FIFO bulk store wait queues
//   - Asynchronous WarpGroup MMA (WGMMA) SMEM read hazard and register wait queues
//   - Asynchronous Blackwell TCGen5 MMA pipelined TMEM writes, SMEM read hazards, and FIFO commits

#include "veriton/Memory.h"

#include <algorithm>
#include <map>
#include <unordered_map>

using namespace mlir;

namespace veriton {

namespace {

// PTX ISA §9.7.12.15: mbarrier arrival counts and transaction counts are 20-bit signed/unsigned
// values bounded by 2^20 - 1 = 1048575.
static constexpr uint32_t kMaxMBarrierCount = (1u << 20) - 1u;

static MBarrierState defaultMBarrier(Z3Ctx &c) {
  Z3Expr z = c.bvVal(0, 32);
  return MBarrierState{c.boolVal(false), z, z, z, z, z, z};
}

static MBarrierState iteMBarrier(Z3Ctx &c, const Z3Expr &cond, const MBarrierState &a,
                                 const MBarrierState &b) {
  return MBarrierState{
      c.ite(cond, a.valid, b.valid),
      c.ite(cond, a.initCount, b.initCount),
      c.ite(cond, a.arriveCount, b.arriveCount),
      c.ite(cond, a.expectedTx, b.expectedTx),
      c.ite(cond, a.issuedTx, b.issuedTx),
      c.ite(cond, a.phase, b.phase),
      c.ite(cond, a.completedPhases, b.completedPhases),
  };
}

static Z3Expr combineBranchGuard(const Z3Expr &cond, const Z3Expr &notCond, const Z3Expr &tGuard,
                                 const Z3Expr &fGuard) {
  if (tGuard.raw() == fGuard.raw())
    return tGuard;
  return cond.land(tGuard).lor(notCond.land(fGuard));
}

static Z3Expr symIdxEqInBounds(Z3Ctx &c, const SymIdx &a, const SymIdx &b, size_t numElems) {
  int64_t N = static_cast<int64_t>(numElems);
  if (a.isStatic && b.isStatic) {
    if (a.staticVal < 0 || a.staticVal >= N || b.staticVal < 0 || b.staticVal >= N)
      return c.boolVal(false);
    return c.boolVal(a.staticVal == b.staticVal);
  }
  if (a.isStatic && (a.staticVal < 0 || a.staticVal >= N))
    return c.boolVal(false);
  if (b.isStatic && (b.staticVal < 0 || b.staticVal >= N))
    return c.boolVal(false);
  Z3Expr av =
      a.isStatic ? c.bvVal(static_cast<uint64_t>(a.staticVal), 64) : a.symVal.zextOrTrunc(64);
  Z3Expr bv =
      b.isStatic ? c.bvVal(static_cast<uint64_t>(b.staticVal), 64) : b.symVal.zextOrTrunc(64);
  Z3Expr eq = av.eq(bv);
  if (!a.isStatic && !b.isStatic)
    eq = eq.land(av.bvult(c.bvVal(static_cast<uint64_t>(numElems), 64)));
  return eq;
}

static void overlayWriteOntoElems(Z3Ctx &c, std::vector<Elem> &out,
                                  const std::vector<SymIdx> &queryIdxs,
                                  const std::vector<SymIdx> &writeIdxs,
                                  const std::vector<Elem> &writeVals, const Z3Expr &guard,
                                  size_t numElems) {
  if (guard.isFalse() || writeIdxs.empty() || numElems == 0)
    return;
  int64_t N = static_cast<int64_t>(numElems);

  bool allWriteStatic = true;
  bool allWriteStridedSameStride = !writeIdxs.empty() && writeIdxs[0].isStrided;
  int64_t wStride = allWriteStridedSameStride ? writeIdxs[0].stridedStride : 0;
  for (const SymIdx &wi : writeIdxs) {
    if (!wi.isStatic)
      allWriteStatic = false;
    if (!wi.isStrided || wi.stridedStride != wStride)
      allWriteStridedSameStride = false;
  }

  if (allWriteStatic) {
    std::unordered_map<int64_t, size_t> slotToPos;
    slotToPos.reserve(writeIdxs.size());
    for (size_t j = 0; j < writeIdxs.size(); ++j) {
      int64_t sv = writeIdxs[j].staticVal;
      if (sv >= 0 && sv < N)
        slotToPos[sv] = j;
    }
    if (slotToPos.empty())
      return;
    for (size_t q = 0; q < queryIdxs.size(); ++q) {
      if (queryIdxs[q].isStatic) {
        int64_t qv = queryIdxs[q].staticVal;
        if (qv >= 0 && qv < N) {
          if (auto it = slotToPos.find(qv); it != slotToPos.end())
            out[q] = iteElem(c, guard, writeVals[it->second], out[q]);
        }
      } else {
        for (const auto &[sv, j] : slotToPos)
          out[q] = iteElem(c, guard.land(symIdxEqInBounds(c, queryIdxs[q], writeIdxs[j], numElems)),
                           writeVals[j], out[q]);
      }
    }
    return;
  }

  // O(Q + W) strided fast path for double-buffered memdesc_index TMEM pipelines:
  // when every query and write index is strided with identical stride S and
  // 0 <= base < S, slot q can only match write slot w having the same stridedBase.
  if (allWriteStridedSameStride && wStride > 0) {
    bool allQueryMatchStride = true;
    for (const SymIdx &qi : queryIdxs) {
      if (!qi.isStrided || qi.stridedStride != wStride || qi.stridedBase < 0 ||
          qi.stridedBase >= wStride) {
        allQueryMatchStride = false;
        break;
      }
    }
    for (const SymIdx &wi : writeIdxs) {
      if (wi.stridedBase < 0 || wi.stridedBase >= wStride) {
        allQueryMatchStride = false;
        break;
      }
    }
    if (allQueryMatchStride) {
      std::unordered_map<int64_t, std::vector<size_t>> baseToWrites;
      baseToWrites.reserve(writeIdxs.size());
      for (size_t j = 0; j < writeIdxs.size(); ++j)
        baseToWrites[writeIdxs[j].stridedBase].push_back(j);
      for (size_t q = 0; q < queryIdxs.size(); ++q) {
        auto it = baseToWrites.find(queryIdxs[q].stridedBase);
        if (it == baseToWrites.end())
          continue;
        for (size_t j : it->second) {
          Z3Expr hit = guard.land(symIdxEqInBounds(c, queryIdxs[q], writeIdxs[j], numElems));
          if (!hit.isFalse())
            out[q] = iteElem(c, hit, writeVals[j], out[q]);
        }
      }
      return;
    }
  }

  for (size_t q = 0; q < queryIdxs.size(); ++q) {
    if (queryIdxs[q].isStatic && (queryIdxs[q].staticVal < 0 || queryIdxs[q].staticVal >= N))
      continue;
    for (size_t j = 0; j < writeIdxs.size(); ++j) {
      Z3Expr hit = guard.land(symIdxEqInBounds(c, queryIdxs[q], writeIdxs[j], numElems));
      if (!hit.isFalse())
        out[q] = iteElem(c, hit, writeVals[j], out[q]);
    }
  }
}

static bool sameSymIdxs(const std::vector<SymIdx> &a, const std::vector<SymIdx> &b) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].isStatic != b[i].isStatic)
      return false;
    if (a[i].isStatic ? (a[i].staticVal != b[i].staticVal)
                      : (a[i].symVal.raw() != b[i].symVal.raw()))
      return false;
  }
  return true;
}

template <typename T, typename MatchFn>
static void mergeGuardedVecDedup(std::vector<T> &dst, const std::vector<T> &tSrc,
                                 const std::vector<T> &fSrc, const Z3Expr &cond,
                                 const Z3Expr &notCond, MatchFn &&sameKey) {
  std::vector<bool> fUsed(fSrc.size(), false);
  for (auto item : tSrc) {
    bool matched = false;
    for (size_t fi = 0; fi < fSrc.size(); ++fi) {
      if (!fUsed[fi] && sameKey(item, fSrc[fi])) {
        fUsed[fi] = true;
        item.pathCond = combineBranchGuard(cond, notCond, item.pathCond, fSrc[fi].pathCond);
        if (!item.pathCond.isFalse())
          dst.push_back(std::move(item));
        matched = true;
        break;
      }
    }
    if (!matched) {
      item.pathCond = cond.land(item.pathCond);
      if (!item.pathCond.isFalse())
        dst.push_back(std::move(item));
    }
  }
  for (size_t fi = 0; fi < fSrc.size(); ++fi) {
    if (fUsed[fi])
      continue;
    auto item = fSrc[fi];
    item.pathCond = notCond.land(item.pathCond);
    if (!item.pathCond.isFalse())
      dst.push_back(std::move(item));
  }
}

template <typename T, typename MatchFn, typename MergeFlagsFn, typename IsDeadFn>
static void mergeBackAlignedGroupsDedup(Z3Ctx &c, std::vector<std::vector<T>> &out,
                                        const std::vector<std::vector<T>> &tGroups,
                                        const std::vector<std::vector<T>> &fGroups,
                                        const Z3Expr &cond, const Z3Expr &notCond,
                                        MatchFn &&sameKey, MergeFlagsFn &&mergeFlags,
                                        IsDeadFn &&isDead) {
  size_t tSz = tGroups.size();
  size_t fSz = fGroups.size();
  size_t mSz = std::max(tSz, fSz);
  out.clear();
  out.resize(mSz);
  const std::vector<T> emptyGrp;
  for (size_t gi = 0; gi < mSz; ++gi) {
    const auto &tg = (gi >= mSz - tSz) ? tGroups[gi - (mSz - tSz)] : emptyGrp;
    const auto &fg = (gi >= mSz - fSz) ? fGroups[gi - (mSz - fSz)] : emptyGrp;
    std::vector<bool> fUsed(fg.size(), false);
    for (auto item : tg) {
      bool matched = false;
      for (size_t fi = 0; fi < fg.size(); ++fi) {
        if (!fUsed[fi] && sameKey(item, fg[fi])) {
          fUsed[fi] = true;
          item.pathCond = combineBranchGuard(cond, notCond, item.pathCond, fg[fi].pathCond);
          mergeFlags(c, cond, item, fg[fi]);
          if (!item.pathCond.isFalse() && !isDead(item))
            out[gi].push_back(std::move(item));
          matched = true;
          break;
        }
      }
      if (!matched) {
        item.pathCond = cond.land(item.pathCond);
        if (!item.pathCond.isFalse() && !isDead(item))
          out[gi].push_back(std::move(item));
      }
    }
    for (size_t fi = 0; fi < fg.size(); ++fi) {
      if (fUsed[fi])
        continue;
      auto item = fg[fi];
      item.pathCond = notCond.land(item.pathCond);
      if (!item.pathCond.isFalse() && !isDead(item))
        out[gi].push_back(std::move(item));
    }
  }
  std::erase_if(out, [](const std::vector<T> &g) { return g.empty(); });
}

} // namespace

//===----------------------------------------------------------------------===//
// Global & Shared Pending-Read / MBarrier / Barrier-Op Hazard Queries
//===----------------------------------------------------------------------===//

void MemoryState::checkPendingGlobalWriteHazard(const Z3Expr &addr, unsigned nbytes,
                                                const Z3Expr &active, Z3Expr &ubOut,
                                                uint32_t skipTmaOpId) const {
  if (pendingTmaStoreGroups_.empty() || active.isFalse() || nbytes == 0)
    return;
  Z3Ctx &c = ctx();
  unsigned pbw = env_.ptrBits;
  Z3Expr na = c.bvVal(nbytes, pbw);
  for (const auto &grp : pendingTmaStoreGroups_) {
    for (const auto &ps : grp) {
      if (skipTmaOpId != 0 && ps.opId == skipTmaOpId)
        continue;
      Z3Expr psAct = active.land(ps.pathCond).land(ps.writePending);
      if (psAct.isFalse())
        continue;
      for (const auto &gw : ps.globalWrites) {
        Z3Expr gAct = psAct.land(gw.active);
        if (gAct.isFalse())
          continue;
        unsigned nb = mlirScalarByteWidth(gw.elemType);
        if (nb == 0)
          continue;
        Z3Expr nbE = c.bvVal(nb, pbw);
        Z3Expr ov = addr.bvsub(gw.addr).bvult(nbE).lor(gw.addr.bvsub(addr).bvult(na));
        recordUB(c, ubOut, gAct.land(ov));
      }
    }
  }
}

void MemoryState::checkPendingGlobalReadHazard(const Z3Expr &addr, unsigned nbytes,
                                               const Z3Expr &active, Z3Expr &ubOut) const {
  if ((barrierPendingWrites_.empty() && curAsyncGroup_.empty() && pendingAsyncGroups_.empty()) ||
      active.isFalse() || nbytes == 0)
    return;
  Z3Ctx &c = ctx();
  unsigned pbw = env_.ptrBits;
  Z3Expr na = c.bvVal(nbytes, pbw);
  auto checkRanges = [&](const std::vector<PendingGlobalRange> &ranges, const Z3Expr &pCond) {
    if (ranges.empty() || pCond.isFalse())
      return;
    Z3Expr baseAct = active.land(pCond);
    if (baseAct.isFalse())
      return;
    for (const auto &gr : ranges) {
      if (gr.nbytes == 0)
        continue;
      Z3Expr gAct = baseAct.land(gr.active);
      if (gAct.isFalse())
        continue;
      Z3Expr nbE = c.bvVal(gr.nbytes, pbw);
      Z3Expr ov = addr.bvsub(gr.addr).bvult(nbE).lor(gr.addr.bvsub(addr).bvult(na));
      recordUB(c, ubOut, gAct.land(ov));
    }
  };
  for (const auto &bw : barrierPendingWrites_)
    checkRanges(bw.globalReads, bw.pathCond);
  for (const auto &cp : curAsyncGroup_)
    checkRanges(cp.globalReads, cp.pathCond);
  for (const auto &grp : pendingAsyncGroups_)
    for (const auto &cp : grp)
      checkRanges(cp.globalReads, cp.pathCond);
}

Z3Expr MemoryState::hasPendingReadFrom(int bufId, const Z3Expr &pathCond) const {
  if (pathCond.isFalse())
    return ctx().boolVal(false);
  std::vector<Z3Expr> conds;
  for (const auto &grp : pendingTmaStoreGroups_)
    for (const auto &ps : grp)
      if (ps.srcBufId == bufId)
        conds.push_back(pathCond.land(ps.pathCond).land(ps.readPending));
  for (const auto &grp : pendingWgmmaGroups_) {
    for (const auto &pw : grp) {
      for (const auto &rd : pw.smemReads)
        if (rd.bufId == bufId)
          conds.push_back(pathCond.land(pw.pathCond).land(pw.smemReadPending));
    }
  }
  for (const auto &br : barrierPendingReads_)
    if (br.srcBufId == bufId)
      conds.push_back(pathCond.land(br.pathCond));
  for (const auto &tc : uncommittedTcGen5_) {
    for (const auto &rd : tc.smemReads)
      if (rd.bufId == bufId)
        conds.push_back(pathCond.land(tc.pathCond));
  }
  return ctx().mkOr(conds);
}

Z3Expr MemoryState::hasPendingReadFrom(const MemDescVal &md, const Z3Expr &pathCond,
                                       const std::vector<SymIdx> *accessFlatIdxs) const {
  if (pathCond.isFalse())
    return ctx().boolVal(false);
  std::vector<Z3Expr> conds;
  auto checkRead = [&](int rBufId, const MemDescVal &rView, const std::vector<SymIdx> &rIdxs,
                       const Z3Expr &rCond) {
    if (rBufId != md.bufId || rCond.isFalse())
      return;
    Z3Expr ov = viewsMayOverlap(rBufId, rView, rIdxs, md, accessFlatIdxs);
    if (!ov.isFalse())
      conds.push_back(pathCond.land(rCond).land(ov));
  };
  for (const auto &grp : pendingTmaStoreGroups_)
    for (const auto &ps : grp)
      checkRead(ps.srcBufId, ps.srcView, ps.srcIndices, ps.pathCond.land(ps.readPending));
  for (const auto &grp : pendingWgmmaGroups_) {
    for (const auto &pw : grp) {
      Z3Expr wc = pw.pathCond.land(pw.smemReadPending);
      for (const auto &rd : pw.smemReads)
        checkRead(rd.bufId, rd.view, rd.flatIndices, wc);
    }
  }
  for (const auto &br : barrierPendingReads_)
    checkRead(br.srcBufId, br.srcView, br.flatIndices, br.pathCond);
  for (const auto &tc : uncommittedTcGen5_) {
    for (const auto &rd : tc.smemReads)
      checkRead(rd.bufId, rd.view, rd.flatIndices, tc.pathCond);
  }
  return ctx().mkOr(conds);
}

Z3Expr MemoryState::hasPendingBarrierOpsForBuf(int bufId, const Z3Expr &pathCond) const {
  if (pathCond.isFalse())
    return ctx().boolVal(false);
  std::vector<Z3Expr> conds;
  for (const auto &bw : barrierPendingWrites_)
    if (bw.bar.bufId == bufId)
      conds.push_back(pathCond.land(bw.pathCond));
  for (const auto &br : barrierPendingReads_)
    if (br.bar.bufId == bufId)
      conds.push_back(pathCond.land(br.pathCond));
  for (const auto &rec : tcGen5Commits_)
    if (rec.bar.bufId == bufId)
      conds.push_back(pathCond.land(rec.pathCond));
  for (const auto &rec : cpAsyncArrives_)
    if (rec.bar.bufId == bufId)
      conds.push_back(pathCond.land(rec.pathCond));
  return ctx().mkOr(conds);
}

Z3Expr MemoryState::hasActiveMBarrierIn(int bufId, const Z3Expr &pathCond) const {
  if (pathCond.isFalse() || mbarriers_.empty())
    return ctx().boolVal(false);
  std::vector<Z3Expr> conds;
  for (const auto &[key, bs] : mbarriers_)
    if (key.bufId == bufId && !bs.valid.isFalse())
      conds.push_back(pathCond.land(bs.valid));
  return ctx().mkOr(conds);
}

Z3Expr MemoryState::hasActiveMBarrierIn(int bufId, const std::vector<SymIdx> &flatIdxs,
                                        const Z3Expr &pathCond) const {
  if (pathCond.isFalse() || mbarriers_.empty())
    return ctx().boolVal(false);
  Z3Ctx &c = ctx();
  std::vector<Z3Expr> conds;
  for (const auto &[key, bs] : mbarriers_) {
    if (key.bufId != bufId || bs.valid.isFalse())
      continue;
    Z3Expr live = pathCond.land(bs.valid);
    if (live.isFalse())
      continue;
    Z3Expr slotBV = c.bvVal(static_cast<uint64_t>(key.slot), 64);
    for (const SymIdx &idx : flatIdxs) {
      if (idx.isStatic) {
        if (idx.staticVal == key.slot) {
          conds.push_back(live);
          break;
        }
      } else {
        Z3Expr hit = live.land(idx.symVal.zextOrTrunc(64).eq(slotBV));
        if (!hit.isFalse())
          conds.push_back(std::move(hit));
      }
    }
  }
  return c.mkOr(conds);
}

//===----------------------------------------------------------------------===//
// MBarrier Resolution & Lifecycle
//===----------------------------------------------------------------------===//

bool MemoryState::resolveBarrierTargets(const MemDescVal &barMd, const Z3Expr &active,
                                        Z3Expr &ubOut,
                                        std::vector<std::pair<MBarrierKey, Z3Expr>> &targetsOut,
                                        std::string &errOut) const {
  targetsOut.clear();
  Z3Ctx &c = ctx();
  if (active.isFalse())
    return true;
  if (barMd.np)
    recordUB(c, ubOut, active.land(barMd.np->lnot()));
  auto bufIt = smem_.find(barMd.bufId);
  if (bufIt == smem_.end()) {
    errOut = "Unknown mbarrier buffer id";
    return false;
  }
  const SharedBuffer &buf = bufIt->second;
  recordUB(c, ubOut, active.land(buf.alive.lnot()));

  auto idxsOpt = resolveViewIndices(barMd, errOut);
  if (!idxsOpt)
    return false;
  if (idxsOpt->size() != 1) {
    errOut = "Expected single-element mbarrier memdesc";
    return false;
  }
  const SymIdx &idx = (*idxsOpt)[0];
  size_t N = buf.numElems;
  if (idx.isStatic) {
    if (idx.staticVal < 0 || static_cast<size_t>(idx.staticVal) >= N) {
      recordUB(c, ubOut, active);
      return true;
    }
    targetsOut.emplace_back(MBarrierKey{barMd.bufId, idx.staticVal}, active);
    return true;
  }

  recordUB(c, ubOut, active.land(idx.symVal.bvuge(c.bvVal(static_cast<uint64_t>(N), 64))));
  if (idx.isStrided && idx.stridedCount <= 16) {
    for (int64_t k = 0; k < idx.stridedCount; ++k) {
      int64_t slot = idx.stridedBase + k * idx.stridedStride;
      Z3Expr eq =
          idx.nonWrapping
              ? idx.stridedDynIdx.eq(c.bvVal(static_cast<uint64_t>(k), idx.stridedDynIdx.bvSize()))
              : idx.symVal.eq(c.bvVal(static_cast<uint64_t>(slot), 64));
      Z3Expr hit = active.land(eq);
      if (!hit.isFalse())
        targetsOut.emplace_back(MBarrierKey{barMd.bufId, slot}, hit);
    }
    return true;
  }
  if (N <= 16) {
    for (size_t s = 0; s < N; ++s) {
      Z3Expr hit = active.land(idx.symVal.eq(c.bvVal(static_cast<uint64_t>(s), 64)));
      if (!hit.isFalse())
        targetsOut.emplace_back(MBarrierKey{barMd.bufId, static_cast<int64_t>(s)}, hit);
    }
    return true;
  }
  errOut = "Dynamic mbarrier array exceeds maximum supported size (16)";
  return false;
}

void MemoryState::maybeCompleteBarrierPhase(MBarrierState &bs, const Z3Expr &hit, Z3Expr &ubOut) {
  Z3Ctx &c = ctx();
  Z3Expr live = hit.land(bs.valid);
  if (live.isFalse())
    return;
  Z3Expr zero = c.bvVal(0, 32);
  Z3Expr one = c.bvVal(1, 32);
  Z3Expr arrDone = bs.arriveCount.eq(zero);
  // If arrivals reached 0 while issuedTx exceeds expectedTx, no future arrive can
  // balance tx-count in this phase -> PTX ISA tx-count underflow UB.
  recordUB(c, ubOut, live.land(arrDone).land(bs.issuedTx.bvugt(bs.expectedTx)));

  Z3Expr phaseDone = live.land(arrDone).land(bs.issuedTx.eq(bs.expectedTx));
  if (phaseDone.isFalse())
    return;
  bs.phase = c.ite(phaseDone, bs.phase.bvxor(one), bs.phase);
  bs.completedPhases = c.ite(phaseDone, bs.completedPhases.bvadd(one), bs.completedPhases);
  bs.arriveCount = c.ite(phaseDone, bs.initCount, bs.arriveCount);
  bs.expectedTx = c.ite(phaseDone, zero, bs.expectedTx);
  bs.issuedTx = c.ite(phaseDone, zero, bs.issuedTx);
}

bool MemoryState::initBarrier(const MemDescVal &barMd, uint32_t count, const Z3Expr &active,
                              Z3Expr &ubOut, std::string &errOut) {
  if (active.isFalse())
    return true;
  Z3Ctx &c = ctx();
  auto idxsOpt = resolveViewIndices(barMd, errOut);
  if (!idxsOpt)
    return false;
  recordUB(c, ubOut, hasPendingWriteTo(barMd, active, &(*idxsOpt)));
  recordUB(c, ubOut, hasPendingReadFrom(barMd, active, &(*idxsOpt)));
  if (count == 0 || count > kMaxMBarrierCount)
    recordUB(c, ubOut, active);
  std::vector<std::pair<MBarrierKey, Z3Expr>> targets;
  if (!resolveBarrierTargets(barMd, active, ubOut, targets, errOut))
    return false;
  Z3Expr cntE = c.bvVal(count, 32);
  Z3Expr zero = c.bvVal(0, 32);
  for (const auto &[key, hit] : targets) {
    auto it = mbarriers_.find(key);
    MBarrierState bs = (it != mbarriers_.end()) ? it->second : defaultMBarrier(c);
    recordUB(c, ubOut, hit.land(bs.valid));
    // Per PTX ISA, mbarrier.init overwrites the backing SMEM slot with opaque hardware state.
    const SharedBuffer &buf = smem_.at(key.bufId);
    Elem poisonElem{defaultScalarVal(c, buf.elemType, env_.ptrBits), c.boolVal(false)};
    applyBufferWrite(key.bufId, {SymIdx::fromConst(key.slot)}, {poisonElem}, hit);
    MBarrierState initSt{c.boolVal(true), cntE, cntE, zero, zero, zero, zero};
    mbarriers_[key] = iteMBarrier(c, hit, initSt, bs);
  }
  return true;
}

bool MemoryState::invalBarrier(const MemDescVal &barMd, const Z3Expr &active, Z3Expr &ubOut,
                               std::string &errOut) {
  if (active.isFalse())
    return true;
  Z3Ctx &c = ctx();
  auto idxsOpt = resolveViewIndices(barMd, errOut);
  if (!idxsOpt)
    return false;
  recordUB(c, ubOut, hasPendingWriteTo(barMd, active, &(*idxsOpt)));
  recordUB(c, ubOut, hasPendingReadFrom(barMd, active, &(*idxsOpt)));
  std::vector<std::pair<MBarrierKey, Z3Expr>> targets;
  if (!resolveBarrierTargets(barMd, active, ubOut, targets, errOut))
    return false;
  Z3Expr zero = c.bvVal(0, 32);
  for (const auto &[key, hit] : targets) {
    auto it = mbarriers_.find(key);
    MBarrierState bs = (it != mbarriers_.end()) ? it->second : defaultMBarrier(c);
    recordUB(c, ubOut, hit.land(bs.valid.lnot()));
    Z3Expr live = hit.land(bs.valid);
    // Per PTX ISA, invalidating an mbarrier in an incomplete phase is UB.
    recordUB(
        c, ubOut,
        live.land(
            bs.arriveCount.ne(bs.initCount).lor(bs.expectedTx.ne(zero)).lor(bs.issuedTx.ne(zero))));
    for (const auto &bw : barrierPendingWrites_)
      if (bw.bar == key)
        recordUB(c, ubOut, hit.land(bw.pathCond));
    for (const auto &br : barrierPendingReads_)
      if (br.bar == key)
        recordUB(c, ubOut, hit.land(br.pathCond));
    Z3Expr notHit = hit.lnot();
    for (auto &rec : tcGen5Commits_) {
      if (rec.bar == key) {
        recordUB(c, ubOut, hit.land(rec.pathCond));
        rec.pathCond = rec.pathCond.land(notHit);
      }
    }
    for (auto &rec : cpAsyncArrives_) {
      if (rec.bar == key) {
        recordUB(c, ubOut, hit.land(rec.pathCond));
        rec.pathCond = rec.pathCond.land(notHit);
      }
    }
    // Per PTX ISA, invalidated mbarrier SMEM holds undefined/poison bytes until overwritten.
    const SharedBuffer &buf = smem_.at(key.bufId);
    Elem poisonElem{defaultScalarVal(c, buf.elemType, env_.ptrBits), c.boolVal(false)};
    applyBufferWrite(key.bufId, {SymIdx::fromConst(key.slot)}, {poisonElem}, hit);
    mbarriers_[key] = iteMBarrier(c, hit, defaultMBarrier(c), bs);
  }
  std::erase_if(tcGen5Commits_, [](const TcGen5CommitRecord &r) { return r.pathCond.isFalse(); });
  std::erase_if(cpAsyncArrives_,
                [](const CpAsyncBarrierArriveRecord &r) { return r.pathCond.isFalse(); });
  return true;
}

bool MemoryState::barrierExpect(const MemDescVal &barMd, uint32_t txBytes, uint32_t arriveDec,
                                const Z3Expr &active, Z3Expr &ubOut, std::string &errOut) {
  if (active.isFalse())
    return true;
  Z3Ctx &c = ctx();
  if (arriveDec == 0)
    recordUB(c, ubOut, active);
  std::vector<std::pair<MBarrierKey, Z3Expr>> targets;
  if (!resolveBarrierTargets(barMd, active, ubOut, targets, errOut))
    return false;
  Z3Expr txE = c.bvVal(txBytes, 32);
  Z3Expr decE = c.bvVal(arriveDec, 32);
  Z3Expr maxE = c.bvVal(kMaxMBarrierCount, 32);
  for (const auto &[key, hit] : targets) {
    auto it = mbarriers_.find(key);
    MBarrierState bs = (it != mbarriers_.end()) ? it->second : defaultMBarrier(c);
    recordUB(c, ubOut, hit.land(bs.valid.lnot()));
    Z3Expr live = hit.land(bs.valid);
    recordUB(c, ubOut, live.land(bs.arriveCount.bvult(decE)));
    Z3Expr newExp = bs.expectedTx.bvadd(txE);
    recordUB(c, ubOut, live.land(newExp.bvult(bs.expectedTx).lor(newExp.bvugt(maxE))));
    bs.expectedTx = c.ite(live, newExp, bs.expectedTx);
    bs.arriveCount = c.ite(live, bs.arriveCount.bvsub(decE), bs.arriveCount);
    maybeCompleteBarrierPhase(bs, hit, ubOut);
    mbarriers_[key] = std::move(bs);
  }
  return true;
}

bool MemoryState::arriveBarrier(const MemDescVal &barMd, uint32_t count, const Z3Expr &active,
                                Z3Expr &ubOut, std::string &errOut) {
  return barrierExpect(barMd, /*txBytes=*/0, count, active, ubOut, errOut);
}

bool MemoryState::waitBarrier(const MemDescVal &barMd, const Z3Expr &reqPhase, const Z3Expr &active,
                              Z3Expr &ubOut, std::string &errOut) {
  if (active.isFalse())
    return true;
  Z3Ctx &c = ctx();
  Z3Expr zero32 = c.bvVal(0, 32);
  Z3Expr reqP32 = reqPhase.zextOrTrunc(32);
  recordUB(c, ubOut, active.land(reqP32.bvugt(c.bvVal(1, 32))));
  std::vector<std::pair<MBarrierKey, Z3Expr>> targets;
  if (!resolveBarrierTargets(barMd, active, ubOut, targets, errOut))
    return false;
  for (const auto &[key, hit] : targets) {
    auto it = mbarriers_.find(key);
    MBarrierState bs = (it != mbarriers_.end()) ? it->second : defaultMBarrier(c);
    recordUB(c, ubOut, hit.land(bs.valid.lnot()));
    Z3Expr live = hit.land(bs.valid);
    // PTX ISA: waiting when completedPhases == 0 is UB (parity 0 deadlocks; parity 1
    // has no immediately preceding completed phase), and waiting on the open phase deadlocks.
    recordUB(c, ubOut, live.land(bs.completedPhases.eq(zero32)));
    recordUB(c, ubOut, live.land(reqP32.eq(bs.phase)));
    Z3Expr waitOk = live.land(reqP32.bvule(c.bvVal(1, 32)))
                        .land(bs.completedPhases.ne(zero32))
                        .land(reqP32.ne(bs.phase));
    if (waitOk.isFalse())
      continue;

    // Collect Blackwell tcgen05 FIFO commit cutoffs satisfied by this wait, and
    // transitively clear earlier commit records in sequential FIFO order.
    struct SatisfiedCommit {
      uint32_t cutoffOpId;
      uint32_t commitSeq;
      Z3Expr done;
    };
    std::vector<SatisfiedCommit> tcCutoffs;
    for (const auto &rec : tcGen5Commits_) {
      if (rec.bar != key || rec.pathCond.isFalse())
        continue;
      Z3Expr recDone = waitOk.land(rec.pathCond).land(rec.issuePhase.bvult(bs.completedPhases));
      if (!recDone.isFalse())
        tcCutoffs.push_back(SatisfiedCommit{rec.cutoffOpId, rec.commitSeq, recDone});
    }
    for (const auto &sc : tcCutoffs) {
      Z3Expr notDone = sc.done.lnot();
      for (auto &rec : tcGen5Commits_)
        if (rec.commitSeq <= sc.commitSeq)
          rec.pathCond = rec.pathCond.land(notDone);
    }
    for (auto &rec : cpAsyncArrives_) {
      if (rec.bar != key || rec.pathCond.isFalse())
        continue;
      Z3Expr recDone = waitOk.land(rec.pathCond).land(rec.issuePhase.bvult(bs.completedPhases));
      if (!recDone.isFalse())
        rec.pathCond = rec.pathCond.land(recDone.lnot());
    }

    // Group completing ops by strictly ascending opId so sequential writes (such as
    // pipelined tc_gen5_mma accumulations) always apply in exact issue order.
    std::map<uint32_t, std::vector<Z3Expr>> opDoneGuards;
    std::map<uint32_t, const BarrierPendingWrite *> opWriteRep;

    for (const auto &bw : barrierPendingWrites_) {
      if (bw.pathCond.isFalse())
        continue;
      if (bw.bar == key) {
        Z3Expr ready = waitOk.land(bw.pathCond).land(bw.issuePhase.bvult(bs.completedPhases));
        if (!ready.isFalse()) {
          opDoneGuards[bw.opId].push_back(ready);
          opWriteRep.try_emplace(bw.opId, &bw);
        }
      }
      if (bw.isTcGen5) {
        for (const auto &sc : tcCutoffs) {
          if (sc.cutoffOpId > 0 && bw.opId <= sc.cutoffOpId) {
            Z3Expr ready = sc.done.land(bw.pathCond);
            if (!ready.isFalse()) {
              opDoneGuards[bw.opId].push_back(ready);
              opWriteRep.try_emplace(bw.opId, &bw);
            }
          }
        }
      }
    }
    for (const auto &br : barrierPendingReads_) {
      if (br.pathCond.isFalse())
        continue;
      if (br.bar == key) {
        Z3Expr ready = waitOk.land(br.pathCond).land(br.issuePhase.bvult(bs.completedPhases));
        if (!ready.isFalse())
          opDoneGuards[br.opId].push_back(ready);
      }
      for (const auto &sc : tcCutoffs) {
        if (sc.cutoffOpId > 0 && br.opId <= sc.cutoffOpId) {
          Z3Expr ready = sc.done.land(br.pathCond);
          if (!ready.isFalse())
            opDoneGuards[br.opId].push_back(ready);
        }
      }
    }

    for (const auto &[opId, guards] : opDoneGuards) {
      Z3Expr done = c.mkOr(guards);
      if (done.isFalse())
        continue;
      if (auto wit = opWriteRep.find(opId); wit != opWriteRep.end()) {
        const BarrierPendingWrite *bw = wit->second;
        applyBufferWrite(bw->dstBufId, bw->flatIndices, bw->values, done);
      }
      Z3Expr notDone = done.lnot();
      for (auto &bw : barrierPendingWrites_)
        if (bw.opId == opId)
          bw.pathCond = bw.pathCond.land(notDone);
      for (auto &br : barrierPendingReads_)
        if (br.opId == opId)
          br.pathCond = br.pathCond.land(notDone);
      for (auto &cp : curAsyncGroup_)
        if (cp.opId == opId)
          cp.pathCond = cp.pathCond.land(notDone);
      for (auto &grp : pendingAsyncGroups_)
        for (auto &cp : grp)
          if (cp.opId == opId)
            cp.pathCond = cp.pathCond.land(notDone);
    }
  }
  std::erase_if(barrierPendingWrites_,
                [](const BarrierPendingWrite &w) { return w.pathCond.isFalse(); });
  std::erase_if(barrierPendingReads_,
                [](const BarrierPendingRead &r) { return r.pathCond.isFalse(); });
  std::erase_if(tcGen5Commits_, [](const TcGen5CommitRecord &r) { return r.pathCond.isFalse(); });
  std::erase_if(cpAsyncArrives_,
                [](const CpAsyncBarrierArriveRecord &r) { return r.pathCond.isFalse(); });
  std::erase_if(curAsyncGroup_, [](const PendingAsyncCopy &cp) { return cp.pathCond.isFalse(); });
  for (auto &grp : pendingAsyncGroups_)
    std::erase_if(grp, [](const PendingAsyncCopy &cp) { return cp.pathCond.isFalse(); });
  return true;
}

bool MemoryState::asyncCopyMbarrierArrive(const MemDescVal &barMd, uint32_t arriveDec,
                                          uint32_t peakInc, const Z3Expr &active, Z3Expr &ubOut,
                                          std::string &errOut) {
  if (active.isFalse())
    return true;
  Z3Ctx &c = ctx();
  std::vector<std::pair<MBarrierKey, Z3Expr>> targets;
  if (!resolveBarrierTargets(barMd, active, ubOut, targets, errOut))
    return false;
  Z3Expr decE = c.bvVal(arriveDec, 32);
  for (const auto &[key, hit] : targets) {
    auto it = mbarriers_.find(key);
    MBarrierState bs = (it != mbarriers_.end()) ? it->second : defaultMBarrier(c);
    recordUB(c, ubOut, hit.land(bs.valid.lnot()));
    Z3Expr live = hit.land(bs.valid);
    if (arriveDec > 0) {
      recordUB(c, ubOut, live.land(bs.arriveCount.bvult(decE)));
    } else if (peakInc > kMaxMBarrierCount) {
      recordUB(c, ubOut, live);
    } else {
      // Default cp.async.mbarrier.arrive increments pending arrival count by up to peakInc
      // across concurrent CTA threads before completion (20-bit counter overflow is UB).
      Z3Expr maxBeforeInc = c.bvVal(kMaxMBarrierCount - peakInc, 32);
      recordUB(c, ubOut, live.land(bs.arriveCount.bvugt(maxBeforeInc)));
    }

    // Record the asynchronous barrier arrival itself so inval_barrier / local_dealloc on this
    // barrier without observing this phase is UB even when no cp.async copies are pending.
    if (!live.isFalse())
      cpAsyncArrives_.push_back(CpAsyncBarrierArriveRecord{key, bs.completedPhases, live});

    // Per PTX ISA (cp.async.mbarrier.arrive), track ALL prior cp.async ops
    // (both committed groups and uncommitted copies) without detaching them from
    // subsequent cp.async.commit_group / wait_group tracking.
    auto attachCopy = [&](const PendingAsyncCopy &cp) {
      Z3Expr cpCond = live.land(cp.pathCond);
      if (cpCond.isFalse())
        return;
      barrierPendingWrites_.push_back(BarrierPendingWrite{
          cp.opId, key, bs.completedPhases, cp.bufId, cp.dstView, cp.flatIndices, cp.values,
          cp.globalReads, cpCond, /*isTcGen5=*/false});
    };
    for (const auto &grp : pendingAsyncGroups_)
      for (const auto &cp : grp)
        attachCopy(cp);
    for (const auto &cp : curAsyncGroup_)
      attachCopy(cp);

    if (arriveDec > 0) {
      bs.arriveCount = c.ite(live, bs.arriveCount.bvsub(decE), bs.arriveCount);
      maybeCompleteBarrierPhase(bs, hit, ubOut);
    }
    mbarriers_[key] = std::move(bs);
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Hopper TMA Async Global<->SMEM Transfers
//===----------------------------------------------------------------------===//

bool MemoryState::enqueueTmaLoad(const MemDescVal &dstView, std::vector<SymIdx> flatIdxs,
                                 std::vector<Elem> vals,
                                 std::vector<PendingGlobalRange> globalReads, uint32_t txBytes,
                                 const MemDescVal &barMd, const Z3Expr &active, Z3Expr &ubOut,
                                 std::string &errOut) {
  if (active.isFalse())
    return true;
  Z3Ctx &c = ctx();
  recordUB(c, ubOut, hasPendingWriteTo(dstView, active, &flatIdxs));
  recordUB(c, ubOut, hasPendingReadFrom(dstView, active, &flatIdxs));
  recordUB(c, ubOut, hasActiveMBarrierIn(dstView.bufId, flatIdxs, active));
  recordUB(c, ubOut, active.land(smem_.at(dstView.bufId).alive.lnot()));

  std::vector<std::pair<MBarrierKey, Z3Expr>> targets;
  if (!resolveBarrierTargets(barMd, active, ubOut, targets, errOut))
    return false;
  Z3Expr txE = c.bvVal(txBytes, 32);
  Z3Expr maxE = c.bvVal(kMaxMBarrierCount, 32);
  uint32_t opId = nextAsyncOpId_++;
  for (const auto &[key, hit] : targets) {
    auto it = mbarriers_.find(key);
    MBarrierState bs = (it != mbarriers_.end()) ? it->second : defaultMBarrier(c);
    recordUB(c, ubOut, hit.land(bs.valid.lnot()));
    Z3Expr live = hit.land(bs.valid);
    Z3Expr newIss = bs.issuedTx.bvadd(txE);
    recordUB(c, ubOut, live.land(newIss.bvult(bs.issuedTx).lor(newIss.bvugt(maxE))));
    if (!live.isFalse()) {
      barrierPendingWrites_.push_back(BarrierPendingWrite{
          opId, key, bs.completedPhases, dstView.bufId, dstView, flatIdxs, vals, globalReads, live,
          /*isTcGen5=*/false});
    }
    bs.issuedTx = c.ite(live, newIss, bs.issuedTx);
    maybeCompleteBarrierPhase(bs, hit, ubOut);
    mbarriers_[key] = std::move(bs);
  }
  return true;
}

void MemoryState::enqueueTmaStore(const MemDescVal &srcView, std::vector<SymIdx> srcIdxs,
                                  std::vector<PendingGlobalWrite> globalWrites,
                                  const Z3Expr &active, Z3Expr &ubOut) {
  if (active.isFalse())
    return;
  Z3Ctx &c = ctx();
  unsigned G = env_.granularity;
  unsigned s = env_.granShift;
  unsigned pbw = env_.ptrBits;
  unsigned slotBits = pbw - s;
  for (const auto &gw : globalWrites) {
    unsigned nb = mlirScalarByteWidth(gw.elemType);
    if (nb == 0)
      continue;
    Z3Expr wAct = active.land(gw.active);
    if (wAct.isFalse())
      continue;
    checkPendingGlobalWriteHazard(gw.addr, nb, wAct, ubOut);
    checkPendingGlobalReadHazard(gw.addr, nb, wAct, ubOut);
    unsigned nSlots = nb / G;
    Z3Expr baseSlot = (s == 0) ? gw.addr : gw.addr.extract(pbw - 1, s);
    std::vector<Z3Expr> valids;
    valids.reserve(nSlots);
    for (unsigned k = 0; k < nSlots; ++k) {
      Z3Expr slot = (k == 0) ? baseSlot : baseSlot.bvadd(c.bvVal(k, slotBits));
      valids.push_back(env_.validWrite.select(slot));
    }
    recordUB(c, ubOut, wAct.land(c.mkAnd(valids).lnot()));
  }
  uint32_t opId = nextAsyncOpId_++;
  std::vector<PendingTmaStore> grp;
  grp.push_back(PendingTmaStore{opId, srcView.bufId, srcView, std::move(srcIdxs),
                                std::move(globalWrites), active, c.boolVal(true), c.boolVal(true)});
  pendingTmaStoreGroups_.push_back(std::move(grp));
}

void MemoryState::commitPendingTmaStore(PendingTmaStore &ps, const Z3Expr &cond, Z3Expr &ubOut) {
  if (cond.isFalse())
    return;
  for (const auto &gw : ps.globalWrites) {
    Z3Expr wAct = cond.land(gw.active);
    if (!wAct.isFalse())
      storeBytes(gw.addr, gw.val, gw.elemType, wAct, ubOut, /*skipTmaOpId=*/ps.opId);
  }
}

void MemoryState::waitTmaStores(int32_t keepNum, bool readOnly, const Z3Expr &active,
                                Z3Expr &ubOut) {
  if (active.isFalse() || pendingTmaStoreGroups_.empty())
    return;
  if (keepNum < 0)
    keepNum = 0;
  size_t n = pendingTmaStoreGroups_.size();
  if (n <= static_cast<size_t>(keepNum))
    return;
  Z3Expr notAct = active.lnot();
  size_t drainCount = n - static_cast<size_t>(keepNum);
  for (size_t gi = 0; gi < drainCount; ++gi) {
    for (auto &ps : pendingTmaStoreGroups_[gi]) {
      Z3Expr rel = active.land(ps.pathCond);
      if (rel.isFalse())
        continue;
      ps.readPending = ps.readPending.land(notAct);
      if (!readOnly) {
        Z3Expr commitCond = rel.land(ps.writePending);
        ps.writePending = ps.writePending.land(notAct);
        commitPendingTmaStore(ps, commitCond, ubOut);
      }
    }
    std::erase_if(pendingTmaStoreGroups_[gi], [](const PendingTmaStore &ps) {
      return ps.pathCond.land(ps.readPending).isFalse() &&
             ps.pathCond.land(ps.writePending).isFalse();
    });
  }
  std::erase_if(pendingTmaStoreGroups_,
                [](const std::vector<PendingTmaStore> &g) { return g.empty(); });
}

void MemoryState::drainAllTmaStores(const Z3Expr &active, Z3Expr &ubOut) {
  if (pendingTmaStoreGroups_.empty() || active.isFalse())
    return;
  auto groups = std::move(pendingTmaStoreGroups_);
  pendingTmaStoreGroups_.clear();
  for (auto &grp : groups) {
    for (auto &ps : grp) {
      Z3Expr cond = active.land(ps.pathCond).land(ps.writePending);
      commitPendingTmaStore(ps, cond, ubOut);
    }
  }
}

//===----------------------------------------------------------------------===//
// Hopper Async WarpGroup MMA (WGMMA)
//===----------------------------------------------------------------------===//

uint32_t MemoryState::enqueueWgmma(std::vector<PendingMemRead> smemReads, const Z3Expr &active) {
  uint32_t id = nextWgmmaId_++;
  if (!active.isFalse()) {
    std::vector<PendingWgmmaOp> grp;
    grp.push_back(
        PendingWgmmaOp{id, std::move(smemReads), active, ctx().boolVal(true), ctx().boolVal(true)});
    pendingWgmmaGroups_.push_back(std::move(grp));
  }
  return id;
}

void MemoryState::waitWgmma(int32_t keepNum, bool releaseSmemReads, const Z3Expr &active) {
  if (active.isFalse() || pendingWgmmaGroups_.empty())
    return;
  if (keepNum < 0)
    keepNum = 0;
  size_t n = pendingWgmmaGroups_.size();
  if (n <= static_cast<size_t>(keepNum))
    return;
  Z3Expr notAct = active.lnot();
  size_t drainCount = n - static_cast<size_t>(keepNum);
  for (size_t gi = 0; gi < drainCount; ++gi) {
    for (auto &pw : pendingWgmmaGroups_[gi]) {
      Z3Expr rel = active.land(pw.pathCond);
      if (rel.isFalse())
        continue;
      pw.resultPending = pw.resultPending.land(notAct);
      if (releaseSmemReads)
        pw.smemReadPending = pw.smemReadPending.land(notAct);
    }
    std::erase_if(pendingWgmmaGroups_[gi], [](const PendingWgmmaOp &pw) {
      return pw.pathCond.land(pw.smemReadPending).isFalse() &&
             pw.pathCond.land(pw.resultPending).isFalse();
    });
  }
  std::erase_if(pendingWgmmaGroups_,
                [](const std::vector<PendingWgmmaOp> &g) { return g.empty(); });
}

void MemoryState::releaseCompletedWgmmaSmemReads(const Z3Expr &active) {
  if (active.isFalse() || pendingWgmmaGroups_.empty())
    return;
  for (auto &grp : pendingWgmmaGroups_) {
    for (auto &pw : grp) {
      Z3Expr rel = active.land(pw.resultPending.lnot());
      if (!rel.isFalse())
        pw.smemReadPending = pw.smemReadPending.land(rel.lnot());
    }
    std::erase_if(grp, [](const PendingWgmmaOp &pw) {
      return pw.pathCond.land(pw.smemReadPending).isFalse() &&
             pw.pathCond.land(pw.resultPending).isFalse();
    });
  }
  std::erase_if(pendingWgmmaGroups_,
                [](const std::vector<PendingWgmmaOp> &g) { return g.empty(); });
}

Z3Expr MemoryState::isWgmmaResultPending(uint32_t wgmmaId, const Z3Expr &active) const {
  if (wgmmaId == 0 || active.isFalse())
    return ctx().boolVal(false);
  std::vector<Z3Expr> conds;
  for (const auto &grp : pendingWgmmaGroups_)
    for (const auto &pw : grp)
      if (pw.wgmmaId == wgmmaId)
        conds.push_back(active.land(pw.pathCond).land(pw.resultPending));
  return ctx().mkOr(conds);
}

//===----------------------------------------------------------------------===//
// Blackwell Async TCGen5 MMA & Commit
//===----------------------------------------------------------------------===//

std::vector<Elem> MemoryState::readBufferForPipelinedTcGen5(int bufId, const MemDescVal &md,
                                                            const std::vector<SymIdx> &flatIdxs,
                                                            const Z3Expr &active,
                                                            Z3Expr &ubOut) const {
  recordUB(ctx(), ubOut, hasPendingWriteTo(md, active, &flatIdxs, /*ignoreTcGen5Writes=*/true));
  std::vector<Elem> out = readBuffer(bufId, flatIdxs, active, ubOut, nullptr);
  if (active.isFalse())
    return out;
  size_t numElems = smem_.at(bufId).numElems;

  // Group all pending TCGen5 writes to bufId by strictly ascending opId and combine
  // their pathConds so split/multi-barrier/dynamic-slot entries are never dropped.
  struct PendingWriteGroup {
    const std::vector<SymIdx> *idxs = nullptr;
    const std::vector<Elem> *vals = nullptr;
    std::vector<Z3Expr> guards;
  };
  std::map<uint32_t, PendingWriteGroup> byOpId;
  for (const auto &bw : barrierPendingWrites_) {
    if (!bw.isTcGen5 || bw.dstBufId != bufId || bw.pathCond.isFalse())
      continue;
    auto &g = byOpId[bw.opId];
    if (!g.idxs) {
      g.idxs = &bw.flatIndices;
      g.vals = &bw.values;
    }
    g.guards.push_back(bw.pathCond);
  }
  for (const auto &tc : uncommittedTcGen5_) {
    if (tc.dBufId != bufId || tc.pathCond.isFalse())
      continue;
    auto &g = byOpId[tc.opId];
    if (!g.idxs) {
      g.idxs = &tc.dIndices;
      g.vals = &tc.dValues;
    }
    g.guards.push_back(tc.pathCond);
  }
  for (const auto &[opId, g] : byOpId) {
    Z3Expr guard = ctx().mkOr(g.guards);
    overlayWriteOntoElems(ctx(), out, flatIdxs, *g.idxs, *g.vals, guard, numElems);
  }
  return out;
}

uint32_t MemoryState::enqueueTcGen5Async(const MemDescVal &dView, std::vector<SymIdx> dIdxs,
                                         std::vector<Elem> dVals,
                                         std::vector<PendingMemRead> smemReads,
                                         const Z3Expr &active) {
  uint32_t id = nextAsyncOpId_++;
  if (!active.isFalse()) {
    uncommittedTcGen5_.push_back(PendingTcGen5Op{id, dView.bufId, dView, std::move(dIdxs),
                                                 std::move(dVals), std::move(smemReads), active});
  }
  return id;
}

bool MemoryState::commitTcGen5ToBarriers(llvm::ArrayRef<std::pair<MemDescVal, Z3Expr>> bars,
                                         Z3Expr &ubOut, std::string &errOut) {
  Z3Ctx &c = ctx();
  Z3Expr one = c.bvVal(1, 32);
  uint32_t cutoffOpId = (nextAsyncOpId_ > 1) ? (nextAsyncOpId_ - 1) : 0;
  std::vector<Z3Expr> committedGuards;
  for (const auto &[barMd, barAct] : bars) {
    if (barAct.isFalse())
      continue;
    std::vector<std::pair<MBarrierKey, Z3Expr>> targets;
    if (!resolveBarrierTargets(barMd, barAct, ubOut, targets, errOut))
      return false;
    for (const auto &[key, hit] : targets) {
      auto it = mbarriers_.find(key);
      MBarrierState bs = (it != mbarriers_.end()) ? it->second : defaultMBarrier(c);
      recordUB(c, ubOut, hit.land(bs.valid.lnot()));
      Z3Expr live = hit.land(bs.valid);
      recordUB(c, ubOut, live.land(bs.arriveCount.bvult(one)));
      if (!live.isFalse()) {
        committedGuards.push_back(live);
        // Record FIFO commit cutoff even when uncommittedTcGen5_ is empty or cutoffOpId == 0:
        // per Triton/PTX tcgen05 semantics, every commit issues an ordered async arrival.
        uint32_t cSeq = nextTcGen5CommitSeq_++;
        tcGen5Commits_.push_back(
            TcGen5CommitRecord{key, bs.completedPhases, cutoffOpId, cSeq, live});
      }

      for (const auto &tc : uncommittedTcGen5_) {
        Z3Expr tcCond = live.land(tc.pathCond);
        if (tcCond.isFalse())
          continue;
        barrierPendingWrites_.push_back(BarrierPendingWrite{tc.opId,
                                                            key,
                                                            bs.completedPhases,
                                                            tc.dBufId,
                                                            tc.dView,
                                                            tc.dIndices,
                                                            tc.dValues,
                                                            {},
                                                            tcCond,
                                                            /*isTcGen5=*/true});
        for (const auto &rd : tc.smemReads) {
          barrierPendingReads_.push_back(BarrierPendingRead{
              tc.opId, key, bs.completedPhases, rd.bufId, rd.view, rd.flatIndices, tcCond});
        }
      }
      bs.arriveCount = c.ite(live, bs.arriveCount.bvsub(one), bs.arriveCount);
      maybeCompleteBarrierPhase(bs, hit, ubOut);
      mbarriers_[key] = std::move(bs);
    }
  }
  Z3Expr anyCommitted = c.mkOr(committedGuards);
  if (!anyCommitted.isFalse()) {
    Z3Expr notCommitted = anyCommitted.lnot();
    for (auto &tc : uncommittedTcGen5_)
      tc.pathCond = tc.pathCond.land(notCommitted);
    std::erase_if(uncommittedTcGen5_,
                  [](const PendingTcGen5Op &tc) { return tc.pathCond.isFalse(); });
  }
  return true;
}

void MemoryState::drainAllTcGen5(const Z3Expr &active) {
  if (active.isFalse())
    return;
  Z3Ctx &c = ctx();
  struct PendingTcWrite {
    int dstBufId = -1;
    const std::vector<SymIdx> *idxs = nullptr;
    const std::vector<Elem> *vals = nullptr;
    std::vector<Z3Expr> guards;
  };
  std::map<uint32_t, PendingTcWrite> byOpId;
  for (const auto &bw : barrierPendingWrites_) {
    if (!bw.isTcGen5 || bw.pathCond.isFalse())
      continue;
    Z3Expr ready = active.land(bw.pathCond);
    if (ready.isFalse())
      continue;
    auto &g = byOpId[bw.opId];
    if (!g.idxs) {
      g.dstBufId = bw.dstBufId;
      g.idxs = &bw.flatIndices;
      g.vals = &bw.values;
    }
    g.guards.push_back(ready);
  }
  for (const auto &tc : uncommittedTcGen5_) {
    if (tc.pathCond.isFalse())
      continue;
    Z3Expr ready = active.land(tc.pathCond);
    if (ready.isFalse())
      continue;
    auto &g = byOpId[tc.opId];
    if (!g.idxs) {
      g.dstBufId = tc.dBufId;
      g.idxs = &tc.dIndices;
      g.vals = &tc.dValues;
    }
    g.guards.push_back(ready);
  }
  for (const auto &[opId, g] : byOpId)
    applyBufferWrite(g.dstBufId, *g.idxs, *g.vals, c.mkOr(g.guards));

  Z3Expr notAct = active.lnot();
  for (auto &bw : barrierPendingWrites_)
    if (bw.isTcGen5)
      bw.pathCond = bw.pathCond.land(notAct);
  for (auto &br : barrierPendingReads_)
    br.pathCond = br.pathCond.land(notAct);
  for (auto &tc : uncommittedTcGen5_)
    tc.pathCond = tc.pathCond.land(notAct);
  for (auto &rec : tcGen5Commits_)
    rec.pathCond = rec.pathCond.land(notAct);
  std::erase_if(barrierPendingWrites_,
                [](const BarrierPendingWrite &w) { return w.pathCond.isFalse(); });
  std::erase_if(barrierPendingReads_,
                [](const BarrierPendingRead &r) { return r.pathCond.isFalse(); });
  std::erase_if(uncommittedTcGen5_,
                [](const PendingTcGen5Op &tc) { return tc.pathCond.isFalse(); });
  std::erase_if(tcGen5Commits_, [](const TcGen5CommitRecord &r) { return r.pathCond.isFalse(); });
}

//===----------------------------------------------------------------------===//
// Branch Merging for Async State
//===----------------------------------------------------------------------===//

void MemoryState::mergeAsyncStateFromIf(const Z3Expr &cond, const MemorySnapshot &tSnap,
                                        const MemorySnapshot &fSnap) {
  Z3Ctx &c = ctx();
  Z3Expr notCond = cond.lnot();

  mbarriers_.clear();
  for (const auto &[key, tb] : tSnap.mbarriers) {
    auto it = fSnap.mbarriers.find(key);
    MBarrierState fb = (it != fSnap.mbarriers.end()) ? it->second : defaultMBarrier(c);
    mbarriers_[key] = iteMBarrier(c, cond, tb, fb);
  }
  for (const auto &[key, fb] : fSnap.mbarriers) {
    if (!mbarriers_.count(key))
      mbarriers_[key] = iteMBarrier(c, cond, defaultMBarrier(c), fb);
  }

  barrierPendingWrites_.clear();
  mergeGuardedVecDedup(
      barrierPendingWrites_, tSnap.barrierPendingWrites, fSnap.barrierPendingWrites, cond, notCond,
      [](const BarrierPendingWrite &a, const BarrierPendingWrite &b) {
        return a.opId == b.opId && a.bar == b.bar && a.issuePhase.raw() == b.issuePhase.raw();
      });

  barrierPendingReads_.clear();
  mergeGuardedVecDedup(barrierPendingReads_, tSnap.barrierPendingReads, fSnap.barrierPendingReads,
                       cond, notCond, [](const BarrierPendingRead &a, const BarrierPendingRead &b) {
                         return a.opId == b.opId && a.bar == b.bar &&
                                a.issuePhase.raw() == b.issuePhase.raw() &&
                                a.srcBufId == b.srcBufId &&
                                sameSymIdxs(a.flatIndices, b.flatIndices);
                       });

  uncommittedTcGen5_.clear();
  mergeGuardedVecDedup(
      uncommittedTcGen5_, tSnap.uncommittedTcGen5, fSnap.uncommittedTcGen5, cond, notCond,
      [](const PendingTcGen5Op &a, const PendingTcGen5Op &b) { return a.opId == b.opId; });

  tcGen5Commits_.clear();
  mergeGuardedVecDedup(tcGen5Commits_, tSnap.tcGen5Commits, fSnap.tcGen5Commits, cond, notCond,
                       [](const TcGen5CommitRecord &a, const TcGen5CommitRecord &b) {
                         return a.commitSeq == b.commitSeq && a.bar == b.bar &&
                                a.cutoffOpId == b.cutoffOpId &&
                                a.issuePhase.raw() == b.issuePhase.raw();
                       });

  cpAsyncArrives_.clear();
  mergeGuardedVecDedup(
      cpAsyncArrives_, tSnap.cpAsyncArrives, fSnap.cpAsyncArrives, cond, notCond,
      [](const CpAsyncBarrierArriveRecord &a, const CpAsyncBarrierArriveRecord &b) {
        return a.bar == b.bar && a.issuePhase.raw() == b.issuePhase.raw();
      });

  mergeBackAlignedGroupsDedup(
      c, pendingTmaStoreGroups_, tSnap.pendingTmaStoreGroups, fSnap.pendingTmaStoreGroups, cond,
      notCond, [](const PendingTmaStore &a, const PendingTmaStore &b) { return a.opId == b.opId; },
      [](Z3Ctx &ctx, const Z3Expr &cd, PendingTmaStore &t, const PendingTmaStore &f) {
        if (t.readPending.raw() != f.readPending.raw())
          t.readPending = ctx.ite(cd, t.readPending, f.readPending);
        if (t.writePending.raw() != f.writePending.raw())
          t.writePending = ctx.ite(cd, t.writePending, f.writePending);
      },
      [](const PendingTmaStore &ps) {
        return ps.pathCond.land(ps.readPending).isFalse() &&
               ps.pathCond.land(ps.writePending).isFalse();
      });

  mergeBackAlignedGroupsDedup(
      c, pendingWgmmaGroups_, tSnap.pendingWgmmaGroups, fSnap.pendingWgmmaGroups, cond, notCond,
      [](const PendingWgmmaOp &a, const PendingWgmmaOp &b) { return a.wgmmaId == b.wgmmaId; },
      [](Z3Ctx &ctx, const Z3Expr &cd, PendingWgmmaOp &t, const PendingWgmmaOp &f) {
        if (t.smemReadPending.raw() != f.smemReadPending.raw())
          t.smemReadPending = ctx.ite(cd, t.smemReadPending, f.smemReadPending);
        if (t.resultPending.raw() != f.resultPending.raw())
          t.resultPending = ctx.ite(cd, t.resultPending, f.resultPending);
      },
      [](const PendingWgmmaOp &pw) {
        return pw.pathCond.land(pw.smemReadPending).isFalse() &&
               pw.pathCond.land(pw.resultPending).isFalse();
      });
}

} // namespace veriton
