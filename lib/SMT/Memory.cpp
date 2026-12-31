#include "veriton/Memory.h"

#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <algorithm>
#include <bit>
#include <cassert>

using namespace mlir;

namespace veriton {

//===----------------------------------------------------------------------===//
// Symbolic Scalar Helpers
//===----------------------------------------------------------------------===//

std::optional<Z3Sort> mlirScalarToZ3Sort(Z3Ctx &ctx, Type ty, unsigned ptrBits) {
  if (isa<IndexType>(ty))
    return ctx.bvSort(64);
  if (auto it = dyn_cast<IntegerType>(ty)) {
    if (it.getWidth() == 0)
      return std::nullopt;
    return ctx.bvSort(it.getWidth());
  }
  if (auto pt = dyn_cast<triton::PointerType>(ty)) {
    Type pty = pt.getPointeeType();
    if (isa<ShapedType, triton::TensorDescType>(pty))
      return std::nullopt;
    if (!mlirScalarToZ3Sort(ctx, pty, ptrBits))
      return std::nullopt;
    return ctx.bvSort(ptrBits);
  }
  if (isa<Float16Type>(ty))
    return ctx.fpSort(5, 11);
  if (isa<BFloat16Type>(ty))
    return ctx.fpSort(8, 8);
  if (isa<Float32Type>(ty))
    return ctx.fpSort(8, 24);
  if (isa<Float64Type>(ty))
    return ctx.fpSort(11, 53);
  if (isa<Float8E5M2Type>(ty))
    return ctx.fpSort(5, 3);
  if (isa<Float8E4M3FNType>(ty))
    return ctx.bvSort(8);
  return std::nullopt;
}

Z3Expr defaultScalarVal(Z3Ctx &ctx, Type ty, unsigned ptrBits) {
  auto sortOpt = mlirScalarToZ3Sort(ctx, ty, ptrBits);
  assert(sortOpt.has_value());
  if (sortOpt->isFP())
    return ctx.fpZero(*sortOpt, false);
  return ctx.bvVal(0, sortOpt->bvSize());
}

static Z3Expr canonicalQNaNBV(Z3Ctx &ctx, const Z3Sort &fpSort) {
  unsigned eb = fpSort.fpEBits();
  unsigned sb = fpSort.fpSBits();
  unsigned mb = sb - 1;
  uint64_t expMask = ((1ULL << eb) - 1ULL) << mb;
  uint64_t quietBit = 1ULL << (mb - 1);
  return ctx.bvVal(expMask | quietBit, eb + sb);
}

Z3Expr elemToBV(Z3Ctx &ctx, const Elem &e) {
  if (!e.val.sort().isFP())
    return e.val;
  if (e.rawBits)
    return *e.rawBits;
  // Map arithmetic NaNs to the canonical GPU quiet NaN bit-pattern rather than
  // exposing Z3's shared unconstrained fp.to_ieee_bv(NaN) UF.
  Z3Sort s = e.val.sort();
  return ctx.ite(e.val.fpIsNaN(), canonicalQNaNBV(ctx, s), e.val.fpToIEEEBV());
}

Z3Expr elemAnyZero(Z3Ctx &ctx, const Elem &e) {
  return e.anyZero ? *e.anyZero : ctx.boolVal(false);
}

Elem iteElem(Z3Ctx &ctx, const Z3Expr &c, const Elem &a, const Elem &b) {
  if (c.isTrue())
    return a;
  if (c.isFalse())
    return b;
  if (sameElem(a, b))
    return a;
  std::optional<Z3Expr> rb;
  if (a.rawBits || b.rawBits)
    rb = ctx.ite(c, elemToBV(ctx, a), elemToBV(ctx, b));
  std::optional<Z3Expr> az;
  if (a.anyZero || b.anyZero)
    az = ctx.ite(c, elemAnyZero(ctx, a), elemAnyZero(ctx, b));
  return Elem{ctx.ite(c, a.val, b.val), ctx.ite(c, a.np, b.np), rb, az};
}

//===----------------------------------------------------------------------===//
// GlobalMemEnv & MemoryState
//===----------------------------------------------------------------------===//

GlobalMemEnv::GlobalMemEnv(Z3Ctx &c, const GlobalMemConfig &cfg)
    : ctx(c), granularity(cfg.granularity ? cfg.granularity : 1u),
      granShift(static_cast<unsigned>(std::countr_zero(granularity))),
      ptrBits(cfg.ptrBits ? cfg.ptrBits : 64u), allowPoisonInput(cfg.allowPoisonInput),
      initMemNpAllTrue(!cfg.allowPoisonInput), trackFPRawBits(cfg.trackFPRawBits) {
  assert((granularity & (granularity - 1)) == 0 && granularity <= 8);
  assert(ptrBits > granShift && ptrBits <= 64);
  unsigned slotBits = ptrBits - granShift;
  auto slotSort = ctx.bvSort(slotBits);
  auto valSort = ctx.bvSort(8 * granularity);
  auto bSort = ctx.boolSort();
  initMem = ctx.constVar("init_mem", ctx.arraySort(slotSort, valSort));
  initMemNp = cfg.allowPoisonInput ? ctx.constVar("init_mem_np", ctx.arraySort(slotSort, bSort))
                                   : ctx.constArray(slotSort, ctx.boolVal(true));
  validRead = ctx.constVar("valid_read", ctx.arraySort(slotSort, bSort));
  validWrite = ctx.constVar("valid_write", ctx.arraySort(slotSort, bSort));
}

static Elem decodeLoadedBV(Z3Ctx &ctx, const Z3Expr &rawBV, const Z3Expr &np, Type elemTy,
                           unsigned nbytes, unsigned ptrBits, bool trackFPRawBits) {
  auto sortOpt = mlirScalarToZ3Sort(ctx, elemTy, ptrBits);
  assert(sortOpt.has_value());
  if (sortOpt->isFP()) {
    unsigned bw = mlirScalarBitWidth(elemTy);
    Z3Expr bits = (bw < 8 * nbytes) ? rawBV.extract(bw - 1, 0) : rawBV;
    std::optional<Z3Expr> rb = trackFPRawBits ? std::optional<Z3Expr>(bits) : std::nullopt;
    return Elem{ctx.fpFromBV(bits, *sortOpt), np, std::move(rb), std::nullopt};
  }
  unsigned sbw = sortOpt->bvSize();
  Z3Expr v = (sbw < 8 * nbytes) ? rawBV.extract(sbw - 1, 0) : rawBV;
  return Elem{v, np};
}

Elem GlobalMemEnv::getVolatileRead(const Z3Expr &seqIdx, Type elemTy) {
  unsigned nbytes = mlirScalarByteWidth(elemTy);
  auto it = volatileReadArrs.find(nbytes);
  if (it == volatileReadArrs.end()) {
    Z3Sort idxSort = ctx.bvSort(32);
    std::string nm = "vol_read_b" + std::to_string(nbytes);
    Z3Expr valArr = ctx.constVar(nm, ctx.arraySort(idxSort, ctx.bvSort(8 * nbytes)));
    Z3Expr npArr = allowPoisonInput
                       ? ctx.constVar(nm + "_np", ctx.arraySort(idxSort, ctx.boolSort()))
                       : ctx.constArray(idxSort, ctx.boolVal(true));
    it = volatileReadArrs.emplace(nbytes, std::make_pair(valArr, npArr)).first;
  }
  Z3Expr rawBV = it->second.first.select(seqIdx);
  Z3Expr np = allowPoisonInput ? it->second.second.select(seqIdx) : ctx.boolVal(true);
  return decodeLoadedBV(ctx, rawBV, np, elemTy, nbytes, ptrBits, trackFPRawBits);
}

MemoryState::MemoryState(GlobalMemEnv &env)
    : env_(env), mem_(env.initMem), memNp_(env.initMemNp), memNpAllTrue_(env.initMemNpAllTrue),
      activeVolCount_(env.ctx.bvVal(0, 32)) {}

void MemoryState::recordUB(Z3Ctx &c, Z3Expr &ubOut, const Z3Expr &cond) {
  if (cond.isFalse())
    return;
  ubOut = cond.isTrue() ? c.boolVal(true) : ubOut.lor(cond);
}

// ---- Global flat byte-addressed memory (slot-granular when proven aligned) ----

namespace {

struct SlotAddrInfo {
  Z3_ast baseAst = nullptr;
  uint64_t constOff = 0;
  bool isConstSlot = false;
  uint64_t constSlotVal = 0;
};

// Decompose a slot address into (baseAst, constOff) modulo 2^slotBits for sound
// syntactic store-to-load forwarding: base + c1 != base + c2 iff c1 != c2 (mod 2^W).
static SlotAddrInfo decomposeSlotAddr(const Z3Expr &slot, unsigned slotBits) {
  SlotAddrInfo info;
  uint64_t cv = 0;
  if (slotBits <= 64 && slot.isBVNumeral(cv)) {
    info.isConstSlot = true;
    info.constSlotVal = maskBits(cv, slotBits);
    info.baseAst = nullptr;
    info.constOff = info.constSlotVal;
    return info;
  }
  Z3_context c = slot.ctx();
  Z3_ast cur = slot.raw();
  uint64_t off = 0;
  for (unsigned depth = 0; depth < 4 && slotBits <= 64; ++depth) {
    if (Z3_get_ast_kind(c, cur) != Z3_APP_AST)
      break;
    Z3_app app = Z3_to_app(c, cur);
    if (Z3_get_decl_kind(c, Z3_get_app_decl(c, app)) != Z3_OP_BADD ||
        Z3_get_app_num_args(c, app) != 2)
      break;
    Z3Expr a0(c, Z3_get_app_arg(c, app, 0));
    Z3Expr a1(c, Z3_get_app_arg(c, app, 1));
    uint64_t k = 0;
    if (a1.isBVNumeral(k)) {
      off = maskBits(off + k, slotBits);
      cur = a0.raw();
    } else if (a0.isBVNumeral(k)) {
      off = maskBits(off + k, slotBits);
      cur = a1.raw();
    } else {
      break;
    }
  }
  info.baseAst = cur;
  info.constOff = off;
  return info;
}

static Z3Expr slotsPermitted(Z3Ctx &ctx, const Z3Expr &permArr, const Z3Expr &baseSlot,
                             unsigned nSlots, unsigned slotBits) {
  std::vector<Z3Expr> valids;
  valids.reserve(nSlots);
  for (unsigned k = 0; k < nSlots; ++k) {
    Z3Expr slot = (k == 0) ? baseSlot : baseSlot.bvadd(ctx.bvVal(k, slotBits));
    valids.push_back(permArr.select(slot));
  }
  return ctx.mkAnd(valids);
}

static void mergeGuardedCopies(std::vector<PendingAsyncCopy> &dst,
                               const std::vector<PendingAsyncCopy> &tSrc,
                               const std::vector<PendingAsyncCopy> &fSrc, const Z3Expr &cond,
                               const Z3Expr &notCond) {
  std::vector<bool> fUsed(fSrc.size(), false);
  for (auto tc : tSrc) {
    bool matched = false;
    for (size_t fi = 0; fi < fSrc.size(); ++fi) {
      if (!fUsed[fi] && fSrc[fi].opId != 0 && fSrc[fi].opId == tc.opId) {
        fUsed[fi] = true;
        tc.pathCond = (tc.pathCond.raw() == fSrc[fi].pathCond.raw())
                          ? tc.pathCond
                          : cond.land(tc.pathCond).lor(notCond.land(fSrc[fi].pathCond));
        if (!tc.pathCond.isFalse())
          dst.push_back(std::move(tc));
        matched = true;
        break;
      }
    }
    if (!matched) {
      tc.pathCond = cond.land(tc.pathCond);
      if (!tc.pathCond.isFalse())
        dst.push_back(std::move(tc));
    }
  }
  for (size_t fi = 0; fi < fSrc.size(); ++fi) {
    if (fUsed[fi])
      continue;
    auto fc = fSrc[fi];
    fc.pathCond = notCond.land(fc.pathCond);
    if (!fc.pathCond.isFalse())
      dst.push_back(std::move(fc));
  }
}

} // namespace

Elem MemoryState::loadBytes(const Z3Expr &addr, unsigned nbytes, Type elemTy, const Z3Expr &active,
                            Z3Expr &ubOut) {
  unsigned G = env_.granularity;
  unsigned s = env_.granShift;
  unsigned pbw = env_.ptrBits;
  unsigned slotBits = pbw - s;
  assert(nbytes % G == 0 && "load byte width must be a multiple of memory granularity");
  unsigned nSlots = nbytes / G;
  Z3Expr baseSlot = (s == 0) ? addr : addr.extract(pbw - 1, s);
  checkPendingGlobalWriteHazard(addr, nbytes, active, ubOut);

  std::vector<Z3Expr> valids;
  std::vector<Z3Expr> chunks;
  std::vector<Z3Expr> nps;
  valids.reserve(nSlots);
  chunks.reserve(nSlots);
  if (!memNpAllTrue_)
    nps.reserve(nSlots);
  for (unsigned k = 0; k < nSlots; ++k) {
    Z3Expr slot = (k == 0) ? baseSlot : baseSlot.bvadd(ctx().bvVal(k, slotBits));
    valids.push_back(env_.validRead.select(slot));

    // Sound syntactic store-to-load forwarding + bounded read-over-write unrolling:
    // scan recentStores_ backwards for an unconditional exact slot match s_h.
    // If found with <= 16 intervening may-alias stores, resolve directly to a
    // pure-BV ite chain (completely eliminating the global Array from the term!).
    bool forwarded = false;
    if (!recentStores_.empty()) {
      SlotAddrInfo q = decomposeSlotAddr(slot, slotBits);
      constexpr unsigned kMaxMayAliasIntervening = 16;
      std::vector<size_t> mayAliasIdxs;
      std::optional<size_t> baseHitIdx;
      for (size_t rev = recentStores_.size(); rev > 0; --rev) {
        size_t idx = rev - 1;
        const auto &st = recentStores_[idx];
        if (st.active.isFalse())
          continue;
        bool sameSlot = (st.slot.raw() == slot.raw()) ||
                        (q.isConstSlot && st.isConstSlot && q.constSlotVal == st.constSlotVal) ||
                        (!q.isConstSlot && !st.isConstSlot && q.baseAst == st.baseAst &&
                         q.constOff == st.constOff);
        if (sameSlot && st.active.isTrue()) {
          baseHitIdx = idx;
          break;
        }
        bool provablyDisjoint =
            !sameSlot && ((q.isConstSlot && st.isConstSlot && q.constSlotVal != st.constSlotVal) ||
                          (!q.isConstSlot && !st.isConstSlot && q.baseAst == st.baseAst &&
                           q.constOff != st.constOff));
        if (provablyDisjoint)
          continue;
        if (mayAliasIdxs.size() >= kMaxMayAliasIntervening)
          break;
        mayAliasIdxs.push_back(idx);
      }
      if (baseHitIdx) {
        Z3Expr val = recentStores_[*baseHitIdx].val;
        Z3Expr np = recentStores_[*baseHitIdx].np;
        for (auto it = mayAliasIdxs.rbegin(); it != mayAliasIdxs.rend(); ++it) {
          const auto &st = recentStores_[*it];
          Z3Expr hit = st.active.land(slot.eq(st.slot));
          val = ctx().ite(hit, st.val, val);
          if (!memNpAllTrue_)
            np = ctx().ite(hit, st.np, np);
        }
        chunks.push_back(std::move(val));
        if (!memNpAllTrue_)
          nps.push_back(std::move(np));
        forwarded = true;
      }
    }
    if (!forwarded) {
      hasReadInitMem_ = true;
      chunks.push_back(mem_.select(slot));
      if (!memNpAllTrue_)
        nps.push_back(memNp_.select(slot));
    }
  }
  recordUB(ctx(), ubOut, active.land(ctx().mkAnd(valids).lnot()));

  Z3Expr rawBV = chunks[nSlots - 1];
  for (int k = static_cast<int>(nSlots) - 2; k >= 0; --k)
    rawBV = rawBV.concat(chunks[k]);
  Z3Expr allNp = memNpAllTrue_ ? ctx().boolVal(true) : ctx().mkAnd(nps);
  return decodeLoadedBV(ctx(), rawBV, allNp, elemTy, nbytes, pbw, env_.trackFPRawBits);
}

Elem MemoryState::loadVolatileBytes(const Z3Expr &addr, unsigned nbytes, Type elemTy,
                                    const Z3Expr &active, Z3Expr &ubOut) {
  if (active.isFalse())
    return Elem{defaultScalarVal(ctx(), elemTy, env_.ptrBits), ctx().boolVal(false)};
  unsigned G = env_.granularity;
  unsigned s = env_.granShift;
  unsigned pbw = env_.ptrBits;
  unsigned slotBits = pbw - s;
  assert(nbytes % G == 0 && "volatile load byte width must be a multiple of memory granularity");
  unsigned nSlots = nbytes / G;
  Z3Expr baseSlot = (s == 0) ? addr : addr.extract(pbw - 1, s);
  checkPendingGlobalWriteHazard(addr, nbytes, active, ubOut);
  recordUB(ctx(), ubOut,
           active.land(slotsPermitted(ctx(), env_.validRead, baseSlot, nSlots, slotBits).lnot()));
  Z3Expr curIdx = allPriorVolTrue_ ? ctx().bvVal(static_cast<uint64_t>(volatileEvents_.size()), 32)
                                   : activeVolCount_;
  Elem res = env_.getVolatileRead(curIdx, elemTy);
  if (active.isTrue()) {
    if (allPriorVolTrue_)
      activeVolCount_ = ctx().bvVal(static_cast<uint64_t>(volatileEvents_.size() + 1), 32);
    else
      activeVolCount_ = activeVolCount_.bvadd(ctx().bvVal(1, 32));
  } else {
    Z3Expr step = ctx().ite(active, ctx().bvVal(1, 32), ctx().bvVal(0, 32));
    if (allPriorVolTrue_ && volatileEvents_.empty())
      activeVolCount_ = step;
    else
      activeVolCount_ = curIdx.bvadd(step);
    allPriorVolTrue_ = false;
  }
  volatileEvents_.push_back(VolatileEvent{active, addr, nbytes});
  return res;
}

void MemoryState::storeBytes(const Z3Expr &addr, const Elem &e, Type elemTy, const Z3Expr &active,
                             Z3Expr &ubOut, uint32_t skipTmaOpId) {
  if (active.isFalse())
    return;
  unsigned nbytes = mlirScalarByteWidth(elemTy);
  unsigned G = env_.granularity;
  unsigned s = env_.granShift;
  unsigned pbw = env_.ptrBits;
  unsigned slotBits = pbw - s;
  assert(nbytes % G == 0 && "store byte width must be a multiple of memory granularity");
  unsigned nSlots = nbytes / G;
  Z3Expr baseSlot = (s == 0) ? addr : addr.extract(pbw - 1, s);
  checkPendingGlobalWriteHazard(addr, nbytes, active, ubOut, skipTmaOpId);
  checkPendingGlobalReadHazard(addr, nbytes, active, ubOut);
  recordUB(ctx(), ubOut,
           active.land(slotsPermitted(ctx(), env_.validWrite, baseSlot, nSlots, slotBits).lnot()));
  bool dupRange = false;
  for (const auto &wr : writtenAddrs_) {
    if (wr.baseSlot.raw() == baseSlot.raw() && wr.nSlots == nSlots &&
        wr.active.raw() == active.raw()) {
      dupRange = true;
      break;
    }
  }
  if (!dupRange)
    writtenAddrs_.push_back(WrittenRange{baseSlot, nSlots, active});

  Z3Expr rawBV = elemToBV(ctx(), e);
  if (rawBV.bvSize() < nbytes * 8)
    rawBV = rawBV.zext(nbytes * 8 - rawBV.bvSize());

  bool updateNp = !(memNpAllTrue_ && e.np.isTrue());
  if (updateNp)
    memNpAllTrue_ = false;

  unsigned slotValBits = 8 * G;
  constexpr size_t kMaxRecentStores = 64;
  for (unsigned k = 0; k < nSlots; ++k) {
    Z3Expr slot = (k == 0) ? baseSlot : baseSlot.bvadd(ctx().bvVal(k, slotBits));
    Z3Expr chunk =
        (nSlots == 1) ? rawBV : rawBV.extract(slotValBits * (k + 1) - 1, slotValBits * k);
    mem_ = mem_.store(slot, ctx().ite(active, chunk, mem_.select(slot)));
    if (updateNp)
      memNp_ = memNp_.store(slot, ctx().ite(active, e.np, memNp_.select(slot)));
    SlotAddrInfo si = decomposeSlotAddr(slot, slotBits);
    if (recentStores_.size() >= kMaxRecentStores) {
      recentStores_.erase(recentStores_.begin());
      memHistoryComplete_ = false;
    }
    recentStores_.push_back(SlotStoreEntry{slot, si.baseAst, si.constOff, si.isConstSlot,
                                           si.constSlotVal, chunk, e.np, active});
  }
}

MemoryRefinementQuery MemoryState::buildGlobalRefinementMismatch(const MemoryState &tgt) const {
  MemoryRefinementQuery q;
  if (writtenAddrs_.empty() && tgt.writtenAddrs_.empty())
    return q;

  unsigned s = env_.granShift;
  unsigned slotBits = env_.ptrBits - s;

  q.hasWrites = true;
  Z3Expr probeSlot = ctx().constVar("mem_probe_addr", ctx().bvSort(slotBits));
  q.probeAddr = (s == 0) ? probeSlot : probeSlot.concat(ctx().bvVal(0, s));
  std::vector<Z3Expr> writtenConds;
  auto addRanges = [&](const std::vector<WrittenRange> &rs) {
    for (const auto &r : rs) {
      for (unsigned k = 0; k < r.nSlots; ++k) {
        Z3Expr sl = (k == 0) ? r.baseSlot : r.baseSlot.bvadd(ctx().bvVal(k, slotBits));
        writtenConds.push_back(r.active.land(probeSlot.eq(sl)));
      }
    }
  };
  addRanges(writtenAddrs_);
  addRanges(tgt.writtenAddrs_);

  // Pure-BV fast path: when neither execution read initial memory directly and
  // both hold a complete bounded write history, replay stores over a scalar
  // initial byte so Check 3 stays in pure QF_BV without Z3 Array reasoning.
  if (memHistoryComplete_ && tgt.memHistoryComplete_ && !hasReadInitMem_ && !tgt.hasReadInitMem_ &&
      (recentStores_.size() + tgt.recentStores_.size() <= 32)) {
    Z3Expr initVal = ctx().constVar("mem_probe_init_val", ctx().bvSort(8 * env_.granularity));
    Z3Expr initNp = env_.initMemNpAllTrue ? ctx().boolVal(true)
                                          : ctx().constVar("mem_probe_init_np", ctx().boolSort());
    auto replay = [&](const std::vector<SlotStoreEntry> &stores, bool allTrueNp, Z3Expr &outVal,
                      Z3Expr &outNp) {
      outVal = initVal;
      outNp = allTrueNp ? ctx().boolVal(true) : initNp;
      for (const auto &st : stores) {
        if (st.active.isFalse())
          continue;
        Z3Expr hit = st.active.land(probeSlot.eq(st.slot));
        outVal = ctx().ite(hit, st.val, outVal);
        if (!allTrueNp)
          outNp = ctx().ite(hit, st.np, outNp);
      }
    };
    Z3Expr srcNp;
    replay(recentStores_, memNpAllTrue_, q.srcByte, srcNp);
    replay(tgt.recentStores_, tgt.memNpAllTrue_, q.tgtByte, q.tgtNp);
    q.mismatchCond =
        ctx().mkOr(writtenConds).land(srcNp).land(q.tgtNp.lnot().lor(q.srcByte.ne(q.tgtByte)));
    return q;
  }

  q.srcByte = mem_.select(probeSlot);
  q.tgtByte = tgt.mem_.select(probeSlot);
  Z3Expr srcNp = memNpAllTrue_ ? ctx().boolVal(true) : memNp_.select(probeSlot);
  q.tgtNp = tgt.memNpAllTrue_ ? ctx().boolVal(true) : tgt.memNp_.select(probeSlot);
  q.mismatchCond =
      ctx().mkOr(writtenConds).land(srcNp).land(q.tgtNp.lnot().lor(q.srcByte.ne(q.tgtByte)));
  return q;
}

Z3Expr MemoryState::buildVolatileMismatch(const MemoryState &tgt) const {
  if (volatileEvents_.empty() && tgt.volatileEvents_.empty())
    return ctx().boolVal(false);
  bool allTrue = true;
  for (const auto &ev : volatileEvents_)
    if (!ev.active.isTrue()) {
      allTrue = false;
      break;
    }
  if (allTrue) {
    for (const auto &ev : tgt.volatileEvents_)
      if (!ev.active.isTrue()) {
        allTrue = false;
        break;
      }
  }
  bool alignedMasks = (volatileEvents_.size() == tgt.volatileEvents_.size());
  if (alignedMasks) {
    for (size_t i = 0; i < volatileEvents_.size(); ++i) {
      if (volatileEvents_[i].active.raw() != tgt.volatileEvents_[i].active.raw()) {
        alignedMasks = false;
        break;
      }
    }
  }
  size_t maxN = std::max(volatileEvents_.size(), tgt.volatileEvents_.size());
  if (allTrue || alignedMasks) {
    std::vector<Z3Expr> viols;
    viols.reserve(maxN);
    for (size_t i = 0; i < maxN; ++i) {
      if (i >= volatileEvents_.size()) {
        viols.push_back(tgt.volatileEvents_[i].active);
      } else if (i >= tgt.volatileEvents_.size()) {
        viols.push_back(volatileEvents_[i].active);
      } else {
        const auto &s = volatileEvents_[i];
        const auto &t = tgt.volatileEvents_[i];
        if (s.nbytes != t.nbytes)
          viols.push_back(s.active);
        else if (s.addr.raw() != t.addr.raw())
          viols.push_back(s.active.land(s.addr.ne(t.addr)));
      }
    }
    return ctx().mkOr(viols);
  }

  // Compact active volatile accesses via a symbolic probe index in O(N) pure BV
  // so dead or mutually-exclusive branch volatile loads do not desynchronize
  // trace indices and wide masked loads avoid quadratic ITE matrices or arrays.
  auto replayAtProbe = [&](const std::vector<VolatileEvent> &evs, const Z3Expr &probe,
                           Z3Expr &cntOut, Z3Expr &addrAtProbe, Z3Expr &bytesAtProbe) {
    cntOut = ctx().bvVal(0, 32);
    addrAtProbe = ctx().bvVal(0, env_.ptrBits);
    bytesAtProbe = ctx().bvVal(0, 32);
    for (const auto &ev : evs) {
      if (ev.active.isFalse())
        continue;
      Z3Expr hit = ev.active.land(cntOut.eq(probe));
      addrAtProbe = ctx().ite(hit, ev.addr, addrAtProbe);
      bytesAtProbe = ctx().ite(hit, ctx().bvVal(ev.nbytes, 32), bytesAtProbe);
      cntOut = cntOut.bvadd(ev.active.isTrue()
                                ? ctx().bvVal(1, 32)
                                : ctx().ite(ev.active, ctx().bvVal(1, 32), ctx().bvVal(0, 32)));
    }
  };
  Z3Expr probe = ctx().constVar("vol_probe_idx", ctx().bvSort(32));
  Z3Expr sCnt, sAddr, sBytes, tCnt, tAddr, tBytes;
  replayAtProbe(volatileEvents_, probe, sCnt, sAddr, sBytes);
  replayAtProbe(tgt.volatileEvents_, probe, tCnt, tAddr, tBytes);
  Z3Expr activeK = probe.bvult(sCnt);
  return sCnt.ne(tCnt).lor(activeK.land(sAddr.ne(tAddr).lor(sBytes.ne(tBytes))));
}

// ---- Control-flow snapshot / restore / conditional merge ----
// (SMEM/TMEM buffer and async copy methods live in SharedMemory.cpp.)

MemorySnapshot MemoryState::snapshot() const {
  return MemorySnapshot{mem_,
                        memNp_,
                        memNpAllTrue_,
                        smem_,
                        curAsyncGroup_,
                        pendingAsyncGroups_,
                        mbarriers_,
                        barrierPendingWrites_,
                        barrierPendingReads_,
                        uncommittedTcGen5_,
                        tcGen5Commits_,
                        cpAsyncArrives_,
                        pendingTmaStoreGroups_,
                        pendingWgmmaGroups_,
                        recentStores_,
                        memHistoryComplete_};
}

void MemoryState::restore(const MemorySnapshot &s) {
  mem_ = s.mem;
  memNp_ = s.memNp;
  memNpAllTrue_ = s.memNpAllTrue;
  smem_ = s.smem;
  curAsyncGroup_ = s.curAsyncGroup;
  pendingAsyncGroups_ = s.pendingAsyncGroups;
  mbarriers_ = s.mbarriers;
  barrierPendingWrites_ = s.barrierPendingWrites;
  barrierPendingReads_ = s.barrierPendingReads;
  uncommittedTcGen5_ = s.uncommittedTcGen5;
  tcGen5Commits_ = s.tcGen5Commits;
  cpAsyncArrives_ = s.cpAsyncArrives;
  pendingTmaStoreGroups_ = s.pendingTmaStoreGroups;
  pendingWgmmaGroups_ = s.pendingWgmmaGroups;
  recentStores_ = s.recentStores;
  memHistoryComplete_ = s.memHistoryComplete;
}

void MemoryState::mergeFromIf(const Z3Expr &cond, const MemorySnapshot &tSnap,
                              const MemorySnapshot &fSnap) {
  if (tSnap.mem.raw() == fSnap.mem.raw() && tSnap.memNp.raw() == fSnap.memNp.raw()) {
    recentStores_ = tSnap.recentStores;
    memHistoryComplete_ = tSnap.memHistoryComplete;
  } else {
    recentStores_.clear();
    memHistoryComplete_ = false;
  }
  mem_ = ctx().ite(cond, tSnap.mem, fSnap.mem);
  if (tSnap.memNpAllTrue && fSnap.memNpAllTrue) {
    memNpAllTrue_ = true;
    memNp_ = env_.initMemNp;
  } else {
    memNpAllTrue_ = false;
    memNp_ = ctx().ite(cond, tSnap.memNp, fSnap.memNp);
  }

  std::map<int, SharedBuffer> merged;
  for (const auto &[bid, tb] : tSnap.smem) {
    auto it = fSnap.smem.find(bid);
    if (it != fSnap.smem.end()) {
      merged[bid] = mergeSharedBuffer(cond, tb, it->second);
    } else {
      SharedBuffer sb = tb;
      sb.alive = cond.land(tb.alive);
      merged[bid] = std::move(sb);
    }
  }
  for (const auto &[bid, fb] : fSnap.smem) {
    if (!merged.count(bid)) {
      SharedBuffer sb = fb;
      sb.alive = cond.lnot().land(fb.alive);
      merged[bid] = std::move(sb);
    }
  }
  smem_ = std::move(merged);

  Z3Expr notCond = cond.lnot();
  curAsyncGroup_.clear();
  mergeGuardedCopies(curAsyncGroup_, tSnap.curAsyncGroup, fSnap.curAsyncGroup, cond, notCond);
  // Align pending async groups from the back because async_wait(num) retains
  // the newest `num` committed groups and drains older groups from the front.
  size_t tSz = tSnap.pendingAsyncGroups.size();
  size_t fSz = fSnap.pendingAsyncGroups.size();
  size_t mSz = std::max(tSz, fSz);
  pendingAsyncGroups_.clear();
  pendingAsyncGroups_.resize(mSz);
  const std::vector<PendingAsyncCopy> emptyGrp;
  for (size_t gi = 0; gi < mSz; ++gi) {
    const auto &tg = (gi >= mSz - tSz) ? tSnap.pendingAsyncGroups[gi - (mSz - tSz)] : emptyGrp;
    const auto &fg = (gi >= mSz - fSz) ? fSnap.pendingAsyncGroups[gi - (mSz - fSz)] : emptyGrp;
    mergeGuardedCopies(pendingAsyncGroups_[gi], tg, fg, cond, notCond);
  }
  mergeAsyncStateFromIf(cond, tSnap, fSnap);
}

} // namespace veriton
