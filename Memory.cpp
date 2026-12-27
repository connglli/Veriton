#include "Memory.h"

#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <algorithm>
#include <cassert>

using namespace mlir;

namespace veriton {

//===----------------------------------------------------------------------===//
// Symbolic Scalar Helpers
//===----------------------------------------------------------------------===//

std::optional<Z3Sort> mlirScalarToZ3Sort(Z3Ctx &ctx, Type ty) {
  if (isa<IndexType>(ty))
    return ctx.bvSort(64);
  if (auto it = dyn_cast<IntegerType>(ty))
    return ctx.bvSort(std::max(1u, it.getWidth()));
  if (isa<triton::PointerType>(ty))
    return ctx.bvSort(64);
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
  return std::nullopt;
}

Z3Expr defaultScalarVal(Z3Ctx &ctx, Type ty) {
  auto sortOpt = mlirScalarToZ3Sort(ctx, ty);
  assert(sortOpt.has_value());
  if (sortOpt->isFP())
    return ctx.fpZero(*sortOpt, false);
  return ctx.bvVal(0, sortOpt->bvSize());
}

Z3Expr elemToBV(Z3Ctx &ctx, const Elem &e) {
  if (!e.val.sort().isFP())
    return e.val;
  if (e.rawBits)
    return *e.rawBits;
  return e.val.fpToIEEEBV();
}

Z3Expr elemAnyZero(Z3Ctx &ctx, const Elem &e) {
  return e.anyZero ? *e.anyZero : ctx.boolVal(false);
}

Elem iteElem(Z3Ctx &ctx, const Z3Expr &c, const Elem &a, const Elem &b) {
  if (c.isTrue())
    return a;
  if (c.isFalse())
    return b;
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

GlobalMemEnv::GlobalMemEnv(Z3Ctx &c, bool allowPoisonInput) : ctx(c) {
  auto bv64 = ctx.bvSort(64);
  auto bv8 = ctx.bvSort(8);
  auto bSort = ctx.boolSort();
  initMem = ctx.constVar("init_mem", ctx.arraySort(bv64, bv8));
  initMemNp = allowPoisonInput
                  ? ctx.constVar("init_mem_np", ctx.arraySort(bv64, bSort))
                  : ctx.constArray(bv64, ctx.boolVal(true));
  validRead = ctx.constVar("valid_read", ctx.arraySort(bv64, bSort));
  validWrite = ctx.constVar("valid_write", ctx.arraySort(bv64, bSort));
}

MemoryState::MemoryState(GlobalMemEnv &env)
    : env_(env), mem_(env.initMem), memNp_(env.initMemNp) {}

void MemoryState::recordUB(Z3Ctx &c, Z3Expr &ubOut, const Z3Expr &cond) {
  if (cond.isFalse())
    return;
  ubOut = cond.isTrue() ? c.boolVal(true) : ubOut.lor(cond);
}

// ---- Global flat byte-addressed memory ----

Elem MemoryState::loadBytes(const Z3Expr &addr, unsigned nbytes, Type elemTy,
                            const Z3Expr &active, Z3Expr &ubOut) {
  std::vector<Z3Expr> valids;
  std::vector<Z3Expr> bytes;
  std::vector<Z3Expr> nps;
  valids.reserve(nbytes);
  bytes.reserve(nbytes);
  nps.reserve(nbytes);
  for (unsigned k = 0; k < nbytes; ++k) {
    Z3Expr a = (k == 0) ? addr : addr.bvadd(ctx().bvVal(k, 64));
    valids.push_back(env_.validRead.select(a));
    bytes.push_back(mem_.select(a));
    nps.push_back(memNp_.select(a));
  }
  recordUB(ctx(), ubOut, active.land(ctx().mkAnd(valids).lnot()));

  Z3Expr rawBV = bytes[nbytes - 1];
  for (int k = static_cast<int>(nbytes) - 2; k >= 0; --k)
    rawBV = rawBV.concat(bytes[k]);
  Z3Expr allNp = ctx().mkAnd(nps);

  auto sortOpt = mlirScalarToZ3Sort(ctx(), elemTy);
  if (sortOpt->isFP())
    return Elem{ctx().fpFromBV(rawBV, *sortOpt), allNp, rawBV, std::nullopt};
  unsigned bits = sortOpt->bvSize();
  if (bits < nbytes * 8)
    rawBV = rawBV.extract(bits - 1, 0);
  return Elem{rawBV, allNp};
}

void MemoryState::storeBytes(const Z3Expr &addr, const Elem &e, Type elemTy,
                             const Z3Expr &active, Z3Expr &ubOut) {
  unsigned nbytes = mlirScalarByteWidth(elemTy);
  std::vector<Z3Expr> valids;
  valids.reserve(nbytes);
  for (unsigned k = 0; k < nbytes; ++k) {
    Z3Expr a = (k == 0) ? addr : addr.bvadd(ctx().bvVal(k, 64));
    valids.push_back(env_.validWrite.select(a));
  }
  recordUB(ctx(), ubOut, active.land(ctx().mkAnd(valids).lnot()));
  writtenAddrs_.push_back(WrittenRange{addr, nbytes, active});

  Z3Expr rawBV = elemToBV(ctx(), e);
  if (rawBV.bvSize() < nbytes * 8)
    rawBV = rawBV.zext(nbytes * 8 - rawBV.bvSize());

  for (unsigned k = 0; k < nbytes; ++k) {
    Z3Expr a = (k == 0) ? addr : addr.bvadd(ctx().bvVal(k, 64));
    Z3Expr b = rawBV.extract(8 * k + 7, 8 * k);
    mem_ = mem_.store(a, ctx().ite(active, b, mem_.select(a)));
    memNp_ = memNp_.store(a, ctx().ite(active, e.np, memNp_.select(a)));
  }
}

MemoryRefinementQuery MemoryState::buildGlobalRefinementMismatch(const MemoryState &tgt) const {
  MemoryRefinementQuery q;
  if (writtenAddrs_.empty() && tgt.writtenAddrs_.empty())
    return q;

  q.hasWrites = true;
  q.probeAddr = ctx().constVar("mem_probe_addr", ctx().bvSort(64));
  std::vector<Z3Expr> writtenConds;
  auto addRanges = [&](const std::vector<WrittenRange> &rs) {
    for (const auto &r : rs) {
      for (unsigned k = 0; k < r.nbytes; ++k) {
        Z3Expr a = (k == 0) ? r.addr : r.addr.bvadd(ctx().bvVal(k, 64));
        writtenConds.push_back(r.active.land(q.probeAddr.eq(a)));
      }
    }
  };
  addRanges(writtenAddrs_);
  addRanges(tgt.writtenAddrs_);

  q.srcByte = mem_.select(q.probeAddr);
  q.tgtByte = tgt.mem_.select(q.probeAddr);
  Z3Expr srcNp = memNp_.select(q.probeAddr);
  q.tgtNp = tgt.memNp_.select(q.probeAddr);
  q.mismatchCond = ctx().mkOr(writtenConds).land(srcNp).land(q.tgtNp.lnot().lor(q.srcByte.ne(q.tgtByte)));
  return q;
}

// ---- Disjoint logical SMEM / TMEM buffers & MemDesc views ----

int MemoryState::allocBuffer(llvm::ArrayRef<int64_t> shape, Type elemTy,
                             std::vector<Elem> initElems) {
  int bid = nextBufId_++;
  SharedBuffer sb;
  sb.bufId = bid;
  sb.shape.assign(shape.begin(), shape.end());
  sb.elemType = elemTy;
  sb.alive = ctx().boolVal(true);
  if (!initElems.empty()) {
    sb.elems = std::move(initElems);
  } else {
    sb.elems.assign(numelFromShape(shape), Elem{defaultScalarVal(ctx(), elemTy), ctx().boolVal(false)});
  }
  smem_[bid] = std::move(sb);
  return bid;
}

void MemoryState::deallocBuffer(int bufId, const Z3Expr &active, Z3Expr &ubOut,
                                bool checkAsyncHazard) {
  if (checkAsyncHazard)
    recordUB(ctx(), ubOut, hasPendingWriteTo(bufId, active));
  auto &buf = smem_.at(bufId);
  recordUB(ctx(), ubOut, active.land(buf.alive.lnot()));
  buf.alive = ctx().ite(active, ctx().boolVal(false), buf.alive);
}

std::optional<std::vector<SymIdx>> MemoryState::resolveViewIndices(
    const MemDescVal &md, std::string &errOut) const {
  size_t viewNumel = numelFromShape(md.shape);
  size_t baseRank = md.baseShape.size();
  llvm::SmallVector<int64_t, 4> strides(baseRank, 1);
  for (int d = static_cast<int>(baseRank) - 2; d >= 0; --d)
    strides[d] = strides[d + 1] * md.baseShape[d + 1];

  std::vector<SymIdx> out;
  out.reserve(viewNumel);
  llvm::SmallVector<int64_t, 4> vCoords;
  for (size_t vf = 0; vf < viewNumel; ++vf) {
    coordsFromFlat(vf, md.shape, vCoords);
    if (!md.perm.empty()) {
      llvm::SmallVector<int64_t, 4> inv(vCoords.size(), 0);
      for (size_t od = 0; od < md.perm.size(); ++od)
        inv[md.perm[od]] = vCoords[od];
      vCoords = inv;
    }
    std::vector<SymIdx> full = md.prefixIndices;
    for (size_t d = 0; d < vCoords.size(); ++d) {
      if (d < md.subviewOffsets.size()) {
        const auto &off = md.subviewOffsets[d];
        if (off.isStatic)
          full.push_back(SymIdx::fromConst(vCoords[d] + off.staticVal));
        else
          full.push_back(SymIdx::fromSym(off.symVal.bvadd(ctx().bvVal(vCoords[d], 64))));
      } else {
        full.push_back(SymIdx::fromConst(vCoords[d]));
      }
    }
    if (full.size() != baseRank) {
      errOut = "MemDesc rank mismatch";
      return std::nullopt;
    }
    bool allStatic = true;
    int64_t sAcc = 0;
    for (size_t d = 0; d < baseRank; ++d) {
      if (!full[d].isStatic) {
        allStatic = false;
        break;
      }
      sAcc += full[d].staticVal * strides[d];
    }
    if (allStatic) {
      out.push_back(SymIdx::fromConst(sAcc));
    } else {
      Z3Expr acc = ctx().bvVal(0, 64);
      for (size_t d = 0; d < baseRank; ++d) {
        Z3Expr cv = full[d].isStatic ? ctx().bvVal(full[d].staticVal, 64) : full[d].symVal;
        if (cv.bvSize() < 64)
          cv = cv.zext(64 - cv.bvSize());
        else if (cv.bvSize() > 64)
          cv = cv.extract(63, 0);
        acc = acc.bvadd(cv.bvmul(ctx().bvVal(strides[d], 64)));
      }
      out.push_back(SymIdx::fromSym(acc));
    }
  }
  return out;
}

std::vector<Elem> MemoryState::readBuffer(int bufId, const std::vector<SymIdx> &flatIdxs,
                                          const Z3Expr &active, Z3Expr &ubOut,
                                          bool checkAsyncHazard) const {
  if (checkAsyncHazard)
    recordUB(ctx(), ubOut, hasPendingWriteTo(bufId, active));
  const auto &buf = smem_.at(bufId);
  recordUB(ctx(), ubOut, active.land(buf.alive.lnot()));

  std::vector<Elem> out;
  out.reserve(flatIdxs.size());
  for (const SymIdx &idx : flatIdxs) {
    if (idx.isStatic) {
      out.push_back(buf.elems[idx.staticVal]);
    } else {
      Elem cur{defaultScalarVal(ctx(), buf.elemType), ctx().boolVal(false)};
      for (int bi = static_cast<int>(buf.elems.size()) - 1; bi >= 0; --bi)
        cur = iteElem(ctx(), idx.symVal.eq(ctx().bvVal(bi, 64)), buf.elems[bi], cur);
      out.push_back(cur);
    }
  }
  return out;
}

void MemoryState::writeBuffer(int bufId, const std::vector<SymIdx> &flatIdxs,
                              const std::vector<Elem> &vals, const Z3Expr &active,
                              Z3Expr &ubOut, bool checkAsyncHazard) {
  if (checkAsyncHazard)
    recordUB(ctx(), ubOut, hasPendingWriteTo(bufId, active));
  auto &buf = smem_.at(bufId);
  recordUB(ctx(), ubOut, active.land(buf.alive.lnot()));

  for (size_t i = 0; i < flatIdxs.size(); ++i) {
    const SymIdx &idx = flatIdxs[i];
    if (idx.isStatic) {
      buf.elems[idx.staticVal] = iteElem(ctx(), active, vals[i], buf.elems[idx.staticVal]);
    } else {
      for (size_t bi = 0; bi < buf.elems.size(); ++bi) {
        Z3Expr hit = active.land(idx.symVal.eq(ctx().bvVal(bi, 64)));
        buf.elems[bi] = iteElem(ctx(), hit, vals[i], buf.elems[bi]);
      }
    }
  }
}

// ---- Asynchronous global-to-SMEM copy queue ----

void MemoryState::enqueueAsyncCopy(int bufId, std::vector<SymIdx> flatIdxs,
                                   std::vector<Elem> vals, const Z3Expr &pathCond,
                                   Z3Expr &ubOut) {
  recordUB(ctx(), ubOut, pathCond.land(smem_.at(bufId).alive.lnot()));
  curAsyncGroup_.push_back(PendingAsyncCopy{bufId, std::move(flatIdxs), std::move(vals), pathCond});
}

void MemoryState::commitAsyncGroup() {
  pendingAsyncGroups_.push_back(std::move(curAsyncGroup_));
  curAsyncGroup_.clear();
}

void MemoryState::waitAsyncGroups(int32_t keepNum) {
  while (static_cast<int32_t>(pendingAsyncGroups_.size()) > keepNum) {
    auto grp = std::move(pendingAsyncGroups_.front());
    pendingAsyncGroups_.erase(pendingAsyncGroups_.begin());
    for (const auto &copy : grp)
      applyAsyncCopy(copy);
  }
}

void MemoryState::applyAsyncCopy(const PendingAsyncCopy &copy) {
  auto it = smem_.find(copy.bufId);
  if (it == smem_.end())
    return;
  SharedBuffer &buf = it->second;
  for (size_t i = 0; i < copy.flatIndices.size(); ++i) {
    const SymIdx &idx = copy.flatIndices[i];
    const Elem &val = copy.values[i];
    if (idx.isStatic) {
      if (idx.staticVal >= 0 && static_cast<size_t>(idx.staticVal) < buf.elems.size())
        buf.elems[idx.staticVal] = iteElem(ctx(), copy.pathCond, val, buf.elems[idx.staticVal]);
    } else {
      for (size_t bi = 0; bi < buf.elems.size(); ++bi) {
        Z3Expr hit = copy.pathCond.land(idx.symVal.eq(ctx().bvVal(bi, 64)));
        buf.elems[bi] = iteElem(ctx(), hit, val, buf.elems[bi]);
      }
    }
  }
}

Z3Expr MemoryState::hasPendingWriteTo(int bufId, const Z3Expr &pathCond) const {
  std::vector<Z3Expr> conds;
  for (const auto &c : curAsyncGroup_)
    if (c.bufId == bufId)
      conds.push_back(pathCond.land(c.pathCond));
  for (const auto &g : pendingAsyncGroups_)
    for (const auto &c : g)
      if (c.bufId == bufId)
        conds.push_back(pathCond.land(c.pathCond));
  return ctx().mkOr(conds);
}

// ---- Control-flow snapshot / restore / conditional merge ----

MemorySnapshot MemoryState::snapshot() const {
  return MemorySnapshot{mem_, memNp_, smem_, curAsyncGroup_, pendingAsyncGroups_};
}

void MemoryState::restore(const MemorySnapshot &s) {
  mem_ = s.mem;
  memNp_ = s.memNp;
  smem_ = s.smem;
  curAsyncGroup_ = s.curAsyncGroup;
  pendingAsyncGroups_ = s.pendingAsyncGroups;
}

void MemoryState::mergeFromIf(const Z3Expr &cond, const MemorySnapshot &tSnap,
                              const MemorySnapshot &fSnap) {
  mem_ = ctx().ite(cond, tSnap.mem, fSnap.mem);
  memNp_ = ctx().ite(cond, tSnap.memNp, fSnap.memNp);

  std::map<int, SharedBuffer> merged;
  for (const auto &[bid, tb] : tSnap.smem) {
    auto it = fSnap.smem.find(bid);
    if (it != fSnap.smem.end()) {
      SharedBuffer sb = tb;
      sb.alive = ctx().ite(cond, tb.alive, it->second.alive);
      for (size_t i = 0; i < sb.elems.size(); ++i)
        sb.elems[i] = iteElem(ctx(), cond, tb.elems[i], it->second.elems[i]);
      merged[bid] = std::move(sb);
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

  curAsyncGroup_.clear();
  for (auto c : tSnap.curAsyncGroup) {
    c.pathCond = cond.land(c.pathCond);
    curAsyncGroup_.push_back(std::move(c));
  }
  for (auto c : fSnap.curAsyncGroup) {
    c.pathCond = cond.lnot().land(c.pathCond);
    curAsyncGroup_.push_back(std::move(c));
  }
  if (tSnap.pendingAsyncGroups.size() == fSnap.pendingAsyncGroups.size()) {
    pendingAsyncGroups_.resize(tSnap.pendingAsyncGroups.size());
    for (size_t gi = 0; gi < tSnap.pendingAsyncGroups.size(); ++gi) {
      pendingAsyncGroups_[gi].clear();
      for (auto c : tSnap.pendingAsyncGroups[gi]) {
        c.pathCond = cond.land(c.pathCond);
        pendingAsyncGroups_[gi].push_back(std::move(c));
      }
      for (auto c : fSnap.pendingAsyncGroups[gi]) {
        c.pathCond = cond.lnot().land(c.pathCond);
        pendingAsyncGroups_[gi].push_back(std::move(c));
      }
    }
  }
}

} // namespace veriton
