#include "Memory.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <numeric>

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

GlobalMemConfig analyzeGlobalMem(llvm::ArrayRef<Operation *> funcs,
                                 bool allowPoisonInput) {
  GlobalMemConfig cfg;
  cfg.allowPoisonInput = allowPoisonInput;
  cfg.granularity = 1;
  if (allowPoisonInput || funcs.empty())
    return cfg;

  bool hasGlobalMemOp = false;
  bool unsafePtrOrigin = false;
  unsigned gcdBytes = 0;
  auto mergeGcd = [&](unsigned b) {
    if (b == 0)
      b = 1;
    gcdBytes = (gcdBytes == 0) ? b : std::gcd(gcdBytes, b);
  };

  for (Operation *fn : funcs) {
    if (!fn)
      continue;
    fn->walk([&](Operation *op) {
      if (unsafePtrOrigin)
        return;
      if (auto o = dyn_cast<triton::LoadOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getType());
        if (isa<triton::PointerType>(ety)) {
          unsafePtrOrigin = true;
          return;
        }
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::StoreOp>(op)) {
        hasGlobalMemOp = true;
        mergeGcd(mlirScalarByteWidth(getElemType(o.getValue().getType())));
      } else if (auto o = dyn_cast<triton::AtomicStoreOp>(op)) {
        hasGlobalMemOp = true;
        mergeGcd(mlirScalarByteWidth(getElemType(o.getValue().getType())));
      } else if (auto o = dyn_cast<triton::AtomicRMWOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getVal().getType());
        if (isa<triton::PointerType>(ety)) {
          unsafePtrOrigin = true;
          return;
        }
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::gpu::AsyncCopyGlobalToLocalOp>(op)) {
        hasGlobalMemOp = true;
        auto mdTy = cast<triton::gpu::MemDescType>(o.getResult().getType());
        if (isa<triton::PointerType>(mdTy.getElementType())) {
          unsafePtrOrigin = true;
          return;
        }
        mergeGcd(mlirScalarByteWidth(mdTy.getElementType()));
      } else if (auto o = dyn_cast<triton::amdgpu::BufferLoadOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getType());
        if (isa<triton::PointerType>(ety)) {
          unsafePtrOrigin = true;
          return;
        }
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::amdgpu::BufferStoreOp>(op)) {
        hasGlobalMemOp = true;
        mergeGcd(mlirScalarByteWidth(getElemType(o.getValue().getType())));
      } else if (isa<triton::IntToPtrOp>(op)) {
        unsafePtrOrigin = true;
      } else if (isa<arith::BitcastOp, triton::BitcastOp>(op)) {
        Type srcEt = getElemType(op->getOperand(0).getType());
        Type dstEt = getElemType(op->getResult(0).getType());
        if (isa<triton::PointerType>(dstEt) && !isa<triton::PointerType>(srcEt))
          unsafePtrOrigin = true;
      } else if (auto o = dyn_cast<triton::AddPtrOp>(op)) {
        auto ptrTy = cast<triton::PointerType>(getElemType(o.getPtr().getType()));
        mergeGcd(mlirScalarByteWidth(ptrTy.getPointeeType()));
      } else if (auto o = dyn_cast<triton::ExternElementwiseOp>(op)) {
        if (isa<triton::PointerType>(getElemType(o.getType())))
          unsafePtrOrigin = true;
      }
    });
  }

  if (!hasGlobalMemOp || unsafePtrOrigin || gcdBytes <= 1)
    return cfg;

  unsigned gran = gcdBytes & (~gcdBytes + 1); // largest pow2 dividing gcdBytes
  gran = std::min(gran, 8u);

  // Verify pointer-argument alignment contract on the source function:
  // - Single scalar pointer arg: every derived address shares the same residue
  //   mod `gran`, so `gran`-byte chunks can never partially overlap.
  // - Multiple scalar pointer args: every pointer arg must carry a `tt.divisibility`
  //   attribute divisible by `gran`.
  auto fi = dyn_cast<FunctionOpInterface>(funcs[0]);
  if (!fi)
    return cfg;

  unsigned numPtrArgs = 0;
  bool allHaveDiv = true;
  uint64_t divGcd = 0;
  auto argTys = fi.getArgumentTypes();
  for (unsigned i = 0; i < argTys.size(); ++i) {
    Type ty = argTys[i];
    if (auto st = dyn_cast<ShapedType>(ty)) {
      if (isa<triton::PointerType>(st.getElementType()))
        return cfg; // tensor of unconstrained pointers may partially alias
      continue;
    }
    if (!isa<triton::PointerType>(ty))
      continue;
    ++numPtrArgs;
    DictionaryAttr attrs = fi.getArgAttrDict(i);
    if (attrs) {
      if (auto da = attrs.getAs<IntegerAttr>("tt.divisibility")) {
        int64_t dk = da.getInt();
        if (dk > 1) {
          uint64_t u = static_cast<uint64_t>(dk);
          divGcd = (divGcd == 0) ? u : std::gcd(divGcd, u);
          continue;
        }
      }
    }
    allHaveDiv = false;
  }

  if (numPtrArgs == 0)
    return cfg;
  if (numPtrArgs >= 2) {
    if (!allHaveDiv || divGcd <= 1)
      return cfg;
    uint64_t divPow2 = divGcd & (~divGcd + 1);
    gran = std::min<unsigned>(gran, static_cast<unsigned>(std::min<uint64_t>(divPow2, 8)));
  }

  cfg.granularity = std::max(1u, gran);
  return cfg;
}

GlobalMemEnv::GlobalMemEnv(Z3Ctx &c, const GlobalMemConfig &cfg)
    : ctx(c),
      granularity(cfg.granularity ? cfg.granularity : 1u),
      granShift(static_cast<unsigned>(std::countr_zero(granularity))) {
  assert((granularity & (granularity - 1)) == 0 && granularity <= 8);
  unsigned slotBits = 64 - granShift;
  auto slotSort = ctx.bvSort(slotBits);
  auto valSort = ctx.bvSort(8 * granularity);
  auto bSort = ctx.boolSort();
  initMem = ctx.constVar("init_mem", ctx.arraySort(slotSort, valSort));
  initMemNp = cfg.allowPoisonInput
                  ? ctx.constVar("init_mem_np", ctx.arraySort(slotSort, bSort))
                  : ctx.constArray(slotSort, ctx.boolVal(true));
  validRead = ctx.constVar("valid_read", ctx.arraySort(slotSort, bSort));
  validWrite = ctx.constVar("valid_write", ctx.arraySort(slotSort, bSort));
}

MemoryState::MemoryState(GlobalMemEnv &env)
    : env_(env), mem_(env.initMem), memNp_(env.initMemNp) {}

void MemoryState::recordUB(Z3Ctx &c, Z3Expr &ubOut, const Z3Expr &cond) {
  if (cond.isFalse())
    return;
  ubOut = cond.isTrue() ? c.boolVal(true) : ubOut.lor(cond);
}

// ---- Global flat byte-addressed memory (slot-granular when proven aligned) ----

Elem MemoryState::loadBytes(const Z3Expr &addr, unsigned nbytes, Type elemTy,
                            const Z3Expr &active, Z3Expr &ubOut) {
  unsigned G = env_.granularity;
  unsigned s = env_.granShift;
  unsigned slotBits = 64 - s;
  assert(nbytes % G == 0 && "load byte width must be a multiple of memory granularity");
  unsigned nSlots = nbytes / G;
  Z3Expr baseSlot = (s == 0) ? addr : addr.extract(63, s);

  std::vector<Z3Expr> valids;
  std::vector<Z3Expr> chunks;
  std::vector<Z3Expr> nps;
  valids.reserve(nSlots);
  chunks.reserve(nSlots);
  nps.reserve(nSlots);
  for (unsigned k = 0; k < nSlots; ++k) {
    Z3Expr slot = (k == 0) ? baseSlot : baseSlot.bvadd(ctx().bvVal(k, slotBits));
    valids.push_back(env_.validRead.select(slot));
    chunks.push_back(mem_.select(slot));
    nps.push_back(memNp_.select(slot));
  }
  recordUB(ctx(), ubOut, active.land(ctx().mkAnd(valids).lnot()));

  Z3Expr rawBV = chunks[nSlots - 1];
  for (int k = static_cast<int>(nSlots) - 2; k >= 0; --k)
    rawBV = rawBV.concat(chunks[k]);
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
  unsigned G = env_.granularity;
  unsigned s = env_.granShift;
  unsigned slotBits = 64 - s;
  assert(nbytes % G == 0 && "store byte width must be a multiple of memory granularity");
  unsigned nSlots = nbytes / G;
  Z3Expr baseSlot = (s == 0) ? addr : addr.extract(63, s);

  std::vector<Z3Expr> valids;
  valids.reserve(nSlots);
  for (unsigned k = 0; k < nSlots; ++k) {
    Z3Expr slot = (k == 0) ? baseSlot : baseSlot.bvadd(ctx().bvVal(k, slotBits));
    valids.push_back(env_.validWrite.select(slot));
  }
  recordUB(ctx(), ubOut, active.land(ctx().mkAnd(valids).lnot()));
  writtenAddrs_.push_back(WrittenRange{baseSlot, nSlots, active});

  Z3Expr rawBV = elemToBV(ctx(), e);
  if (rawBV.bvSize() < nbytes * 8)
    rawBV = rawBV.zext(nbytes * 8 - rawBV.bvSize());

  unsigned slotValBits = 8 * G;
  for (unsigned k = 0; k < nSlots; ++k) {
    Z3Expr slot = (k == 0) ? baseSlot : baseSlot.bvadd(ctx().bvVal(k, slotBits));
    Z3Expr chunk = (nSlots == 1)
                       ? rawBV
                       : rawBV.extract(slotValBits * (k + 1) - 1, slotValBits * k);
    mem_ = mem_.store(slot, ctx().ite(active, chunk, mem_.select(slot)));
    memNp_ = memNp_.store(slot, ctx().ite(active, e.np, memNp_.select(slot)));
  }
}

MemoryRefinementQuery MemoryState::buildGlobalRefinementMismatch(const MemoryState &tgt) const {
  MemoryRefinementQuery q;
  if (writtenAddrs_.empty() && tgt.writtenAddrs_.empty())
    return q;

  unsigned s = env_.granShift;
  unsigned slotBits = 64 - s;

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

  q.srcByte = mem_.select(probeSlot);
  q.tgtByte = tgt.mem_.select(probeSlot);
  Z3Expr srcNp = memNp_.select(probeSlot);
  q.tgtNp = tgt.memNp_.select(probeSlot);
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
