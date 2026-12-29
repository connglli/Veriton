// Shared / Tensor Memory (SMEM / TMEM) and Asynchronous Copy Queue implementation
// for Veriton's multi-space MemoryState:
//   - Static-index fast path: O(1) direct std::vector<Elem> lookup
//   - Factored strided dynamic indexing (e.g. ttg.memdesc_index stage views):
//     restricts dynamic reads/writes to the O(numStages) reachable candidate slots
//   - Lazy compact Array(bvK, elemSort) promotion (K = ceil(log2(numel))) for
//     large non-strided dynamic SMEM accesses and O(1) branch merges

#include "veriton/Memory.h"

#include <algorithm>
#include <bit>
#include <cassert>

using namespace mlir;

namespace veriton {

namespace {

static unsigned computeIdxBits(size_t numElems) {
  if (numElems <= 1)
    return 1;
  return static_cast<unsigned>(std::bit_width(numElems - 1));
}

static bool sameElemAst(const Elem &a, const Elem &b) {
  return a.val.raw() == b.val.raw() && a.np.raw() == b.np.raw() &&
         ((!a.rawBits && !b.rawBits) ||
          (a.rawBits && b.rawBits && a.rawBits->raw() == b.rawBits->raw())) &&
         ((!a.anyZero && !b.anyZero) ||
          (a.anyZero && b.anyZero && a.anyZero->raw() == b.anyZero->raw()));
}

static void promoteBufferToArray(Z3Ctx &ctx, SharedBuffer &buf, unsigned ptrBits,
                                 bool trackFPRawBits) {
  if (buf.useArray)
    return;
  buf.useArray = true;
  buf.idxBits = computeIdxBits(buf.numElems);
  Z3Sort idxSort = ctx.bvSort(buf.idxBits);
  Z3Expr defVal = defaultScalarVal(ctx, buf.elemType, ptrBits);

  bool anyRawBits =
      trackFPRawBits && isa<FloatType>(buf.elemType) && !isa<Float8E4M3FNType>(buf.elemType);
  bool anyAnyZero = false;
  bool allUniform = !buf.elems.empty();
  for (size_t i = 0; i < buf.elems.size(); ++i) {
    if (buf.elems[i].rawBits)
      anyRawBits = true;
    if (buf.elems[i].anyZero)
      anyAnyZero = true;
    if (i > 0 && allUniform && !sameElemAst(buf.elems[0], buf.elems[i]))
      allUniform = false;
  }

  if (allUniform && !buf.elems.empty()) {
    buf.valArr = ctx.constArray(idxSort, buf.elems[0].val);
    buf.npArr = ctx.constArray(idxSort, buf.elems[0].np);
    if (anyRawBits)
      buf.rawBitsArr = ctx.constArray(idxSort, elemToBV(ctx, buf.elems[0]));
    if (anyAnyZero)
      buf.anyZeroArr = ctx.constArray(idxSort, elemAnyZero(ctx, buf.elems[0]));
  } else {
    buf.valArr = ctx.constArray(idxSort, defVal);
    buf.npArr = ctx.constArray(idxSort, ctx.boolVal(false));
    if (anyRawBits) {
      unsigned bw = mlirScalarBitWidth(buf.elemType);
      buf.rawBitsArr = ctx.constArray(idxSort, ctx.bvVal(0, bw));
    }
    if (anyAnyZero)
      buf.anyZeroArr = ctx.constArray(idxSort, ctx.boolVal(false));

    for (size_t i = 0; i < buf.elems.size(); ++i) {
      Z3Expr ki = ctx.bvVal(static_cast<uint64_t>(i), buf.idxBits);
      if (buf.elems[i].val.raw() != defVal.raw())
        buf.valArr = buf.valArr.store(ki, buf.elems[i].val);
      if (!buf.elems[i].np.isFalse())
        buf.npArr = buf.npArr.store(ki, buf.elems[i].np);
      if (anyRawBits)
        buf.rawBitsArr = buf.rawBitsArr->store(ki, elemToBV(ctx, buf.elems[i]));
      if (anyAnyZero)
        buf.anyZeroArr = buf.anyZeroArr->store(ki, elemAnyZero(ctx, buf.elems[i]));
    }
  }
  buf.elems.clear();
  buf.elems.shrink_to_fit();
}

static Elem readElemFromArray(Z3Ctx &ctx, const SharedBuffer &buf, const SymIdx &idx,
                              unsigned ptrBits) {
  if (idx.isStatic) {
    if (idx.staticVal < 0 || static_cast<size_t>(idx.staticVal) >= buf.numElems)
      return Elem{defaultScalarVal(ctx, buf.elemType, ptrBits), ctx.boolVal(false)};
    Z3Expr ki = ctx.bvVal(static_cast<uint64_t>(idx.staticVal), buf.idxBits);
    std::optional<Z3Expr> rb =
        buf.rawBitsArr ? std::optional<Z3Expr>(buf.rawBitsArr->select(ki)) : std::nullopt;
    std::optional<Z3Expr> az =
        buf.anyZeroArr ? std::optional<Z3Expr>(buf.anyZeroArr->select(ki)) : std::nullopt;
    return Elem{buf.valArr.select(ki), buf.npArr.select(ki), std::move(rb), std::move(az)};
  }
  Z3Expr inBounds = idx.symVal.bvult(ctx.bvVal(static_cast<uint64_t>(buf.numElems), 64));
  Z3Expr ki = idx.symVal.extract(buf.idxBits - 1, 0);
  std::optional<Z3Expr> rb =
      buf.rawBitsArr ? std::optional<Z3Expr>(buf.rawBitsArr->select(ki)) : std::nullopt;
  std::optional<Z3Expr> az =
      buf.anyZeroArr ? std::optional<Z3Expr>(buf.anyZeroArr->select(ki)) : std::nullopt;
  return Elem{buf.valArr.select(ki), inBounds.land(buf.npArr.select(ki)), std::move(rb),
              std::move(az)};
}

static void writeElemToArray(Z3Ctx &ctx, SharedBuffer &buf, const SymIdx &idx, const Elem &val,
                             const Z3Expr &active) {
  if (active.isFalse())
    return;
  if (val.anyZero && !buf.anyZeroArr)
    buf.anyZeroArr = ctx.constArray(ctx.bvSort(buf.idxBits), ctx.boolVal(false));

  Z3Expr hit = active;
  Z3Expr ki;
  if (idx.isStatic) {
    if (idx.staticVal < 0 || static_cast<size_t>(idx.staticVal) >= buf.numElems)
      return;
    ki = ctx.bvVal(static_cast<uint64_t>(idx.staticVal), buf.idxBits);
  } else {
    hit = active.land(idx.symVal.bvult(ctx.bvVal(static_cast<uint64_t>(buf.numElems), 64)));
    ki = idx.symVal.extract(buf.idxBits - 1, 0);
  }
  if (hit.isFalse())
    return;

  buf.valArr = ctx.ite(hit, buf.valArr.store(ki, val.val), buf.valArr);
  buf.npArr = ctx.ite(hit, buf.npArr.store(ki, val.np), buf.npArr);
  if (buf.rawBitsArr)
    buf.rawBitsArr = ctx.ite(hit, buf.rawBitsArr->store(ki, elemToBV(ctx, val)), *buf.rawBitsArr);
  if (buf.anyZeroArr)
    buf.anyZeroArr =
        ctx.ite(hit, buf.anyZeroArr->store(ki, elemAnyZero(ctx, val)), *buf.anyZeroArr);
}

static bool needsArrayPromotion(const SharedBuffer &buf, const std::vector<SymIdx> &flatIdxs) {
  if (buf.useArray || buf.numElems <= 8)
    return false;
  for (const SymIdx &idx : flatIdxs) {
    if (idx.isStatic)
      continue;
    if (idx.isStrided && idx.stridedCount <= 8)
      continue;
    return true;
  }
  return false;
}

} // namespace

//===----------------------------------------------------------------------===//
// Disjoint Logical SMEM / TMEM Buffers & MemDesc Views
//===----------------------------------------------------------------------===//

int MemoryState::allocBuffer(llvm::ArrayRef<int64_t> shape, Type elemTy,
                             std::vector<Elem> initElems) {
  int bid = nextBufId_++;
  SharedBuffer sb;
  sb.bufId = bid;
  sb.shape.assign(shape.begin(), shape.end());
  sb.elemType = elemTy;
  sb.numElems = numelFromShape(shape);
  sb.alive = ctx().boolVal(true);
  if (!initElems.empty()) {
    sb.elems = std::move(initElems);
  } else {
    sb.elems.assign(sb.numElems,
                    Elem{defaultScalarVal(ctx(), elemTy, env_.ptrBits), ctx().boolVal(false)});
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

std::optional<std::vector<SymIdx>> MemoryState::resolveViewIndices(const MemDescVal &md,
                                                                   std::string &errOut) const {
  size_t viewNumel = numelFromShape(md.shape);
  size_t baseRank = md.baseShape.size();
  int64_t baseNumel = static_cast<int64_t>(numelFromShape(md.baseShape));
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

    int dynCount = 0;
    size_t dynDim = 0;
    int64_t staticAcc = 0;
    bool staticOOB = false;
    for (size_t d = 0; d < baseRank; ++d) {
      if (full[d].isStatic) {
        if (full[d].staticVal < 0 || full[d].staticVal >= md.baseShape[d])
          staticOOB = true;
        staticAcc += full[d].staticVal * strides[d];
      } else {
        ++dynCount;
        dynDim = d;
      }
    }

    if (staticOOB) {
      out.push_back(SymIdx::fromConst(-1));
      continue;
    }

    if (dynCount == 0) {
      out.push_back(SymIdx::fromConst(staticAcc));
      continue;
    }

    Z3Expr acc = ctx().bvVal(0, 64);
    Z3Expr inBounds = ctx().boolVal(true);
    for (size_t d = 0; d < baseRank; ++d) {
      Z3Expr cv = full[d].isStatic ? ctx().bvVal(full[d].staticVal, 64) : full[d].symVal;
      if (cv.bvSize() < 64)
        cv = cv.zext(64 - cv.bvSize());
      else if (cv.bvSize() > 64)
        cv = cv.extract(63, 0);
      if (!full[d].isStatic)
        inBounds = inBounds.land(cv.bvult(ctx().bvVal(static_cast<uint64_t>(md.baseShape[d]), 64)));
      acc = acc.bvadd(cv.bvmul(ctx().bvVal(strides[d], 64)));
    }
    if (!inBounds.isTrue())
      acc = ctx().ite(inBounds, acc, ctx().bvVal(static_cast<uint64_t>(baseNumel), 64));
    SymIdx si = SymIdx::fromSym(acc);

    // Factor single-dimension strided dynamic accesses (e.g., memdesc_index stage views):
    // When stride S is a power of 2 with 0 <= staticAcc < S (or dyn is non-wrapping u32),
    // flat index can ONLY match buffer slots `staticAcc + k * S` for k in [0, count).
    if (!si.isStatic && dynCount == 1) {
      int64_t S = strides[dynDim];
      bool pow2Stride = (S > 0) && ((S & (S - 1)) == 0);
      bool noWrap = full[dynDim].nonWrapping && S > 0 && S < (1LL << 31) && staticAcc >= 0 &&
                    staticAcc < baseNumel;
      if ((pow2Stride && staticAcc >= 0 && staticAcc < S && staticAcc < baseNumel) ||
          (noWrap && staticAcc < S)) {
        int64_t count = std::min((baseNumel - 1 - staticAcc) / S + 1, md.baseShape[dynDim]);
        si.isStrided = true;
        si.stridedBase = staticAcc;
        si.stridedStride = S;
        si.stridedCount = count;
        if (noWrap) {
          si.nonWrapping = true;
          si.stridedDynIdx = full[dynDim].symVal;
        }
      }
    }
    out.push_back(std::move(si));
  }
  return out;
}

std::vector<Elem> MemoryState::readBuffer(int bufId, const std::vector<SymIdx> &flatIdxs,
                                          const Z3Expr &active, Z3Expr &ubOut,
                                          const MemDescVal *asyncHazardView) const {
  if (asyncHazardView)
    recordUB(ctx(), ubOut, hasPendingWriteTo(*asyncHazardView, active));
  auto &buf = smem_.at(bufId);
  recordUB(ctx(), ubOut, active.land(buf.alive.lnot()));

  if (needsArrayPromotion(buf, flatIdxs))
    promoteBufferToArray(ctx(), buf, env_.ptrBits, env_.trackFPRawBits);

  std::vector<Elem> out;
  out.reserve(flatIdxs.size());
  if (buf.useArray) {
    for (const SymIdx &idx : flatIdxs)
      out.push_back(readElemFromArray(ctx(), buf, idx, env_.ptrBits));
    return out;
  }

  for (const SymIdx &idx : flatIdxs) {
    if (idx.isStatic) {
      if (idx.staticVal >= 0 && static_cast<size_t>(idx.staticVal) < buf.elems.size())
        out.push_back(buf.elems[static_cast<size_t>(idx.staticVal)]);
      else
        out.push_back(
            Elem{defaultScalarVal(ctx(), buf.elemType, env_.ptrBits), ctx().boolVal(false)});
    } else if (idx.isStrided) {
      Elem cur{defaultScalarVal(ctx(), buf.elemType, env_.ptrBits), ctx().boolVal(false)};
      for (int64_t k = idx.stridedCount - 1; k >= 0; --k) {
        size_t bi = static_cast<size_t>(idx.stridedBase + k * idx.stridedStride);
        Z3Expr match = idx.nonWrapping ? idx.stridedDynIdx.eq(ctx().bvVal(
                                             static_cast<uint64_t>(k), idx.stridedDynIdx.bvSize()))
                                       : idx.symVal.eq(ctx().bvVal(static_cast<uint64_t>(bi), 64));
        cur = iteElem(ctx(), match, buf.elems[bi], cur);
      }
      out.push_back(std::move(cur));
    } else {
      Elem cur{defaultScalarVal(ctx(), buf.elemType, env_.ptrBits), ctx().boolVal(false)};
      for (int bi = static_cast<int>(buf.elems.size()) - 1; bi >= 0; --bi)
        cur = iteElem(ctx(), idx.symVal.eq(ctx().bvVal(bi, 64)), buf.elems[bi], cur);
      out.push_back(std::move(cur));
    }
  }
  return out;
}

static void writeSharedBufferElems(Z3Ctx &ctx, SharedBuffer &buf,
                                   const std::vector<SymIdx> &flatIdxs,
                                   const std::vector<Elem> &vals, const Z3Expr &active,
                                   unsigned ptrBits, bool trackFPRawBits) {
  if (needsArrayPromotion(buf, flatIdxs))
    promoteBufferToArray(ctx, buf, ptrBits, trackFPRawBits);

  if (buf.useArray) {
    for (size_t i = 0; i < flatIdxs.size(); ++i)
      writeElemToArray(ctx, buf, flatIdxs[i], vals[i], active);
    return;
  }

  for (size_t i = 0; i < flatIdxs.size(); ++i) {
    const SymIdx &idx = flatIdxs[i];
    if (idx.isStatic) {
      if (idx.staticVal >= 0 && static_cast<size_t>(idx.staticVal) < buf.elems.size())
        buf.elems[static_cast<size_t>(idx.staticVal)] =
            iteElem(ctx, active, vals[i], buf.elems[static_cast<size_t>(idx.staticVal)]);
    } else if (idx.isStrided) {
      for (int64_t k = 0; k < idx.stridedCount; ++k) {
        size_t bi = static_cast<size_t>(idx.stridedBase + k * idx.stridedStride);
        Z3Expr match = idx.nonWrapping ? idx.stridedDynIdx.eq(ctx.bvVal(static_cast<uint64_t>(k),
                                                                        idx.stridedDynIdx.bvSize()))
                                       : idx.symVal.eq(ctx.bvVal(static_cast<uint64_t>(bi), 64));
        buf.elems[bi] = iteElem(ctx, active.land(match), vals[i], buf.elems[bi]);
      }
    } else {
      for (size_t bi = 0; bi < buf.elems.size(); ++bi)
        buf.elems[bi] =
            iteElem(ctx, active.land(idx.symVal.eq(ctx.bvVal(bi, 64))), vals[i], buf.elems[bi]);
    }
  }
}

void MemoryState::writeBuffer(int bufId, const std::vector<SymIdx> &flatIdxs,
                              const std::vector<Elem> &vals, const Z3Expr &active, Z3Expr &ubOut,
                              const MemDescVal *asyncHazardView) {
  if (asyncHazardView)
    recordUB(ctx(), ubOut, hasPendingWriteTo(*asyncHazardView, active));
  auto &buf = smem_.at(bufId);
  recordUB(ctx(), ubOut, active.land(buf.alive.lnot()));
  if (active.isFalse())
    return;
  writeSharedBufferElems(ctx(), buf, flatIdxs, vals, active, env_.ptrBits, env_.trackFPRawBits);
}

//===----------------------------------------------------------------------===//
// Asynchronous Global-to-SMEM Copy Queue
//===----------------------------------------------------------------------===//

void MemoryState::enqueueAsyncCopy(const MemDescVal &dstView, std::vector<SymIdx> flatIdxs,
                                   std::vector<Elem> vals, const Z3Expr &pathCond, Z3Expr &ubOut) {
  recordUB(ctx(), ubOut, hasPendingWriteTo(dstView, pathCond));
  recordUB(ctx(), ubOut, pathCond.land(smem_.at(dstView.bufId).alive.lnot()));
  curAsyncGroup_.push_back(
      PendingAsyncCopy{dstView.bufId, dstView, std::move(flatIdxs), std::move(vals), pathCond});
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
  if (it == smem_.end() || copy.pathCond.isFalse())
    return;
  writeSharedBufferElems(ctx(), it->second, copy.flatIndices, copy.values, copy.pathCond,
                         env_.ptrBits, env_.trackFPRawBits);
}

static Z3Expr memDescViewsMayOverlap(Z3Ctx &ctx, const MemDescVal &a, const MemDescVal &b) {
  if (a.bufId != b.bufId)
    return ctx.boolVal(false);
  std::vector<Z3Expr> conds;
  size_t commonPrefix = std::min(a.prefixIndices.size(), b.prefixIndices.size());
  for (size_t k = 0; k < commonPrefix; ++k) {
    if (k >= a.baseShape.size() || k >= b.baseShape.size() || a.baseShape[k] != b.baseShape[k])
      break;
    const SymIdx &ia = a.prefixIndices[k];
    const SymIdx &ib = b.prefixIndices[k];
    if (ia.isStatic && ib.isStatic) {
      if (ia.staticVal != ib.staticVal)
        return ctx.boolVal(false);
    } else {
      Z3Expr va = ia.isStatic ? ctx.bvVal(ia.staticVal, 64) : ia.symVal;
      Z3Expr vb = ib.isStatic ? ctx.bvVal(ib.staticVal, 64) : ib.symVal;
      if (va.bvSize() < 64)
        va = va.zext(64 - va.bvSize());
      if (vb.bvSize() < 64)
        vb = vb.zext(64 - vb.bvSize());
      conds.push_back(va.eq(vb));
    }
  }
  if (a.baseShape == b.baseShape && a.prefixIndices.size() == b.prefixIndices.size() &&
      a.shape.size() == b.shape.size()) {
    size_t rank = a.shape.size();
    llvm::SmallVector<int64_t, 4> aLen(rank, 0), bLen(rank, 0);
    for (size_t od = 0; od < rank; ++od) {
      size_t ad = a.perm.empty() ? od : static_cast<size_t>(a.perm[od]);
      size_t bd = b.perm.empty() ? od : static_cast<size_t>(b.perm[od]);
      if (ad < rank)
        aLen[ad] = a.shape[od];
      if (bd < rank)
        bLen[bd] = b.shape[od];
    }
    for (size_t d = 0; d < rank; ++d) {
      SymIdx oa = (d < a.subviewOffsets.size()) ? a.subviewOffsets[d] : SymIdx::fromConst(0);
      SymIdx ob = (d < b.subviewOffsets.size()) ? b.subviewOffsets[d] : SymIdx::fromConst(0);
      if (oa.isStatic && ob.isStatic) {
        if (oa.staticVal + aLen[d] <= ob.staticVal || ob.staticVal + bLen[d] <= oa.staticVal)
          return ctx.boolVal(false);
      } else {
        Z3Expr va = oa.isStatic ? ctx.bvVal(oa.staticVal, 64) : oa.symVal;
        Z3Expr vb = ob.isStatic ? ctx.bvVal(ob.staticVal, 64) : ob.symVal;
        if (va.bvSize() < 64)
          va = va.zext(64 - va.bvSize());
        if (vb.bvSize() < 64)
          vb = vb.zext(64 - vb.bvSize());
        Z3Expr aEnd = va.bvadd(ctx.bvVal(static_cast<uint64_t>(aLen[d]), 64));
        Z3Expr bEnd = vb.bvadd(ctx.bvVal(static_cast<uint64_t>(bLen[d]), 64));
        conds.push_back(va.bvslt(bEnd).land(vb.bvslt(aEnd)));
      }
    }
  }
  return conds.empty() ? ctx.boolVal(true) : ctx.mkAnd(conds);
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

Z3Expr MemoryState::hasPendingWriteTo(const MemDescVal &md, const Z3Expr &pathCond) const {
  std::vector<Z3Expr> conds;
  auto checkEntry = [&](const PendingAsyncCopy &c) {
    if (c.bufId != md.bufId)
      return;
    Z3Expr ov = memDescViewsMayOverlap(ctx(), c.dstView, md);
    if (!ov.isFalse())
      conds.push_back(pathCond.land(c.pathCond).land(ov));
  };
  for (const auto &c : curAsyncGroup_)
    checkEntry(c);
  for (const auto &g : pendingAsyncGroups_)
    for (const auto &c : g)
      checkEntry(c);
  return ctx().mkOr(conds);
}

//===----------------------------------------------------------------------===//
// Shared Buffer Conditional Merge Helper (called by MemoryState::mergeFromIf)
//===----------------------------------------------------------------------===//

SharedBuffer MemoryState::mergeSharedBuffer(const Z3Expr &cond, const SharedBuffer &tb,
                                            const SharedBuffer &fb) const {
  if (!tb.useArray && !fb.useArray) {
    SharedBuffer sb = tb;
    sb.alive = ctx().ite(cond, tb.alive, fb.alive);
    for (size_t i = 0; i < sb.elems.size(); ++i)
      sb.elems[i] = iteElem(ctx(), cond, tb.elems[i], fb.elems[i]);
    return sb;
  }

  SharedBuffer ta = tb;
  SharedBuffer fa = fb;
  promoteBufferToArray(ctx(), ta, env_.ptrBits, env_.trackFPRawBits);
  promoteBufferToArray(ctx(), fa, env_.ptrBits, env_.trackFPRawBits);

  SharedBuffer sb = ta;
  sb.alive = ctx().ite(cond, ta.alive, fa.alive);
  sb.valArr = ctx().ite(cond, ta.valArr, fa.valArr);
  sb.npArr = ctx().ite(cond, ta.npArr, fa.npArr);
  if (ta.rawBitsArr && fa.rawBitsArr) {
    sb.rawBitsArr = ctx().ite(cond, *ta.rawBitsArr, *fa.rawBitsArr);
  } else {
    // Only both-tracked buffers keep rawBitsArr (trackFPRawBits always sets both).
    sb.rawBitsArr.reset();
  }
  if (ta.anyZeroArr || fa.anyZeroArr) {
    Z3Expr defArr = ctx().constArray(ctx().bvSort(sb.idxBits), ctx().boolVal(false));
    Z3Expr tz = ta.anyZeroArr ? *ta.anyZeroArr : defArr;
    Z3Expr fz = fa.anyZeroArr ? *fa.anyZeroArr : defArr;
    sb.anyZeroArr = ctx().ite(cond, tz, fz);
  }
  return sb;
}

} // namespace veriton
