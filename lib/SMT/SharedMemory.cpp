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
    recordUB(ctx(), ubOut, hasPendingWriteTo(*asyncHazardView, active, &flatIdxs));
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
    recordUB(ctx(), ubOut, hasPendingWriteTo(*asyncHazardView, active, &flatIdxs));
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
  recordUB(ctx(), ubOut, hasPendingWriteTo(dstView, pathCond, &flatIdxs));
  recordUB(ctx(), ubOut, pathCond.land(smem_.at(dstView.bufId).alive.lnot()));
  curAsyncGroup_.push_back(
      PendingAsyncCopy{dstView.bufId, dstView, std::move(flatIdxs), std::move(vals), pathCond});
}

void MemoryState::commitAsyncGroup() {
  pendingAsyncGroups_.push_back(std::move(curAsyncGroup_));
  curAsyncGroup_.clear();
}

void MemoryState::waitAsyncGroups(int32_t keepNum) {
  if (keepNum < 0)
    keepNum = 0;
  while (!pendingAsyncGroups_.empty() &&
         static_cast<int32_t>(pendingAsyncGroups_.size()) > keepNum) {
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

static Z3Expr toBV64(Z3Ctx &ctx, const SymIdx &idx) {
  if (idx.isStatic)
    return ctx.bvVal(static_cast<uint64_t>(idx.staticVal), 64);
  Z3Expr v = idx.symVal;
  if (v.bvSize() < 64)
    v = v.zext(64 - v.bvSize());
  else if (v.bvSize() > 64)
    v = v.extract(63, 0);
  return v;
}

// Compute the exact in-bounds interval [lo, hi) = {(v + i) mod 2^64 : 0 <= i < len} ∩ [0, bound).
static void symIntervalInBounds(Z3Ctx &ctx, const Z3Expr &v, int64_t len, int64_t bound,
                                Z3Expr &nonEmpty, Z3Expr &lo, Z3Expr &hi) {
  Z3Expr boundE = ctx.bvVal(static_cast<uint64_t>(bound), 64);
  Z3Expr lenE = ctx.bvVal(static_cast<uint64_t>(len), 64);
  Z3Expr zeroE = ctx.bvVal(0, 64);
  Z3Expr direct = v.bvult(boundE);
  Z3Expr wrapped = direct.lnot().land(zeroE.bvsub(v).bvult(lenE));
  nonEmpty = direct.lor(wrapped);
  lo = ctx.ite(direct, v, zeroE);
  Z3Expr end = v.bvadd(lenE);
  hi = ctx.ite(end.bvult(boundE), end, boundE);
}

static llvm::SmallVector<int64_t, 4> unpermutedViewLengths(const MemDescVal &md) {
  size_t rank = md.shape.size();
  llvm::SmallVector<int64_t, 4> lens(rank, 0);
  for (size_t od = 0; od < rank; ++od) {
    size_t bd = md.perm.empty() ? od : static_cast<size_t>(md.perm[od]);
    if (bd < rank)
      lens[bd] = md.shape[od];
  }
  return lens;
}

static Z3Expr memDescViewsMayOverlap(Z3Ctx &ctx, const MemDescVal &a, const MemDescVal &b) {
  if (a.bufId != b.bufId)
    return ctx.boolVal(false);

  std::vector<Z3Expr> conds;
  // Same base shape: unify prefixIndices and subviewOffsets across all base dimensions,
  // intersecting each view's interval with [0, baseShape[d]) to handle OOB views exactly.
  if (a.baseShape == b.baseShape && a.prefixIndices.size() + a.shape.size() == a.baseShape.size() &&
      b.prefixIndices.size() + b.shape.size() == b.baseShape.size()) {
    auto aLens = unpermutedViewLengths(a);
    auto bLens = unpermutedViewLengths(b);
    for (size_t d = 0; d < a.baseShape.size(); ++d) {
      int64_t bound = a.baseShape[d];
      if (bound <= 0)
        return ctx.boolVal(false);
      SymIdx oa = SymIdx::fromConst(0);
      int64_t aLen = 1;
      if (d < a.prefixIndices.size()) {
        oa = a.prefixIndices[d];
      } else {
        size_t ld = d - a.prefixIndices.size();
        oa = (ld < a.subviewOffsets.size()) ? a.subviewOffsets[ld] : SymIdx::fromConst(0);
        aLen = aLens[ld];
      }
      SymIdx ob = SymIdx::fromConst(0);
      int64_t bLen = 1;
      if (d < b.prefixIndices.size()) {
        ob = b.prefixIndices[d];
      } else {
        size_t ld = d - b.prefixIndices.size();
        ob = (ld < b.subviewOffsets.size()) ? b.subviewOffsets[ld] : SymIdx::fromConst(0);
        bLen = bLens[ld];
      }
      if (aLen <= 0 || bLen <= 0)
        return ctx.boolVal(false);

      if (oa.isStatic && ob.isStatic) {
        int64_t aLo = std::max<int64_t>(0, oa.staticVal);
        int64_t aHi = std::min<int64_t>(bound, oa.staticVal + aLen);
        int64_t bLo = std::max<int64_t>(0, ob.staticVal);
        int64_t bHi = std::min<int64_t>(bound, ob.staticVal + bLen);
        if (aLo >= aHi || bLo >= bHi || std::max(aLo, bLo) >= std::min(aHi, bHi))
          return ctx.boolVal(false);
      } else if (aLen == 1 && bLen == 1) {
        Z3Expr boundE = ctx.bvVal(static_cast<uint64_t>(bound), 64);
        if (oa.isStatic && (oa.staticVal < 0 || oa.staticVal >= bound))
          return ctx.boolVal(false);
        if (ob.isStatic && (ob.staticVal < 0 || ob.staticVal >= bound))
          return ctx.boolVal(false);
        Z3Expr va = toBV64(ctx, oa);
        Z3Expr vb = toBV64(ctx, ob);
        if (!oa.isStatic)
          conds.push_back(va.bvult(boundE));
        else if (!ob.isStatic)
          conds.push_back(vb.bvult(boundE));
        conds.push_back(va.eq(vb));
      } else {
        Z3Expr aNE, aLo, aHi, bNE, bLo, bHi;
        if (oa.isStatic) {
          int64_t lo = std::max<int64_t>(0, oa.staticVal);
          int64_t hi = std::min<int64_t>(bound, oa.staticVal + aLen);
          if (lo >= hi)
            return ctx.boolVal(false);
          aNE = ctx.boolVal(true);
          aLo = ctx.bvVal(static_cast<uint64_t>(lo), 64);
          aHi = ctx.bvVal(static_cast<uint64_t>(hi), 64);
        } else {
          symIntervalInBounds(ctx, toBV64(ctx, oa), aLen, bound, aNE, aLo, aHi);
        }
        if (ob.isStatic) {
          int64_t lo = std::max<int64_t>(0, ob.staticVal);
          int64_t hi = std::min<int64_t>(bound, ob.staticVal + bLen);
          if (lo >= hi)
            return ctx.boolVal(false);
          bNE = ctx.boolVal(true);
          bLo = ctx.bvVal(static_cast<uint64_t>(lo), 64);
          bHi = ctx.bvVal(static_cast<uint64_t>(hi), 64);
        } else {
          symIntervalInBounds(ctx, toBV64(ctx, ob), bLen, bound, bNE, bLo, bHi);
        }
        if (!aNE.isTrue())
          conds.push_back(aNE);
        if (!bNE.isTrue())
          conds.push_back(bNE);
        conds.push_back(aLo.bvult(bHi).land(bLo.bvult(aHi)));
      }
    }
    return conds.empty() ? ctx.boolVal(true) : ctx.mkAnd(conds);
  }

  // Different base shapes (e.g., memdesc_reshape): still verify all prefix indices are in bounds
  // and compare matching leading dimensions.
  for (size_t k = 0; k < a.prefixIndices.size() && k < a.baseShape.size(); ++k) {
    const SymIdx &ia = a.prefixIndices[k];
    if (ia.isStatic) {
      if (ia.staticVal < 0 || ia.staticVal >= a.baseShape[k])
        return ctx.boolVal(false);
    } else {
      conds.push_back(toBV64(ctx, ia).bvult(ctx.bvVal(static_cast<uint64_t>(a.baseShape[k]), 64)));
    }
  }
  for (size_t k = 0; k < b.prefixIndices.size() && k < b.baseShape.size(); ++k) {
    const SymIdx &ib = b.prefixIndices[k];
    if (ib.isStatic) {
      if (ib.staticVal < 0 || ib.staticVal >= b.baseShape[k])
        return ctx.boolVal(false);
    } else {
      conds.push_back(toBV64(ctx, ib).bvult(ctx.bvVal(static_cast<uint64_t>(b.baseShape[k]), 64)));
    }
  }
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
      conds.push_back(toBV64(ctx, ia).eq(toBV64(ctx, ib)));
    }
  }
  return conds.empty() ? ctx.boolVal(true) : ctx.mkAnd(conds);
}

static bool allStaticFlatIdxs(const std::vector<SymIdx> &idxs) {
  for (const SymIdx &idx : idxs)
    if (!idx.isStatic)
      return false;
  return true;
}

static std::vector<int64_t> collectStaticInBounds(const std::vector<SymIdx> &idxs,
                                                  int64_t bufNumElems) {
  std::vector<int64_t> out;
  out.reserve(idxs.size());
  for (const SymIdx &idx : idxs)
    if (idx.staticVal >= 0 && idx.staticVal < bufNumElems)
      out.push_back(idx.staticVal);
  return out;
}

static bool sortedStaticOverlap(std::vector<int64_t> &a, const std::vector<int64_t> &b) {
  if (a.empty() || b.empty())
    return false;
  std::sort(a.begin(), a.end());
  int64_t aMin = a.front();
  int64_t aMax = a.back();
  for (int64_t v : b) {
    if (v < aMin || v > aMax)
      continue;
    if (std::binary_search(a.begin(), a.end(), v))
      return true;
  }
  return false;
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

Z3Expr MemoryState::hasPendingWriteTo(const MemDescVal &md, const Z3Expr &pathCond,
                                      const std::vector<SymIdx> *accessFlatIdxs) const {
  auto bufIt = smem_.find(md.bufId);
  int64_t bufNumElems = (bufIt != smem_.end()) ? static_cast<int64_t>(bufIt->second.numElems) : 0;
  bool accessStatic = accessFlatIdxs && allStaticFlatIdxs(*accessFlatIdxs);
  std::vector<int64_t> accessInBounds;
  if (accessStatic) {
    accessInBounds = collectStaticInBounds(*accessFlatIdxs, bufNumElems);
    if (accessInBounds.empty())
      return ctx().boolVal(false);
  }

  std::vector<Z3Expr> conds;
  auto checkEntry = [&](const PendingAsyncCopy &c) {
    if (c.bufId != md.bufId)
      return;
    bool copyStatic = allStaticFlatIdxs(c.flatIndices);
    if (copyStatic) {
      auto copyInBounds = collectStaticInBounds(c.flatIndices, bufNumElems);
      if (copyInBounds.empty())
        return;
      if (accessStatic) {
        if (sortedStaticOverlap(copyInBounds, accessInBounds))
          conds.push_back(pathCond.land(c.pathCond));
        return;
      }
    }
    if (accessFlatIdxs && c.dstView.baseShape != md.baseShape) {
      if (bufNumElems <= 0)
        return;
      Z3Expr boundE = ctx().bvVal(static_cast<uint64_t>(bufNumElems), 64);
      // Fast pure-BV exact check when one side is static: compress sorted static
      // in-bounds indices into maximal contiguous intervals [lo, hi] so Z3 avoids
      // array-theory blowup and folds disjoint ITE indices immediately.
      if (copyStatic || accessStatic) {
        std::vector<int64_t> staticSorted =
            copyStatic ? collectStaticInBounds(c.flatIndices, bufNumElems) : accessInBounds;
        const std::vector<SymIdx> &dynSide = copyStatic ? *accessFlatIdxs : c.flatIndices;
        if (staticSorted.empty())
          return;
        std::sort(staticSorted.begin(), staticSorted.end());
        staticSorted.erase(std::unique(staticSorted.begin(), staticSorted.end()),
                           staticSorted.end());
        std::vector<std::pair<int64_t, int64_t>> intervals;
        for (int64_t v : staticSorted) {
          if (!intervals.empty() && v == intervals.back().second + 1)
            intervals.back().second = v;
          else
            intervals.emplace_back(v, v);
        }
        if (intervals.size() * dynSide.size() <= 512) {
          std::vector<Z3Expr> hits;
          bool definiteOverlap = false;
          for (const SymIdx &di : dynSide) {
            if (di.isStatic) {
              if (di.staticVal < 0 || di.staticVal >= bufNumElems)
                continue;
              if (std::binary_search(staticSorted.begin(), staticSorted.end(), di.staticVal)) {
                definiteOverlap = true;
                break;
              }
              continue;
            }
            Z3Expr dv = toBV64(ctx(), di);
            std::vector<Z3Expr> inIntervals;
            inIntervals.reserve(intervals.size());
            for (const auto &[lo, hi] : intervals) {
              Z3Expr loE = ctx().bvVal(static_cast<uint64_t>(lo), 64);
              if (lo == hi) {
                inIntervals.push_back(dv.eq(loE));
              } else {
                Z3Expr hiE = ctx().bvVal(static_cast<uint64_t>(hi), 64);
                inIntervals.push_back(dv.bvuge(loE).land(dv.bvule(hiE)));
              }
            }
            Z3Expr hit = ctx().mkOr(inIntervals).simplify();
            if (hit.isTrue()) {
              definiteOverlap = true;
              break;
            }
            if (!hit.isFalse())
              hits.push_back(std::move(hit));
          }
          if (definiteOverlap)
            conds.push_back(pathCond.land(c.pathCond));
          else if (!hits.empty())
            conds.push_back(pathCond.land(c.pathCond).land(ctx().mkOr(hits)));
          return;
        }
      }
      if (c.flatIndices.size() * accessFlatIdxs->size() <= 256) {
        std::vector<Z3Expr> pairConds;
        bool definiteOverlap = false;
        for (const SymIdx &ci : c.flatIndices) {
          if (ci.isStatic && (ci.staticVal < 0 || ci.staticVal >= bufNumElems))
            continue;
          for (const SymIdx &ai : *accessFlatIdxs) {
            if (ai.isStatic && (ai.staticVal < 0 || ai.staticVal >= bufNumElems))
              continue;
            if (ci.isStatic && ai.isStatic) {
              if (ci.staticVal == ai.staticVal) {
                definiteOverlap = true;
                break;
              }
              continue;
            }
            Z3Expr cv = toBV64(ctx(), ci);
            Z3Expr av = toBV64(ctx(), ai);
            Z3Expr eq = cv.eq(av);
            if (!ci.isStatic)
              eq = eq.land(cv.bvult(boundE));
            else if (!ai.isStatic)
              eq = eq.land(av.bvult(boundE));
            pairConds.push_back(std::move(eq));
          }
          if (definiteOverlap)
            break;
        }
        if (definiteOverlap) {
          conds.push_back(pathCond.land(c.pathCond));
        } else if (!pairConds.empty()) {
          conds.push_back(pathCond.land(c.pathCond).land(ctx().mkOr(pairConds)));
        }
        return;
      }
      // General O(M + N) exact overlap via compact Array(bvK, Bool) bitset when both
      // reshaped views are large and dynamic.
      unsigned idxBits = computeIdxBits(static_cast<size_t>(bufNumElems));
      const std::vector<SymIdx> *buildSide = &c.flatIndices;
      const std::vector<SymIdx> *probeSide = accessFlatIdxs;
      if (accessStatic || (!copyStatic && accessFlatIdxs->size() < c.flatIndices.size()))
        std::swap(buildSide, probeSide);
      Z3Expr maskArr = ctx().constArray(ctx().bvSort(idxBits), ctx().boolVal(false));
      bool anyValid = false;
      for (const SymIdx &bi : *buildSide) {
        if (bi.isStatic) {
          if (bi.staticVal < 0 || bi.staticVal >= bufNumElems)
            continue;
          anyValid = true;
          maskArr = maskArr.store(ctx().bvVal(static_cast<uint64_t>(bi.staticVal), idxBits),
                                  ctx().boolVal(true));
        } else {
          anyValid = true;
          Z3Expr bv = toBV64(ctx(), bi);
          Z3Expr inB = bv.bvult(boundE);
          maskArr = ctx().ite(inB, maskArr.store(bv.extract(idxBits - 1, 0), ctx().boolVal(true)),
                              maskArr);
        }
      }
      if (!anyValid)
        return;
      std::vector<Z3Expr> hits;
      hits.reserve(probeSide->size());
      for (const SymIdx &pi : *probeSide) {
        if (pi.isStatic) {
          if (pi.staticVal < 0 || pi.staticVal >= bufNumElems)
            continue;
          hits.push_back(maskArr.select(ctx().bvVal(static_cast<uint64_t>(pi.staticVal), idxBits)));
        } else {
          Z3Expr pv = toBV64(ctx(), pi);
          hits.push_back(pv.bvult(boundE).land(maskArr.select(pv.extract(idxBits - 1, 0))));
        }
      }
      if (!hits.empty()) {
        Z3Expr ov = ctx().mkOr(hits);
        if (!ov.isFalse())
          conds.push_back(pathCond.land(c.pathCond).land(ov));
      }
      return;
    }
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
