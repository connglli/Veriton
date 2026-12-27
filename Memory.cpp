#include "Memory.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "llvm/ADT/APInt.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdlib>
#include <numeric>

using namespace mlir;

namespace veriton {

//===----------------------------------------------------------------------===//
// Symbolic Scalar Helpers
//===----------------------------------------------------------------------===//

std::optional<Z3Sort> mlirScalarToZ3Sort(Z3Ctx &ctx, Type ty, unsigned ptrBits) {
  if (isa<IndexType>(ty))
    return ctx.bvSort(64);
  if (auto it = dyn_cast<IntegerType>(ty))
    return ctx.bvSort(std::max(1u, it.getWidth()));
  if (isa<triton::PointerType>(ty))
    return ctx.bvSort(ptrBits);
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

Z3Expr defaultScalarVal(Z3Ctx &ctx, Type ty, unsigned ptrBits) {
  auto sortOpt = mlirScalarToZ3Sort(ctx, ty, ptrBits);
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
  if (a.val.raw() == b.val.raw() && a.np.raw() == b.np.raw() &&
      ((!a.rawBits && !b.rawBits) ||
       (a.rawBits && b.rawBits && a.rawBits->raw() == b.rawBits->raw())) &&
      ((!a.anyZero && !b.anyZero) ||
       (a.anyZero && b.anyZero && a.anyZero->raw() == b.anyZero->raw())))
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

namespace {

// Upper bound on |sext(val)| for an addptr offset operand, or nullopt if >= 2^40.
static std::optional<uint64_t> boundAddPtrOffsetAbs(Value v, unsigned hops = 0) {
  if (hops > 6)
    return std::nullopt;
  if (Operation *def = v.getDefiningOp()) {
    if (auto cst = dyn_cast<arith::ConstantOp>(def)) {
      Attribute attr = cst.getValue();
      auto boundAP = [](const llvm::APInt &ap) -> std::optional<uint64_t> {
        unsigned bw = ap.getBitWidth();
        if (bw > 64)
          return std::nullopt;
        if (bw == 64 && ap.isMinSignedValue())
          return std::nullopt;
        uint64_t mag = ap.abs().getZExtValue();
        return (mag < (1ULL << 40)) ? std::optional<uint64_t>(mag) : std::nullopt;
      };
      if (auto ia = dyn_cast<IntegerAttr>(attr))
        return boundAP(ia.getValue());
      if (auto dea = dyn_cast<DenseElementsAttr>(attr)) {
        if (!isa<IntegerType, IndexType>(getElemType(v.getType())))
          return std::nullopt;
        if (dea.isSplat())
          return boundAP(dea.getSplatValue<llvm::APInt>());
        uint64_t mx = 0;
        for (const llvm::APInt &ap : dea.getValues<llvm::APInt>()) {
          auto b = boundAP(ap);
          if (!b)
            return std::nullopt;
          mx = std::max(mx, *b);
        }
        return mx;
      }
    }
    if (auto mr = dyn_cast<triton::MakeRangeOp>(def)) {
      int64_t s = static_cast<int32_t>(mr.getStart());
      int64_t e = static_cast<int32_t>(mr.getEnd()) - 1;
      uint64_t ms = static_cast<uint64_t>(std::llabs(s));
      uint64_t me = static_cast<uint64_t>(std::llabs(e));
      return std::max(ms, me);
    }
    if (isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp,
            triton::ReshapeOp, triton::TransOp, triton::gpu::ConvertLayoutOp>(def))
      return boundAddPtrOffsetAbs(def->getOperand(0), hops + 1);
  }
  unsigned obw = mlirScalarBitWidth(getElemType(v.getType()));
  if (obw == 0 || obw >= 40)
    return std::nullopt;
  return (obw == 1) ? 1ULL : (1ULL << (obw - 1));
}

} // namespace

GlobalMemConfig analyzeGlobalMem(llvm::ArrayRef<Operation *> funcs,
                                 bool allowPoisonInput,
                                 unsigned maxUnroll,
                                 bool hasPinnedPtrArg) {
  GlobalMemConfig cfg;
  cfg.allowPoisonInput = allowPoisonInput;
  cfg.granularity = 1;
  cfg.ptrBits = 64;
  if (funcs.empty())
    return cfg;

  bool hasGlobalMemOp = false;
  bool unsafeGranPtrOrigin = false;
  unsigned gcdBytes = 0;
  auto mergeGcd = [&](unsigned b) {
    if (b == 0)
      b = 1;
    gcdBytes = (gcdBytes == 0) ? b : std::gcd(gcdBytes, b);
  };

  // Tracking for compact pointer bitwidth (2b) and lazy FP rawBits (3).
  bool ptrEscapes = hasPinnedPtrArg;
  bool needsFPRawBits = false;
  __uint128_t maxFuncDisp = 0;
  uint64_t maxPtrDiv = 1;

  for (Operation *fn : funcs) {
    if (!fn)
      continue;
    auto fi = dyn_cast<FunctionOpInterface>(fn);
    if (!fi) {
      ptrEscapes = true;
      continue;
    }
    for (Type rt : fi.getResultTypes())
      if (isa<triton::PointerType>(getElemType(rt)))
        ptrEscapes = true;

    for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
      if (!isa<triton::PointerType>(getElemType(fi.getArgumentTypes()[i])))
        continue;
      if (DictionaryAttr attrs = fi.getArgAttrDict(i)) {
        if (auto da = attrs.getAs<IntegerAttr>("tt.divisibility")) {
          int64_t dk = da.getInt();
          if (dk > 1) {
            uint64_t u = static_cast<uint64_t>(dk);
            if ((u & (u - 1)) != 0 || u >= (1ULL << 30))
              ptrEscapes = true;
            else
              maxPtrDiv = std::max(maxPtrDiv, u);
          }
        }
      }
    }

    bool multiBlockFn = (fn->getNumRegions() > 0 && !fn->getRegion(0).hasOneBlock());
    __uint128_t fnDisp = 0;

    fn->walk([&](Operation *op) {
      if (auto o = dyn_cast<triton::LoadOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getType());
        if (isa<triton::PointerType>(ety)) {
          unsafeGranPtrOrigin = true;
          ptrEscapes = true;
          return;
        }
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::StoreOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getValue().getType());
        if (isa<triton::PointerType>(ety))
          ptrEscapes = true;
        if (isa<FloatType>(ety))
          needsFPRawBits = true;
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::AtomicStoreOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getValue().getType());
        if (isa<triton::PointerType>(ety))
          ptrEscapes = true;
        if (isa<FloatType>(ety))
          needsFPRawBits = true;
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::AtomicRMWOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getVal().getType());
        if (isa<triton::PointerType>(ety)) {
          unsafeGranPtrOrigin = true;
          ptrEscapes = true;
          return;
        }
        if (isa<FloatType>(ety))
          needsFPRawBits = true;
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::gpu::AsyncCopyGlobalToLocalOp>(op)) {
        hasGlobalMemOp = true;
        auto mdTy = cast<triton::gpu::MemDescType>(o.getResult().getType());
        if (isa<triton::PointerType>(mdTy.getElementType())) {
          unsafeGranPtrOrigin = true;
          ptrEscapes = true;
          return;
        }
        mergeGcd(mlirScalarByteWidth(mdTy.getElementType()));
      } else if (auto o = dyn_cast<triton::amdgpu::MakeBufferDescOp>(op)) {
        ptrEscapes = true;
      } else if (auto o = dyn_cast<triton::amdgpu::BufferLoadOp>(op)) {
        hasGlobalMemOp = true;
        ptrEscapes = true;
        Type ety = getElemType(o.getType());
        if (isa<triton::PointerType>(ety)) {
          unsafeGranPtrOrigin = true;
          return;
        }
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::amdgpu::BufferStoreOp>(op)) {
        hasGlobalMemOp = true;
        ptrEscapes = true;
        Type ety = getElemType(o.getValue().getType());
        if (isa<FloatType>(ety))
          needsFPRawBits = true;
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (isa<triton::IntToPtrOp>(op)) {
        unsafeGranPtrOrigin = true;
        ptrEscapes = true;
      } else if (isa<triton::PtrToIntOp>(op)) {
        ptrEscapes = true;
      } else if (isa<arith::BitcastOp, triton::BitcastOp>(op)) {
        Type srcEt = getElemType(op->getOperand(0).getType());
        Type dstEt = getElemType(op->getResult(0).getType());
        if (isa<FloatType>(srcEt) || isa<FloatType>(dstEt))
          needsFPRawBits = true;
        if (isa<triton::PointerType>(dstEt) != isa<triton::PointerType>(srcEt)) {
          ptrEscapes = true;
          if (isa<triton::PointerType>(dstEt))
            unsafeGranPtrOrigin = true;
        }
      } else if (auto o = dyn_cast<triton::AddPtrOp>(op)) {
        auto ptrTy = cast<triton::PointerType>(getElemType(o.getPtr().getType()));
        unsigned elemBytes = mlirScalarByteWidth(ptrTy.getPointeeType());
        mergeGcd(elemBytes);
        if (!ptrEscapes) {
          if (multiBlockFn) {
            ptrEscapes = true;
          } else {
            uint64_t loopMult = 1;
            for (Operation *p = op->getParentOp(); p && p != fn; p = p->getParentOp()) {
              if (isa<scf::WhileOp>(p)) {
                ptrEscapes = true;
                break;
              }
              if (isa<scf::ForOp>(p)) {
                uint64_t u = std::max<uint64_t>(1, maxUnroll);
                if (loopMult > 64 / u) {
                  ptrEscapes = true;
                  break;
                }
                loopMult *= u;
              }
            }
            if (!ptrEscapes) {
              auto absOff = boundAddPtrOffsetAbs(o.getOffset());
              if (!absOff)
                ptrEscapes = true;
              else
                fnDisp += static_cast<__uint128_t>(*absOff) * elemBytes * loopMult;
            }
          }
        }
      } else if (auto o = dyn_cast<triton::ExternElementwiseOp>(op)) {
        if (isa<triton::PointerType>(getElemType(o.getType()))) {
          unsafeGranPtrOrigin = true;
          ptrEscapes = true;
        }
        for (Value src : o.getSrcs())
          if (isa<triton::PointerType>(getElemType(src.getType())))
            ptrEscapes = true;
      }
    });

    if (fnDisp > maxFuncDisp)
      maxFuncDisp = fnDisp;
  }

  auto fi0 = dyn_cast<FunctionOpInterface>(funcs[0]);
  if (!fi0)
    return cfg;

  unsigned numScalarPtrArgs = 0;
  unsigned totalPtrElems = 0;
  bool anyTensorPtrArg = false;
  bool allScalarHaveDiv = true;
  uint64_t divGcd = 0;
  auto argTys = fi0.getArgumentTypes();
  for (unsigned i = 0; i < argTys.size(); ++i) {
    Type ty = argTys[i];
    if (auto st = dyn_cast<ShapedType>(ty)) {
      if (isa<triton::PointerType>(st.getElementType())) {
        anyTensorPtrArg = true;
        totalPtrElems += static_cast<unsigned>(numelFromShape(getShapeVec(ty)));
      }
      continue;
    }
    if (!isa<triton::PointerType>(ty))
      continue;
    ++numScalarPtrArgs;
    ++totalPtrElems;
    DictionaryAttr attrs = fi0.getArgAttrDict(i);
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
    allScalarHaveDiv = false;
  }

  // 2a: Slot granularity (requires poison-free initial memory + aligned pointers).
  if (!allowPoisonInput && hasGlobalMemOp && !unsafeGranPtrOrigin && gcdBytes > 1 &&
      !anyTensorPtrArg && numScalarPtrArgs > 0) {
    unsigned gran = std::min(gcdBytes & (~gcdBytes + 1), 8u);
    if (numScalarPtrArgs >= 2) {
      if (!allScalarHaveDiv || divGcd <= 1) {
        gran = 1;
      } else {
        uint64_t divPow2 = divGcd & (~divGcd + 1);
        gran = std::min<unsigned>(gran, static_cast<unsigned>(std::min<uint64_t>(divPow2, 8)));
      }
    }
    cfg.granularity = std::max(1u, gran);
  }

  // 2b: Compact pointer bitwidth for non-escaping pointers.
  // Each pointer arg is placed in [2^(K-2), 2^(K-1)) so p + d never wraps past 0 or 2^K,
  // and 2^(K-2) > 4 * P * R + P * maxPtrDiv guarantees all 64-bit aliasing patterns fit.
  if (!ptrEscapes && totalPtrElems > 0 && totalPtrElems <= 64) {
    __uint128_t R = maxFuncDisp + 8;
    __uint128_t req = std::max<__uint128_t>(
        static_cast<__uint128_t>(4) * totalPtrElems * R +
            static_cast<__uint128_t>(totalPtrElems) * maxPtrDiv,
        static_cast<__uint128_t>(2) * R + 1);
    unsigned minDivBits = static_cast<unsigned>(std::countr_zero(
                              std::max<uint64_t>(maxPtrDiv, cfg.granularity))) +
                          6;
    unsigned K = std::max(12u, minDivBits);
    while (K < 48 && (static_cast<__uint128_t>(1) << (K - 2)) <= req)
      ++K;
    // Round up to a multiple of 4 so Z3 formats pointer models in clean #x hex.
    K = ((K + 3u) / 4u) * 4u;
    if (K < 48)
      cfg.ptrBits = K;
  }

  cfg.trackFPRawBits = needsFPRawBits;
  return cfg;
}

GlobalMemEnv::GlobalMemEnv(Z3Ctx &c, const GlobalMemConfig &cfg)
    : ctx(c),
      granularity(cfg.granularity ? cfg.granularity : 1u),
      granShift(static_cast<unsigned>(std::countr_zero(granularity))),
      ptrBits(cfg.ptrBits ? cfg.ptrBits : 64u),
      initMemNpAllTrue(!cfg.allowPoisonInput),
      trackFPRawBits(cfg.trackFPRawBits) {
  assert((granularity & (granularity - 1)) == 0 && granularity <= 8);
  assert(ptrBits > granShift && ptrBits <= 64);
  unsigned slotBits = ptrBits - granShift;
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
    : env_(env), mem_(env.initMem), memNp_(env.initMemNp),
      memNpAllTrue_(env.initMemNpAllTrue) {}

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
  unsigned pbw = env_.ptrBits;
  unsigned slotBits = pbw - s;
  assert(nbytes % G == 0 && "load byte width must be a multiple of memory granularity");
  unsigned nSlots = nbytes / G;
  Z3Expr baseSlot = (s == 0) ? addr : addr.extract(pbw - 1, s);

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
    chunks.push_back(mem_.select(slot));
    if (!memNpAllTrue_)
      nps.push_back(memNp_.select(slot));
  }
  recordUB(ctx(), ubOut, active.land(ctx().mkAnd(valids).lnot()));

  Z3Expr rawBV = chunks[nSlots - 1];
  for (int k = static_cast<int>(nSlots) - 2; k >= 0; --k)
    rawBV = rawBV.concat(chunks[k]);
  Z3Expr allNp = memNpAllTrue_ ? ctx().boolVal(true) : ctx().mkAnd(nps);

  auto sortOpt = mlirScalarToZ3Sort(ctx(), elemTy, pbw);
  if (sortOpt->isFP()) {
    std::optional<Z3Expr> rb = env_.trackFPRawBits ? std::optional<Z3Expr>(rawBV) : std::nullopt;
    return Elem{ctx().fpFromBV(rawBV, *sortOpt), allNp, std::move(rb), std::nullopt};
  }
  unsigned bits = sortOpt->bvSize();
  if (bits < nbytes * 8)
    rawBV = rawBV.extract(bits - 1, 0);
  return Elem{rawBV, allNp};
}

void MemoryState::storeBytes(const Z3Expr &addr, const Elem &e, Type elemTy,
                             const Z3Expr &active, Z3Expr &ubOut) {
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

  bool updateNp = !(memNpAllTrue_ && e.np.isTrue());
  if (updateNp)
    memNpAllTrue_ = false;

  unsigned slotValBits = 8 * G;
  for (unsigned k = 0; k < nSlots; ++k) {
    Z3Expr slot = (k == 0) ? baseSlot : baseSlot.bvadd(ctx().bvVal(k, slotBits));
    Z3Expr chunk = (nSlots == 1)
                       ? rawBV
                       : rawBV.extract(slotValBits * (k + 1) - 1, slotValBits * k);
    mem_ = mem_.store(slot, ctx().ite(active, chunk, mem_.select(slot)));
    if (updateNp)
      memNp_ = memNp_.store(slot, ctx().ite(active, e.np, memNp_.select(slot)));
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

  q.srcByte = mem_.select(probeSlot);
  q.tgtByte = tgt.mem_.select(probeSlot);
  Z3Expr srcNp = memNpAllTrue_ ? ctx().boolVal(true) : memNp_.select(probeSlot);
  q.tgtNp = tgt.memNpAllTrue_ ? ctx().boolVal(true) : tgt.memNp_.select(probeSlot);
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
    sb.elems.assign(numelFromShape(shape),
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
      Elem cur{defaultScalarVal(ctx(), buf.elemType, env_.ptrBits), ctx().boolVal(false)};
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
  return MemorySnapshot{mem_, memNp_, memNpAllTrue_, smem_, curAsyncGroup_, pendingAsyncGroups_};
}

void MemoryState::restore(const MemorySnapshot &s) {
  mem_ = s.mem;
  memNp_ = s.memNp;
  memNpAllTrue_ = s.memNpAllTrue;
  smem_ = s.smem;
  curAsyncGroup_ = s.curAsyncGroup;
  pendingAsyncGroups_ = s.pendingAsyncGroups;
}

void MemoryState::mergeFromIf(const Z3Expr &cond, const MemorySnapshot &tSnap,
                              const MemorySnapshot &fSnap) {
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
