#include "veriton/Memory.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallPtrSet.h"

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

  // Expand transitively across intra-module tt.call / func.call callees so
  // memory ops, pointer escapes, and FP bitcasts in helpers are analyzed.
  llvm::SmallVector<Operation *, 8> allFuncs(funcs.begin(), funcs.end());
  llvm::SmallPtrSet<Operation *, 8> seenFuncs(funcs.begin(), funcs.end());
  for (size_t idx = 0; idx < allFuncs.size(); ++idx) {
    Operation *fn = allFuncs[idx];
    if (!fn) continue;
    ModuleOp mod = fn->getParentOfType<ModuleOp>();
    if (!mod) continue;
    fn->walk([&](Operation *op) {
      StringRef callee;
      if (auto c = dyn_cast<triton::CallOp>(op)) callee = c.getCallee();
      else if (auto c = dyn_cast<func::CallOp>(op)) callee = c.getCallee();
      else return;
      // Interprocedural calls (including repeated/recursive calls) may
      // accumulate pointer offsets across frames; keep full 64-bit pointers.
      ptrEscapes = true;
      if (auto cf = mod.lookupSymbol<FunctionOpInterface>(callee)) {
        if (!cf.isExternal() && seenFuncs.insert(cf.getOperation()).second)
          allFuncs.push_back(cf.getOperation());
      }
    });
  }

  for (Operation *fn : allFuncs) {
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
      } else if (auto o = dyn_cast<triton::AtomicLoadOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getType());
        if (isa<triton::PointerType>(ety)) {
          unsafeGranPtrOrigin = true;
          ptrEscapes = true;
          return;
        }
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::AtomicCASOp>(op)) {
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
      } else if (auto o = dyn_cast<triton::MakeTensorDescOp>(op)) {
        ptrEscapes = true;
      } else if (auto o = dyn_cast<triton::DescriptorLoadOp>(op)) {
        hasGlobalMemOp = true;
        ptrEscapes = true;
        Type ety = getElemType(o.getType());
        if (isa<triton::PointerType>(ety)) {
          unsafeGranPtrOrigin = true;
          return;
        }
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::DescriptorStoreOp>(op)) {
        hasGlobalMemOp = true;
        ptrEscapes = true;
        Type ety = getElemType(o.getSrc().getType());
        if (isa<FloatType>(ety))
          needsFPRawBits = true;
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::DescriptorGatherOp>(op)) {
        hasGlobalMemOp = true;
        ptrEscapes = true;
        Type ety = getElemType(o.getType());
        if (isa<triton::PointerType>(ety)) {
          unsafeGranPtrOrigin = true;
          return;
        }
        mergeGcd(mlirScalarByteWidth(ety));
      } else if (auto o = dyn_cast<triton::DescriptorScatterOp>(op)) {
        hasGlobalMemOp = true;
        ptrEscapes = true;
        Type ety = getElemType(o.getSrc().getType());
        if (isa<FloatType>(ety))
          needsFPRawBits = true;
        mergeGcd(mlirScalarByteWidth(ety));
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
              if (isa<scf::ForOp>(p)) {
                uint64_t u = std::max<uint64_t>(1, maxUnroll);
                if (loopMult > 64 / u) {
                  ptrEscapes = true;
                  break;
                }
                loopMult *= u;
              } else if (isa<scf::IfOp>(p)) {
                continue;
              } else if (auto er = dyn_cast<scf::ExecuteRegionOp>(p)) {
                if (!er.getRegion().hasOneBlock()) {
                  ptrEscapes = true;
                  break;
                }
              } else {
                ptrEscapes = true;
                break;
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
    if (isa<triton::TensorDescType>(ty)) {
      allScalarHaveDiv = false;
      unsafeGranPtrOrigin = true;
      ptrEscapes = true;
      continue;
    }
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
      allowPoisonInput(cfg.allowPoisonInput),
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

Elem GlobalMemEnv::getVolatileRead(size_t seqIdx, Type elemTy) {
  auto sortOpt = mlirScalarToZ3Sort(ctx, elemTy, ptrBits);
  assert(sortOpt.has_value());
  unsigned nbytes = mlirScalarByteWidth(elemTy);
  unsigned bw = mlirScalarBitWidth(elemTy);
  auto key = std::make_pair(seqIdx, nbytes);
  auto it = volatileReads.find(key);
  Z3Expr rawBV, np;
  if (it != volatileReads.end()) {
    rawBV = it->second.first;
    np = it->second.second;
  } else {
    std::string nm = "vol_read_" + std::to_string(seqIdx) + "_b" + std::to_string(nbytes);
    rawBV = ctx.constVar(nm, ctx.bvSort(8 * nbytes));
    np = allowPoisonInput ? ctx.constVar(nm + "_np", ctx.boolSort()) : ctx.boolVal(true);
    volatileReads.emplace(key, std::make_pair(rawBV, np));
  }
  if (sortOpt->isFP()) {
    Z3Expr bits = (bw < 8 * nbytes) ? rawBV.extract(bw - 1, 0) : rawBV;
    std::optional<Z3Expr> rb = trackFPRawBits ? std::optional<Z3Expr>(bits) : std::nullopt;
    return Elem{ctx.fpFromBV(bits, *sortOpt), np, rb, std::nullopt};
  }
  unsigned sbw = sortOpt->bvSize();
  Z3Expr v = (sbw < 8 * nbytes) ? rawBV.extract(sbw - 1, 0) : rawBV;
  return Elem{v, np};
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

namespace {

struct SlotAddrInfo {
  Z3_ast baseAst = nullptr;
  uint64_t constOff = 0;
  bool isConstSlot = false;
  uint64_t constSlotVal = 0;
};

static uint64_t maskSlotBits(uint64_t v, unsigned bits) {
  return (bits >= 64) ? v : (v & ((1ULL << bits) - 1ULL));
}

// Decompose a slot address into (baseAst, constOff) modulo 2^slotBits for sound
// syntactic store-to-load forwarding: base + c1 != base + c2 iff c1 != c2 (mod 2^W).
static SlotAddrInfo decomposeSlotAddr(const Z3Expr &slot, unsigned slotBits) {
  SlotAddrInfo info;
  uint64_t cv = 0;
  if (slotBits <= 64 && slot.isBVNumeral(cv)) {
    info.isConstSlot = true;
    info.constSlotVal = maskSlotBits(cv, slotBits);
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
      off = maskSlotBits(off + k, slotBits);
      cur = a0.raw();
    } else if (a0.isBVNumeral(k)) {
      off = maskSlotBits(off + k, slotBits);
      cur = a1.raw();
    } else {
      break;
    }
  }
  info.baseAst = cur;
  info.constOff = off;
  return info;
}

} // namespace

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
            !sameSlot &&
            ((q.isConstSlot && st.isConstSlot && q.constSlotVal != st.constSlotVal) ||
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
  std::vector<Z3Expr> valids;
  valids.reserve(nSlots);
  for (unsigned k = 0; k < nSlots; ++k) {
    Z3Expr slot = (k == 0) ? baseSlot : baseSlot.bvadd(ctx().bvVal(k, slotBits));
    valids.push_back(env_.validRead.select(slot));
  }
  recordUB(ctx(), ubOut, active.land(ctx().mkAnd(valids).lnot()));
  size_t seqIdx = volatileEvents_.size();
  volatileEvents_.push_back(VolatileEvent{active, addr, nbytes});
  return env_.getVolatileRead(seqIdx, elemTy);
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
    Z3Expr chunk = (nSlots == 1)
                       ? rawBV
                       : rawBV.extract(slotValBits * (k + 1) - 1, slotValBits * k);
    mem_ = mem_.store(slot, ctx().ite(active, chunk, mem_.select(slot)));
    if (updateNp)
      memNp_ = memNp_.store(slot, ctx().ite(active, e.np, memNp_.select(slot)));
    SlotAddrInfo si = decomposeSlotAddr(slot, slotBits);
    if (recentStores_.size() >= kMaxRecentStores)
      recentStores_.erase(recentStores_.begin());
    recentStores_.push_back(SlotStoreEntry{slot, si.baseAst, si.constOff,
                                           si.isConstSlot, si.constSlotVal,
                                           chunk, e.np, active});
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

Z3Expr MemoryState::buildVolatileMismatch(const MemoryState &tgt) const {
  if (volatileEvents_.empty() && tgt.volatileEvents_.empty())
    return ctx().boolVal(false);
  size_t maxN = std::max(volatileEvents_.size(), tgt.volatileEvents_.size());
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
      Z3Expr actDiff = s.active.ne(t.active);
      Z3Expr detDiff = (s.nbytes != t.nbytes)
                           ? s.active
                           : s.active.land(s.addr.ne(t.addr));
      viols.push_back(actDiff.lor(detDiff));
    }
  }
  return ctx().mkOr(viols);
}

// ---- Control-flow snapshot / restore / conditional merge ----
// (SMEM/TMEM buffer and async copy methods live in SharedMemory.cpp.)

MemorySnapshot MemoryState::snapshot() const {
  return MemorySnapshot{mem_, memNp_, memNpAllTrue_, smem_, curAsyncGroup_,
                        pendingAsyncGroups_, recentStores_};
}

void MemoryState::restore(const MemorySnapshot &s) {
  mem_ = s.mem;
  memNp_ = s.memNp;
  memNpAllTrue_ = s.memNpAllTrue;
  smem_ = s.smem;
  curAsyncGroup_ = s.curAsyncGroup;
  pendingAsyncGroups_ = s.pendingAsyncGroups;
  recentStores_ = s.recentStores;
}

void MemoryState::mergeFromIf(const Z3Expr &cond, const MemorySnapshot &tSnap,
                              const MemorySnapshot &fSnap) {
  recentStores_.clear();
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
