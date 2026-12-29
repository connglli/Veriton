#include "veriton/Memory.h"

#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <numeric>

using namespace mlir;

namespace veriton {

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
    if (isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp, triton::ReshapeOp,
            triton::TransOp, triton::gpu::ConvertLayoutOp>(def))
      return boundAddPtrOffsetAbs(def->getOperand(0), hops + 1);
  }
  unsigned obw = mlirScalarBitWidth(getElemType(v.getType()));
  if (obw == 0 || obw >= 40)
    return std::nullopt;
  return (obw == 1) ? 1ULL : (1ULL << (obw - 1));
}

} // namespace

GlobalMemConfig analyzeGlobalMem(llvm::ArrayRef<Operation *> funcs, bool allowPoisonInput,
                                 unsigned maxUnroll, bool hasPinnedPtrArg) {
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

  bool ptrEscapes = hasPinnedPtrArg;
  bool needsFPRawBits = false;
  __uint128_t maxFuncDisp = 0;
  uint64_t maxPtrDiv = 1;
  uint64_t maxElemBytes = 8;
  auto recordElemBytes = [&](unsigned b) {
    maxElemBytes = std::max<uint64_t>(maxElemBytes, std::max(1u, b));
  };

  // Expand transitively across intra-module tt.call / func.call callees so
  // memory ops, pointer escapes, and FP bitcasts in helpers are analyzed.
  llvm::SmallVector<Operation *, 8> allFuncs(funcs.begin(), funcs.end());
  llvm::SmallPtrSet<Operation *, 8> seenFuncs(funcs.begin(), funcs.end());
  for (size_t idx = 0; idx < allFuncs.size(); ++idx) {
    Operation *fn = allFuncs[idx];
    if (!fn)
      continue;
    ModuleOp mod = fn->getParentOfType<ModuleOp>();
    if (!mod)
      continue;
    fn->walk([&](Operation *op) {
      StringRef callee;
      if (auto c = dyn_cast<triton::CallOp>(op))
        callee = c.getCallee();
      else if (auto c = dyn_cast<func::CallOp>(op))
        callee = c.getCallee();
      else
        return;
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

    __uint128_t fnDisp = 0;

    for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
      Type argTy = fi.getArgumentTypes()[i];
      Type argElemTy = getElemType(argTy);
      if (auto pt = dyn_cast<triton::PointerType>(argElemTy))
        recordElemBytes(mlirScalarByteWidth(pt.getPointeeType()));
      DictionaryAttr attrs = fi.getArgAttrDict(i);
      if (!attrs)
        continue;
      if (isa<FloatType>(argElemTy)) {
        for (int64_t c : parseHintIntVec(attrs.get("tt.constancy")))
          if (c > 1)
            needsFPRawBits = true;
      }
      auto pt = dyn_cast<triton::PointerType>(argElemTy);
      if (!pt)
        continue;
      unsigned elemBytes = mlirScalarByteWidth(pt.getPointeeType());
      auto handleDivVal = [&](int64_t dk) {
        if (dk > 1) {
          uint64_t u = static_cast<uint64_t>(dk);
          if ((u & (u - 1)) != 0 || u >= (1ULL << 30))
            ptrEscapes = true;
          else
            maxPtrDiv = std::max(maxPtrDiv, u);
        }
      };
      if (Attribute da = attrs.get("tt.divisibility")) {
        auto vals = parseHintIntVec(da);
        if (vals.empty())
          ptrEscapes = true;
        else
          for (int64_t v : vals)
            handleDivVal(v);
      }
      if (Attribute ca = attrs.get("tt.contiguity")) {
        auto vals = parseHintIntVec(ca);
        if (vals.empty()) {
          ptrEscapes = true;
        } else {
          auto st = dyn_cast<ShapedType>(argTy);
          for (size_t d = 0; d < vals.size(); ++d) {
            if (vals[d] > 1) {
              int64_t dimSz = (st && st.hasRank() && d < static_cast<size_t>(st.getRank()))
                                  ? st.getShape()[d]
                                  : 1;
              if (dimSz <= 0) {
                ptrEscapes = true;
              } else {
                int64_t spanElems = std::min<int64_t>(vals[d] - 1, dimSz - 1);
                fnDisp += static_cast<__uint128_t>(spanElems) * elemBytes;
              }
            }
          }
        }
      }
    }

    bool multiBlockFn = (fn->getNumRegions() > 0 && !fn->getRegion(0).hasOneBlock());

    fn->walk([&](Operation *op) {
      if (auto o = dyn_cast<triton::LoadOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getType());
        if (isa<triton::PointerType>(ety)) {
          unsafeGranPtrOrigin = true;
          ptrEscapes = true;
          return;
        }
        unsigned eb = mlirScalarByteWidth(ety);
        recordElemBytes(eb);
        mergeGcd(eb);
      } else if (auto o = dyn_cast<triton::StoreOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getValue().getType());
        if (isa<triton::PointerType>(ety))
          ptrEscapes = true;
        if (isa<FloatType>(ety))
          needsFPRawBits = true;
        unsigned eb = mlirScalarByteWidth(ety);
        recordElemBytes(eb);
        mergeGcd(eb);
      } else if (auto o = dyn_cast<triton::AtomicStoreOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getValue().getType());
        if (isa<triton::PointerType>(ety))
          ptrEscapes = true;
        if (isa<FloatType>(ety))
          needsFPRawBits = true;
        unsigned eb = mlirScalarByteWidth(ety);
        recordElemBytes(eb);
        mergeGcd(eb);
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
        unsigned eb = mlirScalarByteWidth(ety);
        recordElemBytes(eb);
        mergeGcd(eb);
      } else if (auto o = dyn_cast<triton::AtomicLoadOp>(op)) {
        hasGlobalMemOp = true;
        Type ety = getElemType(o.getType());
        if (isa<triton::PointerType>(ety)) {
          unsafeGranPtrOrigin = true;
          ptrEscapes = true;
          return;
        }
        unsigned eb = mlirScalarByteWidth(ety);
        recordElemBytes(eb);
        mergeGcd(eb);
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
        unsigned eb = mlirScalarByteWidth(ety);
        recordElemBytes(eb);
        mergeGcd(eb);
      } else if (auto o = dyn_cast<triton::gpu::AsyncCopyGlobalToLocalOp>(op)) {
        hasGlobalMemOp = true;
        auto mdTy = cast<triton::gpu::MemDescType>(o.getResult().getType());
        if (isa<triton::PointerType>(mdTy.getElementType())) {
          unsafeGranPtrOrigin = true;
          ptrEscapes = true;
          return;
        }
        unsigned eb = mlirScalarByteWidth(mdTy.getElementType());
        recordElemBytes(eb);
        mergeGcd(eb);
      } else if (isa<triton::MakeTensorDescOp>(op)) {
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
      } else if (isa<triton::amdgpu::MakeBufferDescOp>(op)) {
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
      } else if (isa<math::CopySignOp>(op)) {
        needsFPRawBits = true;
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
        size_t n = 0;
        if (!st.hasRank() || !numelFromShapeChecked(st.getShape(), n)) {
          ptrEscapes = true;
          unsafeGranPtrOrigin = true;
        } else {
          totalPtrElems += static_cast<unsigned>(std::min<size_t>(n, kMaxTensorElements));
        }
      }
      continue;
    }
    if (!isa<triton::PointerType>(ty))
      continue;
    ++numScalarPtrArgs;
    ++totalPtrElems;
    DictionaryAttr attrs = fi0.getArgAttrDict(i);
    if (attrs) {
      auto divVals = parseHintIntVec(attrs.get("tt.divisibility"));
      if (divVals.size() == 1 && divVals[0] > 1) {
        uint64_t u = static_cast<uint64_t>(divVals[0]);
        divGcd = (divGcd == 0) ? u : std::gcd(divGcd, u);
        continue;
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
  if (!ptrEscapes && totalPtrElems > 0 && totalPtrElems <= 64) {
    __uint128_t R = maxFuncDisp + maxElemBytes;
    __uint128_t req = std::max<__uint128_t>(static_cast<__uint128_t>(4) * totalPtrElems * R +
                                                static_cast<__uint128_t>(totalPtrElems) * maxPtrDiv,
                                            static_cast<__uint128_t>(2) * R + 1);
    unsigned minDivBits =
        static_cast<unsigned>(std::countr_zero(std::max<uint64_t>(maxPtrDiv, cfg.granularity))) + 6;
    unsigned K = std::max(12u, minDivBits);
    while (K < 48 && (static_cast<__uint128_t>(1) << (K - 2)) <= req)
      ++K;
    K = ((K + 3u) / 4u) * 4u;
    if (K < 48)
      cfg.ptrBits = K;
  }

  cfg.trackFPRawBits = needsFPRawBits;
  return cfg;
}

} // namespace veriton
