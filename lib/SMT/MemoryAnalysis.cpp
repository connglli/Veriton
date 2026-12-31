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
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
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

struct MemAnalysisState {
  bool hasGlobalMemOp = false;
  bool unsafeGranPtrOrigin = false;
  unsigned gcdBytes = 0;
  bool ptrEscapes = false;
  bool needsFPRawBits = false;
  __uint128_t maxFuncDisp = 0;
  uint64_t maxPtrDiv = 1;
  uint64_t maxElemBytes = 8;

  void mergeGcd(unsigned b) {
    if (b == 0)
      b = 1;
    gcdBytes = (gcdBytes == 0) ? b : std::gcd(gcdBytes, b);
  }

  void recordElemBytes(unsigned b) {
    maxElemBytes = std::max<uint64_t>(maxElemBytes, std::max(1u, b));
  }

  void noteMemAccess(Type ety, bool isLoad, bool isStore, bool escapes) {
    hasGlobalMemOp = true;
    if (escapes)
      ptrEscapes = true;
    if (isa<triton::PointerType>(ety)) {
      ptrEscapes = true;
      if (isLoad) {
        unsafeGranPtrOrigin = true;
        return;
      }
    }
    if (isStore && isa<FloatType>(ety))
      needsFPRawBits = true;
    unsigned eb = mlirScalarByteWidth(ety);
    recordElemBytes(eb);
    mergeGcd(eb);
  }
};

static llvm::SmallVector<Operation *, 8> collectTransitiveCallees(llvm::ArrayRef<Operation *> funcs,
                                                                  MemAnalysisState &st) {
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
      StringRef callee = getDirectCalleeName(op);
      if (callee.empty())
        return;
      // Interprocedural calls (including repeated/recursive calls) may
      // accumulate pointer offsets across frames; keep full 64-bit pointers.
      st.ptrEscapes = true;
      if (auto cf = mod.lookupSymbol<FunctionOpInterface>(callee)) {
        if (!cf.isExternal() && seenFuncs.insert(cf.getOperation()).second)
          allFuncs.push_back(cf.getOperation());
      }
    });
  }
  return allFuncs;
}

static void analyzeFuncHints(FunctionOpInterface fi, MemAnalysisState &st, __uint128_t &fnDisp) {
  for (Type rt : fi.getResultTypes())
    if (isa<triton::PointerType>(getElemType(rt)))
      st.ptrEscapes = true;

  for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
    Type argTy = fi.getArgumentTypes()[i];
    Type argElemTy = getElemType(argTy);
    if (auto pt = dyn_cast<triton::PointerType>(argElemTy))
      st.recordElemBytes(mlirScalarByteWidth(pt.getPointeeType()));
    DictionaryAttr attrs = fi.getArgAttrDict(i);
    if (!attrs)
      continue;
    if (isa<FloatType>(argElemTy)) {
      for (int64_t c : parseHintIntVec(attrs.get("tt.constancy")))
        if (c > 1)
          st.needsFPRawBits = true;
    }
    auto pt = dyn_cast<triton::PointerType>(argElemTy);
    if (!pt)
      continue;
    unsigned elemBytes = mlirScalarByteWidth(pt.getPointeeType());
    if (Attribute da = attrs.get("tt.divisibility")) {
      auto vals = parseHintIntVec(da);
      if (vals.empty()) {
        st.ptrEscapes = true;
      } else {
        for (int64_t dk : vals) {
          if (dk > 1) {
            uint64_t u = static_cast<uint64_t>(dk);
            if ((u & (u - 1)) != 0 || u >= (1ULL << 30))
              st.ptrEscapes = true;
            else
              st.maxPtrDiv = std::max(st.maxPtrDiv, u);
          }
        }
      }
    }
    if (Attribute ca = attrs.get("tt.contiguity")) {
      auto vals = parseHintIntVec(ca);
      if (vals.empty()) {
        st.ptrEscapes = true;
      } else {
        auto shapeTy = dyn_cast<ShapedType>(argTy);
        for (size_t d = 0; d < vals.size(); ++d) {
          if (vals[d] <= 1)
            continue;
          int64_t dimSz =
              (shapeTy && shapeTy.hasRank() && d < static_cast<size_t>(shapeTy.getRank()))
                  ? shapeTy.getShape()[d]
                  : 1;
          if (dimSz <= 0) {
            st.ptrEscapes = true;
          } else {
            int64_t spanElems = std::min<int64_t>(vals[d] - 1, dimSz - 1);
            fnDisp += static_cast<__uint128_t>(spanElems) * elemBytes;
          }
        }
      }
    }
  }
}

static void analyzeFuncOps(Operation *fn, unsigned maxUnroll, MemAnalysisState &st,
                           __uint128_t &fnDisp) {
  bool multiBlockFn = (fn->getNumRegions() > 0 && regionUsesCFG(fn->getRegion(0)));

  fn->walk([&](Operation *op) {
    if (auto o = dyn_cast<triton::LoadOp>(op)) {
      st.noteMemAccess(getElemType(o.getType()), /*isLoad=*/true, /*isStore=*/false, false);
    } else if (auto o = dyn_cast<triton::StoreOp>(op)) {
      st.noteMemAccess(getElemType(o.getValue().getType()), false, true, false);
    } else if (auto o = dyn_cast<triton::AtomicStoreOp>(op)) {
      st.noteMemAccess(getElemType(o.getValue().getType()), false, true, false);
    } else if (auto o = dyn_cast<triton::AtomicRMWOp>(op)) {
      st.noteMemAccess(getElemType(o.getVal().getType()), true, true, false);
    } else if (auto o = dyn_cast<triton::AtomicLoadOp>(op)) {
      st.noteMemAccess(getElemType(o.getType()), true, false, false);
    } else if (auto o = dyn_cast<triton::AtomicCASOp>(op)) {
      st.noteMemAccess(getElemType(o.getVal().getType()), true, true, false);
    } else if (auto o = dyn_cast<triton::gpu::AsyncCopyGlobalToLocalOp>(op)) {
      auto mdTy = cast<triton::gpu::MemDescType>(o.getResult().getType());
      st.noteMemAccess(mdTy.getElementType(), true, false, false);
    } else if (isa<triton::MakeTensorDescOp, triton::amdgpu::MakeBufferDescOp, triton::PtrToIntOp>(
                   op)) {
      st.ptrEscapes = true;
    } else if (auto o = dyn_cast<triton::DescriptorLoadOp>(op)) {
      st.noteMemAccess(getElemType(o.getType()), true, false, true);
    } else if (auto o = dyn_cast<triton::DescriptorStoreOp>(op)) {
      st.noteMemAccess(getElemType(o.getSrc().getType()), false, true, true);
    } else if (auto o = dyn_cast<triton::DescriptorGatherOp>(op)) {
      st.noteMemAccess(getElemType(o.getType()), true, false, true);
    } else if (auto o = dyn_cast<triton::DescriptorScatterOp>(op)) {
      st.noteMemAccess(getElemType(o.getSrc().getType()), false, true, true);
    } else if (auto o = dyn_cast<triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp>(op)) {
      auto mdTy = cast<triton::gpu::MemDescType>(o.getResult().getType());
      st.noteMemAccess(mdTy.getElementType(), true, false, true);
    } else if (auto o = dyn_cast<triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp>(op)) {
      auto mdTy = cast<triton::gpu::MemDescType>(o.getSrc().getType());
      st.noteMemAccess(mdTy.getElementType(), false, true, true);
    } else if (auto o = dyn_cast<triton::amdgpu::BufferLoadOp>(op)) {
      st.noteMemAccess(getElemType(o.getType()), true, false, true);
    } else if (auto o = dyn_cast<triton::amdgpu::BufferStoreOp>(op)) {
      st.noteMemAccess(getElemType(o.getValue().getType()), false, true, true);
    } else if (isa<triton::IntToPtrOp>(op)) {
      st.unsafeGranPtrOrigin = true;
      st.ptrEscapes = true;
    } else if (isa<math::CopySignOp>(op)) {
      st.needsFPRawBits = true;
    } else if (isa<arith::BitcastOp, triton::BitcastOp>(op)) {
      Type srcEt = getElemType(op->getOperand(0).getType());
      Type dstEt = getElemType(op->getResult(0).getType());
      if (isa<FloatType>(srcEt) || isa<FloatType>(dstEt))
        st.needsFPRawBits = true;
      if (isa<triton::PointerType>(dstEt) != isa<triton::PointerType>(srcEt)) {
        st.ptrEscapes = true;
        if (isa<triton::PointerType>(dstEt))
          st.unsafeGranPtrOrigin = true;
      }
    } else if (auto o = dyn_cast<triton::AddPtrOp>(op)) {
      auto ptrTy = cast<triton::PointerType>(getElemType(o.getPtr().getType()));
      unsigned elemBytes = mlirScalarByteWidth(ptrTy.getPointeeType());
      st.mergeGcd(elemBytes);
      if (!st.ptrEscapes) {
        if (multiBlockFn) {
          st.ptrEscapes = true;
        } else {
          uint64_t loopMult = 1;
          for (Operation *p = op->getParentOp(); p && p != fn; p = p->getParentOp()) {
            if (isa<scf::ForOp>(p)) {
              uint64_t u = std::max<uint64_t>(1, maxUnroll);
              if (loopMult > 64 / u) {
                st.ptrEscapes = true;
                break;
              }
              loopMult *= u;
            } else if (isa<scf::IfOp>(p)) {
              continue;
            } else if (auto er = dyn_cast<scf::ExecuteRegionOp>(p)) {
              if (regionUsesCFG(er.getRegion())) {
                st.ptrEscapes = true;
                break;
              }
            } else {
              st.ptrEscapes = true;
              break;
            }
          }
          if (!st.ptrEscapes) {
            if (auto absOff = boundAddPtrOffsetAbs(o.getOffset()))
              fnDisp += static_cast<__uint128_t>(*absOff) * elemBytes * loopMult;
            else
              st.ptrEscapes = true;
          }
        }
      }
    } else if (auto o = dyn_cast<triton::ExternElementwiseOp>(op)) {
      if (isa<triton::PointerType>(getElemType(o.getType()))) {
        st.unsafeGranPtrOrigin = true;
        st.ptrEscapes = true;
      }
      for (Value src : o.getSrcs())
        if (isa<triton::PointerType>(getElemType(src.getType())))
          st.ptrEscapes = true;
    }
  });
}

struct EntryPtrSummary {
  unsigned numScalarPtrArgs = 0;
  unsigned totalPtrElems = 0;
  bool anyTensorPtrArg = false;
  bool allScalarHaveDiv = true;
  uint64_t divGcd = 0;
};

static EntryPtrSummary analyzeEntryPtrArgs(FunctionOpInterface fi0, MemAnalysisState &st) {
  EntryPtrSummary sum;
  auto argTys = fi0.getArgumentTypes();
  for (unsigned i = 0; i < argTys.size(); ++i) {
    Type ty = argTys[i];
    if (isa<triton::TensorDescType>(ty)) {
      sum.allScalarHaveDiv = false;
      st.unsafeGranPtrOrigin = true;
      st.ptrEscapes = true;
      continue;
    }
    if (auto shapeTy = dyn_cast<ShapedType>(ty)) {
      if (isa<triton::PointerType>(shapeTy.getElementType())) {
        sum.anyTensorPtrArg = true;
        size_t n = 0;
        if (!shapeTy.hasRank() || !numelFromShapeChecked(shapeTy.getShape(), n)) {
          st.ptrEscapes = true;
          st.unsafeGranPtrOrigin = true;
        } else {
          sum.totalPtrElems += static_cast<unsigned>(std::min<size_t>(n, kMaxTensorElements));
        }
      }
      continue;
    }
    if (!isa<triton::PointerType>(ty))
      continue;
    ++sum.numScalarPtrArgs;
    ++sum.totalPtrElems;
    if (DictionaryAttr attrs = fi0.getArgAttrDict(i)) {
      auto divVals = parseHintIntVec(attrs.get("tt.divisibility"));
      if (divVals.size() == 1 && divVals[0] > 1) {
        uint64_t u = static_cast<uint64_t>(divVals[0]);
        sum.divGcd = (sum.divGcd == 0) ? u : std::gcd(sum.divGcd, u);
        continue;
      }
    }
    sum.allScalarHaveDiv = false;
  }
  return sum;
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

  MemAnalysisState st;
  st.ptrEscapes = hasPinnedPtrArg;

  auto allFuncs = collectTransitiveCallees(funcs, st);
  for (Operation *fn : allFuncs) {
    if (!fn)
      continue;
    auto fi = dyn_cast<FunctionOpInterface>(fn);
    if (!fi) {
      st.ptrEscapes = true;
      continue;
    }
    __uint128_t fnDisp = 0;
    analyzeFuncHints(fi, st, fnDisp);
    analyzeFuncOps(fn, maxUnroll, st, fnDisp);
    if (fnDisp > st.maxFuncDisp)
      st.maxFuncDisp = fnDisp;
  }

  auto fi0 = dyn_cast<FunctionOpInterface>(funcs[0]);
  if (!fi0)
    return cfg;

  EntryPtrSummary ptrs = analyzeEntryPtrArgs(fi0, st);

  // 2a: Slot granularity (requires poison-free initial memory + aligned pointers).
  if (!allowPoisonInput && st.hasGlobalMemOp && !st.unsafeGranPtrOrigin && st.gcdBytes > 1 &&
      !ptrs.anyTensorPtrArg && ptrs.numScalarPtrArgs > 0) {
    unsigned gran = std::min(st.gcdBytes & (~st.gcdBytes + 1), 8u);
    if (ptrs.numScalarPtrArgs >= 2) {
      if (!ptrs.allScalarHaveDiv || ptrs.divGcd <= 1) {
        gran = 1;
      } else {
        uint64_t divPow2 = ptrs.divGcd & (~ptrs.divGcd + 1);
        gran = std::min<unsigned>(gran, static_cast<unsigned>(std::min<uint64_t>(divPow2, 8)));
      }
    }
    cfg.granularity = std::max(1u, gran);
  }

  // 2b: Compact pointer bitwidth for non-escaping pointers.
  if (!st.ptrEscapes && ptrs.totalPtrElems > 0 && ptrs.totalPtrElems <= 64) {
    __uint128_t R = st.maxFuncDisp + st.maxElemBytes;
    __uint128_t req =
        std::max<__uint128_t>(static_cast<__uint128_t>(4) * ptrs.totalPtrElems * R +
                                  static_cast<__uint128_t>(ptrs.totalPtrElems) * st.maxPtrDiv,
                              static_cast<__uint128_t>(2) * R + 1);
    unsigned minDivBits =
        static_cast<unsigned>(std::countr_zero(std::max<uint64_t>(st.maxPtrDiv, cfg.granularity))) +
        6;
    unsigned K = std::max(12u, minDivBits);
    while (K < 48 && (static_cast<__uint128_t>(1) << (K - 2)) <= req)
      ++K;
    K = ((K + 3u) / 4u) * 4u;
    if (K < 48)
      cfg.ptrBits = K;
  }

  cfg.trackFPRawBits = st.needsFPRawBits;
  return cfg;
}

} // namespace veriton
