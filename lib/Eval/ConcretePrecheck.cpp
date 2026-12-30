#include "EvalDetail.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <array>
#include <chrono>
#include <sstream>

using namespace mlir;

namespace veriton {

namespace {

static uint64_t seedBitsForType(Type ety, unsigned probeIdx, unsigned argIdx, size_t lane) {
  if (isa<triton::PointerType>(ety))
    return 0x10000ULL + (static_cast<uint64_t>(argIdx) * 0x10000ULL) +
           static_cast<uint64_t>(probeIdx * 0x1000ULL) + static_cast<uint64_t>(lane * 64);
  if (isa<FloatType>(ety)) {
    double d = 0.0;
    if (probeIdx == 1) {
      d = 1.0 + static_cast<double>((argIdx + lane) % 5) * 0.25;
    } else if (probeIdx == 2) {
      uint64_t mix = (lane * 0x9E3779B97F4A7C15ULL) ^ ((argIdx + 1ULL) * 0xBF58476D1CE4E5B9ULL);
      int signedBucket = static_cast<int>((mix >> 24) % 129ULL) - 64;
      d = static_cast<double>(signedBucket) * 0.25 + ((lane == 1) ? 32.0 : 0.0);
    } else if (probeIdx == 3) {
      d = -(1.25 + static_cast<double>((argIdx + lane) % 5) * 0.5);
    }
    llvm::APFloat f(d);
    bool loses = false;
    f.convert(fpSem(ety), llvm::APFloat::rmNearestTiesToEven, &loses);
    return fromAPF(f);
  }
  unsigned bw = mlirScalarBitWidth(ety);
  if (probeIdx == 0)
    return 0;
  if (probeIdx == 1)
    return maskU(1ULL + lane, bw);
  if (probeIdx == 3)
    return maskU(static_cast<uint64_t>(-static_cast<int64_t>(1 + argIdx + lane)), bw);
  uint64_t mix = (0x5A3C19ULL * (argIdx + 1) + 17ULL * lane + 3ULL);
  return maskU(mix, bw);
}

static std::array<bool, 3> collectUsedGridAxes(llvm::ArrayRef<Operation *> funcs) {
  std::array<bool, 3> used = {false, false, false};
  llvm::SmallPtrSet<Operation *, 16> visited;
  std::vector<Operation *> worklist;
  for (Operation *fn : funcs) {
    if (fn && visited.insert(fn).second)
      worklist.push_back(fn);
  }
  while (!worklist.empty()) {
    Operation *fn = worklist.back();
    worklist.pop_back();
    auto mod = fn->getParentOfType<ModuleOp>();
    fn->walk([&](Operation *op) {
      if (auto pid = dyn_cast<triton::GetProgramIdOp>(op))
        used[static_cast<unsigned>(pid.getAxis())] = true;
      else if (auto np = dyn_cast<triton::GetNumProgramsOp>(op))
        used[static_cast<unsigned>(np.getAxis())] = true;
      else if (mod) {
        StringRef calleeName = getDirectCalleeName(op);
        if (!calleeName.empty()) {
          if (auto callee = mod.lookupSymbol<FunctionOpInterface>(calleeName)) {
            if (!callee.isExternal() && visited.insert(callee.getOperation()).second)
              worklist.push_back(callee.getOperation());
          }
        }
      }
    });
  }
  return used;
}

static std::map<std::string, std::string>
buildCexMap(MLIRContext *ctx, const EvalState &st, const std::array<bool, 3> &usedGrid,
            const std::vector<CVal> &args, const std::vector<CVal> &sRets,
            const std::vector<CVal> &tRets, bool cexFull, bool includeMismatchLane) {
  std::map<std::string, std::string> cex;
  static constexpr const char *kAxes[3] = {"x", "y", "z"};
  Type i32Ty = IntegerType::get(ctx, 32);
  for (int i = 0; i < 3; ++i) {
    if (!usedGrid[i])
      continue;
    cex[std::string("program_id.") + kAxes[i]] =
        fmtEvalElem(CElem{false, st.progId[i]}, i32Ty, EvalFormat::SmtHex);
    cex[std::string("num_programs.") + kAxes[i]] =
        fmtEvalElem(CElem{false, st.numProgs[i]}, i32Ty, EvalFormat::SmtHex);
  }
  for (size_t i = 0; i < args.size(); ++i) {
    std::string s = fmtCVal(args[i], ctx, cexFull, EvalFormat::SmtHex);
    if (!s.empty())
      cex["%arg" + std::to_string(i)] = std::move(s);
  }
  for (size_t i = 0; i < sRets.size() && i < tRets.size(); ++i) {
    if (sRets[i].index() != tRets[i].index())
      continue;
    std::string ss = fmtCVal(sRets[i], ctx, cexFull, EvalFormat::SmtHex);
    std::string ts = fmtCVal(tRets[i], ctx, cexFull, EvalFormat::SmtHex);
    if (!ss.empty()) {
      cex["src_ret_" + std::to_string(i)] = std::move(ss);
      cex["tgt_ret_" + std::to_string(i)] = std::move(ts);
    }
    if (includeMismatchLane && std::holds_alternative<CTensor>(sRets[i]) &&
        !cex.count("mismatch_lane")) {
      const auto &sr = std::get<CTensor>(sRets[i]);
      const auto &tr = std::get<CTensor>(tRets[i]);
      if (sr.elems.size() > 1 && sr.elems.size() == tr.elems.size()) {
        for (size_t k = 0; k < sr.elems.size(); ++k) {
          if (!elemRefines(sr.elems[k], tr.elems[k], sr.elemTy)) {
            cex["mismatch_lane"] = formatMismatchLane(
                i, k, sr.shape, fmtEvalElem(sr.elems[k], sr.elemTy, EvalFormat::SmtHex),
                fmtEvalElem(tr.elems[k], tr.elemTy, EvalFormat::SmtHex));
            break;
          }
        }
      }
    }
  }
  return cex;
}

} // namespace

ConcreteRefutation tryConcretePrecheck(Operation *srcFunc, Operation *tgtFunc, unsigned srcUnroll,
                                       unsigned tgtUnroll, bool checkMemory, bool cexFull) {
  auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  std::string sigErr;
  if (!checkFuncPairCompatible(srcFunc, tgtFunc, sigErr))
    return {};
  auto srcFI = cast<FunctionOpInterface>(srcFunc);
  auto tgtFI = cast<FunctionOpInterface>(tgtFunc);
  auto argTys = srcFI.getArgumentTypes();

  // Conservatively bail out if arg hint attributes constrain valid inputs.
  for (unsigned i = 0; i < argTys.size(); ++i) {
    if (!isSupportedEvalType(argTys[i]))
      return {};
    for (DictionaryAttr d : {srcFI.getArgAttrDict(i), tgtFI.getArgAttrDict(i)}) {
      if (d && (d.contains("tt.divisibility") || d.contains("tt.contiguity") ||
                d.contains("tt.constancy")))
        return {};
    }
  }

  std::array<bool, 3> usedGrid = collectUsedGridAxes({srcFunc, tgtFunc});

  for (unsigned probe = 0; probe < 4; ++probe) {
    std::vector<CVal> args;
    args.reserve(argTys.size());
    for (unsigned i = 0; i < argTys.size(); ++i) {
      if (isa<triton::TensorDescType>(argTys[i])) {
        uint64_t base = 0x10000ULL + static_cast<uint64_t>(i) * 0x10000ULL +
                        static_cast<uint64_t>(probe) * 4096;
        args.push_back(makeDefaultTensorDesc(argTys[i], base, 1, probe, probe == 2));
        continue;
      }
      auto sh = getShapeVec(argTys[i]);
      Type ety = getElemType(argTys[i]);
      size_t n = numelFromShape(sh);
      CTensor tv{sh, ety, {}};
      tv.elems.reserve(n);
      for (size_t k = 0; k < n; ++k)
        tv.elems.push_back(CElem{false, seedBitsForType(ety, probe, i, k)});
      args.push_back(std::move(tv));
    }

    EvalState sSt, tSt;
    sSt.maxUnroll = srcUnroll;
    tSt.maxUnroll = tgtUnroll;
    std::vector<CVal> sRets, tRets;
    if (!ConcreteExec(sSt).execFunc(srcFunc, args, sRets) ||
        !ConcreteExec(tSt).execFunc(tgtFunc, args, tRets))
      return {};
    if (sSt.approxHit || tSt.approxHit)
      return {};
    if (sSt.boundHit || tSt.boundHit || sSt.ub)
      continue;

    MLIRContext *mctx = srcFunc->getContext();
    auto diff = compareConcreteRuns(mctx, sSt, tSt, sRets, tRets, checkMemory,
                                    /*checkOOBBeforeReturns=*/true);
    switch (diff.kind) {
    case ConcreteDiffKind::Equal:
      break;
    case ConcreteDiffKind::Unsupported:
    case ConcreteDiffKind::Error:
      return {};
    case ConcreteDiffKind::TargetUB:
    case ConcreteDiffKind::OOBReadUB:
    case ConcreteDiffKind::OOBWriteUB:
      return {true, "Source is more defined than target (target triggered UB)",
              buildCexMap(mctx, sSt, usedGrid, args, sRets, tRets, cexFull, false), elapsed()};
    case ConcreteDiffKind::ReturnPoison:
      return {true, "Target is more poisonous than source",
              buildCexMap(mctx, sSt, usedGrid, args, sRets, tRets, cexFull, true), elapsed()};
    case ConcreteDiffKind::ReturnVal:
      return {true, "Value mismatch",
              buildCexMap(mctx, sSt, usedGrid, args, sRets, tRets, cexFull, true), elapsed()};
    case ConcreteDiffKind::GlobalMem: {
      auto cex = buildCexMap(mctx, sSt, usedGrid, args, sRets, tRets, cexFull, false);
      std::ostringstream oss;
      oss << "#x" << std::hex << diff.addr;
      cex["mem_probe_addr"] = oss.str();
      return {true, "Mismatch in global memory", std::move(cex), elapsed()};
    }
    case ConcreteDiffKind::Volatile:
      return {true, "Volatile memory access mismatch",
              buildCexMap(mctx, sSt, usedGrid, args, sRets, tRets, cexFull, false), elapsed()};
    }
  }
  return {};
}

} // namespace veriton
