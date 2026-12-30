#include "VerifierDetail.h"

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Analysis/AxisInfo.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>

using namespace mlir;

namespace veriton {

using namespace verifier_detail;

namespace {

static void updateFirstDefined(Z3Ctx &ctx, int64_t k, const Z3Expr &curVal, const Z3Expr &curNp,
                               Z3Expr &firstVal, Z3Expr &hasDef) {
  if (k == 0) {
    firstVal = curVal;
    hasDef = curNp;
  } else if (!hasDef.isTrue()) {
    firstVal = hasDef.isFalse() ? curVal : ctx.ite(hasDef, firstVal, curVal);
    hasDef = hasDef.isFalse() ? curNp : (curNp.isTrue() ? ctx.boolVal(true) : hasDef.lor(curNp));
  }
}

template <typename Fn>
static void forEachAxisGroup(size_t numel, size_t stride, int64_t dimSz, int64_t groupSize,
                             Fn &&fn) {
  for (size_t baseF = 0; baseF < numel; ++baseF) {
    int64_t baseCd = static_cast<int64_t>((baseF / stride) % static_cast<size_t>(dimSz));
    if ((baseCd % groupSize) != 0)
      continue;
    fn(baseF, std::min<int64_t>(groupSize, dimSz - baseCd));
  }
}

} // namespace

AxisInfoCheckResult verifyAxisInfoSoundness(ModuleOp mod, const VerifyOptions &opts) {
  auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  std::string hintErr;
  if (!validateModuleAxisHints(mod, hintErr))
    return AxisInfoCheckResult{VerifyStatus::Error, std::move(hintErr), "", {}, 0, elapsed()};

  ScopedArgAttrGuard argGuard(mod);
  triton::ModuleAxisInfoAnalysis axisAnalysis(mod);
  // Restore original parameter attributes immediately after analysis so
  // callOpToSMT never enforces mutated callee attributes during verification.
  argGuard.restore();

  // Private callees with in-module call sites are verified in-context when
  // executing their callers (callOpToSMT records callee args and body ops),
  // avoiding false positives on sound IPA facts propagated from callers.
  auto calledPrivate = collectCalledPrivateFuncs(mod);

  unsigned checked = 0;
  bool matchedAny = false;
  SMTStats stats;
  std::vector<std::pair<std::string, std::string>> smtQueries;
  auto finish = [&](VerifyStatus status, std::string reason, std::string offendingOp = "",
                    std::map<std::string, std::string> cex = {},
                    bool hasStats = true) -> AxisInfoCheckResult {
    return AxisInfoCheckResult{
        status,    std::move(reason), std::move(offendingOp), std::move(cex), checked,
        elapsed(), std::move(stats),  std::move(smtQueries),  hasStats};
  };

  for (Operation &topOp : mod.getBody()->getOperations()) {
    auto fi = dyn_cast<FunctionOpInterface>(topOp);
    if (!fi || fi.isExternal())
      continue;
    if (!opts.funcFilter.empty()) {
      if (fi.getName() != opts.funcFilter)
        continue;
    } else if (fi.isPrivate() && calledPrivate.contains(&topOp)) {
      continue;
    }
    matchedAny = true;

    Z3Ctx ctx;
    GlobalMemConfig memCfg;
    memCfg.allowPoisonInput = opts.allowPoisonInput;
    SharedEnv shared(ctx, memCfg);
    std::vector<Z3Expr> preconds;
    std::array<bool, 3> usedGrid = collectUsedGridPreconds({&topOp}, shared, preconds);
    std::vector<SymVal> symArgs;
    std::string errMsg;
    const auto *savedAttrs = argGuard.origAttrs(&topOp);
    for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
      DictionaryAttr aa =
          (savedAttrs && i < savedAttrs->size()) ? (*savedAttrs)[i] : DictionaryAttr();
      auto v = makeSymbolicArg(ctx, i, fi.getArgumentTypes()[i], aa, opts.allowPoisonInput,
                               shared.mem.ptrBits, shared.mem.trackFPRawBits, preconds, errMsg);
      if (!v)
        return finish(VerifyStatus::Error, errMsg, "", {}, false);
      symArgs.push_back(std::move(*v));
    }

    SymState st(shared, opts.maxUnroll);
    std::vector<SymVal> rets;
    std::vector<RecordedVal> recorded;
    if (!SymbolicExecutor(st).execFunction(&topOp, symArgs, rets, &recorded))
      return finish(VerifyStatus::Error, st.errorMsg, "", {}, false);
    if (!st.approxs.empty())
      return finish(VerifyStatus::Unknown, formatApproxReason({&st.approxs}), "", {}, false);

    ReusableSolver reusable(ctx, opts.timeoutMs);
    Z3Solver &solver = reusable.solver();

    for (const RecordedVal &rv : recorded) {
      Value val = rv.val;
      if (!std::holds_alternative<TensorVal>(rv.sym))
        continue;
      const auto &tv = std::get<TensorVal>(rv.sym);
      bool isIntOrPtr = isa<IntegerType, IndexType, triton::PointerType>(tv.elemType);
      bool isFloat = isa<FloatType>(tv.elemType);
      if ((!isIntOrPtr && !isFloat) || tv.elems.empty())
        continue;
      if (rv.reachCond.isFalse())
        continue;
      auto *ai = axisAnalysis.getAxisInfo(val);
      if (!ai || ai->getRank() == 0)
        continue;

      unsigned bw = isIntOrPtr ? tv.elems[0].val.bvSize() : mlirScalarBitWidth(tv.elemType);
      unsigned ptrStride = 1;
      if (auto pt = dyn_cast<triton::PointerType>(tv.elemType))
        ptrStride = mlirScalarByteWidth(pt.getPointeeType());

      llvm::SmallVector<int64_t, 4> shape = tv.shape;
      if (shape.empty())
        shape.push_back(1);
      if (static_cast<int>(shape.size()) != ai->getRank())
        continue;

      std::vector<Z3Expr> viols;
      bool nszSignObs = false;

      if (isIntOrPtr) {
        if (auto cv = ai->getConstantValue()) {
          Z3Expr expVal = apIntToBV(ctx, cv->zextOrTrunc(bw));
          for (size_t i = 0; i < tv.numel(); ++i)
            viols.push_back(tv.elems[i].np.land(tv.elems[i].val.ne(expVal)));
        }
      }

      size_t rank = shape.size();
      auto strides = computeRowMajorStrides(shape);

      auto laneConstancyBits = [&](size_t idx) -> Z3Expr {
        if (isFloat && !isFP8E4M3FN(tv.elemType))
          return elemToBV(ctx, tv.elems[idx]);
        return tv.elems[idx].val;
      };

      for (size_t d = 0; d < rank; ++d) {
        int64_t cont = std::max<int64_t>(1, ai->getContiguity(d));
        int64_t div = ai->getDivisibility(d);
        int64_t cons = std::max<int64_t>(1, ai->getConstancy(d));
        int64_t dimSz = shape[d];

        if (isIntOrPtr && (cont > 1 || div > 1)) {
          forEachAxisGroup(tv.numel(), strides[d], dimSz, cont, [&](size_t baseF, int64_t gLen) {
            Z3Expr hasDef = ctx.boolVal(false);
            Z3Expr firstBase = tv.elems[baseF].val;
            for (int64_t k = 0; k < gLen; ++k) {
              size_t f = baseF + static_cast<size_t>(k) * strides[d];
              Z3Expr impliedBase =
                  (k == 0)
                      ? tv.elems[f].val
                      : tv.elems[f].val.bvsub(ctx.bvVal(static_cast<uint64_t>(k) * ptrStride, bw));
              if (cont > 1 && k > 0 && !hasDef.isFalse() && !tv.elems[f].np.isFalse())
                viols.push_back(hasDef.land(tv.elems[f].np).land(impliedBase.ne(firstBase)));
              if (div > 1 && !tv.elems[f].np.isFalse())
                viols.push_back(
                    tv.elems[f].np.land(isDivisibleBy(ctx, impliedBase, static_cast<uint64_t>(div),
                                                      isa<triton::PointerType>(tv.elemType))
                                            .lnot()));
              if (cont > 1)
                updateFirstDefined(ctx, k, impliedBase, tv.elems[f].np, firstBase, hasDef);
            }
          });
        }

        if (cons > 1) {
          bool broadcastDimUniform = false;
          if (Operation *defOp = val.getDefiningOp()) {
            if (isa<triton::SplatOp>(defOp)) {
              broadcastDimUniform = true;
            } else if (auto bc = dyn_cast<triton::BroadcastOp>(defOp)) {
              auto srcShape = getShapeVec(bc.getSrc().getType());
              if (d < srcShape.size() && srcShape[d] == 1)
                broadcastDimUniform = true;
            }
          }
          forEachAxisGroup(tv.numel(), strides[d], dimSz, cons, [&](size_t baseF, int64_t gLen) {
            if (gLen <= 1)
              return;
            Z3Expr hasDef = ctx.boolVal(false);
            Z3Expr firstVal = laneConstancyBits(baseF);
            for (int64_t k = 0; k < gLen; ++k) {
              size_t f = baseF + static_cast<size_t>(k) * strides[d];
              if (isFloat && !broadcastDimUniform && !tv.elems[f].np.isFalse() &&
                  hasAnyZero(tv.elems[f]) && !tv.elems[f].anyZero->simplify().isFalse())
                nszSignObs = true;
              Z3Expr curVal = laneConstancyBits(f);
              if (k > 0 && !hasDef.isFalse() && !tv.elems[f].np.isFalse())
                viols.push_back(hasDef.land(tv.elems[f].np).land(curVal.ne(firstVal)));
              updateFirstDefined(ctx, k, curVal, tv.elems[f].np, firstVal, hasDef);
            }
          });
        }
      }

      if (nszSignObs)
        return finish(VerifyStatus::Unknown, "Approximations used: fastmath_nsz_sign_observable",
                      formatValueOrDefOp(val));

      if (viols.empty())
        continue;
      ++checked;

      Z3Expr query = rv.reachCond.land(ctx.mkOr(viols));
      if (query.isFalse())
        continue;
      reusable.prepare(preconds, {&st.hitUnrollBound, &st.ub});
      solver.add(query);
      if (opts.dumpSMT)
        smtQueries.emplace_back("axis_info_" + std::to_string(checked), solver.toSMTLIB2());
      ++stats.solverChecks;
      Z3_lbool res = solver.check();
      if (opts.smtStats)
        stats.z3Stats = solver.statsString();
      if (res == Z3_L_TRUE) {
        Z3Model m = solver.model();
        auto cex = extractCex(ctx, m, symArgs, {}, {}, opts.cexFull, false, &shared, &usedGrid);
        std::string aiStr;
        {
          llvm::raw_string_ostream os(aiStr);
          ai->print(os);
        }
        cex["claimed_axis_info"] = aiStr;
        cex["concrete_value"] = fmtTV(m, tv, false, opts.cexFull, 16);
        return finish(VerifyStatus::Incorrect, "Unsound AxisInfo claimed: " + aiStr,
                      formatValueOrDefOp(val), std::move(cex));
      }
      if (res == Z3_L_UNDEF)
        return finish(VerifyStatus::Unknown,
                      "Solver unknown on AxisInfo: " + solver.reasonUnknown(),
                      formatValueOrDefOp(val));
    }
    if (isVacuousUnrollBound(ctx, shared, preconds, st.ub, {&st.hitUnrollBound}, opts.timeoutMs,
                             &stats.solverChecks))
      return finish(VerifyStatus::Unknown,
                    "All defined executions exceed unroll bound; increase --unroll");
  }

  if (!opts.funcFilter.empty() && !matchedAny)
    return finish(VerifyStatus::Error, "No matching defined functions found", "", {}, false);

  return finish(VerifyStatus::Correct, "All checked AxisInfo facts are sound!");
}

} // namespace veriton
