#include "VerifierDetail.h"

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Analysis/AxisInfo.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>

using namespace mlir;

namespace veriton {

using namespace verifier_detail;

AxisInfoCheckResult verifyAxisInfoSoundness(ModuleOp mod, const VerifyOptions &opts) {
  auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  std::string hintErr;
  if (!validateModuleAxisHints(mod, hintErr))
    return AxisInfoCheckResult{VerifyStatus::Error, std::move(hintErr), "", {}, 0, elapsed()};

  llvm::DenseMap<Operation *, std::vector<DictionaryAttr>> origArgAttrs;
  for (Operation &topOp : mod.getBody()->getOperations()) {
    auto fi = dyn_cast<FunctionOpInterface>(topOp);
    if (!fi || fi.isExternal())
      continue;
    std::vector<DictionaryAttr> attrs;
    attrs.reserve(fi.getNumArguments());
    for (unsigned i = 0; i < fi.getNumArguments(); ++i)
      attrs.push_back(fi.getArgAttrDict(i));
    origArgAttrs[&topOp] = std::move(attrs);
  }

  struct RestoreArgAttrs {
    llvm::DenseMap<Operation *, std::vector<DictionaryAttr>> &saved;
    ~RestoreArgAttrs() {
      for (auto &[op, attrs] : saved) {
        if (auto fi = dyn_cast<FunctionOpInterface>(op))
          for (unsigned i = 0; i < attrs.size() && i < fi.getNumArguments(); ++i)
            fi.setArgAttrs(i, attrs[i]);
      }
    }
  } restoreGuard{origArgAttrs};

  triton::ModuleAxisInfoAnalysis axisAnalysis(mod);
  // Restore original parameter attributes immediately after analysis (while
  // keeping restoreGuard active) so callOpToSMT never enforces mutated callee
  // attributes during symbolic verification.
  for (auto &[op, attrs] : origArgAttrs) {
    if (auto fi = dyn_cast<FunctionOpInterface>(op))
      for (unsigned i = 0; i < attrs.size() && i < fi.getNumArguments(); ++i)
        fi.setArgAttrs(i, attrs[i]);
  }

  // Private callees with in-module call sites are verified in-context when
  // executing their callers (callOpToSMT records callee args and body ops),
  // avoiding false positives on sound IPA facts propagated from callers.
  llvm::SmallPtrSet<Operation *, 16> calledPrivate;
  mod.walk([&](Operation *op) {
    StringRef calleeName;
    if (auto tc = dyn_cast<triton::CallOp>(op))
      calleeName = tc.getCallee();
    else if (auto fc = dyn_cast<func::CallOp>(op))
      calleeName = fc.getCallee();
    if (!calleeName.empty()) {
      if (auto callee = mod.lookupSymbol<FunctionOpInterface>(calleeName))
        if (callee.isPrivate())
          calledPrivate.insert(callee.getOperation());
    }
  });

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
    const auto &savedAttrs = origArgAttrs[&topOp];
    for (unsigned i = 0; i < fi.getNumArguments(); ++i) {
      DictionaryAttr aa = (i < savedAttrs.size()) ? savedAttrs[i] : DictionaryAttr();
      auto v = makeSymbolicArg(ctx, i, fi.getArgumentTypes()[i], aa, opts.allowPoisonInput,
                               shared.mem.ptrBits, shared.mem.trackFPRawBits, preconds, errMsg);
      if (!v)
        return finish(VerifyStatus::Error, errMsg, "", {}, false);
      symArgs.push_back(std::move(*v));
    }

    SymState st(shared, opts.maxUnroll, "ai");
    std::vector<SymVal> rets;
    std::vector<RecordedVal> recorded;
    if (!SymbolicExecutor(st).execFunction(&topOp, symArgs, rets, &recorded))
      return finish(VerifyStatus::Error, st.errorMsg, "", {}, false);
    if (!st.approxs.empty()) {
      std::string msg = "Approximations used:";
      for (const auto &a : st.approxs)
        msg += " " + a;
      return finish(VerifyStatus::Unknown, msg, "", {}, false);
    }

    Z3Solver solver(ctx, opts.timeoutMs);
    bool solverDirty = false;
    auto prepareSolver = [&]() {
      if (solverDirty)
        solver.reset();
      solver.setTimeout(opts.timeoutMs);
      for (const auto &p : preconds)
        if (!p.isTrue())
          solver.add(p);
      if (!st.hitUnrollBound.isFalse())
        solver.add(st.hitUnrollBound.lnot());
      if (!st.ub.isFalse())
        solver.add(st.ub.lnot());
      solverDirty = true;
    };

    for (const RecordedVal &rv : recorded) {
      Value val = rv.val;
      if (!std::holds_alternative<TensorVal>(rv.sym))
        continue;
      const auto &tv = std::get<TensorVal>(rv.sym);
      if (!isa<IntegerType, IndexType, triton::PointerType>(tv.elemType))
        continue;
      if (rv.reachCond.isFalse())
        continue;
      auto *ai = axisAnalysis.getAxisInfo(val);
      if (!ai || ai->getRank() == 0)
        continue;

      unsigned bw = mlirScalarBitWidth(tv.elemType);
      unsigned ptrStride = 1;
      if (auto pt = dyn_cast<triton::PointerType>(tv.elemType))
        ptrStride = mlirScalarByteWidth(pt.getPointeeType());

      llvm::SmallVector<int64_t, 4> shape = tv.shape;
      if (shape.empty())
        shape.push_back(1);
      if (static_cast<int>(shape.size()) != ai->getRank())
        continue;

      std::vector<Z3Expr> viols;

      if (auto cv = ai->getConstantValue()) {
        Z3Expr expVal = apIntToBV(ctx, cv->zextOrTrunc(bw));
        for (size_t i = 0; i < tv.numel(); ++i)
          viols.push_back(tv.elems[i].np.land(tv.elems[i].val.ne(expVal)));
      }

      size_t rank = shape.size();
      llvm::SmallVector<size_t, 4> strides(rank, 1);
      for (int d = static_cast<int>(rank) - 2; d >= 0; --d)
        strides[d] = strides[d + 1] * static_cast<size_t>(shape[d + 1]);

      for (size_t d = 0; d < rank; ++d) {
        int64_t cont = std::max<int64_t>(1, ai->getContiguity(d));
        int64_t div = ai->getDivisibility(d);
        int64_t cons = std::max<int64_t>(1, ai->getConstancy(d));
        int64_t dimSz = shape[d];

        for (size_t f = 0; f < tv.numel(); ++f) {
          int64_t cd = static_cast<int64_t>((f / strides[d]) % static_cast<size_t>(dimSz));

          if (cont > 1 && (cd % cont) != 0) {
            int64_t baseCd = cd - (cd % cont);
            size_t baseF = f - static_cast<size_t>(cd - baseCd) * strides[d];
            uint64_t delta = static_cast<uint64_t>(cd - baseCd) * ptrStride;
            Z3Expr expected = tv.elems[baseF].val.bvadd(ctx.bvVal(delta, bw));
            viols.push_back(
                tv.elems[baseF].np.land(tv.elems[f].np).land(tv.elems[f].val.ne(expected)));
          }

          if (div > 1 && (cd % cont) == 0) {
            uint64_t modVal = static_cast<uint64_t>(div);
            viols.push_back(
                tv.elems[f].np.land(isDivisibleBy(ctx, tv.elems[f].val, modVal).lnot()));
          }

          if (cons > 1 && (cd % cons) != 0) {
            int64_t baseCd = cd - (cd % cons);
            size_t baseF = f - static_cast<size_t>(cd - baseCd) * strides[d];
            viols.push_back(tv.elems[baseF]
                                .np.land(tv.elems[f].np)
                                .land(tv.elems[f].val.ne(tv.elems[baseF].val)));
          }
        }
      }

      if (viols.empty())
        continue;
      ++checked;

      Z3Expr query = rv.reachCond.land(ctx.mkOr(viols));
      if (query.isFalse())
        continue;
      prepareSolver();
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
        std::string opStr, aiStr;
        {
          llvm::raw_string_ostream os(opStr);
          if (Operation *def = val.getDefiningOp())
            def->print(os);
          else
            val.print(os);
        }
        {
          llvm::raw_string_ostream os(aiStr);
          ai->print(os);
        }
        cex["claimed_axis_info"] = aiStr;
        cex["concrete_value"] = fmtTV(m, tv, false, opts.cexFull, 16);
        return finish(VerifyStatus::Incorrect, "Unsound AxisInfo claimed: " + aiStr, opStr,
                      std::move(cex));
      }
      if (res == Z3_L_UNDEF) {
        std::string opStr;
        llvm::raw_string_ostream os(opStr);
        if (Operation *def = val.getDefiningOp())
          def->print(os);
        else
          val.print(os);
        return finish(VerifyStatus::Unknown,
                      "Solver unknown on AxisInfo: " + solver.reasonUnknown(), opStr);
      }
    }
    if (!st.hitUnrollBound.isFalse() && !st.ub.isTrue()) {
      Z3Sort slotSort = ctx.bvSort(shared.mem.ptrBits - shared.mem.granShift);
      Z3Expr allValid = ctx.constArray(slotSort, ctx.boolVal(true));
      auto addBase = [&](Z3Solver &s) {
        for (const auto &p : preconds)
          if (!p.isTrue())
            s.add(p);
        s.add(shared.mem.validRead.eq(allValid));
        s.add(shared.mem.validWrite.eq(allValid));
        if (!st.ub.isFalse())
          s.add(st.ub.lnot());
      };
      bool hasNonBound = false;
      if (!st.hitUnrollBound.isTrue()) {
        Z3Solver boundSolver(ctx, std::min<unsigned>(opts.timeoutMs, 3000));
        addBase(boundSolver);
        boundSolver.add(st.hitUnrollBound.lnot());
        ++stats.solverChecks;
        hasNonBound = (boundSolver.check() == Z3_L_TRUE);
      }
      if (!hasNonBound) {
        Z3Solver defSolver(ctx, std::min<unsigned>(opts.timeoutMs, 3000));
        addBase(defSolver);
        ++stats.solverChecks;
        if (defSolver.check() != Z3_L_FALSE)
          return finish(VerifyStatus::Unknown,
                        "All defined executions exceed unroll bound; increase --unroll");
      }
    }
  }

  if (!opts.funcFilter.empty() && !matchedAny)
    return finish(VerifyStatus::Error, "No matching defined functions found", "", {}, false);

  return finish(VerifyStatus::Correct, "All checked AxisInfo facts are sound!");
}

} // namespace veriton
